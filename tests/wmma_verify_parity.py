#!/usr/bin/env python3
"""Live parity for the gfx1151 verify-K kernels against a numpy oracle.

The streams, meta, LUT, x and the expected y are *real* fixtures built by
`kernels/gpu/tans_ref.pack_tans_bf16_matrix` from a seeded random BF16 matrix,
so the harness has ground truth instead of a self-consistency claim:

  yref (nc16_tans_bf16_verify_k16)  ~= ynew (nc16_tans_bf16_verify_k16w) ~= Ye

Ye = x @ W.T in float64, rounded to f32. `loom-test` evaluates the
`check.expect.approximate` records (loom-benchmark's dispatch_complete
measurement does not check anything).

  tests/wmma_verify_parity.py --n 64 --k 512 --tokens 16
  tests/wmma_verify_parity.py --n 2048 --k 3072 --tokens 16
  tests/wmma_verify_parity.py --only new        # negative control: must FAIL
  tests/wmma_verify_parity.py --only none       # negative control: must FAIL
  tests/wmma_verify_parity.py --sanitizer all --n 64 --k 512 --tokens 16
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels" / "gpu"))

import bench_verify_k_72l as B  # noqa: E402
import tans_ref as T  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_LOOM = REPO_ROOT / "kernels" / "gpu" / "nc16_verify_k.loom"
LOOM_03_TEST = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-test/loom-test"
)
TGT = "@nc16_vk_w64"


def build_fixtures(n: int, k: int, tokens: int, seed: int, out: Path) -> dict:
    rng = np.random.default_rng(seed)
    # Realistic BF16 weights: exponents clustered like trained weights.
    w_f32 = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
    w_u16 = T.f32_to_bf16_u16(w_f32)
    lut, meta, stream, sm, _table = T.pack_tans_bf16_matrix(w_u16)
    w_rt = T.bf16_u16_to_f32(w_u16).astype(np.float64)
    x = (rng.standard_normal((tokens, k)) * 0.5).astype(np.float32)
    ye = (x.astype(np.float64) @ w_rt.T).astype(np.float32)

    n_grp = (n + 63) // 64
    avg_bits = 2.625
    wpr = int((k * avg_bits + 31) // 32) + 4
    slen = max(stream.size + 4096, n_grp * 64 * wpr + 128)
    s_pad = np.zeros(slen, dtype=np.int32)
    s_pad[: stream.size] = stream
    sm_len = n_grp * (k // 16) * 64 * 16
    assert sm.size == sm_len, (sm.size, sm_len)

    np.save(out / "lut.npy", lut.astype(np.int32))
    np.save(out / "meta.npy", meta.reshape(-1).astype(np.int32))
    np.save(out / "stream.npy", s_pad)
    np.save(out / "sm.npy", sm.reshape(-1).astype(np.int8))
    np.save(out / "x.npy", x.reshape(-1).astype(np.float32))
    np.save(out / "ye.npy", ye.reshape(-1).astype(np.float32))
    return dict(
        slen=slen,
        sm_len=sm_len,
        stream_used=int(stream.size),
        yabs_max=float(np.abs(ye).max()),
        wabs_max=float(np.abs(w_rt).max()),
    )


def build_case(n: int, k: int, tokens: int, atol: float, rtol: float, only: str) -> tuple[str, int, int]:
    n_grp = (n + 63) // 64
    avg_bits = 2.625
    wpr = int((k * avg_bits + 31) // 32) + 4
    slen_guess = n_grp * 64 * wpr + 128
    sm_len = n_grp * (k // 16) * 64 * 16
    # Real sizes come back from build_fixtures(); the case only needs the file
    # contents, so probe the written npy shapes after the fact.
    return "", slen_guess, sm_len


def gen_case(
    n: int,
    k: int,
    tokens: int,
    atol: float,
    rtol: float,
    only: str,
    slen: int,
    sm_len: int,
    ynew_fill: float,
    extra_lut_check: bool,
    dump: bool = False,
    new_kernel: str = "nc16_tans_bf16_verify_k16w",
) -> str:
    head = (
        B._init_meta_k(TGT)
        + B._init_bf16_lut2625("@nc16_vk_w32")
        + "\ncheck.case public @wmma_parity {\n"
        + f"  %nd = check.literal value({n}) : index\n"
        + f"  %kd = check.literal value({k}) : index\n"
        + f"  %tk = check.literal value({tokens}) : index\n"
        + f"  %sl = check.literal value({slen}) : index\n"
        + f"  %am = check.literal value(0) : i32\n"
    )
    buf = (
        f"  %meta = check.file.read.npy path(\"meta.npy\") : tensor<{n * 3}xi32>\n"
        + f"  %lut = check.file.read.npy path(\"lut.npy\") : tensor<1024xi32>\n"
        + f"  %stream = check.file.read.npy path(\"stream.npy\") : tensor<{slen}xi32>\n"
        + f"  %sm = check.file.read.npy path(\"sm.npy\") : tensor<{sm_len}xi8>\n"
        + f"  %x = check.file.read.npy path(\"x.npy\") : tensor<{tokens * k}xf32>\n"
        + f"  %ye = check.file.read.npy path(\"ye.npy\") : tensor<{tokens * n}xf32>\n"
        + f"  %yref = check.generate.fill value(0.0) : tensor<{tokens * n}xf32>\n"
        + f"  %ynew = check.generate.fill value({ynew_fill}) : tensor<{tokens * n}xf32>\n"
    )
    if extra_lut_check:
        buf += "  %lz = check.generate.fill value(0) : tensor<1024xi32>\n"
    body = ""
    ty = f"tensor<{tokens * k}xf32>, tensor<1024xi32>, tensor<{n * 3}xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{tokens * n}xf32>"
    if only in ("ref", "both"):
        body += (
            "  kernel.launch @nc16_tans_bf16_verify_k16[%nd, %tk](%nd, %kd, %tk, %sl, %am, %x, %lut, %meta, %stream, %sm, %yref) "
            f": [index, index](index, index, index, index, i32, {ty})\n"
        )
    if only in ("new", "both"):
        body += (
            f"  kernel.launch @{new_kernel}[%nd, %tk](%nd, %kd, %tk, %sl, %am, %x, %lut, %meta, %stream, %sm, %ynew) "
            f": [index, index](index, index, index, index, i32, {ty})\n"
        )
    body += (
        f"  check.expect.approximate actual(%yref) expected(%ye) atol({atol}) rtol({rtol}) nan(same) : tensor<{tokens * n}xf32>, tensor<{tokens * n}xf32>\n"
    )
    if only == "both":
        body += (
            f"  check.expect.approximate actual(%ynew) expected(%ye) atol({atol}) rtol({rtol}) nan(same) : tensor<{tokens * n}xf32>, tensor<{tokens * n}xf32>\n"
            + f"  check.expect.approximate actual(%ynew) expected(%yref) atol({atol}) rtol({rtol}) nan(same) : tensor<{tokens * n}xf32>, tensor<{tokens * n}xf32>\n"
        )
    if extra_lut_check:
        body += "  check.expect.equal actual(%lut) expected(%lz) : tensor<1024xi32>\n"
    if dump:
        for nm in ("yref", "ynew"):
            body += f'  check.file.write.npy value(%{nm}) path("{nm}.npy") mode(always) : tensor<{tokens * n}xf32>\n'
    body += "  check.return\n}\n"
    return head + buf + body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--atol", type=float, default=2e-4)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--only", choices=["none", "ref", "new", "both"], default="both")
    ap.add_argument("--ynew-fill", type=float, default=0.0)
    ap.add_argument("--sanitizer", default="")
    ap.add_argument("--lutcheck", action="store_true", help="prove dispatch by expecting lut!=fill")
    ap.add_argument("--keep", default="", help="copy the generated module here")
    ap.add_argument("--dump", action="store_true", help="write yref/ynew npy and keep the module dir")
    ap.add_argument("--new-kernel", default="nc16_tans_bf16_verify_k16w",
                    help="candidate kernel symbol compared against the shipped K=16 one")
    args = ap.parse_args()

    B.check_gpu_ready()
    tmp_obj = tempfile.TemporaryDirectory(prefix="nc16_par_")
    tmp = Path(tmp_obj.name)
    info = build_fixtures(args.n, args.k, args.tokens, args.seed, tmp)
    case = gen_case(
        args.n, args.k, args.tokens, args.atol, args.rtol, args.only,
        info["slen"], info["sm_len"], args.ynew_fill, args.lutcheck, args.dump,
        args.new_kernel,
    )
    src = VERIFY_LOOM.read_text() + "\n" + case
    lp = tmp / "par.loom"
    lp.write_text(src)
    if args.keep:
        Path(args.keep).write_text(src)
    cmd = [
        "timeout", "170", "nice", "-n", "10", str(LOOM_03_TEST), str(lp),
        "--case=@wmma_parity", "--device=rdna",
    ]
    if args.sanitizer:
        cmd += [f"--sanitizer={args.sanitizer}"]
    if args.dump:
        cmd += [f"--file-output-root={tmp / 'out'}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(
        f"n={args.n} k={args.k} tokens={args.tokens} only={args.only} "
        f"stream={info['stream_used']}/{info['slen']} sm={info['sm_len']} "
        f"|y|max={info['yabs_max']:.3f}"
    )
    out = proc.stdout.strip()
    if not out:
        print(proc.stderr[-3000:])
        return 1
    try:
        data = json.loads(out.splitlines()[-1])
    except Exception:
        print(out[-3000:])
        print(proc.stderr[-2000:])
        return 1
    samples = data.get("samples", [])
    exp = samples[0]["expectations"] if samples else {}
    print(
        f"sample_count={data.get('sample_count')} failed={data.get('failed_sample_count')} "
        f"planning_issues={data.get('planning_issue_count')} "
        f"expectations={exp.get('expectation_count')}"
    )
    for f in exp.get("failures", []):
        print("failure:", json.dumps(f)[:600])
    if data.get("planning_issues"):
        print("planning:", json.dumps(data["planning_issues"])[:2000])
    ok = data.get("failed_sample_count") == 0 and data.get("sample_count", 0) > 0
    print("PARITY", "PASS" if ok else "FAIL")
    if args.dump:
        root = tmp / "out"
        npys = sorted(root.rglob("*.npy"))
        print("dumps:", [str(p.relative_to(root)) for p in npys])
        outdir = Path("/tmp/par_dump")
        outdir.mkdir(exist_ok=True)
        for p in npys:
            np.save(outdir / p.name, np.load(p))
        for p in ("lut.npy", "meta.npy", "stream.npy", "sm.npy", "x.npy", "ye.npy"):
            np.save(outdir / p, np.load(tmp / p))
        print("collected to /tmp/par_dump")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
