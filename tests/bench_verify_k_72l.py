#!/usr/bin/env python3
"""Live gfx1151 Cold-DRAM 72-Sublayer K=1, 4, 8, 16 Verify Scaling Benchmark (DPM=auto).

Measures full 72-sublayer NemoChonk-Nano-95B-A7B GPU compute time across K = 1, 4, 8, 16:
  - Enforces GPU lock rule before EVERY dispatch: fuser /dev/kfd empty, gpu_busy_percent == 0,
    DPM == auto, nice -n 10 for compilation.
  - Cold LPDDR5X DRAM: every weight-bound sweep touches >= 156 MB >> 32 MB MALL across
    distinct weight tensors (zero MALL cache illusion).
  - Exact 72L geometry: 32L GDP (in_proj 18528x3072, wo 3072x1536, causal step),
    4L Dense FFN (12288x3072, 3072x12288 zskip), 28L Shared FFN (4096x3072, 3072x4096 zskip),
    28L Router+Down (1280x3072) + Top-10 Router + Routed Up (3072x768),
    8L DSA (qkv 5248x3072, wo 3072x4096, FP8 idx 4K + attn top2048),
    72L HC Read+RMSNorm, 28L Routed MoE MXFP4 (real-trace unique union U=10/29/48/78),
    and 262,144x3,072 Exact Q4_G128 CS lm_head (1x screen pass + union tANS eval + dense fallback).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "kernels" / "gpu"
VERIFY_LOOM = KERNELS_DIR / "nc16_verify_k.loom"
LOOM_03_BENCH = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.tlwu_spec import V6_VERIFY_K_AUDIT, resolve_verify_dispatch

# v6 K=1 decode kernels (the sequential-fallback baseline). These are the
# kernels the exact sequential K=1 verify path dispatches on v6.nc16; there
# are NO multi-token (K>1) v6 verify exports (see V6_VERIFY_K_AUDIT).
V6_K1_KERNEL_SYMBOLS = {
    "dense linear (SHK2_4W)": "sfc_bf16_shk2_gemv",
    "dense/shared w2 (DWZ-48)": "nc16_dwz48_w2_zskip",
    "routed expert w1 (HUF_PAIR)": "nc16_k1_huf_pair_w1_batch",
    "routed expert w2 (HUF_PAIR)": "nc16_k1_huf_pair_w2_zskip_batch",
    "e8m0 scales (E8M0_SC8)": "nc16_k1_e8m0_v5_batch",
    "lm_head (Penumbra)": "nc16_penumbra_argmax",
}


def resolve_verify_k_symbols(archive_version: int, k_vals) -> dict:
    """Map (component, K) -> verify kernel symbol for one archive version.

    Returns {"dispatch": VerifyDispatch, "symbols": {(component, k): symbol|None},
    "missing": [str, ...]}. K>1 entries are None exactly when the multi-token
    verify kernel is missing (v6: all components; v2/v3/v5: wired exports).
    """
    dispatch = resolve_verify_dispatch(archive_version)
    symbols = {}
    missing = list(dispatch.missing_kernels)
    for component in V6_K1_KERNEL_SYMBOLS:
        for k in k_vals:
            if k == 1:
                if int(archive_version) == 6:
                    symbols[(component, k)] = V6_K1_KERNEL_SYMBOLS[component]
                else:
                    symbols[(component, k)] = "<legacy K=1 harness kernel>"
            else:
                symbols[(component, k)] = (
                    None if not dispatch.native_available else "<wired verify-k export>"
                )
    return {"dispatch": dispatch, "symbols": symbols, "missing": missing}


def print_v6_verify_audit(k_vals) -> None:
    """Print the source-verified v6 verify-k audit + dispatch table."""
    res = resolve_verify_k_symbols(6, k_vals)
    dispatch = res["dispatch"]
    print("=== v6.nc16 VERIFY-K DISPATCH AUDIT (source-verified at 071000c, CPU-only) ===", flush=True)
    print(f"dispatch mode: {dispatch.mode} (native batched verify_k available: {dispatch.native_available})", flush=True)
    for e in V6_VERIFY_K_AUDIT:
        print(
            f"  [{'MISSING' if e['status'] == 'missing' else e['status']}] {e['component']} [{e['codec']}]\n"
            f"      K=1 kernel : {e['k1_kernel']}\n"
            f"      K>1 kernel : {e['multi_token_kernel'] or '(none)'}\n"
            f"      note       : {e['note']}",
            flush=True,
        )
    print("resolved (component, K) -> kernel symbol:", flush=True)
    for (component, k), sym in sorted(res["symbols"].items()):
        tag = sym if sym else "MISSING -> exact sequential K=1 fallback"
        print(f"  {component} K={k}: {tag}", flush=True)
    for note in dispatch.notes:
        print(f"  note: {note}", flush=True)
    print(
        "fallback path: NemoChonkEngine.generate_speculative() (draft_mode='tlwu') "
        "verifies drafts with the exact sequential K=1 greedy loop - bit-exact by "
        "construction, rollback-free (rejected drafts are never stepped).",
        flush=True,
    )


def check_gpu_ready(max_wait_s: int = 600) -> str:
    """Wait cleanly until /dev/kfd has no active users, gpu_busy_percent == 0, and DPM == auto."""
    t0 = time.monotonic()
    while True:
        fu = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True, check=False)
        kfd_users = fu.stdout.strip()
        busy_vals = []
        for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
            try:
                busy_vals.append(int(p.read_text().strip()))
            except OSError:
                pass
        max_busy = max(busy_vals) if busy_vals else 0
        if not kfd_users and max_busy == 0:
            break
        if time.monotonic() - t0 > max_wait_s:
            raise RuntimeError(f"GPU busy after {max_wait_s}s: fuser={kfd_users!r}, busy={max_busy}%")
        time.sleep(2.0)

    dpm = "unknown"
    for p in sorted(Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        try:
            dpm = p.read_text().strip()
            break
        except OSError:
            pass
    if dpm != "auto":
        raise RuntimeError(f"Refusing to benchmark with DPM={dpm!r} (must be 'auto')")
    return dpm


def _run_bench(
    loom_text: str,
    bench_sym: str,
    batch_size: int = 4,
    max_batches: int = 10,
) -> tuple[float, float]:
    """Run loom-benchmark --measure=dispatch_complete -> (p50_us, min_us)."""
    check_gpu_ready()
    with tempfile.TemporaryDirectory(prefix="nc16_vk_bench_") as tmp:
        lp = Path(tmp) / "bench.loom"
        oj = Path(tmp) / "res.json"
        lp.write_text(loom_text)
        proc = subprocess.run(
            [
                "timeout",
                "60",
                "nice",
                "-n",
                "10",
                str(LOOM_03_BENCH),
                str(lp),
                "--device=rdna",
                f"--benchmark={bench_sym}",
                "--measure=dispatch_complete",
                f"--batch-size={batch_size}",
                f"--max-batches={max_batches}",
                f"--output={oj}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            jerr = oj.read_text()[:1000] if oj.exists() else ""
            raise RuntimeError(f"loom-benchmark failed for {bench_sym}:\n{proc.stderr}\n{proc.stdout}\n{jerr}")
        data = json.loads(oj.read_text())
        op_t = data["work_items"][0]["measurement"]["operation_timing_ns"]
        return float(op_t["p50"]) / 1e3, float(op_t["min"]) / 1e3


def _init_meta_k(target: str) -> str:
    return f"""
kernel.def target({target}) @b_init_meta(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %stride_arg: i32, %meta_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta_arg[%o0] : buffer -> view<[%n_arg]x3xi32>
    %z = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c64_i = scalar.constant 64 : i32
    %grp = scalar.divsi %r32, %c64_i : i32
    %lane = scalar.remsi %r32, %c64_i : i32
    %grp_stride = scalar.muli %stride_arg, %c64_i : i32
    %grp_base = scalar.muli %grp, %grp_stride : i32
    %off = scalar.addi %grp_base, %lane : i32
    view.store %z, %mv[%row_ok, %c0] : i32, view<[%n_arg]x3xi32>
    view.store %z, %mv[%row_ok, %c1] : i32, view<[%n_arg]x3xi32>
    view.store %off, %mv[%row_ok, %c2] : i32, view<[%n_arg]x3xi32>
  }}
  kernel.return
}}
"""


def _init_bf16_lut2625(target: str) -> str:
    e2 = (127 << 23) | (3 << 14) | (2 << 10)
    e3 = (127 << 23) | (7 << 14) | (3 << 10)
    return f"""
kernel.def target({target}) @b_init_lut2625(%dummy: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%lut_arg: buffer) {{
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %lv = buffer.view %lut_arg[%o0] : buffer -> view<1024xi32>
  %e2_b = scalar.constant {e2} : i32
  %e3_b = scalar.constant {e3} : i32
  %c7_i = scalar.constant 7 : i32
  %c5_i = scalar.constant 5 : i32
  %c1023_i = scalar.constant 1023 : i32
  %c1_i = scalar.constant 1 : i32
  scf.for %i = [%c0 to %c4 step %c1] {{
    %idx_r = index.madd %i, %c256, %tid : index
    %idx = index.assume %idx_r [range(%idx_r, 0, 1023)] : index
    %idx_i = index.cast %idx : index to i32
    %mod8 = scalar.andi %idx_i, %c7_i : i32
    %is2 = scalar.cmpi slt, %mod8, %c5_i : i32
    %nxt_r = scalar.addi %idx_i, %c1_i : i32
    %nxt = scalar.andi %nxt_r, %c1023_i : i32
    %v2 = scalar.ori %e2_b, %nxt : i32
    %v3 = scalar.ori %e3_b, %nxt : i32
    %v = scf.select %is2, %v2, %v3 : i32
    view.store %v, %lv[%idx] : i32, view<1024xi32>
  }}
  kernel.return
}}
"""


def _extract_combine_kernels_as_vk() -> str:
    """Reuse exact combine kernels from nc16_tans_bf16.loom on @nc16_vk_w64 target.

    Also pulls in any inline helper func.defs the extracted kernels call
    (e.g. @nc16_bf16_clamped_relu2 called by ksplit_combine_relu2); without
    them every kv>1 harness fails to parse with ERR_SYMBOL_002 (unresolved
    symbol). Helpers are target-less inline funcs, so no retarget is needed.
    """
    import re

    src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    # Extract w2_zskip_combine, w2_zskip_hc_combine, ksplit_combine_relu2
    out = []
    seen = set()
    for kname in [
        "nc16_tans_bf16_w2_zskip_combine",
        "nc16_tans_bf16_w2_zskip_hc_combine",
        "nc16_tans_bf16_ksplit_combine_relu2",
    ]:
        sig = f'export("{kname}")'
        i0 = src.find(sig)
        assert i0 != -1, f"missing {kname}"
        line_start = src.rfind("\n", 0, i0) + 1
        end = src.find("kernel.return\n}", i0) + len("kernel.return\n}")
        out.append(src[line_start:end].replace("@nc16_bf16_w64", "@nc16_vk_w64"))
        seen.add(kname)
    # recursively pull in inline helper func.defs referenced via func.call
    changed = True
    while changed:
        changed = False
        text = "\n\n".join(out)
        for m in re.finditer(r"func\.call @([A-Za-z0-9_]+)", text):
            fn = m.group(1)
            if fn in seen:
                continue
            dm = re.search(rf"^func\.def[^\n]*@{fn}\(", src, re.M)
            if dm is None:
                continue
            dstart = dm.start()
            dend = src.find("\n}", dstart)
            assert dend != -1, f"unterminated func.def {fn}"
            out.append(src[dstart:dend + 2])
            seen.add(fn)
            changed = True
    return "\n\n".join(out)


def bench_bf16_direct(
    n: int, k: int, n_copies: int, k_vals: list[int], act_mode: int = 0, kern_suffix: str = "",
    kern_override: str = "",
    kern16: str = "",
) -> dict[int, tuple[float, float]]:
    """Cold-DRAM sweep (>= 156 MB) of direct BF16 tANS GEMM at K=1,4,8,16."""
    avg_bits = 2.625
    wpr = int((k * avg_bits + 31) // 32) + 4
    n_grp = (n + 63) // 64
    slen = n_grp * 64 * wpr + 128
    sm_len = n_grp * (k // 4) * 64 * 4
    comp_mb = n_copies * (sm_len + n_grp * 64 * int(k * avg_bits / 32) * 4) / 1e6
    assert comp_mb >= 156.0, f"Sweep {n}x{k}x{n_copies} only {comp_mb:.1f} MB (< 156 MB cold floor)"

    res: dict[int, tuple[float, float]] = {}
    for kv in k_vals:
        if kv == 1:
            base_src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
            tgt = "@nc16_bf16_w64"
            kname = "nc16_tans_bf16_gemv_relu2" if act_mode == 1 else "nc16_tans_bf16_gemv_w128"
        else:
            base_src = VERIFY_LOOM.read_text()
            tgt = "@nc16_vk_w64"
            kname = (kern16 if (kv == 16 and kern16) else "") or kern_override or (
                f"nc16_tans_bf16_verify_k{kv}{kern_suffix}")

        decls, launches = [], []
        decls.append(f"  %m_sh = check.generate.fill value(0) : tensor<{n}x3xi32>")
        inits = [f"  kernel.launch @b_init_meta[%nd](%nd, %st, %m_sh) : [index](index, i32, tensor<{n}x3xi32>)"]
        for ci in range(n_copies):
            decls.append(f"  %s_{ci} = check.generate.fill value(0) : tensor<{slen}xi32>")
            decls.append(f"  %sm_{ci} = check.generate.fill value(0) : tensor<{sm_len}xi8>")
            if kv == 1:
                if act_mode == 1:
                    launches.append(
                        f"  kernel.launch @{kname}[%nd, %tk](%nd, %kd, %sl, %x, %lut, %m_sh, %s_{ci}, %sm_{ci}, %y) "
                        f": [index, index](index, index, index, tensor<{k}xf32>, tensor<1024xi32>, tensor<{n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{n}xf32>)"
                    )
                else:
                    launches.append(
                        f"  kernel.launch @{kname}[%nd, %tk](%nd, %kd, %sl, %am, %x, %lut, %m_sh, %s_{ci}, %sm_{ci}, %y) "
                        f": [index, index](index, index, index, i32, tensor<{k}xf32>, tensor<1024xi32>, tensor<{n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{n}xf32>)"
                    )
            else:
                launches.append(
                    f"  kernel.launch @{kname}[%nd, %tk](%nd, %kd, %tk, %sl, %am, %x, %lut, %m_sh, %s_{ci}, %sm_{ci}, %y) "
                    f": [index, index](index, index, index, index, i32, tensor<{kv * k}xf32>, tensor<1024xi32>, tensor<{n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{kv * n}xf32>)"
                )

        harness = (
            _init_meta_k(tgt)
            + _init_bf16_lut2625(tgt)
            + "\ncheck.case public @bf_dir {\n"
            + f"  %nd = check.literal value({n}) : index\n"
            + f"  %kd = check.literal value({k}) : index\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + f"  %sl = check.literal value({slen}) : index\n"
            + f"  %st = check.literal value({wpr}) : i32\n"
            + f"  %am = check.literal value({act_mode}) : i32\n"
            + "  %t1 = check.literal value(1) : index\n"
            + "  %lut = check.generate.fill value(0) : tensor<1024xi32>\n"
            + f"  %x = check.generate.fill value(0.25) : tensor<{kv * k}xf32>\n"
            + f"  %y = check.generate.fill value(0.0) : tensor<{kv * n}xf32>\n"
            + "  kernel.launch @b_init_lut2625[%t1](%lut) : [index](tensor<1024xi32>)\n"
            + "\n".join(decls)
            + "\n"
            + "\n".join(inits)
            + "\n"
            + "\n".join(launches)
            + "\n  check.return\n}\n"
            + "check.benchmark<@bf_dir> @bench_bf_dir\n"
        )
        p50, mn = _run_bench(base_src + "\n" + harness, "@bench_bf_dir", batch_size=4, max_batches=10)
        res[kv] = (p50 / n_copies, comp_mb)
    return res


def bench_bf16_ksplit(
    n: int, k: int, ks: int, n_copies: int, k_vals: list[int], combine_mode: str
) -> dict[int, tuple[float, float]]:
    """Cold-DRAM sweep (>= 156 MB) of K-split BF16 tANS GEMM + combine at K=1,4,8,16."""
    avg_bits = 2.625
    k16 = k // 16
    j_chunk = (k16 + ks - 1) // ks
    k_slice = j_chunk * 16
    wpr = int((k_slice * avg_bits + 31) // 32) + 4
    n_grp = (n + 63) // 64
    slen = ks * n_grp * 64 * wpr + 128
    sm_len = n_grp * k16 * 64 * 16
    comp_mb = n_copies * (sm_len + ks * n_grp * 64 * int(k_slice * avg_bits / 32) * 4) / 1e6
    assert comp_mb >= 156.0, f"Ksplit sweep {n}x{k}x{n_copies} only {comp_mb:.1f} MB"

    comb_extra = _extract_combine_kernels_as_vk()
    res: dict[int, tuple[float, float]] = {}
    for kv in k_vals:
        if kv == 1:
            base_src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
            tgt = "@nc16_bf16_w64"
            kname = "nc16_tans_bf16_gemv_ksplit"
        else:
            base_src = VERIFY_LOOM.read_text() + "\n" + comb_extra
            tgt = "@nc16_vk_w64"
            kname = f"nc16_tans_bf16_verify_k{kv}_ksplit"

        decls, launches = [], []
        decls.append(f"  %m_sh = check.generate.fill value(0) : tensor<{ks * n}x3xi32>")
        inits = [f"  kernel.launch @b_init_meta[%mr](%mr, %st, %m_sh) : [index](index, i32, tensor<{ks * n}x3xi32>)"]
        for ci in range(n_copies):
            decls.append(f"  %s_{ci} = check.generate.fill value(0) : tensor<{slen}xi32>")
            decls.append(f"  %sm_{ci} = check.generate.fill value(0) : tensor<{sm_len}xi8>")
            if kv == 1:
                launches.append(
                    f"  kernel.launch @{kname}[%nd, %ksd, %tk](%nd, %kd, %sl, %x, %lut, %m_sh, %s_{ci}, %sm_{ci}, %part) "
                    f": [index, index, index](index, index, index, tensor<{k}xf32>, tensor<1024xi32>, tensor<{ks * n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{ks * n}xf32>)"
                )
            else:
                launches.append(
                    f"  kernel.launch @{kname}[%nd, %ksd, %tk](%nd, %kd, %tk, %sl, %x, %lut, %m_sh, %s_{ci}, %sm_{ci}, %part) "
                    f": [index, index, index](index, index, index, index, tensor<{kv * k}xf32>, tensor<1024xi32>, tensor<{ks * n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{kv * ks * n}xf32>)"
                )
            if combine_mode == "relu2":
                comb_k = "nc16_tans_bf16_ksplit_combine_relu2" if kv == 1 else "nc16_tans_bf16_ksplit_combine_clamped_relu2"
                launches.append(
                    f"  kernel.launch @{comb_k}[%nd, %tk](%nd, %ksd, %part, %y) "
                    f": [index, index](index, index, tensor<{kv * ks * n}xf32>, tensor<{kv * n}xf32>)"
                )
            elif combine_mode == "hc_write":
                launches.append(
                    f"  kernel.launch @nc16_tans_bf16_w2_zskip_hc_combine[%nd, %tk](%nd, %ksd, %part, %mix, %ww, %stbuf) "
                    f": [index, index](index, index, tensor<{kv * ks * n}xf32>, tensor<9xf32>, tensor<3xf32>, tensor<{kv * 3 * n}xf32>)"
                )
            else:
                launches.append(
                    f"  kernel.launch @nc16_tans_bf16_w2_zskip_combine[%nd, %tk](%nd, %ksd, %add0, %part, %y) "
                    f": [index, index](index, index, i32, tensor<{kv * ks * n}xf32>, tensor<{kv * n}xf32>)"
                )

        harness = (
            _init_meta_k(tgt)
            + _init_bf16_lut2625(tgt)
            + "\ncheck.case public @bf_ks {\n"
            + f"  %nd = check.literal value({n}) : index\n"
            + f"  %kd = check.literal value({k}) : index\n"
            + f"  %ksd = check.literal value({ks}) : index\n"
            + f"  %mr = check.literal value({ks * n}) : index\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + f"  %sl = check.literal value({slen}) : index\n"
            + f"  %st = check.literal value({wpr}) : i32\n"
            + "  %add0 = check.literal value(0) : i32\n"
            + "  %t1 = check.literal value(1) : index\n"
            + "  %lut = check.generate.fill value(0) : tensor<1024xi32>\n"
            + f"  %x = check.generate.fill value(0.25) : tensor<{kv * k}xf32>\n"
            + f"  %part = check.generate.fill value(0.0) : tensor<{kv * ks * n}xf32>\n"
            + f"  %y = check.generate.fill value(0.0) : tensor<{kv * n}xf32>\n"
            + "  %mix = check.generate.fill value(0.99) : tensor<9xf32>\n"
            + "  %ww = check.generate.fill value(0.5) : tensor<3xf32>\n"
            + f"  %stbuf = check.generate.fill value(0.1) : tensor<{kv * 3 * n}xf32>\n"
            + "  kernel.launch @b_init_lut2625[%t1](%lut) : [index](tensor<1024xi32>)\n"
            + "\n".join(decls)
            + "\n"
            + "\n".join(inits)
            + "\n"
            + "\n".join(launches)
            + "\n  check.return\n}\n"
            + "check.benchmark<@bf_ks> @bench_bf_ks\n"
        )
        p50, _ = _run_bench(base_src + "\n" + harness, "@bench_bf_ks", batch_size=4, max_batches=10)
        res[kv] = (p50 / n_copies, comp_mb)
    return res


def bench_bf16_w2_zskip(n: int, k: int, n_copies: int, k_vals: list[int]) -> dict[int, float]:
    """Cold-DRAM sweep of w2_zskip + hc_combine (realistic 20% nonzero/tok with staggered mask)."""
    n_tiles = n // 768
    k_split = 64 if k >= 12288 else 48
    words_per_col_lane = (20 + 12 * 3 + 31) // 32 + 2
    col_words = words_per_col_lane * 64
    slen = k * n_tiles * col_words + 128
    lut_entry = (127 << 23) | (7 << 14) | (3 << 10)
    comb_extra = _extract_combine_kernels_as_vk()
    res: dict[int, float] = {}

    for kv in k_vals:
        if kv == 1:
            base_src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
            tgt = "@nc16_bf16_w64"
            kname = "nc16_tans_bf16_w2_zskip"
        else:
            base_src = VERIFY_LOOM.read_text() + "\n" + comb_extra
            tgt = "@nc16_vk_w64"
            kname = "nc16_tans_bf16_w2_zskip_verify_k4" if kv == 4 else "nc16_tans_bf16_w2_zskip_verify_k8"

        init_k = f"""
kernel.def target({tgt}) @b_init_zs(%k_dim: index, %n_tok: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %k_dim, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %n_tok, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%k_arg: index, %nt_arg: index, %x_arg: buffer, %coff_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tok = kernel.workgroup.id<y> : index
  %n_tok = kernel.workgroup.count<y> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %col = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %col, %k_arg : index
  scf.if %ok {{
    %col_ok = index.assume %col [ge(%col, 0), lt(%col, %k_arg)] : index
    %tok_ok = index.assume %tok [ge(%tok, 0), lt(%tok, %n_tok)] : index
    %xv = buffer.view %x_arg[%o0] : buffer -> view<[%n_tok]x[%k_arg]xf32>
    %cv = buffer.view %coff_arg[%o0] : buffer -> view<[%k_arg]x[%nt_arg]xi32>
    %c5_i = scalar.constant 5 : i32
    %c2_i = scalar.constant 2 : i32
    %z_i = scalar.constant 0 : i32
    %col_i = index.cast %col_ok : index to i32
    %tok_i = index.cast %tok_ok : index to i32
    // Realistic ~20% active/tok with ~50% adjacent-token overlap (tok//2 shift)
    %tsh = scalar.divsi %tok_i, %c2_i : i32
    %mix_c = scalar.addi %col_i, %tsh : i32
    %rem5 = scalar.remsi %mix_c, %c5_i : i32
    %is_nz = scalar.cmpi eq, %rem5, %z_i : i32
    %f0 = scalar.constant 0.0 : f32
    %f1 = scalar.constant 0.25 : f32
    %xv_val = scf.select %is_nz, %f1, %f0 : f32
    view.store %xv_val, %xv[%tok_ok, %col_ok] : f32, view<[%n_tok]x[%k_arg]xf32>
    %is_t0 = index.cmp eq, %tok_ok, %c0 : index
    scf.if %is_t0 {{
      %c_cw = scalar.constant {col_words} : i32
      %nt_i = index.cast %nt_arg : index to i32
      %base = scalar.muli %col_i, %nt_i : i32
      scf.for %t = [%c0 to %nt_arg step %c1] {{
        %t_ok = index.assume %t [ge(%t, 0), lt(%t, %nt_arg)] : index
        %t_i = index.cast %t_ok : index to i32
        %id = scalar.addi %base, %t_i : i32
        %off = scalar.muli %id, %c_cw : i32
        view.store %off, %cv[%col_ok, %t_ok] : i32, view<[%k_arg]x[%nt_arg]xi32>
      }}
    }}
  }}
  kernel.return
}}
"""
        decls, launches = [], []
        for ci in range(n_copies):
            decls.append(f"  %st_{ci} = check.generate.fill value(0) : tensor<{slen}xi32>")
            decls.append(f"  %sm_{ci} = check.generate.fill value(0) : tensor<{k * n_tiles * 64 * 3}xi32>")
            if kv == 1:
                launches.append(
                    f"  kernel.launch @{kname}[%nt, %ks, %tk](%kb, %sl, %x, %lut, %coff, %st_{ci}, %sm_{ci}, %part) "
                    f": [index, index, index](index, index, tensor<{k}xf32>, tensor<1024xi32>, tensor<{k * n_tiles}xi32>, tensor<{slen}xi32>, tensor<{k * n_tiles * 64 * 3}xi32>, tensor<{k_split * n}xf32>)"
                )
            else:
                launches.append(
                    f"  kernel.launch @{kname}[%nt, %ks, %tk](%kb, %tk, %sl, %x, %lut, %coff, %st_{ci}, %sm_{ci}, %part) "
                    f": [index, index, index](index, index, index, tensor<{kv * k}xf32>, tensor<1024xi32>, tensor<{k * n_tiles}xi32>, tensor<{slen}xi32>, tensor<{k * n_tiles * 64 * 3}xi32>, tensor<{kv * k_split * n}xf32>)"
                )
            launches.append(
                f"  kernel.launch @nc16_tans_bf16_w2_zskip_hc_combine[%nb, %tk](%nb, %ks, %part, %mix, %ww, %streams) "
                f": [index, index](index, index, tensor<{kv * k_split * n}xf32>, tensor<9xf32>, tensor<3xf32>, tensor<{kv * 3 * n}xf32>)"
            )

        harness = (
            init_k
            + "\ncheck.case public @bf_zs {\n"
            + f"  %nt = check.literal value({n_tiles}) : index\n"
            + f"  %ks = check.literal value({k_split}) : index\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + f"  %nb = check.literal value({n}) : index\n"
            + f"  %kb = check.literal value({k}) : index\n"
            + f"  %sl = check.literal value({slen}) : index\n"
            + f"  %x = check.generate.fill value(0.0) : tensor<{kv * k}xf32>\n"
            + f"  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>\n"
            + f"  %coff = check.generate.fill value(0) : tensor<{k * n_tiles}xi32>\n"
            + f"  %part = check.generate.fill value(0.0) : tensor<{kv * k_split * n}xf32>\n"
            + "  %mix = check.generate.fill value(0.99) : tensor<9xf32>\n"
            + "  %ww = check.generate.fill value(0.5) : tensor<3xf32>\n"
            + f"  %streams = check.generate.fill value(0.1) : tensor<{kv * 3 * n}xf32>\n"
            + f"  kernel.launch @b_init_zs[%kb, %tk](%kb, %nt, %x, %coff) : [index, index](index, index, tensor<{kv * k}xf32>, tensor<{k * n_tiles}xi32>)\n"
            + "\n".join(decls)
            + "\n"
            + "\n".join(launches)
            + "\n  check.return\n}\n"
            + "check.benchmark<@bf_zs> @bench_bf_zs\n"
        )
        p50, _ = _run_bench(base_src + "\n" + harness, "@bench_bf_zs", batch_size=4, max_batches=10)
        res[kv] = p50 / n_copies
    return res


def bench_gdp_32l_and_hc_read(k_vals: list[int]) -> tuple[dict[int, float], dict[int, float]]:
    """Measure 32L cold GDP step (160 cold layers = 198 MB >> 32 MB MALL, scaled 32/160!) + 72L hc_read_norm."""
    gdp_res: dict[int, float] = {}
    hc_res: dict[int, float] = {}
    n_l = 160  # 160 * 1.24 MB = 198.4 MB >> 32 MB MALL (F05 cold-DRAM!)
    hc_src = (KERNELS_DIR / "nc16_gdp_decode.loom").read_text()

    for kv in k_vals:
        if kv == 1:
            decls, launches = [], []
            for i in range(n_l):
                decls.append(f"  %cw_{i} = check.generate.fill value(0.25) : tensor<{4 * 16896}xf32>")
                decls.append(f"  %ch_{i} = check.generate.fill value(0.1) : tensor<{3 * 16896}xf32>")
                decls.append(f"  %st_{i} = check.generate.fill value(0.05) : tensor<{24 * 64 * 128}xf32>")
                launches.append(
                    f"  kernel.launch @nc16_gdp_decode_step[%t1](%fr0, %ip, %cw_{i}, %sa, %dt, %on, %ch_{i}, %st_{i}, %out) "
                    f": [index](i32, tensor<18528xf32>, tensor<{4 * 16896}xf32>, tensor<24xf32>, tensor<24xf32>, tensor<1536xf32>, tensor<{3 * 16896}xf32>, tensor<{24 * 64 * 128}xf32>, tensor<1536xf32>)"
                )
            h_gdp = (
                "\ncheck.case public @gdp32 {\n"
                + "  %t1 = check.literal value(1) : index\n  %fr0 = check.literal value(0) : i32\n"
                + "  %ip = check.generate.fill value(0.15) : tensor<18528xf32>\n"
                + "  %sa = check.generate.fill value(-0.5) : tensor<24xf32>\n"
                + "  %dt = check.generate.fill value(0.1) : tensor<24xf32>\n"
                + "  %on = check.generate.fill value(1.0) : tensor<1536xf32>\n"
                + "  %out = check.generate.fill value(0.0) : tensor<1536xf32>\n"
                + "\n".join(decls) + "\n" + "\n".join(launches) + "\n  check.return\n}\n"
                + "check.benchmark<@gdp32> @bench_gdp32\n"
            )
            p50_g, _ = _run_bench(hc_src + "\n" + h_gdp, "@bench_gdp32", batch_size=4, max_batches=10)
        else:
            vk_src = VERIFY_LOOM.read_text()
            decls, launches = [], []
            for i in range(n_l):
                decls.append(f"  %cw_{i} = check.generate.fill value(0.25) : tensor<{4 * 16896}xf32>")
                decls.append(f"  %chi_{i} = check.generate.fill value(0.1) : tensor<{3 * 16896}xf32>")
                decls.append(f"  %sti_{i} = check.generate.fill value(0.05) : tensor<{24 * 64 * 128}xf32>")
                launches.append(
                    f"  kernel.launch @nc16_gdp_step_verify_k[](%tk, %tk, %fr0, %sv0, %ip, %cw_{i}, %sa, %dt, %on, %chi_{i}, %sti_{i}, %cho, %sto, %chs, %sts, %out) "
                    f": [](index, index, i32, i32, tensor<{kv * 18528}xf32>, tensor<{4 * 16896}xf32>, tensor<24xf32>, tensor<24xf32>, tensor<1536xf32>, tensor<{3 * 16896}xf32>, tensor<{24 * 64 * 128}xf32>, tensor<{3 * 16896}xf32>, tensor<{24 * 64 * 128}xf32>, tensor<{kv * 3 * 16896}xf32>, tensor<{kv * 24 * 64 * 128}xf32>, tensor<{kv * 1536}xf32>)"
                )
            h_gdp = (
                "\ncheck.case public @gdp32 {\n"
                + f"  %tk = check.literal value({kv}) : index\n"
                + "  %fr0 = check.literal value(0) : i32\n  %sv0 = check.literal value(0) : i32\n"
                + f"  %ip = check.generate.fill value(0.15) : tensor<{kv * 18528}xf32>\n"
                + "  %sa = check.generate.fill value(-0.5) : tensor<24xf32>\n"
                + "  %dt = check.generate.fill value(0.1) : tensor<24xf32>\n"
                + "  %on = check.generate.fill value(1.0) : tensor<1536xf32>\n"
                + f"  %cho = check.generate.fill value(0.0) : tensor<{3 * 16896}xf32>\n"
                + f"  %sto = check.generate.fill value(0.0) : tensor<{24 * 64 * 128}xf32>\n"
                + f"  %chs = check.generate.fill value(0.0) : tensor<{kv * 3 * 16896}xf32>\n"
                + f"  %sts = check.generate.fill value(0.0) : tensor<{kv * 24 * 64 * 128}xf32>\n"
                + f"  %out = check.generate.fill value(0.0) : tensor<{kv * 1536}xf32>\n"
                + "\n".join(decls) + "\n" + "\n".join(launches) + "\n  check.return\n}\n"
                + "check.benchmark<@gdp32> @bench_gdp32\n"
            )
            p50_g, _ = _run_bench(vk_src + "\n" + h_gdp, "@bench_gdp32", batch_size=4, max_batches=10)
        gdp_res[kv] = p50_g * (32.0 / n_l)

        # 72L hc_read_norm[%K]
        h_hc = (
            "\ncheck.case public @hc72 {\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + f"  %st = check.generate.fill value(0.2) : tensor<{kv * 9216}xf32>\n"
            + "  %rw = check.generate.fill value(0.33) : tensor<3xf32>\n"
            + "  %nw = check.generate.fill value(1.0) : tensor<3072xf32>\n"
            + f"  %o = check.generate.fill value(0.0) : tensor<{kv * 3072}xf32>\n"
            + "\n".join(
                f"  kernel.launch @nc16_hc_read_norm[%tk](%st, %rw, %nw, %o) : [index](tensor<{kv * 9216}xf32>, tensor<3xf32>, tensor<3072xf32>, tensor<{kv * 3072}xf32>)"
                for _ in range(72)
            )
            + "\n  check.return\n}\ncheck.benchmark<@hc72> @bench_hc72\n"
        )
        p50_h, _ = _run_bench(hc_src + "\n" + h_hc, "@bench_hc72", batch_size=8, max_batches=12)
        hc_res[kv] = p50_h
    return gdp_res, hc_res


def bench_dsa_8l_and_router_28l(k_vals: list[int], seq_len: int = 4096) -> tuple[dict[int, float], dict[int, float]]:
    src = (KERNELS_DIR / "nc16_dsa_decode.loom").read_text()
    dsa_res: dict[int, float] = {}
    rt_res: dict[int, float] = {}
    for kv in k_vals:
        decls, l_idx, l_attn = [], [], []
        for i in range(8):
            decls.append(f"  %ik_{i} = check.generate.fill value(101058054) : tensor<{seq_len * 32}xi32>")
            decls.append(f"  %kk_{i} = check.generate.fill value(101058054) : tensor<{2048 * 64}xi32>")
            decls.append(f"  %vk_{i} = check.generate.fill value(101058054) : tensor<{2048 * 64}xi32>")
            l_idx.append(
                f"  kernel.launch @nc16_dsa_fp8_indexer_score[%sl, %tk](%sl, %qi, %wi, %ik_{i}, %ks_i, %sc) "
                f": [index, index](index, tensor<{kv * 512}xf32>, tensor<{kv * 4}xf32>, tensor<{seq_len * 32}xi32>, tensor<{seq_len}xf32>, tensor<{kv * seq_len}xf32>)"
            )
            l_attn.append(
                f"  kernel.launch @nc16_dsa_decode_attn_fp8[%tk](%nkv, %nkv, %qa, %tk_buf, %kk_{i}, %vk_{i}, %ksc, %vsc, %po, %ml, %dc, %ao) "
                f": [index](index, index, tensor<{kv * 4096}xf32>, tensor<{kv * 2048}xi32>, tensor<{2048 * 64}xi32>, tensor<{2048 * 64}xi32>, tensor<2048xf32>, tensor<2048xf32>, tensor<{kv * 32 * 16 * 256}xf32>, tensor<{kv * 32 * 16 * 2}xf32>, tensor<{kv}xi32>, tensor<{kv * 4096}xf32>)"
            )
        init_tk = f"""
kernel.def target(@nc16_dsa_w32) @b_init_tk(%n_tok: index) {{
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c8, %n_tok, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tk_arg: buffer) {{
  %wg = kernel.workgroup.id<x> : index
  %tok = kernel.workgroup.id<y> : index
  %n_tok = kernel.workgroup.count<y> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %p = index.madd %wg, %c256, %tid : index
  %pok = index.assume %p [range(%p, 0, 2047)] : index
  %tok_ok = index.assume %tok [ge(%tok, 0), lt(%tok, %n_tok)] : index
  %pi = index.cast %pok : index to i32
  %tv = buffer.view %tk_arg[%o0] : buffer -> view<[%n_tok]x2048xi32>
  view.store %pi, %tv[%tok_ok, %pok] : i32, view<[%n_tok]x2048xi32>
  kernel.return
}}
"""
        h = (
            init_tk
            + "\ncheck.case public @dsa8 {\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + f"  %sl = check.literal value({seq_len}) : index\n"
            + "  %nkv = check.literal value(2048) : index\n"
            + f"  %qi = check.generate.fill value(0.2) : tensor<{kv * 512}xf32>\n"
            + f"  %wi = check.generate.fill value(0.5) : tensor<{kv * 4}xf32>\n"
            + f"  %ks_i = check.generate.fill value(0.1) : tensor<{seq_len}xf32>\n"
            + f"  %sc = check.generate.fill value(0.0) : tensor<{kv * seq_len}xf32>\n"
            + f"  %qa = check.generate.fill value(0.2) : tensor<{kv * 4096}xf32>\n"
            + f"  %tk_buf = check.generate.fill value(0) : tensor<{kv * 2048}xi32>\n"
            + "  %ksc = check.generate.fill value(0.1) : tensor<2048xf32>\n"
            + "  %vsc = check.generate.fill value(0.1) : tensor<2048xf32>\n"
            + f"  %po = check.generate.fill value(0.0) : tensor<{kv * 32 * 16 * 256}xf32>\n"
            + f"  %ml = check.generate.fill value(0.0) : tensor<{kv * 32 * 16 * 2}xf32>\n"
            + f"  %dc = check.generate.fill value(0) : tensor<{kv}xi32>\n"
            + f"  %ao = check.generate.fill value(0.0) : tensor<{kv * 4096}xf32>\n"
            + f"  kernel.launch @b_init_tk[%tk](%tk_buf) : [index](tensor<{kv * 2048}xi32>)\n"
            + "\n".join(decls) + "\n" + "\n".join(l_idx) + "\n" + "\n".join(l_attn) + "\n  check.return\n}\n"
            + "check.benchmark<@dsa8> @bench_dsa8\n"
            + "\ncheck.case public @rt28 {\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + "  %st = check.literal value(1280) : index\n"
            + f"  %lg = check.generate.fill value(0.1) : tensor<{kv * 1280}xf32>\n"
            + "  %bi = check.generate.fill value(0.01) : tensor<512xf32>\n"
            + f"  %ids = check.generate.fill value(0) : tensor<{kv * 10}xi32>\n"
            + f"  %tw = check.generate.fill value(0.0) : tensor<{kv * 10}xf32>\n"
            + "\n".join(
                f"  kernel.launch @nc16_moe_route_top10[%tk](%st, %lg, %bi, %ids, %tw) : [index](index, tensor<{kv * 1280}xf32>, tensor<512xf32>, tensor<{kv * 10}xi32>, tensor<{kv * 10}xf32>)"
                for _ in range(28)
            )
            + "\n  check.return\n}\ncheck.benchmark<@rt28> @bench_rt28\n"
        )
        p50_d, _ = _run_bench(src + "\n" + h, "@bench_dsa8", batch_size=6, max_batches=12)
        p50_r, _ = _run_bench(src + "\n" + h, "@bench_rt28", batch_size=8, max_batches=12)
        dsa_res[kv] = p50_d
        rt_res[kv] = p50_r
    return dsa_res, rt_res


def bench_moe_mxfp4_verify_k(k_configs: list[tuple[int, int, str]]) -> dict[tuple[int, str], tuple[float, float, float]]:
    """Cold-DRAM sweep (>= 160 MB w1 & >= 160 MB w2) of expert-grouped MXFP4 MoE for (K, U, label).
    Returns {(K, label): (w1_28l_us, w2_28l_us, tot_28l_us)}."""
    n_slots = 10
    n_alive = 4096
    nb_bits = 3
    wpr = (24 * (1 + 32 * nb_bits) + 31) // 32 + 2
    lut_pos = (3 << 24) | (7 << 14) | (3 << 10) | 0

    # Extract w2_combine_rmsnorm from nc16_tans_mxfp4.loom onto @nc16_vk_w64
    mx_src = (KERNELS_DIR / "nc16_tans_mxfp4.loom").read_text()
    i0 = mx_src.find('export("nc16_tans_mxfp4_w2_combine_rmsnorm")')
    ls = mx_src.rfind("\n", 0, i0) + 1
    le = mx_src.find("kernel.return\n}", i0) + len("kernel.return\n}")
    comb_fn = mx_src[ls:le].replace("@nc16_mxfp4_w64", "@nc16_vk_w64")
    vk_src = VERIFY_LOOM.read_text() + "\n" + comb_fn

    out: dict[tuple[int, str], tuple[float, float, float]] = {}
    for kv, u_uniq, label in k_configs:
        # Choose n_layers_sweep so w1 >= 160 MB AND w2 >= 160 MB (strict cold DRAM, <= 300 MB peak!)
        w1_per_layer_mb = (u_uniq * n_alive * wpr * 4) / 1e6
        w2_per_layer_mb = (u_uniq * n_alive * 384) / 1e6
        n_l_w1 = max(2, int(170.0 / w1_per_layer_mb) + 1)
        n_l_w2 = max(2, int(170.0 / w2_per_layer_mb) + 1)

        meta_rows = u_uniq * n_alive
        slen = meta_rows * wpr + 128
        total_blocks = u_uniq * 128
        total_raw = u_uniq * n_alive * 384

        # Build realistic top_ids[kv, 10] covering EXACTLY u_uniq unique experts (0..u_uniq-1)!
        # Distribute the (kv * 10 - u_uniq) shared slots across experts 0..u_uniq-1 cleanly:
        assigns: list[list[int]] = [[] for _ in range(kv)]
        for s in range(n_slots):
            for t in range(kv):
                idx = t * n_slots + s
                e = idx % u_uniq
                # Ensure unique expert per token
                while e in assigns[t]:
                    e = (e + 1) % u_uniq
                assigns[t].append(e)
        flat_ids = [e for row in assigns for e in row]

        init_ids_stores = "\n".join(
            f"    %id_{i} = scalar.constant {eid} : i32\n    %ix_{i} = index.constant {i} : index\n    view.store %id_{i}, %iv[%ix_{i}] : i32, view<{kv * 10}xi32>"
            for i, eid in enumerate(flat_ids)
        )

        # Realistic union active columns in each 128-row chunk for w2_raw:
        # 16% active per token -> union fraction = 1 - 0.84^(m_avg) -> capped at 128
        m_avg = (kv * 10.0) / u_uniq
        union_active = min(128, max(20, int(round(128.0 * (1.0 - (0.84 ** m_avg))))))

        init_helpers = f"""
{_init_meta_k("@nc16_vk_w64")}

kernel.def target(@nc16_vk_w64) @b_init_moe_desc(%n_exp: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_exp, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %desc_arg: buffer, %ids_arg: buffer) {{
  %wg = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %e = index.madd %wg, %c256, %tid : index
  %ok = index.cmp ult, %e, %n_arg : index
  scf.if %ok {{
    %e_ok = index.assume %e [ge(%e, 0), lt(%e, %n_arg)] : index
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<[%n_arg]x8xi32>
    %e32 = index.cast %e_ok : index to i32
    %z = scalar.constant 0 : i32
    %b120 = scalar.constant 120 : i32
    %c4096 = scalar.constant 4096 : i32
    %c128 = scalar.constant 128 : i32
    %c1572864 = scalar.constant 1572864 : i32
    %m1_off = scalar.muli %e32, %c4096 : i32
    %raw_off = scalar.muli %e32, %c1572864 : i32
    %sc_off = scalar.muli %e32, %c128 : i32
    view.store %c4096, %dv[%e_ok, %c0] : i32, view<[%n_arg]x8xi32>
    view.store %m1_off, %dv[%e_ok, %c1] : i32, view<[%n_arg]x8xi32>
    view.store %z, %dv[%e_ok, %c2] : i32, view<[%n_arg]x8xi32>
    view.store %b120, %dv[%e_ok, %c3] : i32, view<[%n_arg]x8xi32>
    view.store %m1_off, %dv[%e_ok, %c4] : i32, view<[%n_arg]x8xi32>
    view.store %raw_off, %dv[%e_ok, %c5] : i32, view<[%n_arg]x8xi32>
    view.store %sc_off, %dv[%e_ok, %c6] : i32, view<[%n_arg]x8xi32>
    view.store %z, %dv[%e_ok, %c7] : i32, view<[%n_arg]x8xi32>
  }}
  %is0 = index.cmp eq, %e, %c0 : index
  scf.if %is0 {{
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<{kv * 10}xi32>
{init_ids_stores}
  }}
  kernel.return
}}

kernel.def target(@nc16_vk_w64) @b_init_u_act(%n_u: index) {{
  %c32 = index.constant 32 : index
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%n_u, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%ucnt_arg: buffer, %ucol_arg: buffer) {{
  %u = kernel.workgroup.id<x> : index
  %nu = kernel.workgroup.count<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %c32 = index.constant 32 : index
  %ok = index.cmp ult, %tid, %c32 : index
  scf.if %ok {{
    %ks = index.assume %tid [range(%tid, 0, 31)] : index
    %u_ok = index.assume %u [ge(%u, 0), lt(%u, %nu)] : index
    %o0 = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %c_act = index.constant {union_active} : index
    %cnt_v = buffer.view %ucnt_arg[%o0] : buffer -> view<[%nu]x32xi32>
    %col_v = buffer.view %ucol_arg[%o0] : buffer -> view<[%nu]x32x128xi32>
    %ca_i = scalar.constant {union_active} : i32
    view.store %ca_i, %cnt_v[%u_ok, %ks] : i32, view<[%nu]x32xi32>
    %ks_i = index.cast %ks : index to i32
    %c128_i = scalar.constant 128 : i32
    %c5_i = scalar.constant 5 : i32
    %c16_i = scalar.constant 16 : i32
    %rbase = scalar.muli %ks_i, %c128_i : i32
    scf.for %j = [%c0 to %c_act step %c1] {{
      %j_ok = index.assume %j [range(%j, 0, 127)] : index
      %ji = index.cast %j_ok : index to i32
      %rk = scalar.addi %rbase, %ji : i32
      %blk = scalar.shrui %rk, %c5_i : i32
      %bhi = scalar.shli %blk, %c16_i : i32
      %pk = scalar.ori %bhi, %rk : i32
      view.store %pk, %col_v[%u_ok, %ks, %j_ok] : i32, view<[%nu]x32x128xi32>
    }}
  }}
  kernel.return
}}
"""
        # 1. Cold w1 sweep (includes GPU expert grouper!)
        w1_decls, w1_launches = [], []
        for li in range(n_l_w1):
            w1_decls.append(f"  %s1_{li} = check.generate.fill value(0) : tensor<{slen}xi32>")
            w1_launches.append(
                f"  kernel.launch @nc16_moe_group_experts_k[](%tk, %ns, %nu, %top_ids, %top_w, %uc, %ue, %utc, %uti, %usi, %uw) "
                f": [](index, index, index, tensor<{kv * 10}xi32>, tensor<{kv * 10}xf32>, tensor<1xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xf32>)"
            )
            w1_launches.append(
                f"  kernel.launch @nc16_mxfp4_w1_verify_k[%nu](%tk, %ns, %nu, %mr, %sl, %lat, %uc, %ue, %utc, %uti, %usi, %desc, %lut, %meta, %s1_{li}, %hout, %ucnt, %ucol) "
                f": [index](index, index, index, index, index, tensor<{kv * 768}xf32>, tensor<1xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 8}xi32>, tensor<1024xi32>, tensor<{meta_rows}x3xi32>, tensor<{slen}xi32>, tensor<{kv * 10 * 4096}xf32>, tensor<{u_uniq * 32}xi32>, tensor<{u_uniq * 32 * 128}xi32>)"
            )
        w1_case = (
            init_helpers
            + "\ncheck.case public @moe_w1 {\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + "  %ns = check.literal value(10) : index\n"
            + f"  %nu = check.literal value({u_uniq}) : index\n"
            + f"  %mr = check.literal value({meta_rows}) : index\n"
            + f"  %sl = check.literal value({slen}) : index\n"
            + f"  %st = check.literal value({wpr}) : i32\n"
            + f"  %lat = check.generate.fill value(0.25) : tensor<{kv * 768}xf32>\n"
            + f"  %top_ids = check.generate.fill value(0) : tensor<{kv * 10}xi32>\n"
            + f"  %top_w = check.generate.fill value(0.1) : tensor<{kv * 10}xf32>\n"
            + "  %uc = check.generate.fill value(0) : tensor<1xi32>\n"
            + f"  %ue = check.generate.fill value(0) : tensor<{u_uniq}xi32>\n"
            + f"  %utc = check.generate.fill value(0) : tensor<{u_uniq}xi32>\n"
            + f"  %uti = check.generate.fill value(0) : tensor<{u_uniq * 16}xi32>\n"
            + f"  %usi = check.generate.fill value(0) : tensor<{u_uniq * 16}xi32>\n"
            + f"  %uw = check.generate.fill value(0.1) : tensor<{u_uniq * 16}xf32>\n"
            + f"  %desc = check.generate.fill value(0) : tensor<{u_uniq * 8}xi32>\n"
            + f"  %lut = check.generate.fill value({lut_pos}) : tensor<1024xi32>\n"
            + f"  %meta = check.generate.fill value(0) : tensor<{meta_rows}x3xi32>\n"
            + f"  %hout = check.generate.fill value(0.0) : tensor<{kv * 10 * 4096}xf32>\n"
            + f"  %ucnt = check.generate.fill value(0) : tensor<{u_uniq * 32}xi32>\n"
            + f"  %ucol = check.generate.fill value(0) : tensor<{u_uniq * 32 * 128}xi32>\n"
            + f"  kernel.launch @b_init_moe_desc[%nu](%nu, %desc, %top_ids) : [index](index, tensor<{u_uniq * 8}xi32>, tensor<{kv * 10}xi32>)\n"
            + f"  kernel.launch @b_init_meta[%mr](%mr, %st, %meta) : [index](index, i32, tensor<{meta_rows}x3xi32>)\n"
            + "\n".join(w1_decls) + "\n" + "\n".join(w1_launches) + "\n  check.return\n}\n"
            + "check.benchmark<@moe_w1> @bench_moe_w1\n"
        )
        p50_w1, _ = _run_bench(vk_src + "\n" + w1_case, "@bench_moe_w1", batch_size=4, max_batches=10)
        w1_28l = (p50_w1 / n_l_w1) * 28.0

        # 2. Cold w2_raw + combine_rmsnorm sweep
        w2_decls, w2_launches = [], []
        for li in range(n_l_w2):
            w2_decls.append(f"  %sc2_{li} = check.generate.fill value(120) : tensor<{total_blocks * 768}xi8>")
            w2_decls.append(f"  %raw2_{li} = check.generate.fill value(51) : tensor<{total_raw}xi8>")
            w2_launches.append(
                f"  kernel.launch @nc16_mxfp4_w2_raw_verify_k[%nu](%tk, %ns, %nu, %tb, %rl, %hout, %uc, %ue, %utc, %uti, %usi, %uw, %ucnt, %ucol, %desc, %kval, %sc2_{li}, %raw2_{li}, %sout) "
                f": [index](index, index, index, index, index, tensor<{kv * 10 * 4096}xf32>, tensor<1xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xf32>, tensor<{u_uniq * 32}xi32>, tensor<{u_uniq * 32 * 128}xi32>, tensor<{u_uniq * 8}xi32>, tensor<16xi32>, tensor<{total_blocks * 768}xi8>, tensor<{total_raw}xi8>, tensor<{kv * 320 * 768}xf32>)"
            )
            w2_launches.append(
                f"  kernel.launch @nc16_tans_mxfp4_w2_combine_rmsnorm[%tk](%ns32, %eps, %sout, %nw, %pss, %dc, %lout) "
                f": [index](index, f32, tensor<{kv * 320 * 768}xf32>, tensor<768xf32>, tensor<{kv * 12}xf32>, tensor<{kv}xi32>, tensor<{kv * 768}xf32>)"
            )
        w2_case = (
            init_helpers
            + "\ncheck.case public @moe_w2 {\n"
            + f"  %tk = check.literal value({kv}) : index\n"
            + "  %ns = check.literal value(10) : index\n"
            + "  %ns32 = check.literal value(320) : index\n"
            + f"  %nu = check.literal value({u_uniq}) : index\n"
            + f"  %tb = check.literal value({total_blocks}) : index\n"
            + f"  %rl = check.literal value({total_raw}) : index\n"
            + "  %eps = check.literal value(1.0e-5) : f32\n"
            + f"  %top_ids = check.generate.fill value(0) : tensor<{kv * 10}xi32>\n"
            + f"  %top_w = check.generate.fill value(0.1) : tensor<{kv * 10}xf32>\n"
            + "  %uc = check.generate.fill value(0) : tensor<1xi32>\n"
            + f"  %ue = check.generate.fill value(0) : tensor<{u_uniq}xi32>\n"
            + f"  %utc = check.generate.fill value(0) : tensor<{u_uniq}xi32>\n"
            + f"  %uti = check.generate.fill value(0) : tensor<{u_uniq * 16}xi32>\n"
            + f"  %usi = check.generate.fill value(0) : tensor<{u_uniq * 16}xi32>\n"
            + f"  %uw = check.generate.fill value(0.1) : tensor<{u_uniq * 16}xf32>\n"
            + f"  %desc = check.generate.fill value(0) : tensor<{u_uniq * 8}xi32>\n"
            + f"  %hout = check.generate.fill value(0.25) : tensor<{kv * 10 * 4096}xf32>\n"
            + f"  %ucnt = check.generate.fill value(0) : tensor<{u_uniq * 32}xi32>\n"
            + f"  %ucol = check.generate.fill value(0) : tensor<{u_uniq * 32 * 128}xi32>\n"
            + "  %kval = check.generate.fill value(3) : tensor<16xi32>\n"
            + f"  %sout = check.generate.fill value(0.0) : tensor<{kv * 320 * 768}xf32>\n"
            + "  %nw = check.generate.fill value(1.0) : tensor<768xf32>\n"
            + f"  %pss = check.generate.fill value(0.0) : tensor<{kv * 12}xf32>\n"
            + f"  %dc = check.generate.fill value(0) : tensor<{kv}xi32>\n"
            + f"  %lout = check.generate.fill value(0.0) : tensor<{kv * 768}xf32>\n"
            + f"  kernel.launch @b_init_moe_desc[%nu](%nu, %desc, %top_ids) : [index](index, tensor<{u_uniq * 8}xi32>, tensor<{kv * 10}xi32>)\n"
            + f"  kernel.launch @nc16_moe_group_experts_k[](%tk, %ns, %nu, %top_ids, %top_w, %uc, %ue, %utc, %uti, %usi, %uw) : [](index, index, index, tensor<{kv * 10}xi32>, tensor<{kv * 10}xf32>, tensor<1xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xi32>, tensor<{u_uniq * 16}xf32>)\n"
            + f"  kernel.launch @b_init_u_act[%nu](%ucnt, %ucol) : [index](tensor<{u_uniq * 32}xi32>, tensor<{u_uniq * 32 * 128}xi32>)\n"
            + "\n".join(w2_decls) + "\n" + "\n".join(w2_launches) + "\n  check.return\n}\n"
            + "check.benchmark<@moe_w2> @bench_moe_w2\n"
        )
        p50_w2, _ = _run_bench(vk_src + "\n" + w2_case, "@bench_moe_w2", batch_size=4, max_batches=10)
        w2_28l = (p50_w2 / n_l_w2) * 28.0
        out[(kv, label)] = (w1_28l, w2_28l, w1_28l + w2_28l)
    return out


def bench_lm_head_verify_k(k_vals: list[int]) -> dict[int, tuple[float, float]]:
    """Full 262,144 x 3,072 Q4_G128 (416.3 MB cold! F04 fix) exact CS lm_head at K=1,4,8,16 -> (screen_us, full_us)."""
    v_dim, k_dim = 262144, 3072
    n_grp = v_dim // 64
    n_shards = 256
    wpr = (k_dim * 3 + 31) // 32 + 4
    slen_small = 256 * 64 * wpr + 128
    lut_entry = (127 << 23) | (7 << 14) | (3 << 10)
    res: dict[int, tuple[float, float]] = {}

    for kv in k_vals:
        if kv == 1:
            base_src = (KERNELS_DIR / "nc16_lm_head_cs.loom").read_text()
            tgt = "@nc16_lmh_w64"
            max_u = 1024
            n_surv_sim = 64
        else:
            base_src = VERIFY_LOOM.read_text()
            tgt = "@nc16_vk_w64"
            max_u = 1024
            n_surv_sim = min(512, 32 + 24 * kv)  # realistic Q4_G128 union survivors (1-122/tok -> dedup union)

        init_k = f"""
kernel.def target({tgt}) @b_init_lmh(%n_s: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c63 = index.constant 63 : index
  %np = index.add %n_s, %c63 : index
  %wg = index.div %np, %c64 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%uc_arg: buffer, %uids_arg: buffer) {{
  %wg = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %c0 = index.constant 0 : index
  %c64 = index.constant 64 : index
  %o0 = index.constant 0 : offset
  %idx = index.madd %wg, %c64, %tid : index
  %is0 = index.cmp eq, %idx, %c0 : index
  scf.if %is0 {{
    %ucv = buffer.view %uc_arg[%o0] : buffer -> view<1xi32>
    %cs = scalar.constant {n_surv_sim} : i32
    view.store %cs, %ucv[%c0] : i32, view<1xi32>
  }}
  %c_max = index.constant {n_surv_sim} : index
  %ok = index.cmp ult, %idx, %c_max : index
  scf.if %ok {{
    %i_ok = index.assume %idx [range(%idx, 0, {max_u - 1})] : index
    %uiv = buffer.view %uids_arg[%o0] : buffer -> view<{max_u}xi32>
    %ii = index.cast %i_ok : index to i32
    view.store %ii, %uiv[%i_ok] : i32, view<{max_u}xi32>
  }}
  kernel.return
}}
"""
        q_decls = (
            f"  %qn = check.generate.fill value(1431655765) : tensor<{n_grp * 24 * 4 * 64 * 4}xi32>\n"
            f"  %qs = check.generate.fill value(0.01) : tensor<{n_grp * 24 * 64}xf16>\n"
        )
        if kv == 1:
            scr_call = (
                f"  kernel.launch @nc16_lm_head_cs_screen[%nsh, %tk](%vd, %kd, %x, %qn, %qs, %rad, %ub, %sh_ids, %sh_q, %ucnt, %ovf) "
                f": [index, index](index, index, tensor<{k_dim}xf32>, tensor<{n_grp * 24 * 4 * 64 * 4}xi32>, tensor<{n_grp * 24 * 64}xf16>, tensor<{v_dim}xf32>, tensor<{v_dim}xf32>, tensor<{n_shards}xi32>, tensor<{n_shards}xf32>, tensor<1xi32>, tensor<1xi32>)"
            )
            full_rest = (
                f"  kernel.launch @nc16_lm_head_cs_eval_tau[%tk](%vd, %kd, %sl, %nsh, %mrg, %x, %lut, %meta, %stream, %sm, %sh_ids, %sh_q, %sh_lg, %tau) : [index](index, index, index, index, f32, tensor<{k_dim}xf32>, tensor<1024xi32>, tensor<{v_dim}x3xi32>, tensor<{slen_small}xi32>, tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>, tensor<{n_shards}xi32>, tensor<{n_shards}xf32>, tensor<64xf32>, tensor<1xf32>)\n"
                f"  kernel.launch @nc16_lm_head_cs_collect[%tk](%vd, %mu, %ub, %tau, %ucnt, %uids, %ovf) : [index](index, index, tensor<{v_dim}xf32>, tensor<1xf32>, tensor<1xi32>, tensor<{max_u}xi32>, tensor<1xi32>)\n"
                f"  kernel.launch @b_init_lmh[%nsim](%ucnt, %uids) : [index](tensor<1xi32>, tensor<{max_u}xi32>)\n"
                f"  kernel.launch @nc16_lm_head_cs_tans_eval_ids[%mu, %tk](%vd, %kd, %sl, %mu, %x, %lut, %meta, %stream, %sm, %uids, %ucnt, %ulg) : [index, index](index, index, index, index, tensor<{k_dim}xf32>, tensor<1024xi32>, tensor<{v_dim}x3xi32>, tensor<{slen_small}xi32>, tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>, tensor<{max_u}xi32>, tensor<1xi32>, tensor<{max_u}xf32>)\n"
            )
        else:
            scr_k = f"nc16_lm_head_verify_k{kv}_screen_q4"
            scr_call = (
                f"  kernel.launch @{scr_k}[%nsh, %tk](%vd, %kd, %tk, %x, %qn, %qs, %rad, %ub, %sh_ids, %sh_q, %ucnt, %ovf) "
                f": [index, index](index, index, index, tensor<{kv * k_dim}xf32>, tensor<{n_grp * 24 * 4 * 64 * 4}xi32>, tensor<{n_grp * 24 * 64}xf16>, tensor<{v_dim}xf32>, tensor<{kv * v_dim}xf32>, tensor<{kv * n_shards}xi32>, tensor<{kv * n_shards}xf32>, tensor<1xi32>, tensor<1xi32>)"
            )
            full_rest = (
                f"  kernel.launch @nc16_lm_head_verify_k_eval_tau[%tk](%vd, %kd, %sl, %nsh, %mrg, %x, %lut, %meta, %stream, %sm, %sh_ids, %sh_q, %sh_lg, %tau) : [index](index, index, index, index, f32, tensor<{kv * k_dim}xf32>, tensor<1024xi32>, tensor<{v_dim}x3xi32>, tensor<{slen_small}xi32>, tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>, tensor<{kv * n_shards}xi32>, tensor<{kv * n_shards}xf32>, tensor<{kv * 64}xf32>, tensor<{kv}xf32>)\n"
                f"  kernel.launch @nc16_lm_head_verify_k_collect_union[](%vd, %tk, %mu, %ub, %tau, %ucnt, %uids, %umsk, %ovf) : [](index, index, index, tensor<{kv * v_dim}xf32>, tensor<{kv}xf32>, tensor<1xi32>, tensor<{max_u}xi32>, tensor<{max_u}xi32>, tensor<1xi32>)\n"
                f"  kernel.launch @b_init_lmh[%nsim](%ucnt, %uids) : [index](tensor<1xi32>, tensor<{max_u}xi32>)\n"
                f"  kernel.launch @nc16_lm_head_verify_k_tans_eval_union[%mu](%vd, %kd, %tk, %sl, %mu, %x, %lut, %meta, %stream, %sm, %uids, %ucnt, %ulg) : [index](index, index, index, index, index, tensor<{kv * k_dim}xf32>, tensor<1024xi32>, tensor<{v_dim}x3xi32>, tensor<{slen_small}xi32>, tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>, tensor<{max_u}xi32>, tensor<1xi32>, tensor<{kv * max_u}xf32>)\n"
            )

        h = (
            init_k
            + "\ncheck.case public @lmh_scr {\n"
            + f"  %vd = check.literal value({v_dim}) : index\n  %kd = check.literal value({k_dim}) : index\n"
            + f"  %nsh = check.literal value({n_shards}) : index\n  %tk = check.literal value({kv}) : index\n"
            + f"  %x = check.generate.fill value(0.1) : tensor<{kv * k_dim}xf32>\n"
            + q_decls
            + f"  %rad = check.generate.fill value(0.05) : tensor<{v_dim}xf32>\n"
            + f"  %ub = check.generate.fill value(0.0) : tensor<{kv * v_dim}xf32>\n"
            + f"  %sh_ids = check.generate.fill value(0) : tensor<{kv * n_shards}xi32>\n"
            + f"  %sh_q = check.generate.fill value(0.0) : tensor<{kv * n_shards}xf32>\n"
            + "  %ucnt = check.generate.fill value(0) : tensor<1xi32>\n  %ovf = check.generate.fill value(0) : tensor<1xi32>\n"
            + scr_call + "\n  check.return\n}\n"
            + "\ncheck.case public @lmh_full {\n"
            + f"  %vd = check.literal value({v_dim}) : index\n  %kd = check.literal value({k_dim}) : index\n"
            + f"  %nsh = check.literal value({n_shards}) : index\n  %tk = check.literal value({kv}) : index\n"
            + f"  %mu = check.literal value({max_u}) : index\n  %nsim = check.literal value({n_surv_sim}) : index\n"
            + f"  %sl = check.literal value({slen_small}) : index\n  %mrg = check.literal value(-1.0e-4) : f32\n"
            + f"  %x = check.generate.fill value(0.1) : tensor<{kv * k_dim}xf32>\n"
            + q_decls
            + f"  %rad = check.generate.fill value(0.05) : tensor<{v_dim}xf32>\n"
            + f"  %ub = check.generate.fill value(0.0) : tensor<{kv * v_dim}xf32>\n"
            + f"  %sh_ids = check.generate.fill value(0) : tensor<{kv * n_shards}xi32>\n"
            + f"  %sh_q = check.generate.fill value(0.0) : tensor<{kv * n_shards}xf32>\n"
            + "  %ucnt = check.generate.fill value(0) : tensor<1xi32>\n  %ovf = check.generate.fill value(0) : tensor<1xi32>\n"
            + f"  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>\n"
            + f"  %meta = check.generate.fill value(0) : tensor<{v_dim}x3xi32>\n"
            + f"  %stream = check.generate.fill value(0) : tensor<{slen_small}xi32>\n"
            + f"  %sm = check.generate.fill value(0) : tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>\n"
            + f"  %sh_lg = check.generate.fill value(0.0) : tensor<{kv * 64}xf32>\n"
            + f"  %tau = check.generate.fill value(0.0) : tensor<{kv}xf32>\n"
            + f"  %uids = check.generate.fill value(0) : tensor<{max_u}xi32>\n"
            + f"  %umsk = check.generate.fill value(0) : tensor<{max_u}xi32>\n"
            + f"  %ulg = check.generate.fill value(0.0) : tensor<{kv * max_u}xf32>\n"
            + scr_call + "\n" + full_rest + "  check.return\n}\n"
            + "check.benchmark<@lmh_scr> @bench_lmh_scr\n"
            + "check.benchmark<@lmh_full> @bench_lmh_full\n"
        )
        p50_s, _ = _run_bench(base_src + "\n" + h, "@bench_lmh_scr", batch_size=4, max_batches=10)
        p50_f, _ = _run_bench(base_src + "\n" + h, "@bench_lmh_full", batch_size=4, max_batches=10)
        res[kv] = (p50_s, p50_f)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument(
        "--k-vals",
        default="1,4,8,16",
        help="comma-separated token batch sizes to sweep (subset of 1,4,8,16)",
    )
    ap.add_argument(
        "--tag",
        default="",
        help="free-form label echoed into the log for A/B provenance",
    )
    ap.add_argument(
        "--kern16",
        default="",
        help="force the K=16 direct-variant kernel symbol (token-block A/B)",
    )
    ap.add_argument(
        "--archive-version",
        default="3",
        choices=["3", "5", "6"],
        help=(
            "archive version whose verify-k dispatch to report/bench. '6' prints "
            "the source-verified v6 audit + missing multi-token kernels and exits "
            "without touching the GPU (no v6 bench harnesses are wired in this "
            "CPU-only change); '3' (default) runs the legacy nc16_verify_k.loom "
            "harnesses unchanged."
        ),
    )
    args, _unknown = ap.parse_known_args()
    k_vals = [int(v) for v in args.k_vals.split(",") if v.strip()]
    if not k_vals or any(v not in (1, 4, 8, 16) for v in k_vals):
        raise SystemExit(f"bad --k-vals {args.k_vals!r}")
    if args.archive_version == "6":
        # audit-only mode: zero GPU access, clear missing-kernel flagging
        print_v6_verify_audit(k_vals)
        return 0
    if args.archive_version == "5":
        print(
            "note: --archive-version 5 keeps the legacy nc16_verify_k.loom "
            "harnesses below (v3-format proxies); the wired v5 verify exports "
            "live in kernels/gpu/nc16_verify_k_v5.loom (see "
            "engine/tlwu_spec.py resolve_verify_dispatch).",
            flush=True,
        )
    dpm = check_gpu_ready()
    print(
        f"=== NemoChonk-Nano-95B-A7B 72L Cold-DRAM Verify-K Scaling Benchmark "
        f"(gfx1151, DPM={dpm}, K={k_vals}{', tag=' + args.tag if args.tag else ''}) ===",
        flush=True,
    )

    # 1. 32L GDP: in_proj (18528x3072, 3 cold=228MB) + wo (3072x1536, ks=4, 28 cold=176MB) + step
    gdp_in = bench_bf16_direct(18528, 3072, n_copies=3, k_vals=k_vals, act_mode=0,
                               kern16=args.kern16)
    gdp_wo = bench_bf16_ksplit(3072, 1536, ks=4, n_copies=28, k_vals=k_vals, combine_mode="hc_write")
    gdp_step, hc_read = bench_gdp_32l_and_hc_read(k_vals)
    print(
        "[1] 32L GDP in_proj (228MB cold): "
        + " | ".join(f"K={k}:{32*gdp_in[k][0]/1e3:.3f}ms ({gdp_in[k][0]:.1f}us/L)" for k in k_vals),
        flush=True,
    )
    print(
        "    32L GDP wo+hc   (176MB cold): "
        + " | ".join(f"K={k}:{32*gdp_wo[k][0]/1e3:.3f}ms" for k in k_vals),
        flush=True,
    )
    print(
        "    32L GDP step    (causal)    : "
        + " | ".join(f"K={k}:{gdp_step[k]/1e3:.3f}ms" for k in k_vals),
        flush=True,
    )

    # 2. Dense FFN (4L) + Shared FFN (28L) + Router/Down/Up (28L) + DSA (8L)
    dw1 = bench_bf16_direct(12288, 3072, n_copies=4, k_vals=k_vals, act_mode=1,
                            kern16=args.kern16)
    dw2 = bench_bf16_w2_zskip(3072, 12288, n_copies=8, k_vals=k_vals)
    sw1 = bench_bf16_ksplit(4096, 3072, ks=4, n_copies=10, k_vals=k_vals, combine_mode="relu2")
    sw2 = bench_bf16_w2_zskip(3072, 4096, n_copies=16, k_vals=k_vals)
    rt_dn = bench_bf16_ksplit(1280, 3072, ks=4, n_copies=30, k_vals=k_vals, combine_mode="linear")
    r_up = bench_bf16_ksplit(3072, 768, ks=4, n_copies=56, k_vals=k_vals, combine_mode="hc_write")
    dsa_qkv = bench_bf16_ksplit(5248, 3072, ks=4, n_copies=8, k_vals=k_vals, combine_mode="linear")
    dsa_wo = bench_bf16_ksplit(3072, 4096, ks=4, n_copies=12, k_vals=k_vals, combine_mode="hc_write")
    dsa_attn, route_28 = bench_dsa_8l_and_router_28l(k_vals, seq_len=4096)

    print(
        "[2] 4L dense w1/w2  : "
        + " | ".join(f"K={k}:{4*dw1[k][0]/1e3:.2f}+{4*dw2[k]/1e3:.2f}ms" for k in k_vals),
        flush=True,
    )
    print(
        "    28L shared w1/w2: "
        + " | ".join(f"K={k}:{28*sw1[k][0]/1e3:.2f}+{28*sw2[k]/1e3:.2f}ms" for k in k_vals),
        flush=True,
    )
    print(
        "    28L rtr+up+8Ldsa: "
        + " | ".join(
            f"K={k}:{(28*rt_dn[k][0]+28*r_up[k][0]+8*dsa_qkv[k][0]+8*dsa_wo[k][0]+dsa_attn[k]+route_28[k]+hc_read[k])/1e3:.2f}ms"
            for k in k_vals
        ),
        flush=True,
    )

    # 3. 28L Routed MoE MXFP4 (real-trace decode_cot_code U=10,29,48,78 + warm code-edit U=20,28,40)
    moe = bench_moe_mxfp4_verify_k(
        [
            (kc, uu, rr)
            for (kc, uu, rr) in [
                (1, 10, "cot"),
                (4, 29, "cot"),
                (8, 48, "cot"),
                (16, 78, "cot"),
                (4, 20, "edit"),
                (8, 28, "edit"),
                (16, 40, "edit"),
            ]
            if kc in k_vals
        ]
    )
    print(
        "[3] 28L Routed MoE (CoT U=10/29/48/78): "
        + " | ".join(f"K={k}:{moe[(k,'cot')][0]/1e3:.2f}+{moe[(k,'cot')][1]/1e3:.2f}={moe[(k,'cot')][2]/1e3:.2f}ms" for k in k_vals),
        flush=True,
    )
    print(
        "    28L Routed MoE (Edit U=20/28/40)  : "
        + " | ".join(f"K={k}:{moe[(k,'edit')][0]/1e3:.2f}+{moe[(k,'edit')][1]/1e3:.2f}={moe[(k,'edit')][2]/1e3:.2f}ms" for k in [4, 8, 16] if k in k_vals),
        flush=True,
    )

    # 4. Exact CS Q4_G128 lm_head (416.3 MB cold! F04 fix)
    lmh = bench_lm_head_verify_k(k_vals)
    print(
        "[4] Exact CS Q4_G128 lm_head (416MB cold): "
        + " | ".join(f"K={k}:scr={lmh[k][0]/1e3:.3f}ms full={lmh[k][1]/1e3:.3f}ms" for k in k_vals),
        flush=True,
    )

    # 5. Summary Table
    print("\n=== 72-SUBLAYER COLD-DRAM GPU VERIFY-K SCALING (gfx1151, DPM=auto) ===", flush=True)
    print(
        f"{'K':>3s} | {'32L GDP':>8s} | {'Dense+DSA':>9s} | {'28L MoE':>8s} | {'lm_head':>7s} | {'ms/batch':>9s} | {'ms/tok':>7s} | {'GPU tok/s':>9s} | {'vs K=1':>6s}",
        flush=True,
    )
    print("-" * 88, flush=True)
    base_ms = None
    for k in k_vals:
        gdp_ms = (32.0 * gdp_in[k][0] + 32.0 * gdp_wo[k][0] + gdp_step[k]) / 1e3
        dense_ms = (
            4.0 * dw1[k][0]
            + 4.0 * dw2[k]
            + 28.0 * sw1[k][0]
            + 28.0 * sw2[k]
            + 28.0 * rt_dn[k][0]
            + 28.0 * r_up[k][0]
            + 8.0 * dsa_qkv[k][0]
            + 8.0 * dsa_wo[k][0]
            + dsa_attn[k]
            + route_28[k]
            + hc_read[k]
        ) / 1e3
        moe_ms = moe[(k, "cot")][2] / 1e3
        lmh_ms = lmh[k][1] / 1e3
        tot_ms = gdp_ms + dense_ms + moe_ms + lmh_ms
        ms_tok = tot_ms / k
        tok_s = 1000.0 / ms_tok
        if base_ms is None:
            base_ms = ms_tok
        sp = base_ms / ms_tok
        print(
            f"{k:3d} | {gdp_ms:8.3f} | {dense_ms:9.3f} | {moe_ms:8.3f} | {lmh_ms:7.3f} | {tot_ms:9.3f} | {ms_tok:7.3f} | {tok_s:9.2f} | {sp:5.2f}x",
            flush=True,
        )

    print("\n--- Warm Code-Edit Shared-Expert Regime (U=20/28/40 for K=4/8/16) ---", flush=True)
    for k in [4, 8, 16]:
        if k not in k_vals:
            continue
        gdp_ms = (32.0 * gdp_in[k][0] + 32.0 * gdp_wo[k][0] + gdp_step[k]) / 1e3
        dense_ms = (
            4.0 * dw1[k][0]
            + 4.0 * dw2[k]
            + 28.0 * sw1[k][0]
            + 28.0 * sw2[k]
            + 28.0 * rt_dn[k][0]
            + 28.0 * r_up[k][0]
            + 8.0 * dsa_qkv[k][0]
            + 8.0 * dsa_wo[k][0]
            + dsa_attn[k]
            + route_28[k]
            + hc_read[k]
        ) / 1e3
        moe_ms = moe[(k, "edit")][2] / 1e3
        lmh_ms = lmh[k][1] / 1e3
        tot_ms = gdp_ms + dense_ms + moe_ms + lmh_ms
        ms_tok = tot_ms / k
        tok_s = 1000.0 / ms_tok
        print(
            f"K={k:2d} (edit): ms/batch={tot_ms:6.3f} ms | ms/tok={ms_tok:5.3f} ms | GPU={tok_s:6.2f} tok/s ({base_ms/ms_tok:4.2f}x vs K=1)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
