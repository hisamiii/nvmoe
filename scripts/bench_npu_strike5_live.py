#!/usr/bin/env python3
"""1-command live /dev/accel/accel0 A/B benchmark & offline kernel builder for Strike 5 NPU prefill.

Usage:
  # Offline kernel build only (ZERO /dev/accel/accel0, ZERO /dev/kfd):
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 python3 scripts/bench_npu_strike5_live.py --build-only

  # Offline dry-run (checks ctypes ABI + compiled .xdna inventory, ZERO device opens):
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 scripts/bench_npu_strike5_live.py --dry-run

  # Live 1-command A/B on /dev/accel/accel0 (run ONLY when hardware is free!):
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 scripts/bench_npu_strike5_live.py --batch 32768 --mode both --runs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
RES_JSON = ROOT / "results" / "npu_strike5_live.json"
LOOM_MAIN = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

MODEL_CANDIDATES = [
    pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16"),
    pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16"),
    pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16"),
]


class Prefill72LCfg(ctypes.Structure):
    _fields_ = [
        ("batch_tokens", ctypes.c_uint32),
        ("cold_slabs_total", ctypes.c_uint32),
        ("cold_slab_bytes", ctypes.c_uint64),
        ("use_sparse_w2_fetch", ctypes.c_uint32),
        ("sparse_w2_keep_frac", ctypes.c_double),
        ("use_fast_silu_gdp", ctypes.c_uint32),
        ("measure_npu_only", ctypes.c_uint32),
        ("kernel_dir", ctypes.c_char_p),
    ]


class Prefill72LResult(ctypes.Structure):
    _fields_ = [
        ("batch_tokens", ctypes.c_uint32),
        ("cold_slabs_streamed", ctypes.c_uint32),
        ("nvme_bytes_read", ctypes.c_uint64),
        ("total_npu_dispatches", ctypes.c_uint64),
        ("total_flops", ctypes.c_uint64),
        ("dense_flops", ctypes.c_uint64),
        ("sparse_flops", ctypes.c_uint64),
        ("cpu_weight_bytes_touched", ctypes.c_uint64),
        ("ring_slots", ctypes.c_uint32),
        ("zero_copy_slots", ctypes.c_uint32),
        ("ring_pinned_bytes", ctypes.c_uint64),
        ("wall_ms", ctypes.c_double),
        ("ttft_s", ctypes.c_double),
        ("tok_per_s", ctypes.c_double),
        ("npu_only_ms", ctypes.c_double),
        ("npu_only_tok_per_s", ctypes.c_double),
        ("nvme_stream_ms", ctypes.c_double),
        ("nvme_gbps", ctypes.c_double),
        ("dense_gemm_ms", ctypes.c_double),
        ("sparse_w2_ms", ctypes.c_double),
        ("mxfp4_unpack_ms", ctypes.c_double),
        ("gdp_ms", ctypes.c_double),
        ("dsa_ms", ctypes.c_double),
        ("aux_ms", ctypes.c_double),
        ("dense_tflops", ctypes.c_double),
        ("sparse_tflops", ctypes.c_double),
        ("eff_gemm_tflops", ctypes.c_double),
        ("cpu_user_ms", ctypes.c_double),
        ("cpu_sys_ms", ctypes.c_double),
        ("cpu_overhead_pct", ctypes.c_double),
        ("peak_rss_kib", ctypes.c_uint64),
    ]


class Prefill4KResult(ctypes.Structure):
    _fields_ = [
        ("base", Prefill72LResult),
        ("fused_hcwr_ms", ctypes.c_double),
        ("fused_hcwr_flops", ctypes.c_uint64),
        ("router_ms", ctypes.c_double),
        ("hc_aux_ms", ctypes.c_double),
        ("fused_hcwr_layers", ctypes.c_uint32),
    ]


# Core B=32768 Strike 5 + Strike 4 A/B kernel set
STRIKE5_B32K_KERNELS = [
    # Dense N=768 + legacy N=1024 + 4-row Cascade (n1024, n640, n768)
    "nc16_4k_dense_m49152_n768_k3072",
    "nc16_4k_dense_m49152_n768_k3072_l1_48k",
    "nc16_4k_dense_m49152_n1024_k3072",
    "nc16_4k_cascade_dense_m16384_n1024_k3072",
    "nc16_4k_cascade_dense_m24576_n640_k3072",
    "nc16_4k_cascade_dense_m32768_n768_k3072",
    # Sparse W2 (stall-fixed k512_m3 + high-reuse m6_k256)
    "nc16_4k_w2_2pass_m61440_n768_k3584_p256",
    "nc16_4k_w2_2pass_sub6_m61440_n768_k3584_p256",
    "nc16_4k_w2_2pass_sub6_m61440_n768_k3584_p256_l1_48k",
    # Fused HCWR (v3 legacy + Wide-N spr=2)
    "nc16_4k_dense_hcwr_m11520_n1024_k1536",
    "nc16_4k_dense_hcwr_m15360_n512_k3072",
    "nc16_4k_dense_hcwr_wide_m4096_n1536_k1536",
    "nc16_4k_dense_hcwr_wide_m8192_n1024_k3072",
    # GDP v4 + DSA v5
    "nc16_4k_gdp_2048",
    "nc16_4k_dsa_2048",
]

# Unchanged support kernels required by nc16_zcpu_run_72l_prefill_4k_fuse @ B=32768
SUPPORT_B32K_KERNELS = [
    "mxfp4_unpack_p64",
    "nc16_npu_aux_2048",
    "nc16_4k_router_top10_32768",
]

# Interleaved A/B matrix (env overrides applied per run)
AB_PROFILES = [
    ("strike4_baseline", {
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "n1024",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "0",
    }),
    ("s5_dense_n768_only", {
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "n768",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "0",
    }),
    ("s5_cas_n640_only", {
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "cas_n640",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "0",
    }),
    ("s5_cas_n768_only", {
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "cas_n768",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "0",
    }),
    ("s5_w2_m6k256_only", {
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "n1024",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "1",
        "NC16_W2_M6_K256": "1",
        "NC16_HCWR_WIDE": "0",
    }),
    ("s5_hcwr_wide_only", {
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "n1024",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "1",
    }),
    ("strike5_full_default", {
        "NC16_STRIKE5": "1",
        "NC16_DENSE_MODE": "",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "1",
    }),
    ("strike5_full_cas640", {
        "NC16_STRIKE5": "1",
        "NC16_DENSE_MODE": "cas_n640",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "0",
        "NC16_W2_M6_K256": "0",
        "NC16_HCWR_WIDE": "1",
    }),
    ("strike5_full_m6k256", {
        "NC16_STRIKE5": "1",
        "NC16_DENSE_MODE": "n768",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_W2_SUB6": "1",
        "NC16_W2_M6_K256": "1",
        "NC16_HCWR_WIDE": "1",
    }),
]


def _compile_loom_one(loom_path: pathlib.Path, xdna_path: pathlib.Path) -> tuple[str, int]:
    r = subprocess.run(
        [LOOM_MAIN, str(loom_path), f"--target={AIE2P_TARGET}", f"--output={xdna_path}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"loom-compile failed for {loom_path.name}:\n{r.stderr[-1500:]}")
    return xdna_path.name, xdna_path.stat().st_size


def build_strike5_kernels(out_dir: pathlib.Path, jobs: int = 4, include_slab: bool = True) -> None:
    """Offline-safe build of Strike 5 .xdna kernels into out_dir (ZERO device opens!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "kernels" / "npu"))
    import gen_4k_cascade_dense as gcas
    import gen_4k_dense_sparse as gds
    import gen_4k_hcwr_pair as ghcwr
    import gen_4k_w2_2pass_fast as gw2
    import gen_dsa_fast as gdsa
    import gen_gdp_fast32 as ggdp

    loom_jobs: list[tuple[pathlib.Path, pathlib.Path]] = []

    def queue_loom(name: str, src: str) -> None:
        lp = out_dir / f"{name}.loom"
        xp = out_dir / f"{name}.xdna"
        lp.write_text(src)
        loom_jobs.append((lp, xp))

    # 1) Dense N=768 + legacy N=1024 + #1085 slab shapes
    dense_specs = [
        ("nc16_4k_dense_m49152_n768_k3072", (49152, 768, 3072, 3, 384)),
        ("nc16_4k_dense_m49152_n1024_k3072", (49152, 1024, 3072, 2, 512)),
    ]
    if include_slab:
        dense_specs += [
            ("nc16_4k_dense_m1920_n768_k3072", (1920, 768, 3072, 3, 384)),
            ("nc16_4k_dense_m3840_n768_k3072", (3840, 768, 3072, 3, 384)),
        ]
    for name, (M, N, K, mb, kb) in dense_specs:
        queue_loom(name, gds.generate_4k_dense_vshare(M, N, K, mb, kb, name))
    # Strike 5 <=48 KiB L1 dense N=768 variants (zero-cpu forward latent down_proj
    # + #1085 grouped slab shapes).
    for M, mb, kb in [
        (512, 2, 512),
        (2048, 2, 512),
        (1920, 3, 384),
        (3840, 3, 384),
        (15360, 3, 384),
        (30720, 3, 384),
        (49152, 3, 384),
    ]:
        name = f"nc16_4k_dense_m{M}_n768_k3072_l1_48k"
        queue_loom(
            name,
            gds.generate_4k_dense_vshare(
                M, 768, 3072, mb, kb, name, core_cap_limit=49136
            ),
        )

    # 2) Sparse W2 (stall-fixed k512_m3 + high-reuse m6_k256)
    w2_m_list = [61440] + ([1920, 3840] if include_slab else [])
    for M in w2_m_list:
        n1 = f"nc16_4k_w2_2pass_m{M}_n768_k3584_p256"
        queue_loom(n1, gw2.generate_4k_w2_2pass_fast(M, 768, 4096, 3, 512, 3584, 256, n1))
        if M % 384 == 0:
            n2 = f"nc16_4k_w2_2pass_sub6_m{M}_n768_k3584_p256"
            queue_loom(n2, gw2.generate_4k_w2_2pass_sub6(M, 768, 4096, 3584, 256, 6, n2))
    # Strike 5 <=48 KiB L1 sparse ReLU^2 W2 variants (m_blk=3, k_blk=256).
    for M in (1920, 3840, 15360, 30720, 61440):
        n1 = f"nc16_4k_w2_2pass_m{M}_n768_k3584_p256_l1_48k"
        queue_loom(
            n1,
            gw2.generate_4k_w2_2pass_fast(
                M, 768, 4096, 3, 256, 3584, 256, n1, core_cap_limit=49136
            ),
        )
    for M in (3840, 15360, 30720, 61440):
        n2 = f"nc16_4k_w2_2pass_sub6_m{M}_n768_k3584_p256_l1_48k"
        queue_loom(
            n2,
            gw2.generate_4k_w2_2pass_sub6(
                M, 768, 4096, 3584, 256, 3, n2, core_cap_limit=49136
            ),
        )

    # 3) Fused HCWR (v3 legacy + Wide-N spr=2)
    for M, N, K in [(11520, 1024, 1536), (15360, 512, 3072)]:
        name = f"nc16_4k_dense_hcwr_m{M}_n{N}_k{K}"
        queue_loom(name, ghcwr.generate_pair_dense_hcwr(M, N, K, name))
    for M, N, K in [(4096, 1536, 1536), (8192, 1024, 3072)]:
        name = f"nc16_4k_dense_hcwr_wide_m{M}_n{N}_k{K}"
        queue_loom(name, ghcwr.generate_pair_dense_hcwr_wide(M, N, K, name))

    # 4) GDP v4 + DSA v5 (L=2048)
    queue_loom("nc16_4k_gdp_2048", ggdp.generate_gdp_fast32_module(2048))
    queue_loom("nc16_4k_dsa_2048", gdsa.generate_dsa_fast_module(2048))

    print(f"[build] compiling {len(loom_jobs)} loom-main kernels (-j{jobs})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_compile_loom_one, lp, xp) for lp, xp in loom_jobs]
        for fut in concurrent.futures.as_completed(futs):
            nm, sz = fut.result()
            print(f"  [OK] {nm:48s} ({sz:7d} B)")

    # 5) 4-Row Cascade Dense (hrx-v compiler with LOOM_EXP_* flags)
    cas_specs = [
        ("nc16_4k_cascade_dense_m16384_n1024_k3072", (8, 256, 4, 8, (34, 34, 34, 26), 3, True)),
        ("nc16_4k_cascade_dense_m24576_n640_k3072", (8, 256, 6, 5, (34, 34, 34, 26), 3, False)),
        ("nc16_4k_cascade_dense_m32768_n768_k3072", (8, 256, 8, 6, (26, 26, 26, 18), 4, False)),
    ]
    print(f"[build] compiling {len(cas_specs)} hrx-v cascade dense kernels...")
    for name, (cols, nb, mp, np_c, ks, passes, flip) in cas_specs:
        lp = out_dir / f"{name}.loom"
        xp = out_dir / f"{name}.xdna"
        lp.write_text(gcas.generate_cascade_dense(cols, nb, mp, np_c, ks, passes, name, mu=2, flipped=flip))
        gcas.compile_cascade_dense(lp, xp, name, passes)
        print(f"  [OK] {xp.name:48s} ({xp.stat().st_size:7d} B)")

    # 6) Copy unchanged support .xdna files from main checkout if missing in worktree build dir
    main_kdir = pathlib.Path("/home/q/Development/Projects/nemochonk-16g/runtime/build/npu_kernels")
    for sup in SUPPORT_B32K_KERNELS:
        dst = out_dir / f"{sup}.xdna"
        src = main_kdir / f"{sup}.xdna"
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            print(f"  [CP] {dst.name:48s} ({dst.stat().st_size:7d} B)")


def read_gpu_health() -> dict:
    out = {"gpu_busy_percent": -1, "dpm": "unknown", "kfd_fds": 0}
    for p in pathlib.Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
        try:
            out["gpu_busy_percent"] = int(p.read_text().strip())
        except Exception:
            pass
    for p in pathlib.Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level"):
        try:
            out["dpm"] = p.read_text().strip()
        except Exception:
            pass
    for fd in pathlib.Path("/proc/self/fd").iterdir():
        try:
            if "/dev/kfd" in os.readlink(fd):
                out["kfd_fds"] += 1
        except Exception:
            pass
    return out


def struct_to_dict(st) -> dict:
    d = {}
    for name, _ in st._fields_:
        v = getattr(st, name)
        d[name] = struct_to_dict(v) if isinstance(v, ctypes.Structure) else v
    return d


def pick_model_path(override: str | None) -> pathlib.Path:
    if override:
        p = pathlib.Path(override)
        assert p.exists(), f"Model not found: {p}"
        return p
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"No .nc16 model found in {MODEL_CANDIDATES}")


def run_dry_run(kdir: pathlib.Path) -> None:
    so = ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"
    assert so.exists(), f"Missing {so}; run: make -f runtime/Makefile.xdna_hal && make -f runtime/Makefile.zero_cpu_npu"
    lib = ctypes.CDLL(str(so))
    assert hasattr(lib, "nc16_zcpu_run_72l_prefill_4k_fuse")
    assert hasattr(lib, "nc16_zcpu_cold_active")
    present_s5 = [k for k in STRIKE5_B32K_KERNELS if (kdir / f"{k}.xdna").exists()]
    missing_s5 = [k for k in STRIKE5_B32K_KERNELS if not (kdir / f"{k}.xdna").exists()]
    missing_sup = [k for k in SUPPORT_B32K_KERNELS if not (kdir / f"{k}.xdna").exists()]
    print(f"[dry-run] lib={so} ({so.stat().st_size} B) ABI OK (ZERO device opens)")
    print(f"[dry-run] Strike 5 B=32768 kernels present: {len(present_s5)}/{len(STRIKE5_B32K_KERNELS)} in {kdir}")
    if missing_s5:
        print(f"  missing Strike 5: {missing_s5}")
    if missing_sup:
        print(f"  missing support (from main checkout runtime/build/npu_kernels): {missing_sup}")
    print(f"[dry-run] A/B profiles ({len(AB_PROFILES)}): {[p[0] for p in AB_PROFILES]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--mode", choices=["warm", "cold", "both"], default="warm")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--kdir", type=pathlib.Path, default=KDIR)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--profiles", type=str, default=None, help="Comma-separated subset of profile names")
    ap.add_argument("--build-only", action="store_true", help="Offline build of Strike 5 .xdna kernels only")
    ap.add_argument("--build-kernels", action="store_true", help="Build Strike 5 .xdna kernels before live bench")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="Check ABI and kernel inventory without opening /dev/accel/accel0")
    args = ap.parse_args()

    if args.build_only:
        build_strike5_kernels(args.kdir, jobs=args.jobs)
        return
    if args.dry_run:
        run_dry_run(args.kdir)
        return
    if args.build_kernels:
        build_strike5_kernels(args.kdir, jobs=args.jobs)

    missing = [k for k in STRIKE5_B32K_KERNELS + SUPPORT_B32K_KERNELS if not (args.kdir / f"{k}.xdna").exists()]
    assert not missing, f"Missing .xdna kernels in {args.kdir}: {missing}"

    model_path = pick_model_path(args.model)
    lib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"))
    lib.nc16_zcpu_open.restype = ctypes.c_void_p
    lib.nc16_zcpu_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.nc16_zcpu_close.argtypes = [ctypes.c_void_p]
    lib.nc16_zcpu_last_error.restype = ctypes.c_char_p
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.restype = ctypes.c_int
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Prefill72LCfg),
        ctypes.POINTER(Prefill4KResult),
    ]

    h0 = read_gpu_health()
    print(f"[health-before] {h0}")
    assert h0["gpu_busy_percent"] in (0, -1) and h0["kfd_fds"] == 0, f"Unsafe GPU state: {h0}"

    ctx = lib.nc16_zcpu_open(b"xdna://0?columns=8", str(model_path).encode(), 3, 2 * 1024 * 1024)
    assert ctx, f"nc16_zcpu_open failed: {lib.nc16_zcpu_last_error()}"

    sel = AB_PROFILES
    if args.profiles:
        want = set(args.profiles.split(","))
        sel = [p for p in AB_PROFILES if p[0] in want]
    modes = ["warm", "cold"] if args.mode == "both" else [args.mode]

    results: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "batch_tokens": args.batch,
        "model": str(model_path),
        "kdir": str(args.kdir),
        "health_before": h0,
        "runs": {},
    }

    try:
        for mode in modes:
            is_warm = (mode == "warm")
            results["runs"][mode] = {}
            print(f"\n=== LIVE 72L B={args.batch} ({mode.upper()}) on /dev/accel/accel0 ===")
            for rep_i in range(args.runs):
                order = sel if (rep_i % 2 == 0) else list(reversed(sel))
                for pname, env_map in order:
                    for k, v in env_map.items():
                        if v:
                            os.environ[k] = v
                        else:
                            os.environ.pop(k, None)
                    cfg = Prefill72LCfg(
                        batch_tokens=args.batch,
                        cold_slabs_total=0 if is_warm else 10686,
                        cold_slab_bytes=0 if is_warm else 3342336,
                        use_sparse_w2_fetch=0,
                        sparse_w2_keep_frac=1.0,
                        use_fast_silu_gdp=1,
                        measure_npu_only=1 if is_warm else 0,
                        kernel_dir=str(args.kdir).encode(),
                    )
                    res = Prefill4KResult()
                    rc = lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(res))
                    assert rc == 0, f"{pname} ({mode}) failed: {lib.nc16_zcpu_last_error()}"
                    assert res.base.cpu_weight_bytes_touched == 0
                    d = struct_to_dict(res)
                    results["runs"][mode].setdefault(pname, []).append(d)
                    b = res.base
                    print(
                        f"  [{mode:4s} r{rep_i}] {pname:22s}: {b.tok_per_s:7.1f} tok/s ({b.wall_ms:7.1f} ms) | "
                        f"dense={b.dense_gemm_ms:6.1f}ms ({b.dense_tflops:4.1f}TF) "
                        f"hcwr={res.fused_hcwr_ms:6.1f}ms w2={b.sparse_w2_ms:6.1f}ms ({b.sparse_tflops:4.1f}TF) "
                        f"gdp={b.gdp_ms:6.1f}ms dsa={b.dsa_ms:5.1f}ms aux={res.hc_aux_ms:5.1f}ms rt={res.router_ms:4.1f}ms | "
                        f"cpu_wt={b.cpu_weight_bytes_touched}B rss={b.peak_rss_kib/1024:.0f}MiB"
                    )
    finally:
        lib.nc16_zcpu_close(ctx)

    h1 = read_gpu_health()
    results["health_after"] = h1
    print(f"\n[health-after] {h1}")
    assert h1["gpu_busy_percent"] in (0, -1) and h1["kfd_fds"] == 0

    RES_JSON.parent.mkdir(parents=True, exist_ok=True)
    RES_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved live Strike 5 benchmark telemetry -> {RES_JSON}")


if __name__ == "__main__":
    main()
