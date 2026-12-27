#!/usr/bin/env python3
"""1-command live /dev/accel/accel0 A/B benchmark & offline builder for Strike 6 Megakernel NPU prefill.

Usage:
  # Offline megakernel build only (ZERO /dev/accel/accel0, ZERO /dev/kfd):
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 python3 scripts/bench_npu_megakernel_live.py --build-only

  # Offline dry-run (checks ctypes ABI + compiled .xdna inventory, ZERO device opens):
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 scripts/bench_npu_megakernel_live.py --dry-run

  # Live 1-command A/B on /dev/accel/accel0 (run ONLY when hardware is free!):
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 scripts/bench_npu_megakernel_live.py --batch 32768 --mode warm --runs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import pathlib
import subprocess
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_npu_strike5_live as s5

KDIR = ROOT / "runtime" / "build" / "npu_kernels"
RES_JSON = ROOT / "results" / "npu_strike6_mega_live.json"

STRIKE6_MEGA_KERNELS = [
    "nc16_4k_dense_hcwr_mega_m4096_n1536_k1536",
    "nc16_4k_dense_hcwr_mega_m8192_n1024_k3072",
    "nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256",
    "nc16_4k_w2_hcw2r_mega_m4096_n768_k3584_p256",
    "nc16_4k_w1_relu2_mega_m49152_n768_k3072",
]

AB_PROFILES = [
    ("strike4_baseline", {
        "NC16_STRIKE6_MEGA": "0",
        "NC16_STRIKE5": "0",
        "NC16_DENSE_MODE": "n1024",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_HCWR_WIDE": "0",
    }),
    ("strike5_default", {
        "NC16_STRIKE6_MEGA": "0",
        "NC16_STRIKE5": "1",
        "NC16_DENSE_MODE": "",
        "NC16_W2_2PASS_K3584": "1",
        "NC16_HCWR_WIDE": "1",
    }),
    ("strike6_mega_full", {
        "NC16_STRIKE6_MEGA": "1",
        "NC16_STRIKE5": "1",
        "NC16_DENSE_MODE": "n768",
        "NC16_W2_2PASS_K3584": "1",
    }),
    ("strike6_mega_cas640", {
        "NC16_STRIKE6_MEGA": "1",
        "NC16_STRIKE5": "1",
        "NC16_DENSE_MODE": "cas_n640",
        "NC16_W2_2PASS_K3584": "1",
    }),
]


def build_strike6_kernels(out_dir: pathlib.Path, jobs: int = 4) -> None:
    """Offline-safe build of all 5 Strike 6 Megakernel .xdna binaries (ZERO device opens!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "kernels" / "npu"))
    import gen_4k_hcwr_mega as ga
    import gen_4k_w2_hcwr_mega as gb
    import gen_4k_w1_qex_mega as gc

    specs = [
        ("nc16_4k_dense_hcwr_mega_m4096_n1536_k1536", ga.generate_pair_dense_hcwr_mega(4096, 1536, 1536, "nc16_4k_dense_hcwr_mega_m4096_n1536_k1536")),
        ("nc16_4k_dense_hcwr_mega_m8192_n1024_k3072", ga.generate_pair_dense_hcwr_mega(8192, 1024, 3072, "nc16_4k_dense_hcwr_mega_m8192_n1024_k3072")),
        ("nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256", gb.generate_pair_w2_hcwr_mega(4096, 4096, 3584, 256, False, "nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256")),
        ("nc16_4k_w2_hcw2r_mega_m4096_n768_k3584_p256", gb.generate_pair_w2_hcwr_mega(4096, 4096, 3584, 256, True, "nc16_4k_w2_hcw2r_mega_m4096_n768_k3584_p256")),
        ("nc16_4k_w1_relu2_mega_m49152_n768_k3072", gc.generate_4k_w1_relu2_bfp8_mega(49152, 768, 3072, 3, 384, "nc16_4k_w1_relu2_mega_m49152_n768_k3072")),
    ]
    loom_jobs = []
    for nm, src in specs:
        lp = out_dir / f"{nm}.loom"
        xp = out_dir / f"{nm}.xdna"
        lp.write_text(src)
        loom_jobs.append((lp, xp))

    print(f"[build] compiling {len(loom_jobs)} Strike 6 megakernels (-j{jobs})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(s5._compile_loom_one, lp, xp) for lp, xp in loom_jobs]
        for fut in concurrent.futures.as_completed(futs):
            nm, sz = fut.result()
            print(f"  [OK] {nm:48s} ({sz:7d} B)")


def run_dry_run(kdir: pathlib.Path) -> None:
    so = ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"
    assert so.exists(), f"Missing {so}; run: make -f runtime/Makefile.xdna_hal && make -f runtime/Makefile.zero_cpu_npu"
    lib = ctypes.CDLL(str(so))
    assert hasattr(lib, "nc16_zcpu_run_72l_prefill_4k_fuse")
    assert hasattr(lib, "nc16_zcpu_cold_active")
    present = [k for k in STRIKE6_MEGA_KERNELS if (kdir / f"{k}.xdna").exists()]
    missing = [k for k in STRIKE6_MEGA_KERNELS if not (kdir / f"{k}.xdna").exists()]
    print(f"[dry-run] lib={so} ({so.stat().st_size} B) ABI OK (ZERO device opens)")
    print(f"[dry-run] Strike 6 Megakernel .xdna present: {len(present)}/{len(STRIKE6_MEGA_KERNELS)} in {kdir}")
    if missing:
        print(f"  missing Strike 6: {missing}")
    print(f"[dry-run] A/B profiles ({len(AB_PROFILES)}): {[p[0] for p in AB_PROFILES]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--mode", choices=["warm", "cold", "both"], default="warm")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--kdir", type=pathlib.Path, default=KDIR)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.build_only:
        build_strike6_kernels(args.kdir, jobs=args.jobs)
        return
    if args.dry_run:
        run_dry_run(args.kdir)
        return

    model_path = s5.pick_model_path(args.model)
    lib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"))
    lib.nc16_zcpu_open.restype = ctypes.c_void_p
    lib.nc16_zcpu_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.nc16_zcpu_close.argtypes = [ctypes.c_void_p]
    lib.nc16_zcpu_last_error.restype = ctypes.c_char_p
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.restype = ctypes.c_int
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(s5.Prefill72LCfg),
        ctypes.POINTER(s5.Prefill4KResult),
    ]
    h0 = s5.read_gpu_health()
    assert h0["gpu_busy_percent"] in (0, -1) and h0["kfd_fds"] == 0, f"Unsafe GPU state: {h0}"
    ctx = lib.nc16_zcpu_open(b"xdna://0?columns=8", str(model_path).encode(), 3, 2 * 1024 * 1024)
    assert ctx, f"nc16_zcpu_open failed: {lib.nc16_zcpu_last_error()}"

    modes = ["warm", "cold"] if args.mode == "both" else [args.mode]
    results: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "batch_tokens": args.batch, "runs": {}}
    try:
        for mode in modes:
            is_warm = (mode == "warm")
            results["runs"][mode] = {}
            for rep_i in range(args.runs):
                order = AB_PROFILES if (rep_i % 2 == 0) else list(reversed(AB_PROFILES))
                for pname, env_map in order:
                    for k, v in env_map.items():
                        if v:
                            os.environ[k] = v
                        else:
                            os.environ.pop(k, None)
                    cfg = s5.Prefill72LCfg(
                        batch_tokens=args.batch,
                        cold_slabs_total=0 if is_warm else 10686,
                        cold_slab_bytes=0 if is_warm else 3342336,
                        use_sparse_w2_fetch=0,
                        sparse_w2_keep_frac=1.0,
                        use_fast_silu_gdp=1,
                        measure_npu_only=1 if is_warm else 0,
                        kernel_dir=str(args.kdir).encode(),
                    )
                    res = s5.Prefill4KResult()
                    rc = lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(res))
                    assert rc == 0, f"{pname} ({mode}) failed: {lib.nc16_zcpu_last_error()}"
                    d = s5.struct_to_dict(res)
                    results["runs"][mode].setdefault(pname, []).append(d)
                    b = res.base
                    print(
                        f"  [{mode:4s} r{rep_i}] {pname:20s}: {b.tok_per_s:7.1f} tok/s ({b.wall_ms:7.1f} ms) | "
                        f"dense={b.dense_gemm_ms:6.1f}ms hcwr={res.fused_hcwr_ms:6.1f}ms w2={b.sparse_w2_ms:6.1f}ms "
                        f"aux={res.hc_aux_ms:5.1f}ms fused_L={res.fused_hcwr_layers}"
                    )
    finally:
        lib.nc16_zcpu_close(ctx)
    RES_JSON.parent.mkdir(parents=True, exist_ok=True)
    RES_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved live Strike 6 telemetry -> {RES_JSON}")


if __name__ == "__main__":
    main()
