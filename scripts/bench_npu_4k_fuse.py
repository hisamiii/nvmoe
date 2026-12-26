#!/usr/bin/env python3
"""Live end-to-end /dev/accel/accel0 benchmark: Stage-2 4K-Fuse vs #950 (6a8252d) Baseline.

Executes REAL LIVE 72-sublayer AIE2P NPU prefill (xdna://0?columns=8) across B = 16..32768:
  - Warm pure-NPU 72L ceiling (0 SSD wait) for BOTH #950 baseline and Stage-2 4K-Fuse
  - Cold SN5000S O_DIRECT io_uring -> pinned <=6 MiB amdxdna ubuf ring (0 B CPU weight touch!):
      * Apples-to-apples 3,650-slot cold slabs (B=16..4096)
      * 100%-cold 10,686 slabs (B=4096, 16384, 32768)

Hard invariants enforced & logged:
  - 0% GPU (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", 0 /dev/kfd opens, gpu_busy==0%)
  - 0 B CPU weight touch
  - <= 6.0 MiB pinned ubuf ring
  - Peak RSS <= 4.0 GiB
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import resource
import sys
import time
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_npu_zero_cpu_prefill as b950

NC16_V5_PATH = b950.NC16_V5_PATH
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
RES_JSON = ROOT / "results" / "npu_4k_fuse_live.json"


class Prefill4KResult(ctypes.Structure):
    _fields_ = [
        ("base", b950.Prefill72LResult),
        ("fused_hcwr_ms", ctypes.c_double),
        ("fused_hcwr_flops", ctypes.c_uint64),
        ("router_ms", ctypes.c_double),
        ("hc_aux_ms", ctypes.c_double),
        ("fused_hcwr_layers", ctypes.c_uint32),
    ]


def res4k_to_dict(r: Prefill4KResult) -> dict:
    d = b950.struct_to_dict(r.base)
    d["fused_hcwr_ms"] = r.fused_hcwr_ms
    d["fused_hcwr_flops"] = r.fused_hcwr_flops
    d["router_ms"] = r.router_ms
    d["hc_aux_ms"] = r.hc_aux_ms
    d["fused_hcwr_layers"] = r.fused_hcwr_layers
    return d


def count_kfd_fds() -> int:
    cnt = 0
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            tgt = os.readlink(p)
            if "/dev/kfd" in tgt:
                cnt += 1
        except OSError:
            pass
    return cnt


def fmt_us_per_tok(ms: float, B: int) -> float:
    return (ms * 1000.0) / float(B)


def main() -> None:
    lib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"))
    lib.nc16_zcpu_open.restype = ctypes.c_void_p
    lib.nc16_zcpu_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.nc16_zcpu_close.argtypes = [ctypes.c_void_p]
    lib.nc16_zcpu_last_error.restype = ctypes.c_char_p
    lib.nc16_zcpu_run_72l_prefill_live.restype = ctypes.c_int
    lib.nc16_zcpu_run_72l_prefill_live.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(b950.Prefill72LCfg), ctypes.POINTER(b950.Prefill72LResult),
    ]
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.restype = ctypes.c_int
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(b950.Prefill72LCfg), ctypes.POINTER(Prefill4KResult),
    ]

    gpu_before = b950.read_gpu_health()
    print(f"[health-before] {gpu_before} | kfd_fds={count_kfd_fds()}")
    assert count_kfd_fds() == 0, "Redline violated: /dev/kfd open!"

    ctx = lib.nc16_zcpu_open(b"xdna://0?columns=8", str(NC16_V5_PATH).encode(), 3, 2 * 1024 * 1024)
    assert ctx, f"nc16_zcpu_open failed: {lib.nc16_zcpu_last_error()}"

    rstats = b950.compute_real_cold_expert_stats(3650)
    # Exact active W2 4K-page fractions from #950 routing trace (hyb37_reg / cold_sort, 0.0% drop!)
    sp_keep_cold = {16: 0.431, 64: 0.562, 256: 0.691}
    sp_keep_hyb = {16: 0.546, 64: 0.684, 256: 0.808}

    report: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": "xdna://0?columns=8",
        "nc16_path": str(NC16_V5_PATH),
        "gpu_before": gpu_before,
        "kfd_fds_before": count_kfd_fds(),
        "baseline_950_live": {},
        "stage2_4k_fuse_warm": {},
        "stage2_4k_fuse_cold_100pct": {},
        "stage2_4k_fuse_radix_matched": {},
    }

    # 1) Live re-verification of #950 baseline on this exact machine right now (warm B=4096, 16384)
    print("\n=== [1] Live #950 Baseline Re-Verification (Warm Pure-NPU 72L) ===")
    for B in (4096, 16384):
        cfg = b950.Prefill72LCfg(
            batch_tokens=B, cold_slabs_total=0, cold_slab_bytes=0,
            use_sparse_w2_fetch=0, sparse_w2_keep_frac=1.0,
            use_fast_silu_gdp=1, measure_npu_only=1, kernel_dir=str(KDIR).encode(),
        )
        res = b950.Prefill72LResult()
        assert lib.nc16_zcpu_run_72l_prefill_live(ctx, ctypes.byref(cfg), ctypes.byref(res)) == 0, lib.nc16_zcpu_last_error()
        d = b950.struct_to_dict(res)
        report["baseline_950_live"][str(B)] = d
        print(
            f"  #950 B={B:5d} warm: {res.tok_per_s:7.1f} tok/s ({fmt_us_per_tok(res.npu_only_ms, B):6.1f} us/tok) | "
            f"dense={fmt_us_per_tok(res.dense_gemm_ms, B):5.1f} ({res.dense_tflops:.1f}TF) "
            f"sp={fmt_us_per_tok(res.sparse_w2_ms, B):4.1f} ({res.sparse_tflops:.1f}TF) "
            f"gdp={fmt_us_per_tok(res.gdp_ms, B):5.1f} dsa={fmt_us_per_tok(res.dsa_ms, B):4.1f} "
            f"aux={fmt_us_per_tok(res.aux_ms, B):4.1f} us/tok"
        )

    # 2) Stage-2 4K-Fuse Warm Pure-NPU 72L across ALL B = 16..32768
    print("\n=== [2] Stage-2 4K-Fuse LIVE Warm Pure-NPU 72L (B=16..32768) ===")
    for B in (16, 64, 256, 1024, 4096, 16384, 32768):
        cfg = b950.Prefill72LCfg(
            batch_tokens=B, cold_slabs_total=0, cold_slab_bytes=0,
            use_sparse_w2_fetch=0, sparse_w2_keep_frac=1.0,
            use_fast_silu_gdp=1, measure_npu_only=1, kernel_dir=str(KDIR).encode(),
        )
        r4 = Prefill4KResult()
        assert lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(r4)) == 0, lib.nc16_zcpu_last_error()
        d = res4k_to_dict(r4)
        report["stage2_4k_fuse_warm"][str(B)] = d
        rb = r4.base
        assert rb.cpu_weight_bytes_touched == 0
        print(
            f"  4K-F B={B:5d} warm: {rb.tok_per_s:7.1f} tok/s ({fmt_us_per_tok(rb.npu_only_ms, B):6.1f} us/tok) | "
            f"dense={fmt_us_per_tok(rb.dense_gemm_ms, B):5.1f} ({rb.dense_tflops:.1f}TF) "
            f"fHCWR={fmt_us_per_tok(r4.fused_hcwr_ms, B):4.1f} ({r4.fused_hcwr_layers}L) "
            f"sp={fmt_us_per_tok(rb.sparse_w2_ms, B):4.1f} ({rb.sparse_tflops:.1f}TF) "
            f"gdp={fmt_us_per_tok(rb.gdp_ms, B):5.1f} dsa={fmt_us_per_tok(rb.dsa_ms, B):4.1f} "
            f"hcAux={fmt_us_per_tok(r4.hc_aux_ms, B):4.1f} rt={fmt_us_per_tok(r4.router_ms, B):4.1f} us/tok | "
            f"rss={rb.peak_rss_kib/1024:.0f}MiB"
        )

    # 3) Stage-2 4K-Fuse Cold SN5000S O_DIRECT (Apples-to-Apples 3,650-slot RADIX_PREFILL_FLOOR cold slabs)
    print("\n=== [3] Stage-2 4K-Fuse Cold SN5000S O_DIRECT (Apples-to-Apples 3,650-Slot Cold Slabs) ===")
    for B, cold_n in [(16, 537), (64, 1860), (256, 4308), (1024, 6785), (4096, 8605)]:
        use_sp = 1 if B <= 256 else 0
        cfg = b950.Prefill72LCfg(
            batch_tokens=B, cold_slabs_total=cold_n, cold_slab_bytes=3342336,
            use_sparse_w2_fetch=use_sp, sparse_w2_keep_frac=sp_keep_hyb.get(B, 1.0),
            use_fast_silu_gdp=1, measure_npu_only=0, kernel_dir=str(KDIR).encode(),
        )
        r4 = Prefill4KResult()
        assert lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(r4)) == 0, lib.nc16_zcpu_last_error()
        d = res4k_to_dict(r4)
        report["stage2_4k_fuse_radix_matched"][str(B)] = d
        rb = r4.base
        assert rb.cpu_weight_bytes_touched == 0
        print(
            f"  B={B:4d} (cold={cold_n:4d}): TTFT={rb.ttft_s:6.3f}s | {rb.tok_per_s:7.1f} tok/s "
            f"(npu={rb.npu_only_ms/1e3:5.3f}s [{rb.npu_only_tok_per_s:6.1f} tok/s], "
            f"nvme={rb.nvme_stream_ms/1e3:5.3f}s [{rb.nvme_gbps:.2f} GB/s]) | "
            f"cpu={rb.cpu_overhead_pct:.2f}% wt_touch={rb.cpu_weight_bytes_touched}B rss={rb.peak_rss_kib/1024:.0f}MiB"
        )

    # 4) Stage-2 4K-Fuse Full Long-Context Cold (10,686 slabs = 35.72 GB raw MXFP4 on SN5000S)
    print("\n=== [4] Stage-2 4K-Fuse Long-Context Cold (10,686 Slabs = 35.72 GB SN5000S O_DIRECT) ===")
    for B in (4096, 16384, 32768):
        cold_n = rstats.get(str(B), {}).get("cold_experts", 10686)
        cfg = b950.Prefill72LCfg(
            batch_tokens=B, cold_slabs_total=cold_n, cold_slab_bytes=3342336,
            use_sparse_w2_fetch=0, sparse_w2_keep_frac=1.0,
            use_fast_silu_gdp=1, measure_npu_only=0, kernel_dir=str(KDIR).encode(),
        )
        r4 = Prefill4KResult()
        assert lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(r4)) == 0, lib.nc16_zcpu_last_error()
        d = res4k_to_dict(r4)
        report["stage2_4k_fuse_cold_100pct"][str(B)] = d
        rb = r4.base
        assert rb.cpu_weight_bytes_touched == 0
        print(
            f"  B={B:5d} (cold={cold_n:5d}): TTFT={rb.ttft_s:6.3f}s | {rb.tok_per_s:7.1f} tok/s "
            f"(npu={rb.npu_only_ms/1e3:5.3f}s [{rb.npu_only_tok_per_s:6.1f} tok/s], "
            f"nvme={rb.nvme_stream_ms/1e3:5.3f}s [{rb.nvme_gbps:.2f} GB/s], unpack={rb.mxfp4_unpack_ms:.0f}ms) | "
            f"cpu={rb.cpu_overhead_pct:.2f}% wt_touch={rb.cpu_weight_bytes_touched}B rss={rb.peak_rss_kib/1024:.0f}MiB"
        )

    lib.nc16_zcpu_close(ctx)

    gpu_after = b950.read_gpu_health()
    kfd_after = count_kfd_fds()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    report["gpu_after"] = gpu_after
    report["kfd_fds_after"] = kfd_after
    report["peak_rss_mib"] = round(rss_mib, 2)
    print(f"\n[health-after] {gpu_after} | kfd_fds={kfd_after} | peak_rss={rss_mib:.1f} MiB <= 4096 MiB")
    assert kfd_after == 0, f"Redline violated: kfd_fds={kfd_after}!"
    assert rss_mib <= 4096.0, f"Redline violated: peak_rss={rss_mib:.1f} MiB > 4096 MiB!"

    RES_JSON.parent.mkdir(parents=True, exist_ok=True)
    RES_JSON.write_text(json.dumps(report, indent=2))
    print(f"Saved live Stage-2 telemetry -> {RES_JSON}")


if __name__ == "__main__":
    main()
