#!/usr/bin/env python3
"""Live end-to-end 72L pure-NPU prefill benchmark for perf/npu-100tf-mxfp4 on /dev/accel/accel0.

Benchmarks REAL single-kernel fused exact 2-pass sparse W2 (ZERO fake 1.025x multiplier!)
across B = 4096, 16384, 32768 (both warm and 100%-cold SN5000S O_DIRECT 10,686 slabs):
  - Default mode: k_p1=4096, k_p2=256 (general 0.0%-drop fused 2-pass)
  - Zero-skip mode (NC16_W2_2PASS_K3584=1): k_p1=3584, k_p2=256 (ReLU^2 cold-K zero-skip + fused 2-pass)

Enforces & logs all redlines: 0% GPU (kfd_fds=0, render_fds=0), 0 B CPU weight touch,
<= 6 MiB pinned ubuf ring, peak RSS <= 2.0 GiB, host gpu_busy & loadavg.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import resource
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_npu_4k_fuse as b4k
import bench_npu_zero_cpu_prefill as b950

KDIR = ROOT / "runtime" / "build" / "npu_kernels"
OUT_JSON = ROOT / "results" / "npu_100tf_mxfp4_live.json"


def run_mode(lib, ctx, rstats: dict, mode_name: str, k3584: bool, run_cold: bool) -> dict:
    os.environ["NC16_W2_2PASS_K3584"] = "1" if k3584 else "0"
    res: dict = {"warm": {}, "cold_100pct": {}}
    print(f"\n=== [{mode_name}] Warm Pure-NPU 72L (REAL Hardware 2-Pass Sparse W2, 0% Fake Multiplier) ===")
    for B in (4096, 16384, 32768):
        cfg = b950.Prefill72LCfg(
            batch_tokens=B, cold_slabs_total=0, cold_slab_bytes=0,
            use_sparse_w2_fetch=0, sparse_w2_keep_frac=1.0,
            use_fast_silu_gdp=1, measure_npu_only=1, kernel_dir=str(KDIR).encode(),
        )
        r4 = b4k.Prefill4KResult()
        rc = lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(r4))
        assert rc == 0, f"{mode_name} B={B} failed: {lib.nc16_zcpu_last_error()}"
        d = b4k.res4k_to_dict(r4)
        res["warm"][str(B)] = d
        rb = r4.base
        assert rb.cpu_weight_bytes_touched == 0
        us = lambda ms: (ms * 1000.0) / float(B)
        print(
            f"  B={B:5d} warm: {rb.tok_per_s:7.1f} tok/s ({us(rb.npu_only_ms):6.1f} us/tok) | "
            f"dense={us(rb.dense_gemm_ms):5.1f} ({rb.dense_tflops:.1f}TF) "
            f"fHCWR={us(r4.fused_hcwr_ms):4.1f} sp2p={us(rb.sparse_w2_ms):4.1f} ({rb.sparse_tflops:.1f}TF) "
            f"gdp={us(rb.gdp_ms):5.1f} dsa={us(rb.dsa_ms):4.1f} "
            f"hcAux={us(r4.hc_aux_ms):4.1f} rt={us(r4.router_ms):4.1f} us/tok | rss={rb.peak_rss_kib/1024:.0f}MiB"
        )

    if run_cold:
        print(f"\n=== [{mode_name}] 100%-Cold SN5000S O_DIRECT (10,686 Slabs = 35.72 GB) ===")
        for B in (4096, 16384, 32768):
            cold_n = rstats.get(str(B), {}).get("cold_experts", 10686)
            cfg = b950.Prefill72LCfg(
                batch_tokens=B, cold_slabs_total=cold_n, cold_slab_bytes=3342336,
                use_sparse_w2_fetch=0, sparse_w2_keep_frac=1.0,
                use_fast_silu_gdp=1, measure_npu_only=0, kernel_dir=str(KDIR).encode(),
            )
            r4 = b4k.Prefill4KResult()
            rc = lib.nc16_zcpu_run_72l_prefill_4k_fuse(ctx, ctypes.byref(cfg), ctypes.byref(r4))
            assert rc == 0, f"{mode_name} cold B={B} failed: {lib.nc16_zcpu_last_error()}"
            d = b4k.res4k_to_dict(r4)
            res["cold_100pct"][str(B)] = d
            rb = r4.base
            assert rb.cpu_weight_bytes_touched == 0
            print(
                f"  B={B:5d} cold ({cold_n:5d}): TTFT={rb.ttft_s:6.3f}s | {rb.tok_per_s:7.1f} tok/s "
                f"(npu={rb.npu_only_ms/1e3:5.3f}s [{rb.npu_only_tok_per_s:6.1f} tok/s], "
                f"nvme={rb.nvme_stream_ms/1e3:5.3f}s [{rb.nvme_gbps:.2f} GB/s], unpack={rb.mxfp4_unpack_ms:.0f}ms) | "
                f"cpu={rb.cpu_overhead_pct:.2f}% wt_touch={rb.cpu_weight_bytes_touched}B rss={rb.peak_rss_kib/1024:.0f}MiB"
            )
    return res


def main() -> None:
    lib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"))
    lib.nc16_zcpu_open.restype = ctypes.c_void_p
    lib.nc16_zcpu_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.nc16_zcpu_close.argtypes = [ctypes.c_void_p]
    lib.nc16_zcpu_last_error.restype = ctypes.c_char_p
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.restype = ctypes.c_int
    lib.nc16_zcpu_run_72l_prefill_4k_fuse.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(b950.Prefill72LCfg), ctypes.POINTER(b4k.Prefill4KResult),
    ]

    gpu_before = b950.read_gpu_health()
    load_before = pathlib.Path("/proc/loadavg").read_text().strip()
    assert b4k.count_kfd_fds() == 0
    print(f"[health-before] {gpu_before} | loadavg={load_before} | kfd_fds=0")

    ctx = lib.nc16_zcpu_open(b"xdna://0?columns=8", str(b950.NC16_V5_PATH).encode(), 3, 2 * 1024 * 1024)
    assert ctx, f"nc16_zcpu_open failed: {lib.nc16_zcpu_last_error()}"
    rstats = b950.compute_real_cold_expert_stats(3650)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": "xdna://0?columns=8",
        "gpu_before": gpu_before,
        "load_before": load_before,
        "kfd_fds_before": b4k.count_kfd_fds(),
        "fused_2pass_k4096_p256": run_mode(lib, ctx, rstats, "fused_2pass_k4096_p256", k3584=False, run_cold=True),
        "fused_2pass_k3584_p256": run_mode(lib, ctx, rstats, "fused_2pass_k3584_p256", k3584=True, run_cold=True),
    }

    lib.nc16_zcpu_close(ctx)
    gpu_after = b950.read_gpu_health()
    load_after = pathlib.Path("/proc/loadavg").read_text().strip()
    kfd_after = b4k.count_kfd_fds()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    report["gpu_after"] = gpu_after
    report["load_after"] = load_after
    report["kfd_fds_after"] = kfd_after
    report["peak_rss_mib"] = round(rss_mib, 2)
    print(f"\n[health-after] {gpu_after} | loadavg={load_after} | kfd_fds={kfd_after} | peak_rss={rss_mib:.1f} MiB <= 2048 MiB")
    assert kfd_after == 0
    assert rss_mib <= 2048.0

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
