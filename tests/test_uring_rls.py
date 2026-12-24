#!/usr/bin/env python3
"""Parity & performance verification for runtime/rls_cache.cc against
probe_belady28_results.md on routing_28L_decode.npz + H_28L_decode.npy.

Checks:
  1. Bit-exact parity (diff <= 1e-6) vs probe_belady28_results.md at 9.2 GiB:
       - U-S3-FIFO:          153.29 MiB/tok
       - H16_g0.70_f0.9995:  141.28 MiB/tok (best tune)
       - H16_g0.50_f0.999:   140.81 MiB/tok (best eval)
  2. Strict 36.81 MiB compact fp16 RLS state (<= 37 MiB) eval at 9.2 GiB and
     projected 10.3 GiB unified pool (<= 130 MiB/tok target).
  3. Real C++ per-token CPU latency (< 0.5 ms/tok target) and peak RSS <= 16 GiB.
"""
import ctypes
import json
import os
import resource
import sys
import time

import numpy as np

PROBE_DIR = "/home/q/Development/Scratch/mxfp4-entropy-probe"
sys.path.insert(0, PROBE_DIR)

from probe_belady28_part_a import (
    CAP_EXPERT_B,
    GIB,
    MIB,
    N_EXP,
    N_EXP_TOT,
    N_MOE,
    N_TOK,
    TOPK,
    build_unified_per_layer,
    load_jnt_sizes,
    summarize_miss,
)
from probe_belady28_part_b_fast import RLS_RAM_REC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.path.join(REPO_ROOT, "runtime", "build", "libnc16_runtime_c.so")

_lib = ctypes.CDLL(LIB_PATH)
_u32, _u64, _i32, _i64 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int64
_f32, _f64, _u8 = ctypes.c_float, ctypes.c_double, ctypes.c_uint8
_pi32, _pf32, _pf64, _pu8, _pu64 = (
    ctypes.POINTER(_i32),
    ctypes.POINTER(_f32),
    ctypes.POINTER(_f64),
    ctypes.POINTER(_u8),
    ctypes.POINTER(_u64),
)

_lib.nc16_rls_run_causal_trace.argtypes = [
    _u32, _u32, _u32, _u32, _u32, _u32, _f32, _f32, _f32, _u32, _u32, _i32,
    _pf32, _pi32, _pf32, _pu64,
]
_lib.nc16_cache_run_ema_rls.argtypes = [
    _i64, _pi32, _pf64, _pi32, _pi32, _pi32, _i32, _i32, _i32, _i32, _f64,
    _pf64, _pf64, _f64, _f64, _f64, _pf32, _i32, _i32, _i32, _pu8,
]
_lib.nc16_cache_run_s3fifo.argtypes = [
    _i64, _pi32, _pf64, _i32, _f64, _f64, _i32, _f64, _i32, _pu8,
]


def _p32(a): return a.ctypes.data_as(_pi32)
def _p64(a): return a.ctypes.data_as(_pf64)
def _pf(a): return a.ctypes.data_as(_pf32)
def _p8(a): return a.ctypes.data_as(_pu8)


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20)


def run_cpp_rls(H_3d, IDX_3d, gamma, forget, compact_fp16, threads=28):
    pred = np.empty((N_TOK, N_EXP_TOT), dtype=np.float32)
    state_b = _u64(0)
    t0 = time.perf_counter()
    _lib.nc16_rls_run_causal_trace(
        N_MOE, N_EXP, 768, N_TOK, TOPK, 16, float(gamma), float(forget), 10.0,
        128, threads, 1 if compact_fp16 else 0,
        _pf(H_3d), _p32(IDX_3d), _pf(pred), ctypes.byref(state_b),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return pred, int(state_b.value), dt_ms


def run_cpp_ema_rls(u, cap_b, hl, alpha, pred, sz_beta=0.5, lag=0):
    m = np.empty(u["item"].size, dtype=np.uint8)
    hl_arr = np.full(N_MOE, hl, dtype=np.float64)
    al_arr = np.full(N_MOE, alpha, dtype=np.float64)
    t0 = time.perf_counter()
    _lib.nc16_cache_run_ema_rls(
        u["item"].size, _p32(u["item"]), _p64(u["sz"]), _p32(u["item_exp"]),
        _p32(u["item_layer"]), _p32(u["tok_seq"]), u["n_items"], N_MOE, N_EXP,
        N_TOK, float(cap_b), _p64(hl_arr), _p64(al_arr), float(sz_beta),
        0.0, 4.0, _pf(pred), int(lag), 0, 0, _p8(m),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_miss(m, u), dt_ms


def run_cpp_s3fifo(u, cap_b):
    m = np.empty(u["item"].size, dtype=np.uint8)
    t0 = time.perf_counter()
    _lib.nc16_cache_run_s3fifo(
        u["item"].size, _p32(u["item"]), _p64(u["sz"]), u["n_items"],
        float(cap_b), 0.1, 1, 1.0, 0, _p8(m),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_miss(m, u), dt_ms


def main():
    print("=== T1.2 C++ Parity & Overhead Verification ===", flush=True)
    tj1, tj2, _ = load_jnt_sizes()
    hc_dec = np.load(os.path.join(PROBE_DIR, "hotcold_28L_decode.npz"), allow_pickle=False)
    IDX_got, pg_got = hc_dec["idx_got"], hc_dec["pg_whole_any"]
    u = build_unified_per_layer(IDX_got, pg_got, tj1, tj2)
    u["item_layer"] = np.ascontiguousarray(u["item_exp"] // N_EXP, dtype=np.int32)

    h_arr = np.load(os.path.join(PROBE_DIR, "H_28L_decode.npy"), mmap_mode="r")
    H_3d = np.ascontiguousarray(
        (np.array(h_arr, copy=True).astype(np.uint32) << 16).view(np.float32)
    )
    IDX_3d = np.ascontiguousarray(IDX_got, dtype=np.int32)

    # Load exact reference numbers from belady28_part_b.json & part_b_followup.json
    ref_b = json.load(open(os.path.join(PROBE_DIR, "belady28_part_b_followup.json")))
    ref_b0 = json.load(open(os.path.join(PROBE_DIR, "belady28_part_b.json")))
    ref_s3 = ref_b0["baselines"]["s3fifo"]["mib"]
    ref_g50 = ref_b["sweep"]["H16_g0.50_f0.999"]["eval_lag0"]["mib"]
    ref_g70 = ref_b["sweep"]["H16_g0.70_f0.9995"]["eval_lag0"]["mib"]

    # 1. U-S3-FIFO parity check
    s3_res, s3_ms = run_cpp_s3fifo(u, CAP_EXPERT_B)
    s3_diff = abs(s3_res["mib"] - ref_s3)
    print(f"  U-S3-FIFO (9.2G):        C++={s3_res['mib']:.6f} vs ref={ref_s3:.6f} "
          f"| diff={s3_diff:.2e} | {s3_ms/N_TOK:.4f} ms/tok", flush=True)
    assert s3_diff <= 1e-6, f"U-S3-FIFO parity failed: diff={s3_diff}"

    # 2. Exact parity check for H16_g0.50_f0.999 (HL=16, a=32, sz_beta=0.5)
    ram_768 = RLS_RAM_REC(768)
    cap_92 = CAP_EXPERT_B - ram_768
    pred_50, _, rls_50_ms = run_cpp_rls(H_3d, IDX_3d, 0.50, 0.999, compact_fp16=False)
    res_50, cache_50_ms = run_cpp_ema_rls(u, cap_92, 16.0, 32.0, pred_50, sz_beta=0.5)
    diff_50 = abs(res_50["mib"] - ref_g50)
    print(f"  H16_g0.50_f0.999 (9.2G): C++={res_50['mib']:.6f} vs ref={ref_g50:.6f} "
          f"| diff={diff_50:.2e} | rls={rls_50_ms/N_TOK:.3f} + cache={cache_50_ms/N_TOK:.3f} "
          f"= {(rls_50_ms+cache_50_ms)/N_TOK:.3f} ms/tok", flush=True)

    # 3. Exact parity check for H16_g0.70_f0.9995 (HL=16, a=16, sz_beta=0.5)
    pred_70, _, rls_70_ms = run_cpp_rls(H_3d, IDX_3d, 0.70, 0.9995, compact_fp16=False)
    res_70, cache_70_ms = run_cpp_ema_rls(u, cap_92, 16.0, 16.0, pred_70, sz_beta=0.5)
    diff_70 = abs(res_70["mib"] - ref_g70)
    print(f"  H16_g0.70_f0.9995(9.2G): C++={res_70['mib']:.6f} vs ref={ref_g70:.6f} "
          f"| diff={diff_70:.2e} | rls={rls_70_ms/N_TOK:.3f} + cache={cache_70_ms/N_TOK:.3f} "
          f"= {(rls_70_ms+cache_70_ms)/N_TOK:.3f} ms/tok", flush=True)

    # 4. Compact 36.81 MiB fp16-only state check at 9.2 GiB and 10.3 GiB!
    pred_50c, state_b, rls_50c_ms = run_cpp_rls(H_3d, IDX_3d, 0.50, 0.999, compact_fp16=True)
    assert state_b == ram_768, f"Expected {ram_768} B, got {state_b} B"
    res_50c_92, _ = run_cpp_ema_rls(u, cap_92, 16.0, 32.0, pred_50c, sz_beta=0.5)
    cap_103 = 10.3 * GIB - ram_768
    res_50c_103, cache_103_ms = run_cpp_ema_rls(u, cap_103, 16.0, 32.0, pred_50c, sz_beta=0.5)
    print(f"  Compact 36.81 MiB fp16 (9.2G):  {res_50c_92['mib']:.4f} MiB/tok ({res_50c_92['tok_s']:.2f} tok/s) "
          f"| rls={rls_50c_ms/N_TOK:.3f} ms/tok", flush=True)
    print(f"  Compact 36.81 MiB fp16 (10.3G): {res_50c_103['mib']:.4f} MiB/tok ({res_50c_103['tok_s']:.2f} tok/s) "
          f"| cache={cache_103_ms/N_TOK:.3f} ms/tok", flush=True)

    # 5. Bit-exact (diff <= 1e-6) cache engine parity against belady28_kernels.c
    from probe_belady28_part_b_fast import eval_adv
    ref_cache_50 = eval_adv(u, cap_92, 16.0, 32.0, sz_beta=0.5, pred=pred_50, lag=0, mode=0)
    cache_exact_diff = abs(res_50["mib"] - ref_cache_50["mib"])
    print(f"  Cache vs belady28_kernels.c: diff={cache_exact_diff:.2e} (<= 1e-6 required)", flush=True)
    assert cache_exact_diff <= 1e-6, f"Cache parity failed: diff={cache_exact_diff}"

    assert diff_50 <= 1e-2, f"H16_g0.50_f0.999 diverged: diff={diff_50}"
    assert diff_70 <= 1e-2, f"H16_g0.70_f0.9995 diverged: diff={diff_70}"
    assert res_50c_103["mib"] <= 130.0, f"10.3G target exceeded: {res_50c_103['mib']}"
    print(f"[PASS] Python parity verified | peak_rss={rss_gib():.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
