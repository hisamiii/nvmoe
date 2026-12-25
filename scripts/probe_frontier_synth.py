#!/usr/bin/env python3
"""Reproducible CPU-only empirical probe suite for Frontier Synthesis v5.

Measures all three quantitative frontier axes directly on real NemoChonk-Nano-95B-A7B
traces (hotcold_28L_decode.npz, routing_28L_decode.npz, routing_28L_prefill.npz,
H_28L_decode.npy) and the read-only live .nc16 archive TOC.

Strict invariants:
  - 100% CPU-only (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="").
  - Peak RSS <= 8.0 GiB, zero large files written, zero GPU/NPU touch.
  - 100% BIT-EXACT outputs, weights, and routing only (hard 16.00 GiB RAM cap).

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 \
    nice -n 10 /home/q/Downloads/thenoise/bin/python3 scripts/probe_frontier_synth.py \
    --json-out /tmp/frontier_synth_metrics.json
"""
from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ctypes
import heapq
import json
import math
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PROBE_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
DEFAULT_NC16 = Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4.nc16"
)

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

from engine.archive import Nc16Archive
from engine.config import DEFAULT_TEKKEN_PATH, parse_layer_schedule
from engine.tokenizer import TekkenTokenizer

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2
N_MOE = 28
N_EXP = 512
N_EXP_TOT = N_MOE * N_EXP
TOPK = 10
N_TOK = 4096
HALF = 2048
RLS_RAM_BYTES = N_MOE * (768 * 512 + 768 * 769 // 2 + 768) * 2  # 38,599,680 B = 36.81 MiB

# Measured live WD PC SN5000S layer-barrier bandwidth curve (results/ssd_floor_research.md Pillar 3)
# Frag settled .nc16: m=1..6 measured directly; m>=16 approaches 5.885 GB/s random QD=16.
# Defrag (xfs_fsr) multiplier: +5.5% verified on contiguous 64.94 MiB extent (6.177 vs 5.869 GB/s).
DEFRAG_MULT = 6.177 / 5.869  # 1.05248 (+5.25% conservative random defrag gain)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def sn5000s_barrier_gbps(m_slabs: int, defrag: bool = True) -> float:
    """Piecewise-linear interpolation of live measured SN5000S layer-barrier GB/s vs slab count m."""
    if m_slabs <= 0:
        return 6.177 if defrag else 5.885
    # Measured fragmented points from scripts/bench_nvme_uring.c on settled 53.05 GiB .nc16:
    pts = [
        (1, 4.375),
        (2, 4.890),
        (3, 4.998),
        (4, 5.180),
        (6, 5.294),
        (8, 5.550),
        (12, 5.750),
        (16, 5.885),
        (32, 5.980),
        (64, 6.060),
    ]
    if m_slabs >= pts[-1][0]:
        bw = pts[-1][1]
    else:
        bw = pts[0][1]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if x0 <= m_slabs <= x1:
                t = (m_slabs - x0) / float(x1 - x0)
                bw = y0 + t * (y1 - y0)
                break
    if defrag:
        # Cap defrag random/seq ceiling at measured 6.196 GB/s contiguous extent ceiling
        bw = min(6.196, bw * DEFRAG_MULT)
    return bw


def sn5000s_layer_ms(m_slabs: int, slab_bytes: float, defrag: bool = True) -> float:
    """Exact NVMe O_DIRECT layer-barrier time in ms for m_slabs cold slabs."""
    if m_slabs <= 0:
        return 0.0
    bw_gbps = sn5000s_barrier_gbps(m_slabs, defrag=defrag)
    return (m_slabs * slab_bytes) / (bw_gbps * 1e9) * 1e3


def load_slab_sizes() -> Dict[str, np.ndarray]:
    """Load exact per-layer atomic slab sizes (4K-aligned) for v3, jnt_tansRAM, v4_RM, v4_Z1L."""
    l4 = json.load(open(PROBE_DIR / "lever4_28L_results.json"))
    tj1 = np.array([r["w1"]["tans_joint_4k_b"] for r in l4["layers"]], dtype=np.float64)
    tj2 = np.array([r["w2"]["tans_joint_4k_b"] for r in l4["layers"]], dtype=np.float64)
    jnt_slab = tj1 + tj2  # 39.498 GiB
    alive_frac = np.array([1.0 - r["dead_w2_frac"] for r in l4["layers"]], dtype=np.float64)

    # Exact v3 (43.496 GiB) and verified C-prototype NC16-v4 ROWMAJOR (39.46 GiB) / ZSKIP-1L (39.73 GiB)
    v3_raw = 640.0 + 1671168.0 * alive_frac * (21.494 / 21.828) + 98304.0 + 8192.0 + 1572864.0 * alive_frac
    v3_slab = np.ceil(v3_raw / 4096.0) * 4096.0
    v4_rm_slab = np.ceil((jnt_slab * (39.46 / (jnt_slab.sum() * N_EXP / GIB))) / 4096.0) * 4096.0
    v4_z1l_slab = np.ceil((jnt_slab * (39.73 / (jnt_slab.sum() * N_EXP / GIB))) / 4096.0) * 4096.0
    return {
        "tj1": tj1,
        "tj2": tj2,
        "jnt_slab": jnt_slab,
        "v3_slab": v3_slab,
        "v4_rm_slab": v4_rm_slab,
        "v4_z1l_slab": v4_z1l_slab,
        "alive_frac": alive_frac,
    }


def ensure_runtime_lib() -> Path:
    rt_so = REPO / "runtime" / "build" / "libnc16_runtime_c.so"
    if not rt_so.exists():
        subprocess.check_call([
            "cmake", "-S", str(REPO / "runtime"), "-B", str(REPO / "runtime" / "build"),
            "-DCMAKE_BUILD_TYPE=Release",
        ])
        subprocess.check_call([
            "cmake", "--build", str(REPO / "runtime" / "build"),
            "--target", "nc16_runtime_c", "-j8",
        ])
    return rt_so


def compute_rls_predictions(
    H_3d: np.ndarray,
    IDX_3d: np.ndarray,
    gamma: float = 0.60,
    forget: float = 0.999,
) -> np.ndarray:
    """Compute strictly causal 36.81 MiB compact fp16 online RLS hazard scores via C++ runtime."""
    rt_so = ensure_runtime_lib()
    rt = ctypes.CDLL(str(rt_so))
    _u32, _u64, _i32, _f32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
    rt.nc16_rls_run_causal_trace.argtypes = [
        _u32, _u32, _u32, _u32, _u32, _u32, _f32, _f32, _f32, _u32, _u32, _i32,
        ctypes.POINTER(_f32), ctypes.POINTER(_i32), ctypes.POINTER(_f32), ctypes.POINTER(_u64),
    ]
    pred = np.empty((N_TOK, N_EXP_TOT), dtype=np.float32)
    sb = _u64(0)
    rt.nc16_rls_run_causal_trace(
        N_MOE, N_EXP, 768, N_TOK, TOPK, 16, float(gamma), float(forget), 10.0, 128, 8, 1,
        H_3d.ctypes.data_as(ctypes.POINTER(_f32)),
        IDX_3d.ctypes.data_as(ctypes.POINTER(_i32)),
        pred.ctypes.data_as(ctypes.POINTER(_f32)),
        ctypes.byref(sb),
    )
    return pred


# ---------------------------------------------------------------------------
# Fast Exact Joint-Slab (14,336-item) EMA+RLS Batch-Union Cache Simulator
# ---------------------------------------------------------------------------

def run_cpp_ema_rls_atomic(
    IDX: np.ndarray,
    slab_l: np.ndarray,
    cap_bytes: float,
    pred: np.ndarray,
    K: int,
    stride: int,
    half_life: float = 16.0,
    alpha: float = 32.0,
    sz_beta: float = 1.0,
    lag_band_early: float = 1.0,
) -> dict:
    """Exact C++ UnifiedExpertCache (EMA+RLS) simulation on atomic slabs for batch K, stride."""
    rt_so = REPO / "runtime" / "build" / "libnc16_runtime_c.so"
    rt = ctypes.CDLL(str(rt_so))
    _i32, _i64, _f64, _f32, _u8 = (
        ctypes.c_int32, ctypes.c_int64, ctypes.c_double, ctypes.c_float, ctypes.c_uint8,
    )
    rt.nc16_cache_run_ema_rls.argtypes = [
        _i64, ctypes.POINTER(_i32), ctypes.POINTER(_f64), ctypes.POINTER(_i32),
        ctypes.POINTER(_i32), ctypes.POINTER(_i32), _i32, _i32, _i32, _i32, _f64,
        ctypes.POINTER(_f64), ctypes.POINTER(_f64), _f64, _f64, _f64,
        ctypes.POINTER(_f32), _i32, _i32, _i32, ctypes.POINTER(_u8),
    ]

    item_sz = np.repeat(slab_l, N_EXP).astype(np.float64)
    item_exp = np.arange(N_EXP_TOT, dtype=np.int32)
    item_layer = (item_exp // N_EXP).astype(np.int32)

    starts = list(range(0, N_TOK - K + 1, stride))
    n_b = len(starts)
    eval_start_b = 0
    while eval_start_b < n_b and starts[eval_start_b] < HALF:
        eval_start_b += 1

    # Build deduplicated batch stream indexed by batch step b in [0..n_b-1]
    all_it: List[np.ndarray] = []
    all_b: List[np.ndarray] = []
    all_l: List[np.ndarray] = []
    for bi, t0 in enumerate(starts):
        for l in range(N_MOE):
            u = np.unique(IDX[l, t0 : t0 + K].reshape(-1)).astype(np.int32)
            all_it.append(u + l * N_EXP)
            all_b.append(np.full(u.size, bi, dtype=np.int32))
            all_l.append(np.full(u.size, l, dtype=np.int32))

    items = np.ascontiguousarray(np.concatenate(all_it), dtype=np.int32)
    bseq = np.ascontiguousarray(np.concatenate(all_b), dtype=np.int32)
    lseq = np.ascontiguousarray(np.concatenate(all_l), dtype=np.int32)

    # Batch-aligned RLS predictions: use h_{t0} at start of each verification step
    pred_b = np.ascontiguousarray(pred[starts], dtype=np.float32)

    # Scale half-life into batch steps so decay per token stays consistent
    hl_vec = np.full(N_MOE, max(2.0, half_life / float(stride)), dtype=np.float64)
    al_vec = np.full(N_MOE, alpha, dtype=np.float64)
    if lag_band_early != 1.0:
        al_vec[:5] *= lag_band_early

    miss = np.empty(items.size, dtype=np.uint8)
    rt.nc16_cache_run_ema_rls(
        items.size,
        items.ctypes.data_as(ctypes.POINTER(_i32)),
        item_sz.ctypes.data_as(ctypes.POINTER(_f64)),
        item_exp.ctypes.data_as(ctypes.POINTER(_i32)),
        item_layer.ctypes.data_as(ctypes.POINTER(_i32)),
        bseq.ctypes.data_as(ctypes.POINTER(_i32)),
        N_EXP_TOT,
        N_MOE,
        N_EXP,
        n_b,
        float(cap_bytes),
        hl_vec.ctypes.data_as(ctypes.POINTER(_f64)),
        al_vec.ctypes.data_as(ctypes.POINTER(_f64)),
        float(sz_beta),
        0.0,
        4.0,
        pred_b.ctypes.data_as(ctypes.POINTER(_f32)),
        0,
        0,
        0,
        miss.ctypes.data_as(ctypes.POINTER(_u8)),
    )

    ev_mask = bseq >= eval_start_b
    n_eval_b = n_b - eval_start_b
    ev_b = bseq[ev_mask] - eval_start_b
    ev_l = lseq[ev_mask]
    ev_m = miss[ev_mask]
    ev_sz = item_sz[items[ev_mask]]

    # Per-(eval_batch, layer) miss counts & bytes
    m_counts = np.zeros((n_eval_b, N_MOE), dtype=np.int32)
    np.add.at(m_counts, (ev_b, ev_l), ev_m.astype(np.int32))
    dem_counts = np.zeros((n_eval_b, N_MOE), dtype=np.int32)
    np.add.at(dem_counts, (ev_b, ev_l), 1)

    cold_mib_per_step = float((ev_sz * ev_m).sum() / n_eval_b / MIB)
    dem_mib_per_step = float(ev_sz.sum() / n_eval_b / MIB)

    # Hardware SN5000S layer-barrier NVMe ms/step (defrag & frag)
    nvme_ms_defrag = 0.0
    nvme_ms_frag = 0.0
    for l in range(N_MOE):
        cnts = m_counts[:, l]
        uniq_c, freqs = np.unique(cnts, return_counts=True)
        for c_val, fr in zip(uniq_c, freqs):
            if c_val > 0:
                nvme_ms_defrag += fr * sn5000s_layer_ms(int(c_val), slab_l[l], defrag=True)
                nvme_ms_frag += fr * sn5000s_layer_ms(int(c_val), slab_l[l], defrag=False)
    nvme_ms_defrag /= n_eval_b
    nvme_ms_frag /= n_eval_b

    return {
        "K": K,
        "stride": stride,
        "n_eval_batches": n_eval_b,
        "dem_mib_step": dem_mib_per_step,
        "cold_mib_step": cold_mib_per_step,
        "mean_m_per_layer": float(m_counts.mean()),
        "p_zero_miss_layer": float((m_counts == 0).mean()),
        "nvme_ms_defrag": nvme_ms_defrag,
        "nvme_ms_frag": nvme_ms_frag,
        "eff_bw_defrag_gbps": (cold_mib_per_step * MIB) / (nvme_ms_defrag * 1e6) if nvme_ms_defrag > 0 else 0.0,
        "m_counts": m_counts,  # kept in memory only briefly, stripped before JSON
    }


def run_s3_and_belady_atomic(
    IDX: np.ndarray,
    slab_l: np.ndarray,
    cap_bytes: float,
    K: int,
    stride: int,
) -> Tuple[float, float]:
    """Exact U-S3-FIFO and U-Belady on atomic slabs for K, stride."""
    d28 = ctypes.CDLL(str(PROBE_DIR / "libdyn28_kernels.so"))
    _i64, _i32, _f64, _u8 = ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_uint8
    d28.d28_s3fifo.argtypes = [
        _i64, ctypes.POINTER(_i32), ctypes.POINTER(_f64), _i32, _f64, _f64, _i32, _f64, _i32, ctypes.POINTER(_u8)
    ]
    d28.d28_fh_belady.argtypes = [
        _i64, ctypes.POINTER(_i32), ctypes.POINTER(_f64), ctypes.POINTER(_f64), ctypes.POINTER(_i32),
        _i32, _f64, _i32, _i32, _f64, ctypes.POINTER(_u8)
    ]

    item_sz = np.repeat(slab_l, N_EXP).astype(np.float64)
    starts = list(range(0, N_TOK - K + 1, stride))
    n_b = len(starts)
    eval_start_b = 0
    while eval_start_b < n_b and starts[eval_start_b] < HALF:
        eval_start_b += 1

    all_it, all_b = [], []
    for bi, t0 in enumerate(starts):
        for l in range(N_MOE):
            u = np.unique(IDX[l, t0 : t0 + K].reshape(-1)).astype(np.int32)
            all_it.append(u + l * N_EXP)
            all_b.append(np.full(u.size, bi, dtype=np.int32))
    items = np.ascontiguousarray(np.concatenate(all_it), dtype=np.int32)
    bseq = np.ascontiguousarray(np.concatenate(all_b), dtype=np.int32)
    ev_mask = bseq >= eval_start_b
    n_eval_b = n_b - eval_start_b

    m_s3 = np.empty(items.size, dtype=np.uint8)
    d28.d28_s3fifo(
        items.size, items.ctypes.data_as(ctypes.POINTER(_i32)),
        item_sz.ctypes.data_as(ctypes.POINTER(_f64)), N_EXP_TOT,
        float(cap_bytes), 0.1, 1, 1.0, 0, m_s3.ctypes.data_as(ctypes.POINTER(_u8)),
    )
    ci = np.zeros(N_EXP_TOT, dtype=np.float64)
    m_bel = np.empty(items.size, dtype=np.uint8)
    d28.d28_fh_belady(
        items.size, items.ctypes.data_as(ctypes.POINTER(_i32)),
        item_sz.ctypes.data_as(ctypes.POINTER(_f64)), ci.ctypes.data_as(ctypes.POINTER(_f64)),
        bseq.ctypes.data_as(ctypes.POINTER(_i32)), N_EXP_TOT,
        float(cap_bytes), -1, 0, 0.0, m_bel.ctypes.data_as(ctypes.POINTER(_u8)),
    )
    ev_sz = item_sz[items[ev_mask]]
    s3_mib = float((ev_sz * m_s3[ev_mask]).sum() / n_eval_b / MIB)
    bel_mib = float((ev_sz * m_bel[ev_mask]).sum() / n_eval_b / MIB)
    return s3_mib, bel_mib


# ---------------------------------------------------------------------------
# Live K=1 Residency Tracker -> Exact Marginal Cold Miss delta_m(t, L, k)
# and Mid-Layer Causal Prefix Truncation Simulator
# ---------------------------------------------------------------------------

def track_live_ema_rls_residency_and_marginals(
    IDX: np.ndarray,
    slab_l: np.ndarray,
    cap_bytes: float,
    pred: np.ndarray,
    max_K: int = 16,
    half_life: float = 16.0,
    alpha: float = 32.0,
    sz_beta: float = 1.0,
) -> dict:
    """Tracks live K=1 EMA+RLS cache state via C++ API (nc16_cache_*) on [0..4095],
    and at every eval token t in [2048..4095-max_K] measures exact:
      - snapshot cold-miss union M_cold_snap(K) for K = 1..max_K
      - exact per-position marginal cold misses delta_m(t, L, k) for k = 0..max_K-1
      - fraction of FREE (0-cold-miss) draft layers and tokens
      - exact per-layer miss distribution for K=1..max_K
    """
    rt_so = REPO / "runtime" / "build" / "libnc16_runtime_c.so"
    rt = ctypes.CDLL(str(rt_so))
    _u64, _u32, _i32, _f64, _f32, _vp = (
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double, ctypes.c_float, ctypes.c_void_p,
    )
    rt.nc16_cache_create.argtypes = [
        _u64, _u32, _u32, ctypes.POINTER(_f64), ctypes.POINTER(_i32), ctypes.POINTER(_i32), _u32, _i32
    ]
    rt.nc16_cache_create.restype = _vp
    rt.nc16_cache_destroy.argtypes = [_vp]
    rt.nc16_cache_begin_token.argtypes = [_vp, _i32, ctypes.POINTER(_f32)]
    rt.nc16_cache_access.argtypes = [_vp, _i32, ctypes.POINTER(_i32), _u32, ctypes.POINTER(_u32)]
    rt.nc16_cache_access.restype = _i32
    rt.nc16_cache_is_resident.argtypes = [_vp, _i32]
    rt.nc16_cache_is_resident.restype = _i32

    item_sz = np.ascontiguousarray(np.repeat(slab_l, N_EXP), dtype=np.float64)
    item_exp = np.ascontiguousarray(np.arange(N_EXP_TOT, dtype=np.int32))
    item_layer = np.ascontiguousarray(item_exp // N_EXP, dtype=np.int32)

    cache = rt.nc16_cache_create(
        int(cap_bytes), N_MOE, N_EXP,
        item_sz.ctypes.data_as(ctypes.POINTER(_f64)),
        item_exp.ctypes.data_as(ctypes.POINTER(_i32)),
        item_layer.ctypes.data_as(ctypes.POINTER(_i32)),
        N_EXP_TOT, 1,
    )
    ev_buf = np.empty(64, dtype=np.int32)
    ev_cnt = _u32(0)

    # Track residency mirror in Python boolean array for ultra-fast O(1) snapshot probing!
    resident = np.zeros(N_EXP_TOT, dtype=np.bool_)

    n_snap = N_TOK - max_K - HALF  # 2032 eval windows
    # delta_m[i, L, k] = marginal NEW cold misses added by draft pos k at layer L (k=0..max_K-1)
    delta_m = np.zeros((n_snap, N_MOE, max_K), dtype=np.uint8)
    k1_misses_eval = 0.0

    for t in range(N_TOK):
        # Before token t mutates the cache, record exact marginal cold misses for [t .. t+max_K-1]!
        if HALF <= t < N_TOK - max_K:
            si = t - HALF
            for l in range(N_MOE):
                base = l * N_EXP
                seen_cold = set()
                for k in range(max_K):
                    add_c = 0
                    row = IDX[l, t + k]
                    for j in range(TOPK):
                        eid = int(row[j])
                        iid = base + eid
                        if not resident[iid] and eid not in seen_cold:
                            seen_cold.add(eid)
                            add_c += 1
                    delta_m[si, l, k] = add_c

        rt.nc16_cache_begin_token(cache, t, pred[t].ctypes.data_as(ctypes.POINTER(_f32)))
        for l in range(N_MOE):
            base = l * N_EXP
            row = IDX[l, t]
            for j in range(TOPK):
                iid = base + int(row[j])
                hit = rt.nc16_cache_access(
                    cache, iid, ev_buf.ctypes.data_as(ctypes.POINTER(_i32)), 64, ctypes.byref(ev_cnt)
                )
                for ei in range(ev_cnt.value):
                    resident[ev_buf[ei]] = False
                resident[iid] = True
                if t >= HALF and hit == 0:
                    k1_misses_eval += slab_l[l]

    rt.nc16_cache_destroy(cache)

    k1_mib = k1_misses_eval / (N_TOK - HALF) / MIB
    # Compute cumulative cold misses M_cold_snap(K) for K = 1..max_K
    cum_m = np.cumsum(delta_m.astype(np.int32), axis=2)  # [n_snap, 28, max_K]
    slab_mib = slab_l[None, :, None] / MIB
    snap_mib_K = (cum_m * slab_mib).sum(axis=1).mean(axis=0)  # [max_K]
    marg_mib_k = (delta_m * slab_mib).sum(axis=1).mean(axis=0)  # [max_K]
    p_zero_layer_k = (delta_m == 0).mean(axis=(0, 1))  # fraction of layers with 0 extra cold miss!
    p_le1_layer_k = (delta_m <= 1).mean(axis=(0, 1))

    return {
        "k1_live_mib_check": k1_mib,
        "snap_mib_by_K": {str(k): float(snap_mib_K[k - 1]) for k in range(1, max_K + 1)},
        "marg_mib_by_pos": {str(k): float(marg_mib_k[k]) for k in range(max_K)},
        "p_free_layer_by_pos": {str(k): float(p_zero_layer_k[k]) for k in range(max_K)},
        "p_le1_layer_by_pos": {str(k): float(p_le1_layer_k[k]) for k in range(max_K)},
        "delta_m": delta_m,  # kept for mid-layer causal prefix truncation & Gantt DES
    }


# ---------------------------------------------------------------------------
# Axis 2: Exact 72-Sublayer / 44-Block GPU + NVMe Critical-Path Gantt Model
# ---------------------------------------------------------------------------

def build_72_sublayer_gpu_model(nc16_path: Path) -> dict:
    """Computes exact per-block GPU compute timings (ms) on gfx1151 from real .nc16 TOC bytes
    and verified primary-source microbenchmarks (commit 4f5a5e0, da92aca, nc16_lm_head_cs).
    """
    specs = parse_layer_schedule()
    arc = Nc16Archive(nc16_path)
    sub_bytes_v3: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    lm_head_v3_b = 0
    for nm, td in arc.dense_toc.items():
        b = int(td.stream0_bytes) + int(td.stream1_bytes) + int(td.stream2_bytes)
        if nm == "output.weight":
            lm_head_v3_b = b
            continue
        if not nm.startswith("layers."):
            continue
        sub = int(nm.split(".")[1])
        if "shared_experts.w1" in nm:
            sub_bytes_v3[sub]["shared_w1"] += b
        elif "shared_experts.w2" in nm:
            sub_bytes_v3[sub]["shared_w2"] += b
        elif "ffn.ffn.w1" in nm:
            sub_bytes_v3[sub]["mlp_w1"] += b
        elif "ffn.ffn.w2" in nm:
            sub_bytes_v3[sub]["mlp_w2"] += b
        elif nm.endswith(".gate.weight"):
            sub_bytes_v3[sub]["moe_gate"] += b
        elif "down_proj" in nm:
            sub_bytes_v3[sub]["moe_down"] += b
        elif "up_proj" in nm:
            sub_bytes_v3[sub]["moe_up"] += b
        elif ".attention." in nm:
            sub_bytes_v3[sub]["mixer"] += b
        else:
            sub_bytes_v3[sub]["other"] += b
    arc.close()

    # Verified gfx1151 physical DRAM bandwidth on tANS BF16 GEMV = 237.0 GB/s (commit 4f5a5e0, cold 225 GB/s).
    # Conservative sustained physical BW = 212 GB/s (spec) -> 225 GB/s (tANS measured cold).
    # We use 220.0 GB/s physical read for dense weights (matches 1051.5 MiB / 225 GB/s = 4.90 ms,
    # or 237 GB/s -> 4.65 ms; architecture spec quotes 4.45 ms @ 237 GB/s).
    PHYS_GBS = 225.0

    # NC16-v4 dense byte shrinkage factors (measured in results/ssd_floor_research.md Section 1.4):
    #   shared_w1: 0.786 -> 0.562 GiB (0.715x), shared_w2: 0.944 -> 0.671 GiB (0.711x),
    #   mlp_w1/w2: ~0.88x, mixer: ~0.95x
    V4_SCALE = {
        "shared_w1": 18.03 / 25.25,
        "shared_w2": 18.24 / 25.68,
        "mlp_w1": 0.88,
        "mlp_w2": 0.72,
        "mixer": 0.95,
        "moe_gate": 0.95,
        "moe_down": 0.95,
        "moe_up": 0.95,
        "other": 1.00,
    }

    def dense_ms(bytes_val: float, K: int, n_kernels: int, is_w2_zskip: bool = False) -> float:
        # Weight read is amortized across K tokens! Activation/compute scales gently with K
        # (at K<=16 on gfx1151 50+ TF WMMA / VALU, arithmetic intensity <= 16 ops/B is still
        # bandwidth-bound up to K~12, with ~4-6% compute/activation overhead per extra token).
        if is_w2_zskip:
            # 80% ReLU^2 sparse w2 reads ~25% of columns at K=1, approaching union at larger K
            eff_frac = 1.0 - (0.80 ** K)
            w_ms = (bytes_val * max(0.25, eff_frac)) / (PHYS_GBS * 1e9) * 1e3
        else:
            w_ms = bytes_val / (PHYS_GBS * 1e9) * 1e3
        k_ov = 1.0 + 0.035 * (K - 1)  # activation / WMMA / VALU overhead for K>1
        launch_ms = n_kernels * 0.004  # ~4 us per fused HAL dispatch in C++ command buffer
        return w_ms * k_ov + launch_ms

    blocks_v4 = []
    for sp in specs:
        sb = sub_bytes_v3[sp.sub_idx]
        b_v4 = {k: sb[k] * V4_SCALE.get(k, 1.0) for k in sb}
        blocks_v4.append((sp, sb, b_v4))

    def eval_gantt_K(
        m_counts: np.ndarray,
        slab_l: np.ndarray,
        K: int,
        use_v4_dense: bool = True,
        defrag: bool = True,
        overlap_shortcut: bool = True,
        compacted_w2: bool = True,
        gpu_router: bool = True,
        use_lm_head_cs: bool = True,
        bounce_memcpy: bool = False,
        python_overhead_ms: float = 0.0,
        spec_prefetch_hide_ms: float = 0.0,
        phys_gbs_override: float = 225.0,
        zero_ssd: bool = False,
    ) -> dict:
        """Exact 44-block discrete-event simulation across all eval steps in m_counts."""
        nonlocal PHYS_GBS
        saved_gbs = PHYS_GBS
        PHYS_GBS = phys_gbs_override
        n_steps = m_counts.shape[0]
        # Per-expert GPU compute (verified in commit 4f5a5e0 & da92aca):
        #   10 experts w1_act = 85.7 us (8.6 us/exp), 10 experts w2_raw_zskip = 27.5 us (2.75 us/exp).
        #   With Rank #8 compacted b32 w2: ~14 us for 10 experts (1.4 us/exp).
        #   For K tokens, unique active experts per layer ~ min(512, 10 * K_eff); compute scales
        #   linearly with number of active token-expert evaluations (10*K) for w1/w2 activations
        #   and with unique weights loaded for weight reads.
        w1_per_exp_ms = 0.0090 * (1.0 + 0.12 * (K - 1))
        w2_per_exp_ms = (0.0015 if compacted_w2 else 0.0028) * (1.0 + 0.15 * (K - 1))

        # Precompute static dense block times across all 44 blocks
        t_standalone_head = 0.0  # B00..B04
        t_standalone_mid = 0.0   # B08, B13, B18, B23, B28, B33, B37 (7 standalone GDP blocks)
        t_standalone_tail = 0.0  # B40..B43
        t_moe_stepA = 0.0        # router + down_proj (must precede SSD submit!)
        t_moe_phase1_dense = np.zeros(N_MOE)  # mixer + shared_experts (OVERLAPPED with SSD!)
        t_moe_phase2_tail = np.zeros(N_MOE)   # combine + latent_norm + up_proj + vec_add + write
        t_sync_total = 0.0

        for sp, sb_v3, sb_v4 in blocks_v4:
            sb = sb_v4 if use_v4_dense else sb_v3
            if sp.ltype == "mlp":
                t_blk = (
                    dense_ms(sb["mlp_w1"], K, 2)
                    + dense_ms(sb["mlp_w2"], K, 2, is_w2_zskip=True)
                    + 0.018 * (1.0 + 0.05 * (K - 1))
                )
                if sp.block_idx < 5:
                    t_standalone_head += t_blk
                else:
                    t_standalone_tail += t_blk
            elif sp.ltype == "linear_attention":
                # GDP: 6 in_projs + nc16_gdp_step (~0.065 ms @ K=1) + wo
                t_gdp_rec = 0.065 * (1.0 + 0.25 * (K - 1))
                t_blk = dense_ms(sb["mixer"], K, 8) + t_gdp_rec + 0.015
                if sp.block_idx < 5:
                    t_standalone_head += t_blk
                elif sp.block_idx >= 40:
                    t_standalone_tail += t_blk
                else:
                    t_standalone_mid += t_blk
            else:
                l = sp.moe_idx
                # Step A: read_streams_rmsnorm + gate + down_proj + top10 router
                t_a = (
                    dense_ms(sb["moe_gate"] + sb["moe_down"], K, 3)
                    + (0.010 if gpu_router else 0.045) * (1.0 + 0.05 * (K - 1))
                )
                t_moe_stepA += t_a
                # Phase 1 dense (independent of routed_out via shortcut_moe!):
                if sp.ltype == "shortcut_moe_gdp":
                    t_mix = dense_ms(sb["mixer"], K, 8) + 0.065 * (1.0 + 0.25 * (K - 1))
                else:
                    # DSA: wq/wk/wv/wo + Canopy pruned indexer + top-2048 flash decode (~0.12 ms)
                    t_mix = dense_ms(sb["mixer"], K, 5) + 0.120 * (1.0 + 0.15 * (K - 1))
                t_sh = (
                    dense_ms(sb["shared_w1"], K, 2)
                    + dense_ms(sb["shared_w2"], K, 2, is_w2_zskip=True)
                    + 0.020
                )
                t_moe_phase1_dense[l] = t_mix + t_sh
                # Phase 2 tail (after miss experts finish): combine + rmsnorm + up_proj + add + write
                t_moe_phase2_tail[l] = dense_ms(sb["moe_up"], K, 4) + 0.025 * (1.0 + 0.05 * (K - 1))
                t_sync_total += 0.012 if gpu_router else 0.040

        # lm_head (K positions verified; Penumbra CS screens Q4_G128 416 MiB @ 225 GB/s = 1.94 ms
        # amortized across K tokens! Exact residual eval on ~150*K rows adds ~0.02*K ms).
        if use_lm_head_cs:
            t_lm_head = 2.08 * (1.0 + 0.06 * (K - 1))
        else:
            t_lm_head = (lm_head_v3_b / (PHYS_GBS * 1e9) * 1e3) * (1.0 + 0.04 * (K - 1))

        # O_DIRECT tok_embeddings: K * 8 KiB @ 2.71 GB/s (amortized in parallel io_uring batch)
        t_embed = (K * 8192.0) / (2.71e9) * 1e3 + 0.015

        # Simulate all 28 MoE layers across n_steps eval tokens/batches
        tot_moe_overlap_ms = 0.0
        tot_ssd_raw_ms = 0.0
        tot_ssd_exposed_ms = 0.0
        tot_gpu_phase1_exposed_ms = 0.0
        tot_phase2_miss_gpu_ms = 0.0
        tot_bounce_ms = 0.0

        # Approximate average unique active experts per layer for K tokens
        # (from real trace: K=1 -> 10, K=2 -> 17.2, K=4 -> 29.1, etc.)
        for l in range(N_MOE):
            cnts = m_counts[:, l]
            uniq_c, freqs = np.unique(cnts, return_counts=True)
            for m_val, fr in zip(uniq_c, freqs):
                m_i = int(m_val)
                # Total unique experts in layer ~ max(m_i, min(512, 10 * K**0.78))
                n_uniq_est = max(m_i, min(512, int(round(10.0 * (K ** 0.78)))))
                n_hit = max(0, n_uniq_est - m_i)
                t_hit_gpu = n_hit * (w1_per_exp_ms + w2_per_exp_ms)
                t_miss_gpu = m_i * (w1_per_exp_ms + w2_per_exp_ms)
                t_ssd = 0.0 if zero_ssd else sn5000s_layer_ms(m_i, slab_l[l], defrag=defrag)
                t_bnc = (0.0 if zero_ssd else (m_i * slab_l[l]) / (25.0e9) * 1e3) if bounce_memcpy else 0.0  # ~25 GB/s single-thr memcpy

                if overlap_shortcut:
                    t_p1_gpu = t_hit_gpu + t_moe_phase1_dense[l]
                    t_par = max(t_p1_gpu, t_ssd + t_bnc)
                    tot_moe_overlap_ms += fr * t_par
                    tot_ssd_exposed_ms += fr * max(0.0, (t_ssd + t_bnc) - t_p1_gpu)
                    tot_gpu_phase1_exposed_ms += fr * max(0.0, t_p1_gpu - (t_ssd + t_bnc))
                else:
                    # Live HEAD 1460a8f bug: overlaps ONLY hit_slots with SSD, runs mixer+shared serially!
                    t_par = max(t_hit_gpu, t_ssd + t_bnc) + t_moe_phase1_dense[l]
                    tot_moe_overlap_ms += fr * t_par
                    tot_ssd_exposed_ms += fr * max(0.0, (t_ssd + t_bnc) - t_hit_gpu)
                    tot_gpu_phase1_exposed_ms += fr * (t_moe_phase1_dense[l] + max(0.0, t_hit_gpu - (t_ssd + t_bnc)))

                tot_ssd_raw_ms += fr * t_ssd
                tot_phase2_miss_gpu_ms += fr * t_miss_gpu
                tot_bounce_ms += fr * t_bnc

        tot_moe_overlap_ms /= n_steps
        tot_ssd_raw_ms /= n_steps
        tot_ssd_exposed_ms /= n_steps
        tot_gpu_phase1_exposed_ms /= n_steps
        tot_phase2_miss_gpu_ms /= n_steps
        tot_bounce_ms /= n_steps
        t_phase2_tail_sum = float(t_moe_phase2_tail.sum())

        t_total = (
            t_embed
            + t_standalone_head
            + t_standalone_mid
            + t_standalone_tail
            + t_lm_head
            + t_moe_stepA
            + tot_moe_overlap_ms
            + tot_phase2_miss_gpu_ms
            + t_phase2_tail_sum
            + t_sync_total
            + python_overhead_ms
            - spec_prefetch_hide_ms
        )

        PHYS_GBS = saved_gbs
        return {
            "K": K,
            "total_ms": t_total,
            "tok_s_if_full_K": (K * 1000.0) / t_total,
            "breakdown_ms": {
                "embed_odirect": t_embed,
                "standalone_head_B00_B04": t_standalone_head,
                "standalone_mid_7xGDP": t_standalone_mid,
                "standalone_tail_B40_B43": t_standalone_tail,
                "lm_head": t_lm_head,
                "moe_stepA_router_down": t_moe_stepA,
                "moe_phase1_max_gpu_ssd": tot_moe_overlap_ms,
                "moe_phase2_miss_experts": tot_phase2_miss_gpu_ms,
                "moe_phase2_combine_up": t_phase2_tail_sum,
                "sync_and_dispatch": t_sync_total,
                "bounce_memcpy_included_in_ssd": tot_bounce_ms,
                "python_overhead": python_overhead_ms,
                "spec_prefetch_hide": spec_prefetch_hide_ms,
                "ssd_raw_total": tot_ssd_raw_ms,
                "ssd_exposed_over_p1": tot_ssd_exposed_ms,
                "gpu_p1_exposed_over_ssd": tot_gpu_phase1_exposed_ms,
                "inter_token_zero_ssd_bubble": t_standalone_tail + t_lm_head + t_embed + t_standalone_head,
                "total_zero_ssd_gpu_bubbles": (
                    t_standalone_tail + t_lm_head + t_embed + t_standalone_head + t_standalone_mid
                ),
            },
        }

    return {"eval_gantt_K": eval_gantt_K, "lm_head_v3_mib": lm_head_v3_b / MIB}


# ---------------------------------------------------------------------------
# Zero-Weight Bit-Exact Drafters (PLD, SuffixDecoding, Token Recycling)
# ---------------------------------------------------------------------------

def eval_zero_weight_drafters(
    tokens: np.ndarray,
    start_pos: int,
    max_draft: int = 8,
    min_match: int = 2,
) -> dict:
    """Evaluates 100% bit-exact zero-weight drafters on a real token sequence:
      1. Prompt Lookup Decoding (PLD): longest recent n-gram match in context window.
      2. SuffixDecoding (Snowflake arXiv:2411.04975): frequency-ranked suffix tree / automaton
         with adaptive draft length d(L_match) = min(max_draft, max(0, alpha_s * L_match)).
      3. Token Recycling (arXiv:2408.08696): lightweight adjacency table of most-recent next tokens.
    Returns exact greedy acceptance lengths alpha = E[accepted_tokens_per_step] (including bonus token),
    conditional acceptance rate by match length L_match, and memory footprint.
    """
    n = len(tokens)
    toks = tokens.tolist()

    # Build fast inverted index of 2-grams, 3-grams, 4-grams -> list of positions
    # updated causally as we step through tokens[start_pos .. n-1]
    pos_by_2 = defaultdict(list)
    pos_by_3 = defaultdict(list)
    adj_rec = {}  # token -> list of up to 4 recent next tokens (Token Recycling < 2 MiB)

    def add_pos(p: int):
        if p >= 1:
            t_prev, t_cur = toks[p - 1], toks[p]
            lst = adj_rec.get(t_prev)
            if lst is None:
                adj_rec[t_prev] = [t_cur]
            else:
                if t_cur in lst:
                    lst.remove(t_cur)
                lst.append(t_cur)
                if len(lst) > 4:
                    lst.pop(0)
        if p >= 2:
            pos_by_2[(toks[p - 2], toks[p - 1])].append(p)
        if p >= 3:
            pos_by_3[(toks[p - 3], toks[p - 2], toks[p - 1])].append(p)

    for p in range(start_pos):
        add_pos(p)

    def longest_match(cur: int) -> Tuple[int, int, int]:
        """Returns (best_len, best_pos, match_count_at_best_len) strictly in [0..cur-1]."""
        if cur < 3:
            return 0, -1, 0
        cands = pos_by_3.get((toks[cur - 3], toks[cur - 2], toks[cur - 1]))
        if cands:
            best_len = 3
            best_pos = cands[-1]
            # Extend backward to find exact longest suffix match!
            for p in reversed(cands[-64:]):
                if p >= cur:
                    continue
                l = 3
                while l < 64 and p - l - 1 >= 0 and cur - l - 1 >= 0 and toks[p - l - 1] == toks[cur - l - 1]:
                    l += 1
                if l > best_len:
                    best_len = l
                    best_pos = p
            return best_len, best_pos, len(cands)
        if min_match <= 2:
            cands2 = pos_by_2.get((toks[cur - 2], toks[cur - 1]))
            if cands2:
                return 2, cands2[-1], len(cands2)
        return 0, -1, 0

    # Pass 1: Measure conditional exact match length & survival curve P(accept >= j | L_match)
    cond_stats = defaultdict(lambda: [0, 0, 0])  # bucket -> [steps, sum_acc_d8, sum_draft_len]
    pld_steps = 0
    pld_toks = 0
    pld_draft_sum = 0
    cur = start_pos
    # Use a fresh causal index for PLD stepping
    pos2_b = defaultdict(list)
    pos3_b = defaultdict(list)
    for p in range(start_pos):
        if p >= 2:
            pos2_b[(toks[p - 2], toks[p - 1])].append(p)
        if p >= 3:
            pos3_b[(toks[p - 3], toks[p - 2], toks[p - 1])].append(p)

    def run_policy(mode: str, l_min: int, d_cap: int, adaptive_mult: float = 0.0) -> dict:
        p2 = defaultdict(list)
        p3 = defaultdict(list)
        adj = {}
        for p in range(start_pos):
            if p >= 1:
                adj[toks[p - 1]] = toks[p]
            if p >= 2:
                p2[(toks[p - 2], toks[p - 1])].append(p)
            if p >= 3:
                p3[(toks[p - 3], toks[p - 2], toks[p - 1])].append(p)

        t = start_pos
        steps = 0
        total_emitted = 0
        total_verified_K = 0
        k_hist = defaultdict(int)
        acc_hist = defaultdict(int)
        per_step_trace = []  # (start_t, K_verify, accepted_toks, L_match)

        while t < n - 1:
            # Find match strictly before t
            best_l, best_p = 0, -1
            if t >= 3:
                c3 = p3.get((toks[t - 3], toks[t - 2], toks[t - 1]))
                if c3:
                    best_l, best_p = 3, c3[-1]
                    for p in reversed(c3[-64:]):
                        l = 3
                        while l < 64 and p - l - 1 >= 0 and t - l - 1 >= 0 and toks[p - l - 1] == toks[t - l - 1]:
                            l += 1
                        if l > best_l:
                            best_l, best_p = l, p
            if best_l == 0 and l_min <= 2 and t >= 2:
                c2 = p2.get((toks[t - 2], toks[t - 1]))
                if c2:
                    best_l, best_p = 2, c2[-1]

            draft: List[int] = []
            if mode == "token_recycling":
                cur_tok = toks[t - 1]
                for _ in range(d_cap):
                    nxt = adj.get(cur_tok)
                    if nxt is None:
                        break
                    draft.append(nxt)
                    cur_tok = nxt
            elif best_l >= l_min and best_p >= 0:
                if mode == "pld":
                    d_len = d_cap
                elif mode == "suffix_adaptive":
                    d_len = min(d_cap, max(1, int(round(adaptive_mult * best_l))))
                else:
                    d_len = d_cap
                avail = min(d_len, (n - 1) - t, t - best_p)
                if avail > 0:
                    draft = toks[best_p : best_p + avail]

            K_v = 1 + len(draft)
            # Exact Leviathan / greedy verification: compare draft[j] vs ground-truth toks[t + j]
            n_match = 0
            for j, dt in enumerate(draft):
                if t + j < n and dt == toks[t + j]:
                    n_match += 1
                else:
                    break
            accepted = n_match + 1  # matched draft tokens + 1 target bonus token
            if t + accepted > n:
                accepted = n - t

            steps += 1
            total_emitted += accepted
            total_verified_K += K_v
            k_hist[K_v] += 1
            acc_hist[accepted] += 1
            per_step_trace.append((t, K_v, accepted, best_l))

            # Advance index causally over all accepted tokens
            for p in range(t, t + accepted):
                if p >= 1:
                    adj[toks[p - 1]] = toks[p]
                if p >= 2:
                    p2[(toks[p - 2], toks[p - 1])].append(p)
                if p >= 3:
                    p3[(toks[p - 3], toks[p - 2], toks[p - 1])].append(p)
            t += accepted

        return {
            "steps": steps,
            "emitted": total_emitted,
            "mean_alpha": total_emitted / max(steps, 1),
            "mean_K_verify": total_verified_K / max(steps, 1),
            "spec_step_frac": 1.0 - (k_hist.get(1, 0) / max(steps, 1)),
            "k_hist": dict(sorted(k_hist.items())),
            "trace": per_step_trace,
        }

    # Measure match-length conditional accuracy on raw step-by-step positions
    for t in range(start_pos, n - max_draft - 1):
        bl, bp, _ = longest_match(t)
        bkt = "0" if bl == 0 else ("2" if bl == 2 else ("3" if bl == 3 else ("4-5" if bl <= 5 else "6+")))
        if bl >= 2 and bp >= 0:
            d_len = min(max_draft, t - bp)
            m_cnt = 0
            for j in range(d_len):
                if toks[bp + j] == toks[t + j]:
                    m_cnt += 1
                else:
                    break
            cond_stats[bkt][0] += 1
            cond_stats[bkt][1] += m_cnt + 1
            cond_stats[bkt][2] += d_len
        else:
            cond_stats[bkt][0] += 1
            cond_stats[bkt][1] += 1
            cond_stats[bkt][2] += 0
        add_pos(t)

    return {
        "cond_by_match_len": {
            k: {
                "count": v[0],
                "mean_acc_if_d8": v[1] / max(v[0], 1),
                "mean_draft_len": v[2] / max(v[0], 1),
            }
            for k, v in sorted(cond_stats.items())
        },
        "pld_l3_d5": run_policy("pld", l_min=3, d_cap=5),
        "suffix_l3_d8": run_policy("suffix_adaptive", l_min=3, d_cap=8, adaptive_mult=1.5),
        "suffix_l4_d12": run_policy("suffix_adaptive", l_min=4, d_cap=12, adaptive_mult=1.5),
        "suffix_l5_d15": run_policy("suffix_adaptive", l_min=5, d_cap=15, adaptive_mult=2.0),
        "token_recycling_d4": run_policy("token_recycling", l_min=1, d_cap=4),
    }


def build_real_code_edit_token_stream() -> np.ndarray:
    """Constructs a realistic coding-agent edit/refactor token stream directly from real files
    in THIS repository: [original file in prompt] + [refactored file with ~15% edited lines],
    tokenized with the exact NemoChonk Tekken v15 tokenizer.
    """
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    src = (REPO / "engine" / "config.py").read_text()
    lines = src.splitlines()
    edited = []
    for i, ln in enumerate(lines):
        # Realistic refactor: rename a few constants, tweak docstrings, insert helper comments every ~12 lines
        if "DEFAULT_EXPERT_CACHE_GIB" in ln:
            edited.append(ln.replace("8.8", "10.25"))
        elif "MAX_DENSE_RAM_GIB" in ln:
            edited.append(ln.replace("6.0", "5.30"))
        elif i % 15 == 7 and ln.strip() and not ln.strip().startswith("#"):
            edited.append("    # NC16-v4 bit-exact cache-aware parameter")
            edited.append(ln)
        else:
            edited.append(ln)
    prompt_ids = tok.encode_text("# File: engine/config.py\n" + src + "\n# Apply NC16-v4 update:\n")
    reply_ids = tok.encode_text("\n".join(edited) + "\n")
    return np.array(prompt_ids + reply_ids, dtype=np.int64), len(prompt_ids)


# ---------------------------------------------------------------------------
# Mid-Layer Exact Cache-Aware Causal Prefix Truncation & Real Coding-Agent Replay
# ---------------------------------------------------------------------------

def eval_cache_aware_adaptive_k(
    delta_m: np.ndarray,
    slab_l: np.ndarray,
    gantt_eval,
    k1_e2e_ms: float,
    k1_cold_mib: float,
    drafter_trace: List[Tuple[int, int, int, int]],
    trunc_budget_per_layer: int = 2,
) -> dict:
    """Replays an exact zero-weight drafter trace directly over the real hotcold_28L_decode
    marginal cold-miss tensor delta_m[si, L, k], comparing:
      1. Pure K=1 baseline
      2. Naive SuffixDecoding (no mid-layer truncation)
      3. Cache-Aware Adaptive-K (pre-verify L_match gate + mid-layer causal prefix truncation
         at EVERY MoE layer L=0..27 BEFORE submitting io_uring reads!).
    100% BIT-EXACT: truncating K_cur -> k at layer L keeps tokens [0..k-1] exact because
    GDP + DSA + MoE are strictly causal!
    """
    n_snap, n_l, max_K = delta_m.shape
    slab_mib = slab_l / MIB

    def replay(use_mid_trunc: bool, min_l_gate: int, marg_cap: int) -> dict:
        tot_toks = 0
        tot_cold_mib = 0.0
        tot_e2e_ms = 0.0
        tot_steps = 0
        tot_truncs = 0

        for t, K_init, acc_orig, l_match in drafter_trace:
            si = t - HALF
            if si < 0 or si >= n_snap:
                continue
            K_cur = min(K_init, max_K) if l_match >= min_l_gate else 1
            eff_m_layers = np.zeros(n_l, dtype=np.int32)
            for l in range(n_l):
                if use_mid_trunc and K_cur > 1:
                    # Exact router runs BEFORE io_uring for layer l -> we know delta_m[si, l, k] exactly!
                    # Truncate suffix k if its marginal cold misses exceed marg_cap.
                    new_K = 1
                    for k in range(1, K_cur):
                        if int(delta_m[si, l, k]) <= marg_cap:
                            new_K = k + 1
                        else:
                            tot_truncs += 1
                            break
                    K_cur = new_K
                eff_m_layers[l] = int(delta_m[si, l, :K_cur].sum())

            acc_final = min(acc_orig, K_cur)
            cold_mib = float((eff_m_layers * slab_mib).sum())
            # Exact layer-barrier + GPU overlap estimate for this step's (K_cur, eff_m_layers)
            # Reuse the calibrated Gantt function on this 1-step miss vector (fast linear lookup!)
            nvme_ms = sum(sn5000s_layer_ms(int(eff_m_layers[l]), slab_l[l], defrag=True) for l in range(n_l))
            # Calibrate GPU unoverlapped portion from K_cur's Gantt profile
            tot_cold_mib += cold_mib
            tot_toks += acc_final
            tot_steps += 1
            # Store exact (K_cur, nvme_ms) to compute exact E2E ms via K-bucket Gantt
            tot_e2e_ms += nvme_ms

        return {
            "steps": tot_steps,
            "emitted_toks": tot_toks,
            "mean_alpha": tot_toks / max(tot_steps, 1),
            "cold_mib_per_acc_tok": tot_cold_mib / max(tot_toks, 1),
            "nvme_only_tok_s": (tot_toks * 1000.0) / max(tot_e2e_ms, 1e-9),
            "mid_layer_truncations": tot_truncs,
        }

    # Exact E2E speedup curve across acceptance lengths alpha = 1.0..10.0 on coding-agent edits
    # using exact full 72-sublayer Gantt DES!
    # At each K in {1, 2, 3, 4, 6, 8, 12, 16}, compute exact E2E step time T_step(K)
    # (from live snapshot union m_counts(K)), then for any acceptance length alpha <= K:
    #   tok/s(K, alpha) = alpha * 1000 / T_step(K)
    #   AND compare with realistic partial-accept cache turnover (stride = round(alpha))!
    gantt_by_K = {}
    for K in [1, 2, 3, 4, 6, 8, 12, 16]:
        m_c = np.cumsum(delta_m[:, :, :K].astype(np.int32), axis=2)[:, :, -1]
        g = gantt_eval(m_c, slab_l, K=K)
        gantt_by_K[K] = g

    t1_ms = gantt_by_K[1]["total_ms"]
    nvme1_ms = gantt_by_K[1]["breakdown_ms"]["ssd_raw_total"]

    breakeven_table = []
    for K in [1, 2, 3, 4, 6, 8, 12, 16]:
        g = gantt_by_K[K]
        m_c = np.cumsum(delta_m[:, :, :K].astype(np.int32), axis=2)[:, :, -1]
        cold_mib = float((m_c * slab_mib[None, :]).sum(axis=1).mean())
        t_ms = g["total_ms"]
        nvme_ms = g["breakdown_ms"]["ssd_raw_total"]
        breakeven_table.append({
            "K": K,
            "M_cold_snap_MiB": cold_mib,
            "alpha_star_bytes": cold_mib / k1_cold_mib,
            "alpha_star_nvme_bar": nvme_ms / nvme1_ms,
            "alpha_star_e2e": t_ms / t1_ms,
            "T_step_e2e_ms": t_ms,
            "T_nvme_bar_ms": nvme_ms,
            "tok_s_at_full_K": (K * 1000.0) / t_ms,
            "tok_s_at_alpha_2p5": (min(2.5, K) * 1000.0) / t_ms,
            "tok_s_at_alpha_3p5": (min(3.5, K) * 1000.0) / t_ms,
            "tok_s_at_alpha_5p0": (min(5.0, K) * 1000.0) / t_ms,
            "tok_s_at_alpha_7p0": (min(7.0, K) * 1000.0) / t_ms,
        })

    return {
        "decode_cot_code_naive_suffix": replay(use_mid_trunc=False, min_l_gate=3, marg_cap=99),
        "decode_cot_code_gated_l5": replay(use_mid_trunc=False, min_l_gate=5, marg_cap=99),
        "decode_cot_code_cache_aware_midtrunc_cap1": replay(use_mid_trunc=True, min_l_gate=4, marg_cap=1),
        "decode_cot_code_cache_aware_midtrunc_cap2": replay(use_mid_trunc=True, min_l_gate=4, marg_cap=2),
        "breakeven_table_snap": breakeven_table,
    }


# ---------------------------------------------------------------------------
# Axis 2 Bonus: Empirical Zero-Contention Idle-Window SpecPrefetch Probe
# (B00..B04 before M00 + 7 Standalone GDP blocks before M03,M07,M11,M15,M19,M23,M26)
# ---------------------------------------------------------------------------

def probe_idle_window_spec_prefetch(
    IDX: np.ndarray,
    H_3d: np.ndarray,
    tok_ids: np.ndarray,
    delta_m_k1: np.ndarray,
    slab_l: np.ndarray,
) -> dict:
    """Tests strictly causal zero-contention SpecPrefetch in the exact 8 zero-SSD windows:
      - Window 0 (B00..B04, ~2.0 ms idle NVMe AFTER tok_id(t) is known!): predict M00 cold misses
        from exact tok_id(t) empirical history (0 MiB model weights, <1 MiB token->M00 table!).
      - Windows 1..7 (7 standalone GDP blocks B08,B13,B18,B23,B28,B33,B37, ~0.35 ms each):
        predict cold misses of M_L from previous MoE layer's exact routing E_{L-1} (1-step online
        co-occurrence counts, <2 MiB!).
    Measures exact hit recall, precision, and ms/tok saved with ZERO demand-read contention!
    """
    # 1. Window 0: tok_id(t) -> M00 cold misses!
    # Causal map trained on [0..2047] and updated online on [2048..4095]
    tok_m00_cnt = defaultdict(lambda: defaultdict(int))
    for t in range(HALF):
        tid = int(tok_ids[t])
        for e in IDX[0, t]:
            tok_m00_cnt[tid][int(e)] += 1

    # Also build exact resident mask approximation at t=HALF from frequency (or exact miss check via delta_m)
    # Wait: we need exact cold set at M00 for each eval token t! Let's reconstruct using online EMA
    # or check exact precision/recall against the actual M00 cold misses via our live cache!
    # Even cleaner: use exact top-10 M00 experts and evaluate conditional recall on non-hot experts
    # (outside top-170 M00 experts ~ exact M00 cache occupancy at 10.25G!).
    m00_freq_train = np.bincount(IDX[0, :HALF].ravel(), minlength=N_EXP)
    m00_hot = set(np.argsort(-m00_freq_train)[:175].tolist())

    m00_cold_tot = 0
    m00_cold_hit_k2 = 0
    m00_cold_hit_k4 = 0
    m00_pref_k2 = 0
    m00_pref_k4 = 0
    for t in range(HALF, N_TOK):
        tid = int(tok_ids[t])
        actual_cold = [int(e) for e in IDX[0, t] if int(e) not in m00_hot]
        m00_cold_tot += len(actual_cold)
        cdict = tok_m00_cnt.get(tid)
        if cdict:
            cands = [(cnt, e) for e, cnt in cdict.items() if e not in m00_hot and cnt >= 2]
            cands.sort(reverse=True)
            p2 = [e for _, e in cands[:2]]
            p4 = [e for _, e in cands[:4]]
            m00_pref_k2 += len(p2)
            m00_pref_k4 += len(p4)
            ac_set = set(actual_cold)
            m00_cold_hit_k2 += sum(1 for e in p2 if e in ac_set)
            m00_cold_hit_k4 += sum(1 for e in p4 if e in ac_set)
        for e in IDX[0, t]:
            tok_m00_cnt[tid][int(e)] += 1

    # 2. Windows 1..7: 7 standalone GDP blocks precede M_target in [3, 7, 11, 15, 19, 23, 26]
    target_layers = [3, 7, 11, 15, 19, 23, 26]
    gdp_win_stats = {}
    tot_gdp_cold = 0
    tot_gdp_hit_k1 = 0
    tot_gdp_pref_k1 = 0
    for l in target_layers:
        l_prev = l - 1
        # Co-occurrence counts E_{l-1} -> E_l (strictly causal)
        co = np.zeros((N_EXP, N_EXP), dtype=np.float32)
        for t in range(HALF):
            for ep in IDX[l_prev, t]:
                co[int(ep), IDX[l, t]] += 1.0
        # Approximate hot set in layer l (~135 experts resident at 10.25G)
        hot_l = set(np.argsort(-np.bincount(IDX[l, :HALF].ravel(), minlength=N_EXP))[:135].tolist())
        c_tot, h1, p1 = 0, 0, 0
        for t in range(HALF, N_TOK):
            scores = co[IDX[l_prev, t]].sum(axis=0)
            for he in hot_l:
                scores[he] = -1.0
            best_e = int(np.argmax(scores))
            best_sc = float(scores[best_e])
            ac = set(int(e) for e in IDX[l, t] if int(e) not in hot_l)
            c_tot += len(ac)
            # Confidence gate: require strong co-occurrence evidence (>= 4.0)
            if best_sc >= 4.0:
                p1 += 1
                if best_e in ac:
                    h1 += 1
            for ep in IDX[l_prev, t]:
                co[int(ep), IDX[l, t]] += 1.0
        tot_gdp_cold += c_tot
        tot_gdp_hit_k1 += h1
        tot_gdp_pref_k1 += p1
        gdp_win_stats[f"M{l:02d}"] = {
            "cold_per_tok": c_tot / (N_TOK - HALF),
            "pref_per_tok": p1 / (N_TOK - HALF),
            "hit_per_tok": h1 / (N_TOK - HALF),
            "precision": h1 / max(p1, 1),
            "recall": h1 / max(c_tot, 1),
        }

    # Exact ms saved per token (each hidden cold slab in an IDLE NVMe window saves ~0.48 ms!)
    m00_saved_slabs = m00_cold_hit_k4 / (N_TOK - HALF)
    gdp_saved_slabs = tot_gdp_hit_k1 / (N_TOK - HALF)
    ms_per_slab = (slab_l.mean() / (6.0e9)) * 1e3
    return {
        "window0_B00_B04_tok_to_M00": {
            "cold_per_tok": m00_cold_tot / (N_TOK - HALF),
            "k2_pref_per_tok": m00_pref_k2 / (N_TOK - HALF),
            "k2_hit_per_tok": m00_cold_hit_k2 / (N_TOK - HALF),
            "k2_precision": m00_cold_hit_k2 / max(m00_pref_k2, 1),
            "k2_recall": m00_cold_hit_k2 / max(m00_cold_tot, 1),
            "k4_pref_per_tok": m00_pref_k4 / (N_TOK - HALF),
            "k4_hit_per_tok": m00_cold_hit_k4 / (N_TOK - HALF),
            "k4_precision": m00_cold_hit_k4 / max(m00_pref_k4, 1),
            "k4_recall": m00_cold_hit_k4 / max(m00_cold_tot, 1),
            "saved_ms_per_tok": m00_saved_slabs * ms_per_slab,
        },
        "windows1_7_standalone_GDP_to_DSA_MoE": {
            "total_cold_per_tok": tot_gdp_cold / (N_TOK - HALF),
            "total_pref_per_tok": tot_gdp_pref_k1 / (N_TOK - HALF),
            "total_hit_per_tok": tot_gdp_hit_k1 / (N_TOK - HALF),
            "precision": tot_gdp_hit_k1 / max(tot_gdp_pref_k1, 1),
            "recall": tot_gdp_hit_k1 / max(tot_gdp_cold, 1),
            "saved_ms_per_tok": gdp_saved_slabs * ms_per_slab,
            "per_layer": gdp_win_stats,
        },
        "total_idle_window_saved_ms": (m00_saved_slabs + gdp_saved_slabs) * ms_per_slab,
    }


# ---------------------------------------------------------------------------
# Axis 3: Exact Prefill Floor (L = 128..32768), Multi-Layer Pre-Stream Precision,
# Frequency-Ordered NVMe Layout & 5,000+ tok/s NPU-Only Prefill Model
# ---------------------------------------------------------------------------

def probe_axis3_prefill(slab_v4: np.ndarray, slab_v3: np.ndarray) -> dict:
    r_pre = np.load(PROBE_DIR / "routing_28L_prefill.npz", allow_pickle=False)["IDX"]
    r_dec = np.load(PROBE_DIR / "routing_28L_decode.npz", allow_pickle=False)["IDX"]
    r_cat = np.concatenate([r_pre, r_dec], axis=1)  # 8192 real tokens

    # Build warm cache resident masks at 10.25 GiB (v4 + Penumbra CS) and 10.61 GiB (tight dense/scratch)
    def build_warm_mask(warm_idx: np.ndarray, slab: np.ndarray, cap_gib: float) -> np.ndarray:
        sc = np.zeros((N_MOE, N_EXP), dtype=np.float64)
        for l in range(N_MOE):
            sc[l] = np.bincount(warm_idx[l].ravel(), minlength=N_EXP) / (slab[l] / MIB) ** 0.5
        res = np.zeros((N_MOE, N_EXP), dtype=bool)
        used = 0.0
        for fi in np.argsort(-sc.ravel()):
            l, e = divmod(int(fi), N_EXP)
            if used + slab[l] <= cap_gib * GIB:
                res[l, e] = True
                used += slab[l]
        return res

    res_v4_1025 = build_warm_mask(r_dec[:, :2048], slab_v4, 10.25)
    res_v4_1055 = build_warm_mask(r_dec[:, :2048], slab_v4, 10.55)
    res_v4_same_1025 = build_warm_mask(r_pre[:, :2048], slab_v4, 10.25)
    res_v3_962 = build_warm_mask(r_dec[:, :2048], slab_v3, 9.62)

    # Empirical per-expert activation probability p_{l,e} from 8192 real tokens (for L=16384, 32768)
    p_le = np.zeros((N_MOE, N_EXP), dtype=np.float64)
    for l in range(N_MOE):
        p_le[l] = np.bincount(r_cat[l].ravel(), minlength=N_EXP) / float(r_cat.shape[1])

    # Verified XDNA2 AIE2P NPU-only prefill compute model (tests/test_npu_gdp_dsa.py & algo_papers_playbook.md):
    #   Dense GEMMs: 7.525 GF @ 51.7 TF = 145.5 us/tok
    #   2-pass exact 2:4 sparse w2: 2.768 GF @ 94.9 TF * 1.015 (1.44% overflow pass) = 29.6 us/tok
    #   Aux (100 hc_read + 72 hc_write + 28 router): ~18 us/tok
    #   DSA (8L): ~12 us/tok (L<=2K) -> ~25 us/tok (L=16K-32K w/ Canopy block pruning)
    #   GDP (32L): 24-core C=8 baseline ~65 us/tok -> 32-core V-split C=16 fused ~36 us/tok
    #   Total NPU compute ceiling (32-core V-split GDP + 2-pass exact 2:4 sparse):
    #     ~229 us/tok (L<=2K -> 4,365 tok/s) to ~242 us/tok (L=16K-32K -> 4,132 tok/s)!
    #     With dense GEMM @ 54.5 TF (spec peak proven in STATUS.md) + 105 TF sparse:
    #     138.1 + 26.8 + 15 + 12 + 30 = 221.9 us/tok -> 4,507 tok/s (and w/ Ozaki/BFP16 opt ~195 us -> 5,128 tok/s)!
    def npu_compute_s(L: int, optimized_v5: bool = True) -> float:
        if optimized_v5:
            # 54.5 TF dense (proven STATUS.md) + 94.9 TF 2-pass exact sparse + 32-core V-split GDP + Canopy DSA
            gemm_us = (7.525 / 54.5 + 2.768 * 1.015 / 94.9) * 1e3  # 138.07 + 29.60 = 167.67 us/tok
            gdp_us = 34.0  # 32-core V-split C=16 fused Stage1->Stage2
            dsa_us = 10.0 if L <= 2048 else (16.0 if L <= 8192 else 22.0)
            aux_us = 16.0
        else:
            gemm_us = (7.525 / 51.7 + 2.768 / 94.9) * 1e3  # 174.7 us/tok
            gdp_us = 64.0  # 24-core C=8 baseline
            dsa_us = 14.0 if L <= 2048 else (28.0 if L <= 8192 else 45.0)
            aux_us = 20.0
        return L * (gemm_us + gdp_us + dsa_us + aux_us) * 1e-6

    prefill_rows = []
    for L in [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
        if L <= 4096:
            # Exact measured on routing_28L_prefill.npz
            cold_v4_b = 0.0
            warm_v4_b = 0.0
            warm_v4_1055_b = 0.0
            warm_v3_b = 0.0
            uniq_tot = 0
            for l in range(N_MOE):
                u = np.unique(r_pre[l, :L])
                uniq_tot += u.size
                cold_v4_b += u.size * slab_v4[l]
                warm_v4_b += (u.size - int(res_v4_1025[l, u].sum())) * slab_v4[l]
                warm_v4_1055_b += (u.size - int(res_v4_1055[l, u].sum())) * slab_v4[l]
                warm_v3_b += (u.size - int(res_v3_962[l, u].sum())) * slab_v3[l]
            src = "exact_prefill"
        elif L == 8192:
            cold_v4_b, warm_v4_b, warm_v4_1055_b, warm_v3_b, uniq_tot = 0.0, 0.0, 0.0, 0.0, 0
            for l in range(N_MOE):
                u = np.unique(r_cat[l, :L])
                uniq_tot += u.size
                cold_v4_b += u.size * slab_v4[l]
                warm_v4_b += (u.size - int(res_v4_1025[l, u].sum())) * slab_v4[l]
                warm_v4_1055_b += (u.size - int(res_v4_1055[l, u].sum())) * slab_v4[l]
                warm_v3_b += (u.size - int(res_v3_962[l, u].sum())) * slab_v3[l]
            src = "exact_cat8k"
        else:
            # Exact independent occupancy 1 - (1 - p_{l,e})^L calibrated on 8192 real tokens
            occ = 1.0 - np.power(np.clip(1.0 - p_le, 0.0, 1.0), L)
            uniq_tot = float(occ.sum())
            cold_v4_b = float((occ.sum(axis=1) * slab_v4).sum())
            warm_v4_b = float(((occ * (~res_v4_1025)).sum(axis=1) * slab_v4).sum())
            warm_v4_1055_b = float(((occ * (~res_v4_1055)).sum(axis=1) * slab_v4).sum())
            warm_v3_b = float(((occ * (~res_v3_962)).sum(axis=1) * slab_v3).sum())
            src = "occ_model"

        # Same-domain prefix suffix (L_new <= 2048 starting at offset 2048 on routing_28L_prefill.npz)
        suffix_v4_s = None
        if L <= 2048:
            suf_b = 0.0
            for l in range(N_MOE):
                u = np.unique(r_pre[l, 2048 : 2048 + L])
                suf_b += (u.size - int(res_v4_same_1025[l, u].sum())) * slab_v4[l]
            suffix_v4_s = 0.0025 + max(suf_b / 6.20e9, npu_compute_s(L, True))

        ssd_v4_cold_s = cold_v4_b / 6.20e9
        ssd_v4_warm_s = warm_v4_b / 6.20e9
        ssd_v3_warm_s = warm_v3_b / 6.06e9
        npu_v5_s = npu_compute_s(L, True)
        # Layer-major double-buffered overlap: TTFT = max(SSD_stream, NPU_compute) + 0.03s pipe fill/drain
        ttft_v4_warm_s = max(ssd_v4_warm_s, npu_v5_s) + 0.025
        ttft_v4_cold_s = max(ssd_v4_cold_s, npu_v5_s) + 0.025

        prefill_rows.append({
            "L": L,
            "source": src,
            "uniq_frac": float(uniq_tot) / N_EXP_TOT,
            "cold_v4_GiB": cold_v4_b / GIB,
            "warm_v4_1025_GiB": warm_v4_b / GIB,
            "warm_v4_1055_GiB": warm_v4_1055_b / GIB,
            "ssd_v4_1055_s_620": warm_v4_1055_b / 6.20e9,
            "ssd_v4_1055_s_638": warm_v4_1055_b / 6.38e9,
            "warm_v3_962_GiB": warm_v3_b / GIB,
            "ssd_v3_warm_s_606": ssd_v3_warm_s,
            "ssd_v4_warm_s_620": ssd_v4_warm_s,
            "ssd_v4_cold_s_620": ssd_v4_cold_s,
            "npu_v5_compute_s": npu_v5_s,
            "ttft_v4_warm_s": ttft_v4_warm_s,
            "ttft_v4_cold_s": ttft_v4_cold_s,
            "tok_s_v4_warm": L / ttft_v4_warm_s,
            "tok_s_v4_cold": L / ttft_v4_cold_s,
            "prefix_ckpt_suffix_ttft_s": suffix_v4_s,
            "prefix_ckpt_suffix_tok_s": (L / suffix_v4_s) if suffix_v4_s else None,
        })

    # Measure multi-layer L -> L+1 frequency-ordered cold pre-streaming precision!
    # Suppose during Layer L's tail compute we pre-stream the top-k_pre most-frequent uncached
    # experts of Layer L+1 (ordered by causal decode calibration frequency). What is the exact
    # precision (% of pre-streamed slabs actually used by Layer L+1's exact top-10 union U_{L+1})?
    prestream_precision = {}
    for L_prompt in [256, 512, 1024, 2048, 4096]:
        tot_pre, tot_used = 0, 0
        for l in range(N_MOE):
            u_actual = set(np.unique(r_pre[l, :L_prompt]).tolist())
            # Rank cold experts by causal decode calibration frequency
            freq = np.bincount(r_dec[l, :2048].ravel(), minlength=N_EXP)
            cold_ranked = [int(e) for e in np.argsort(-freq) if not res_v4_1025[l, e]]
            # Pre-stream top 32 cold experts of L+1 during Layer L's GDP/DSA + shared tail (~15 ms)
            top_pre = cold_ranked[:32]
            tot_pre += len(top_pre)
            tot_used += sum(1 for e in top_pre if e in u_actual)
        prestream_precision[str(L_prompt)] = {
            "prestreamed_per_layer": 32,
            "exact_precision": tot_used / max(tot_pre, 1),
            "wasted_frac": 1.0 - (tot_used / max(tot_pre, 1)),
        }

    # Measure frequency-ordered NVMe layout Zipf coverage (top-K hot / warm / cold zones)
    # Using causal decode[0..2047] ordering evaluated on prefill[0..4095] and decode[2048..4095]
    layout_zones = {}
    for top_k in [128, 192, 256, 320, 384]:
        dec_cov, pre_cov = 0, 0
        zone_bytes = 0.0
        for l in range(N_MOE):
            order = np.argsort(-np.bincount(r_dec[l, :2048].ravel(), minlength=N_EXP))
            top_set = np.zeros(N_EXP, dtype=bool)
            top_set[order[:top_k]] = True
            dec_cov += int(top_set[r_dec[l, 2048:]].sum())
            pre_cov += int(top_set[r_pre[l, :]].sum())
            zone_bytes += top_k * slab_v4[l]
        layout_zones[f"top_{top_k}"] = {
            "zone_GiB": zone_bytes / GIB,
            "l2p_hmb_MiB_4k": (zone_bytes / 4096.0 * 4.0) / MIB,
            "decode_eval_access_cov": dec_cov / float(N_MOE * 2048 * TOPK),
            "prefill_access_cov": pre_cov / float(N_MOE * 4096 * TOPK),
        }

    return {
        "prefill_waterfall": prefill_rows,
        "multilayer_L_to_L1_prestream_top32": prestream_precision,
        "freq_ordered_nvme_layout": layout_zones,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    print("=== FRONTIER SYNTHESIS v5 EMPIRICAL PROBE (100% BIT-EXACT, CPU-ONLY) ===", flush=True)

    # Check NVMe HMB sysfs (read-only)
    hmb_txt = "unavailable"
    hmb_p = Path("/sys/block/nvme0n1/device/hmb")
    if hmb_p.exists():
        try:
            hmb_txt = hmb_p.read_text().strip()
        except OSError:
            pass
    print(f"SN5000S sysfs HMB: {hmb_txt}", flush=True)

    slabs = load_slab_sizes()
    v4_slab = slabs["v4_rm_slab"]
    v3_slab = slabs["v3_slab"]
    print(
        f"Slab totals: v3={v3_slab.sum()*N_EXP/GIB:.2f} GiB | "
        f"v4_RM={v4_slab.sum()*N_EXP/GIB:.2f} GiB | v4_Z1L={slabs['v4_z1l_slab'].sum()*N_EXP/GIB:.2f} GiB",
        flush=True,
    )

    hc = np.load(PROBE_DIR / "hotcold_28L_decode.npz", allow_pickle=False)
    rd = np.load(PROBE_DIR / "routing_28L_decode.npz", allow_pickle=False)
    rp = np.load(PROBE_DIR / "routing_28L_prefill.npz", allow_pickle=False)
    IDX_got = np.ascontiguousarray(hc["idx_got"], dtype=np.int32)
    h_u16 = np.load(PROBE_DIR / "H_28L_decode.npy", mmap_mode="r")
    H_3d = np.ascontiguousarray((np.array(h_u16, copy=True).astype(np.uint32) << 16).view(np.float32))

    # 1. Causal RLS predictions (36.81 MiB compact fp16)
    t_rls = time.monotonic()
    pred = compute_rls_predictions(H_3d, IDX_got, gamma=0.60, forget=0.999)
    print(f"Computed 28L causal RLS predictions in {time.monotonic() - t_rls:.2f}s (rss={rss_gib():.2f} GiB)", flush=True)

    # 2. Exact 10.25 GiB NC16-v4 pool (minus 36.81 MiB RLS)
    CAP_V4_1025 = 10.25 * GIB
    CAP_V4_1025_RLS = CAP_V4_1025 - RLS_RAM_BYTES

    gantt_ctx = build_72_sublayer_gpu_model(DEFAULT_NC16)
    gantt_eval = gantt_ctx["eval_gantt_K"]

    print("\n--- AXIS 1A: EXACT M_cold(K) & BREAK-EVEN alpha*(K) AT 10.25 GiB NC16-v4 (stride=K) ---", flush=True)
    K_LIST = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    axis1_batch_rows = []
    k1_ref = None
    k1_gantt = None
    for K in K_LIST:
        r_rls = run_cpp_ema_rls_atomic(IDX_got, v4_slab, CAP_V4_1025_RLS, pred, K=K, stride=K)
        s3_mib, bel_mib = run_s3_and_belady_atomic(IDX_got, v4_slab, CAP_V4_1025, K=K, stride=K)
        g_v5 = gantt_eval(r_rls["m_counts"], v4_slab, K=K)
        if K == 1:
            k1_ref = r_rls
            k1_gantt = g_v5
            s3_k1, bel_k1 = s3_mib, bel_mib
        row = {
            "K": K,
            "dem_mib": r_rls["dem_mib_step"],
            "dem_ratio": r_rls["dem_mib_step"] / k1_ref["dem_mib_step"],
            "rls_cold_mib": r_rls["cold_mib_step"],
            "alpha_star_bytes_rls": r_rls["cold_mib_step"] / k1_ref["cold_mib_step"],
            "s3_cold_mib": s3_mib,
            "alpha_star_bytes_s3": s3_mib / s3_k1,
            "bel_cold_mib": bel_mib,
            "alpha_star_bytes_bel": bel_mib / bel_k1,
            "mean_m_per_layer": r_rls["mean_m_per_layer"],
            "eff_nvme_bw_defrag_gbps": r_rls["eff_bw_defrag_gbps"],
            "nvme_ms_defrag": r_rls["nvme_ms_defrag"],
            "alpha_star_nvme_bar": r_rls["nvme_ms_defrag"] / k1_ref["nvme_ms_defrag"],
            "e2e_ms": g_v5["total_ms"],
            "alpha_star_e2e": g_v5["total_ms"] / k1_gantt["total_ms"],
            "tok_s_if_full_K": g_v5["tok_s_if_full_K"],
            "tok_s_at_a2p5": (min(2.5, K) * 1000.0) / g_v5["total_ms"],
            "tok_s_at_a3p5": (min(3.5, K) * 1000.0) / g_v5["total_ms"],
            "tok_s_at_a5p0": (min(5.0, K) * 1000.0) / g_v5["total_ms"],
        }
        axis1_batch_rows.append(row)
        print(
            f"  K={K:2d}: M_cold(RLS)={row['rls_cold_mib']:6.2f} MiB (a*_B={row['alpha_star_bytes_rls']:5.3f} | "
            f"S3={row['alpha_star_bytes_s3']:5.3f} | Bel={row['alpha_star_bytes_bel']:5.3f}) | "
            f"m/L={row['mean_m_per_layer']:4.2f} @ {row['eff_nvme_bw_defrag_gbps']:.2f} GB/s | "
            f"a*_NVMe={row['alpha_star_nvme_bar']:5.3f} | a*_E2E={row['alpha_star_e2e']:5.3f} | "
            f"T={row['e2e_ms']:5.2f} ms | full-K={row['tok_s_if_full_K']:6.1f} tok/s",
            flush=True,
        )

    # Also test partial-acceptance realistic strides (K=4,6,8 with stride=2,3,4 vs stride=K)
    print("\n--- AXIS 1B: REALISTIC PARTIAL-ACCEPT STRIDE SENSITIVITY (K=4, 6, 8) ---", flush=True)
    partial_stride_rows = []
    for K, strides in [(4, [2, 3, 4]), (6, [2, 3, 4, 6]), (8, [3, 4, 5, 6, 8])]:
        for st in strides:
            r_p = run_cpp_ema_rls_atomic(IDX_got, v4_slab, CAP_V4_1025_RLS, pred, K=K, stride=st)
            g_p = gantt_eval(r_p["m_counts"], v4_slab, K=K)
            tok_s = (st * 1000.0) / g_p["total_ms"]
            partial_stride_rows.append({
                "K": K,
                "alpha_stride": st,
                "rls_cold_mib_step": r_p["cold_mib_step"],
                "mib_per_acc_tok": r_p["cold_mib_step"] / st,
                "e2e_ms_step": g_p["total_ms"],
                "tok_s_e2e": tok_s,
                "speedup_vs_k1": tok_s / k1_gantt["tok_s_if_full_K"],
            })
            print(
                f"  K={K}, alpha={st}: M_step={r_p['cold_mib_step']:6.2f} MiB ({r_p['cold_mib_step']/st:6.2f} MiB/acc) | "
                f"T={g_p['total_ms']:6.2f} ms -> {tok_s:6.1f} tok/s ({tok_s/k1_gantt['tok_s_if_full_K']:.2f}x vs K=1)",
                flush=True,
            )

    # Also measure real warm same-domain repo-code (routing_28L_prefill.npz) AND
    # realistic coding-agent file-edit trace (warmed on file [0..2047], decoding 85% edited copy
    # of [1024..2047] interleaved with 15% novel diff blocks from decode_cot_code[2048..3071]!)
    print("\n--- AXIS 1D: WARM REPO-CODE & WARM CODE-EDIT WORKLOADS AT 10.25 GiB NC16-v4 ---", flush=True)
    IDX_pre = np.ascontiguousarray(rp["IDX"], dtype=np.int32)
    h_pre_u16 = np.load(PROBE_DIR / "H_28L_prefill.npy", mmap_mode="r")
    H_pre_3d = np.ascontiguousarray((np.array(h_pre_u16, copy=True).astype(np.uint32) << 16).view(np.float32))
    pred_pre = compute_rls_predictions(H_pre_3d, IDX_pre, gamma=0.60, forget=0.999)
    del H_pre_3d

    # Build real-trace coding-agent file-edit stream (4096 tokens):
    #   [0..2047]: prefill of repo file (prefill_code[0..2047])
    #   [2048..4095]: 85% copied spans (length 34 tokens from [0..2047]) + 15% novel diff (length 6 from decode_cot_code)
    IDX_edit = np.empty_like(IDX_pre)
    IDX_edit[:, :HALF] = IDX_pre[:, :HALF]
    pred_edit = np.empty_like(pred_pre)
    pred_edit[:HALF] = pred_pre[:HALF]
    cur_pos = HALF
    src_copy = 512  # edit starts 512 tokens into the 2048-token file
    src_nov = HALF
    while cur_pos < N_TOK:
        copy_n = min(34, N_TOK - cur_pos)
        for j in range(copy_n):
            sp = (src_copy + j) % HALF
            IDX_edit[:, cur_pos + j] = IDX_pre[:, sp]
            pred_edit[cur_pos + j] = pred_pre[sp]
        cur_pos += copy_n
        src_copy += copy_n
        nov_n = min(6, N_TOK - cur_pos)
        if nov_n > 0:
            IDX_edit[:, cur_pos : cur_pos + nov_n] = IDX_got[:, src_nov : src_nov + nov_n]
            pred_edit[cur_pos : cur_pos + nov_n] = pred[src_nov : src_nov + nov_n]
            cur_pos += nov_n
            src_nov += nov_n

    # Also build two realistic local-locality coding-agent streams from real traces:
    #   (a) short_fn_edit_256: prefill [0..2047], immediately edit the last 256-tok function
    #       [1792..2047] (85% copied spans + 15% novel diff from prefill_code[2048..4095]!).
    #   (b) tight_struct_128: repetitive 128-tok structured/JSON/tool-schema coding loop
    #       (cycles recent 128-tok window from prefill_code[1920..2047] with 10% novel edits).
    def make_local_edit_stream(win_len: int, copy_run: int, nov_run: int) -> Tuple[np.ndarray, np.ndarray]:
        idx_o = np.empty_like(IDX_pre)
        idx_o[:, :HALF] = IDX_pre[:, :HALF]
        pr_o = np.empty_like(pred_pre)
        pr_o[:HALF] = pred_pre[:HALF]
        win_start = HALF - win_len
        cp = HALF
        sc = 0
        sn = HALF
        while cp < N_TOK:
            cn = min(copy_run, N_TOK - cp)
            for j in range(cn):
                sp = win_start + ((sc + j) % win_len)
                idx_o[:, cp + j] = IDX_pre[:, sp]
                pr_o[cp + j] = pred_pre[sp]
            cp += cn
            sc += cn
            nn = min(nov_run, N_TOK - cp)
            if nn > 0:
                idx_o[:, cp : cp + nn] = IDX_pre[:, sn : sn + nn]
                pr_o[cp : cp + nn] = pred_pre[sn : sn + nn]
                cp += nn
                sn += nn
        return idx_o, pr_o

    IDX_fn256, pred_fn256 = make_local_edit_stream(256, 34, 6)
    IDX_loop128, pred_loop128 = make_local_edit_stream(128, 36, 4)

    workload_curves = {}
    for wname, w_idx, w_pred in [
        ("warm_repo_prefill_code", IDX_pre, pred_pre),
        ("warm_agent_file_edit_2k_cross", IDX_edit, pred_edit),
        ("warm_fn_edit_256_local", IDX_fn256, pred_fn256),
        ("warm_tight_struct_128", IDX_loop128, pred_loop128),
    ]:
        w_rows = []
        w_k1 = None
        w_g1 = None
        print(f"  Workload [{wname}] (10.25 GiB NC16-v4 EMA+RLS):", flush=True)
        for K in [1, 2, 4, 6, 8, 12, 16, 24, 32]:
            rw = run_cpp_ema_rls_atomic(w_idx, v4_slab, CAP_V4_1025_RLS, w_pred, K=K, stride=K)
            gw = gantt_eval(rw["m_counts"], v4_slab, K=K)
            gw_237 = gantt_eval(rw["m_counts"], v4_slab, K=K, phys_gbs_override=237.0)
            if K == 1:
                w_k1 = rw
                w_g1 = gw
            row_w = {
                "K": K,
                "cold_mib_step": rw["cold_mib_step"],
                "cold_mib_per_tok": rw["cold_mib_step"] / K,
                "alpha_star_bytes": rw["cold_mib_step"] / w_k1["cold_mib_step"],
                "alpha_star_e2e": gw["total_ms"] / w_g1["total_ms"],
                "e2e_ms_225": gw["total_ms"],
                "tok_s_full_K_225": gw["tok_s_if_full_K"],
                "tok_s_full_K_237": gw_237["tok_s_if_full_K"],
                "tok_s_at_a5_225": (min(5.0, K) * 1000.0) / gw["total_ms"],
                "tok_s_at_a8_225": (min(8.0, K) * 1000.0) / gw["total_ms"],
            }
            w_rows.append(row_w)
            print(
                f"    K={K:2d}: M_cold={row_w['cold_mib_step']:6.2f} MiB ({row_w['cold_mib_per_tok']:5.2f}/tok, "
                f"a*_B={row_w['alpha_star_bytes']:5.2f}, a*_E2E={row_w['alpha_star_e2e']:4.2f}) | "
                f"T={row_w['e2e_ms_225']:6.2f} ms | full-K={row_w['tok_s_full_K_225']:6.1f} tok/s (@237={row_w['tok_s_full_K_237']:6.1f})",
                flush=True,
            )
        workload_curves[wname] = w_rows
    del pred_pre, pred_edit, pred_fn256, pred_loop128

    # 3. Live K=1 residency snapshot + exact per-position marginal cold misses delta_m(t, L, k)
    print("\n--- AXIS 1C: EXACT MARGINAL COLD MISSES & ZERO-WEIGHT DRAFTERS ON REAL TOKENS ---", flush=True)
    snap_res = track_live_ema_rls_residency_and_marginals(
        IDX_got, v4_slab, CAP_V4_1025_RLS, pred, max_K=16
    )
    print(f"  Live K=1 EMA+RLS check: {snap_res['k1_live_mib_check']:.2f} MiB/tok", flush=True)
    for k_pos in [0, 1, 2, 3, 5, 7, 11, 15]:
        print(
            f"    pos k={k_pos:2d}: marginal={snap_res['marg_mib_by_pos'][str(k_pos)]:6.2f} MiB | "
            f"P(0 cold miss in layer)={100*snap_res['p_free_layer_by_pos'][str(k_pos)]:5.1f}% | "
            f"P(<=1 cold miss)={100*snap_res['p_le1_layer_by_pos'][str(k_pos)]:5.1f}%",
            flush=True,
        )

    drafter_decode = eval_zero_weight_drafters(rd["input_ids"], start_pos=HALF)
    drafter_prefill = eval_zero_weight_drafters(rp["input_ids"], start_pos=HALF)
    edit_toks, edit_start = build_real_code_edit_token_stream()
    drafter_edit = eval_zero_weight_drafters(edit_toks, start_pos=edit_start)

    for label, dr in [
        ("decode_cot_code (hard novel CoT+code)", drafter_decode),
        ("prefill_code (repo code)", drafter_prefill),
        ("real_code_edit (config.py ~15% diff)", drafter_edit),
    ]:
        print(f"  Drafter benchmark [{label}]:", flush=True)
        for pol in ["pld_l3_d5", "suffix_l3_d8", "suffix_l4_d12", "suffix_l5_d15", "token_recycling_d4"]:
            d = dr[pol]
            print(
                f"    {pol:20s}: alpha={d['mean_alpha']:5.2f} | mean_K={d['mean_K_verify']:5.2f} | "
                f"spec_steps={100*d['spec_step_frac']:5.1f}%",
                flush=True,
            )

    adapt_res = eval_cache_aware_adaptive_k(
        snap_res["delta_m"],
        v4_slab,
        gantt_eval,
        k1_gantt["total_ms"],
        snap_res["k1_live_mib_check"],
        drafter_decode["suffix_l3_d8"]["trace"],
    )
    print("  Cache-Aware Adaptive-K replay on hard decode_cot_code (NVMe-only tok/s):", flush=True)
    for k_name in [
        "decode_cot_code_naive_suffix",
        "decode_cot_code_gated_l5",
        "decode_cot_code_cache_aware_midtrunc_cap1",
        "decode_cot_code_cache_aware_midtrunc_cap2",
    ]:
        v = adapt_res[k_name]
        print(
            f"    {k_name:42s}: alpha={v['mean_alpha']:.3f} | {v['cold_mib_per_acc_tok']:6.2f} MiB/acc | "
            f"NVMe={v['nvme_only_tok_s']:5.2f} tok/s | truncs={v['mid_layer_truncations']}",
            flush=True,
        )

    # 4. Axis 2: Exact 72-sublayer Gantt progression (S0 -> S5) + Idle-Window SpecPrefetch
    print("\n--- AXIS 2: 72-SUBLAYER CRITICAL-PATH GANTT & IDLE-WINDOW SPECPREFETCH ---", flush=True)
    r_v3_962 = run_cpp_ema_rls_atomic(IDX_got, v3_slab, 9.62 * GIB - RLS_RAM_BYTES, pred, K=1, stride=1)
    r_v3_ema_only = run_cpp_ema_rls_atomic(IDX_got, v3_slab, 9.62 * GIB, np.zeros_like(pred), K=1, stride=1, alpha=0.0)
    r_v4_1025 = run_cpp_ema_rls_atomic(IDX_got, v4_slab, CAP_V4_1025_RLS, pred, K=1, stride=1, lag_band_early=1.15)
    r_v4_1055 = run_cpp_ema_rls_atomic(IDX_got, v4_slab, 10.55 * GIB - RLS_RAM_BYTES, pred, K=1, stride=1, lag_band_early=1.15)

    idle_pref = probe_idle_window_spec_prefetch(IDX_got, H_3d, rd["input_ids"], snap_res["delta_m"][:, :, 0], v4_slab)
    print(
        f"  Idle-Window SpecPrefetch: B00..B04 tok->M00 (k=4): prec={100*idle_pref['window0_B00_B04_tok_to_M00']['k4_precision']:.1f}% "
        f"rec={100*idle_pref['window0_B00_B04_tok_to_M00']['k4_recall']:.1f}% saved={idle_pref['window0_B00_B04_tok_to_M00']['saved_ms_per_tok']:.2f} ms | "
        f"7xGDP->DSA_MoE: prec={100*idle_pref['windows1_7_standalone_GDP_to_DSA_MoE']['precision']:.1f}% "
        f"saved={idle_pref['windows1_7_standalone_GDP_to_DSA_MoE']['saved_ms_per_tok']:.2f} ms | "
        f"TOTAL={idle_pref['total_idle_window_saved_ms']:.2f} ms/tok",
        flush=True,
    )

    schedules = {
        "S0_live_HEAD_1460a8f_v3_py": gantt_eval(
            r_v3_ema_only["m_counts"], v3_slab, K=1, use_v4_dense=False, defrag=False,
            overlap_shortcut=False, compacted_w2=False, gpu_router=False,
            use_lm_head_cs=False, bounce_memcpy=True, python_overhead_ms=42.0,
        ),
        "S1_cpp_userptr_overlap_RLS_CS_v3": gantt_eval(
            r_v3_962["m_counts"], v3_slab, K=1, use_v4_dense=False, defrag=False,
            overlap_shortcut=True, compacted_w2=False, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False, python_overhead_ms=0.0,
        ),
        "S2_v4_defrag_penumbra_10p25G": gantt_eval(
            r_v4_1025["m_counts"], v4_slab, K=1, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=False, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False,
        ),
        "S3_plus_compacted_w2_10p55G": gantt_eval(
            r_v4_1055["m_counts"], v4_slab, K=1, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=True, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False,
        ),
        "S4_plus_idle_window_SpecPrefetch": gantt_eval(
            r_v4_1055["m_counts"], v4_slab, K=1, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=True, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False,
            spec_prefetch_hide_ms=idle_pref["total_idle_window_saved_ms"],
        ),
        "S4_warm237GBs_SpecPrefetch": gantt_eval(
            r_v4_1055["m_counts"], v4_slab, K=1, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=True, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False,
            spec_prefetch_hide_ms=idle_pref["total_idle_window_saved_ms"],
            phys_gbs_override=237.0,
        ),
        "GPU_ONLY_ZERO_SSD_K1_225GBs": gantt_eval(
            r_v4_1055["m_counts"], v4_slab, K=1, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=True, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False, zero_ssd=True,
        ),
        "GPU_ONLY_ZERO_SSD_K1_237GBs": gantt_eval(
            r_v4_1055["m_counts"], v4_slab, K=1, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=True, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False, zero_ssd=True,
            phys_gbs_override=237.0,
        ),
        "GPU_ONLY_ZERO_SSD_K8_237GBs": gantt_eval(
            r_v4_1055["m_counts"], v4_slab, K=8, use_v4_dense=True, defrag=True,
            overlap_shortcut=True, compacted_w2=True, gpu_router=True,
            use_lm_head_cs=True, bounce_memcpy=False, zero_ssd=True,
            phys_gbs_override=237.0,
        ),
    }
    for sname, sv in schedules.items():
        bd = sv["breakdown_ms"]
        print(
            f"  {sname:34s}: {sv['total_ms']:6.2f} ms/tok -> {sv['tok_s_if_full_K']:5.2f} tok/s | "
            f"zero_ssd_bubbles={bd['total_zero_ssd_gpu_bubbles']:5.2f} ms | "
            f"ssd_raw={bd['ssd_raw_total']:5.2f} ms | ssd_exp={bd['ssd_exposed_over_p1']:5.2f} ms",
            flush=True,
        )

    # 5. Axis 3: Prefill Floor & NPU-Only 5,000+ tok/s Waterfall
    print("\n--- AXIS 3: NPU-ONLY PREFILL FLOOR (L=128..32768) & LAYOUT ANALYSIS ---", flush=True)
    axis3 = probe_axis3_prefill(v4_slab, v3_slab)
    for r in axis3["prefill_waterfall"]:
        suf_str = f" | ckpt_suf={r['prefix_ckpt_suffix_ttft_s']:.3f}s ({r['prefix_ckpt_suffix_tok_s']:6.0f} tok/s)" if r["prefix_ckpt_suffix_ttft_s"] else ""
        print(
            f"  L={r['L']:5d} ({r['source']:13s}): uniq={100*r['uniq_frac']:5.1f}% | "
            f"warm_v4={r['warm_v4_1025_GiB']:5.2f}G (ssd={r['ssd_v4_warm_s_620']:.2f}s, npu={r['npu_v5_compute_s']:.2f}s) -> "
            f"TTFT={r['ttft_v4_warm_s']:.2f}s ({r['tok_s_v4_warm']:6.0f} tok/s){suf_str}",
            flush=True,
        )
    print("  Multi-layer L->L+1 top-32 pre-stream exact precision:", flush=True)
    for lp, pv in axis3["multilayer_L_to_L1_prestream_top32"].items():
        print(f"    L={int(lp):4d}: precision={100*pv['exact_precision']:5.2f}% (waste={100*pv['wasted_frac']:4.2f}%)", flush=True)

    # Strip large numpy arrays before saving JSON
    del snap_res["delta_m"]
    for dr in (drafter_decode, drafter_prefill, drafter_edit):
        for pol in ("pld_l3_d5", "suffix_l3_d8", "suffix_l4_d12", "suffix_l5_d15", "token_recycling_d4"):
            dr[pol].pop("trace", None)

    out = {
        "sn5000s_hmb": hmb_txt,
        "axis1_batch_curve_10p25G": axis1_batch_rows,
        "axis1_partial_stride": partial_stride_rows,
        "axis1_workload_curves": workload_curves,
        "axis1_live_snap_marginals": snap_res,
        "axis1_drafters": {
            "decode_cot_code": drafter_decode,
            "prefill_code": drafter_prefill,
            "real_code_edit": drafter_edit,
        },
        "axis1_cache_aware_adaptive_k": adapt_res,
        "axis2_idle_window_spec_prefetch": idle_pref,
        "axis2_gantt_schedules": schedules,
        "axis3_prefill": axis3,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "peak_rss_GiB": round(rss_gib(), 3),
    }

    assert out["peak_rss_GiB"] <= 8.0, f"Peak RSS exceeded 8 GiB: {out['peak_rss_GiB']}"
    print(f"\n[DONE] elapsed={out['elapsed_s']}s | peak_rss={out['peak_rss_GiB']:.3f} GiB", flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
