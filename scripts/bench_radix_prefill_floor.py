#!/usr/bin/env python3
"""Live NC16-v5 RadixPrefixCache & Post-Prefix (B_delta) Prefill Floor Benchmark.

Runs strictly on CPU + NVMe O_DIRECT (0% GPU, HIP/ROCR disabled, <= 8 GiB RSS,
stray_procs=0) directly against `models/nemochonk-nano-95b-mxfp4-v5.nc16`
(read-only, never repacked or modified) and real 28-layer NemoChonk routing
traces (`routing_28L_prefill.npz` + `routing_28L_decode.npz` + `H_28L_*.npy`).

Experiments:
  1. RadixPrefixCache v2: lossless AVX-512 FP32/BF16 GDP compression, 64/128/256-tok
     multi-branch O_DIRECT SSD spill under 32/64 MiB hot RAM caps, Cost-Aware
     vs LRU eviction on branching agent workload, zero-copy fork & COW KV refcounts.
  2. LBA-Sorted Extent Coalescing + Gap-Merge + QD Sweep LIVE on NC16-v5 across
     B_delta = 16, 64, 128, 256, 1024, 4096 at 3,403 and 3,650 resident slots.
  3. Cross-Layer Speculative Cold-Union Lookahead LIVE on NC16-v5: Dual-EMA vs
     Hybrid (H-OPT M00..M05 + Cross-Layer CoAct + Dual-EMA + L+2).
  4. Co-Activation / Frequency Physical Re-Ordering Analysis (Read-Only Sim +
     LIVE SN5000S O_DIRECT Read-Order Microbench via real physical slab offsets).
  5. True 3-Stage Pipelined NVMe -> MT AVX-512 v5 Repack -> NPU (<= 128 MiB ring,
     0 decode evictions) LIVE on NC16-v5 vs #911 serial baseline.
"""

from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import ctypes
import glob
import json
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import process_hwm_gib, process_rss_gib
from engine.prefill_stream import MAX_STAGING_RING_BYTES, NpuPrefillStream
from engine.radix_prefix import (
    RADIX_COMPRESS_AUTO,
    RADIX_COMPRESS_BF16_PLANE,
    RADIX_COMPRESS_FP32_PLANE,
    RADIX_COMPRESS_NONE,
    RADIX_EVICT_COST_AWARE,
    RADIX_EVICT_LRU,
    DsaPageHandle,
    RadixPrefixCache,
    RadixPrefixConfig,
)
from engine.warm_prefill import (
    GDP_STATE_BF16_BYTES,
    GDP_STATE_ELEMENTS,
    GDP_STATE_FP32_BYTES,
    DualHorizonExpertPinner,
    Nc16WarmPrefillStatsC,
    WarmPrefillEngine,
    WarmPrefillStats,
    load_warm_prefill_lib,
)

V5_NC16_DEFAULT = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16")
PROBE_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
PREFILL_TRACE = PROBE_DIR / "routing_28L_prefill.npz"
DECODE_TRACE = PROBE_DIR / "routing_28L_decode.npz"
H_PREFILL_PATH = PROBE_DIR / "H_28L_prefill.npy"
H_DECODE_PATH = PROBE_DIR / "H_28L_decode.npy"
REPACK_SO = REPO_ROOT / "runtime" / "build" / "libnc16_npu_repack.so"


class Nc16RepackPipelineStatsC(ctypes.Structure):
    _fields_ = [
        ("active_experts", ctypes.c_uint64),
        ("resident_experts", ctypes.c_uint64),
        ("cold_experts", ctypes.c_uint64),
        ("skipped_experts", ctypes.c_uint64),
        ("coalesced_extents", ctypes.c_uint64),
        ("cold_bytes_read", ctypes.c_uint64),
        ("raw_io_bytes", ctypes.c_uint64),
        ("staging_ring_bytes", ctypes.c_uint64),
        ("slab_magic_verified", ctypes.c_uint64),
        ("io_errors", ctypes.c_uint64),
        ("decode_cache_evictions_delta", ctypes.c_uint64),
        ("wall_sec", ctypes.c_double),
        ("nvme_thread_sec", ctypes.c_double),
        ("repack_cpu_sum_sec", ctypes.c_double),
        ("consumer_sec", ctypes.c_double),
        ("effective_gbps", ctypes.c_double),
        ("raw_io_gbps", ctypes.c_double),
        ("effective_repack_ms_per_slab", ctypes.c_double),
    ]


def nvme_temps_c() -> List[float]:
    temps = []
    for p in sorted(glob.glob("/sys/class/nvme/nvme0/hwmon*/temp*_input")):
        try:
            temps.append(round(int(Path(p).read_text().strip()) / 1000.0, 1))
        except OSError:
            pass
    return temps


def wait_nvme_cool(max_temp_c: float = 46.0, max_wait_s: float = 15.0) -> List[float]:
    t0 = time.monotonic()
    while True:
        ts = nvme_temps_c()
        if not ts or max(ts) <= max_temp_c or (time.monotonic() - t0) >= max_wait_s:
            return ts
        time.sleep(1.0)


def read_v5_expert_toc(nc16_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Reads exact 4K-aligned [28, 512] file_offsets (u64) & slab_bytes (u32) from v5.nc16."""
    with open(nc16_path, "rb") as f:
        hdr = f.read(4096)
        magic = hdr[:8]
        assert magic == b"NC16\x00\x00\x00\x01", f"unexpected magic {magic!r}"
        version = struct.unpack_from("<I", hdr, 8)[0]
        exp_toc_off, exp_data_off, exp_data_bytes, exp_toc_cnt = struct.unpack_from(
            "<QQQI", hdr, 136
        )
        assert version == 5 and exp_toc_cnt == 28 * 512, (
            f"expected v5 with 14336 experts, got v{version} cnt={exp_toc_cnt}"
        )
        f.seek(exp_toc_off)
        raw = f.read(exp_toc_cnt * 64)

    offsets = np.zeros((28, 512), dtype=np.uint64)
    sizes = np.zeros((28, 512), dtype=np.uint32)
    for i in range(exp_toc_cnt):
        fo, sb, _pb, _lidx, moe_idx, exp_idx = struct.unpack_from("<QIIHHH", raw, i * 64)
        offsets[moe_idx, exp_idx] = fo
        sizes[moe_idx, exp_idx] = sb
    return offsets, sizes


def load_traces() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tr_pre = np.load(PREFILL_TRACE, allow_pickle=False)
    tr_dec = np.load(DECODE_TRACE, allow_pickle=False)
    idx_pre = np.ascontiguousarray(tr_pre["IDX"], dtype=np.int32)
    idx_dec = np.ascontiguousarray(tr_dec["IDX"], dtype=np.int32)
    tok_pre = np.ascontiguousarray(tr_pre["input_ids"], dtype=np.int32)
    tok_dec = np.ascontiguousarray(tr_dec["input_ids"], dtype=np.int32)
    return idx_pre, idx_dec, tok_pre, tok_dec


_RLS_CACHE: Dict[Tuple[str, int], np.ndarray] = {}


def compute_causal_rls(
    H_u16_path: Path, idx_all: np.ndarray, cutoff: int, gamma: float = 0.60, horizon: int = 16
) -> np.ndarray:
    key = (str(H_u16_path), int(cutoff))
    if key in _RLS_CACHE:
        return _RLS_CACHE[key]
    if not H_u16_path.is_file() or cutoff <= horizon + 32:
        return np.zeros((28, 512), dtype=np.float32)
    H_mmap = np.load(H_u16_path, mmap_mode="r")
    start = max(0, cutoff - 512)
    end_train = cutoff - horizon
    n_tr = end_train - start
    if n_tr < 32:
        return np.zeros((28, 512), dtype=np.float32)
    gammas = np.array([gamma ** (k + 1) for k in range(horizon)], dtype=np.float32)
    preds = np.zeros((28, 512), dtype=np.float32)
    lam = 10.0
    for l in range(28):
        H_slice = (H_mmap[l, start:cutoff, :].astype(np.uint32) << 16).view(np.float32)
        X = H_slice[:n_tr]
        x_q = H_slice[-1]
        Y = np.zeros((n_tr, 512), dtype=np.float32)
        for k in range(horizon):
            tok_idx = idx_all[l, start + 1 + k : start + 1 + k + n_tr, :]
            np.add.at(Y, (np.arange(n_tr)[:, None], tok_idx), gammas[k])
        Kmat = X @ X.T
        Kmat[np.diag_indices_from(Kmat)] += lam
        alpha = np.linalg.solve(Kmat, X @ x_q)
        preds[l] = alpha @ Y
    _RLS_CACHE[key] = preds
    return preds


def build_causal_pinner_and_mask(
    slabs_28l: np.ndarray,
    train_idx: np.ndarray,
    H_path: Optional[Path],
    cutoff: int,
    n_res_slots: int,
    extra_train_idx: Optional[np.ndarray] = None,
) -> Tuple[DualHorizonExpertPinner, np.ndarray, int]:
    pinner = DualHorizonExpertPinner(
        hl_fast=4.0, w_fast=1.0,
        hl_mid=24.0, w_mid=1.0,
        hl_slow=256.0, w_slow=0.5,
        rls_alpha=32.0, sz_beta=1.0,
        band0_mult=1.15, band1_mult=1.00, band2_mult=1.00,
        lookahead_conf_thresh=0.75,
    )
    pinner.set_slab_sizes(slabs_28l)
    if extra_train_idx is not None:
        pinner.observe_batch(extra_train_idx)
    pinner.observe_batch(train_idx[:, :cutoff, :])
    if H_path is not None:
        rls = compute_causal_rls(H_path, train_idx, cutoff=cutoff)
        pinner.set_rls_predictions(rls)
    mask, n_act, pinned_b = pinner.build_resident_mask(max_slots=n_res_slots)
    return pinner, mask, pinned_b


def load_repack_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(REPACK_SO))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    sz_p = ctypes.POINTER(ctypes.c_size_t)
    u8_pp = ctypes.POINTER(u8_p)

    lib.nc16_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.nc16_repack_open.restype = ctypes.c_void_p
    lib.nc16_repack_close.argtypes = [ctypes.c_void_p]
    lib.nc16_repack_close.restype = None
    lib.nc16_repack_last_error.argtypes = []
    lib.nc16_repack_last_error.restype = ctypes.c_char_p

    lib.nc16_repack_read_slabs_odirect_mt.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, u32_p,
        u8_pp, u8_pp, u64_p, u64_p, u64_p,
    ]
    lib.nc16_repack_read_slabs_odirect_mt.restype = ctypes.c_int

    lib.nc16_repack_slabs_batch_mt.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, u8_pp, sz_p, u8_pp, u8_pp,
    ]
    lib.nc16_repack_slabs_batch_mt.restype = ctypes.c_int

    lib.nc16_repack_pipeline_stream_prompt.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u8_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(Nc16RepackPipelineStatsC),
    ]
    lib.nc16_repack_pipeline_stream_prompt.restype = ctypes.c_int
    return lib


# =============================================================================
# Experiment 1: Re-Engineered RadixPrefixCache v2
# =============================================================================
def run_exp1_radix(tok_pre: np.ndarray) -> dict:
    print("\n" + "=" * 78)
    print("[EXP 1] RadixPrefixCache v2: Lossless GDP Codec, O_DIRECT Spill, Cost-Aware Eviction")
    print("=" * 78, flush=True)
    out: dict = {"compression": [], "ssd_spill": {}, "eviction_ab": {}}
    rng = np.random.default_rng(2026)

    # 1A: Lossless bit-exact GDP compression across realistic distributions
    H_real = np.load(H_PREFILL_PATH, mmap_mode="r")
    h_u16 = np.ascontiguousarray(H_real[:16, :2048, :].ravel())
    reps_bf16 = (GDP_STATE_ELEMENTS + h_u16.size - 1) // h_u16.size
    real_bf16 = np.tile(h_u16, reps_bf16)[:GDP_STATE_ELEMENTS].copy()
    real_bf16_as_f32 = (real_bf16.astype(np.uint32) << 16).view(np.float32)

    gauss_f32 = rng.standard_normal(GDP_STATE_ELEMENTS).astype(np.float32)
    sparse25_elem_f32 = gauss_f32.copy()
    sparse25_elem_f32[rng.random(GDP_STATE_ELEMENTS) < 0.25] = 0.0
    # Block/head-sparse FP32 GDP state (e.g., 25% zeroed heads/conv-pad regions)
    sparse25_blk_f32 = gauss_f32.copy().reshape(-1, 256)
    sparse25_blk_f32[::4, :] = 0.0
    sparse25_f32 = sparse25_blk_f32.ravel()
    noise_u8 = rng.integers(0, 256, size=GDP_STATE_FP32_BYTES, dtype=np.uint8)

    datasets = [
        ("gauss_fp32_full23b", gauss_f32.view(np.uint8), RADIX_COMPRESS_FP32_PLANE),
        ("gdp_fp32_25pct_elem0", sparse25_elem_f32.view(np.uint8), RADIX_COMPRESS_FP32_PLANE),
        ("gdp_fp32_25pct_blk0", sparse25_f32.view(np.uint8), RADIX_COMPRESS_FP32_PLANE),
        ("real_H28L_bf16_as_f32", real_bf16_as_f32.view(np.uint8), RADIX_COMPRESS_FP32_PLANE),
        ("real_H28L_bf16_native", real_bf16.view(np.uint8), RADIX_COMPRESS_BF16_PLANE),
        ("incompressible_noise", noise_u8, RADIX_COMPRESS_FP32_PLANE),
    ]
    for name, raw_u8, cmode in datasets:
        cfg = RadixPrefixConfig(
            chunk_tokens=64,
            max_ram_bytes=64 * 1024 * 1024,
            compression_mode=cmode,
            eviction_policy=RADIX_EVICT_COST_AWARE,
        )
        with RadixPrefixCache(cfg) as rc:
            t0 = time.monotonic()
            nid = rc.insert_checkpoint(tok_pre[:512], raw_u8)
            ins_ms = (time.monotonic() - t0) * 1e3
            m = rc.match_longest_prefix(tok_pre[:512])
            assert m.found and m.node_id == nid
            # Average 3 restores for stable latency
            rest_times = []
            for _ in range(3):
                tr0 = time.monotonic()
                got, _ = rc.restore_checkpoint(m)
                rest_times.append((time.monotonic() - tr0) * 1e3)
                assert np.array_equal(got, raw_u8), f"memcmp mismatch on {name}!"
            ext = rc.stats_ext()
            st = rc.stats()
            assert st.crc_errors == 0
            raw_mib = raw_u8.nbytes / 1048576.0
            stored_mib = ext["stored_gdp_bytes_resident"] / 1048576.0
            ratio = raw_mib / stored_mib if stored_mib > 0 else 1.0
            rec = {
                "name": name,
                "raw_mib": round(raw_mib, 3),
                "stored_mib": round(stored_mib, 3),
                "ratio": round(ratio, 3),
                "insert_ms": round(ins_ms, 2),
                "compress_ms": round(ext["compress_ms_total"], 2),
                "restore_avg_ms": round(float(np.mean(rest_times)), 2),
                "decompress_avg_ms": round(ext["decompress_ms_total"] / 3.0, 2),
                "memcmp_ok": True,
            }
            out["compression"].append(rec)
            print(
                f"  codec {name:22s}: {raw_mib:5.2f} -> {stored_mib:5.2f} MiB ({ratio:5.3f}x) | "
                f"comp={rec['compress_ms']:5.2f} ms, restore={rec['restore_avg_ms']:5.2f} ms | memcmp=0",
                flush=True,
            )

    # 1B: 64-tok multi-branch O_DIRECT SSD spill under 32 MiB and 64 MiB hot RAM caps
    # Test BOTH 30.19 MiB FP32 (sparse25) and 15.09 MiB BF16 native payloads!
    for tag, payload_u8, cmode, cap_mib in [
        ("fp32_cap64", sparse25_f32.view(np.uint8), RADIX_COMPRESS_FP32_PLANE, 64),
        ("fp32_cap32", sparse25_f32.view(np.uint8), RADIX_COMPRESS_FP32_PLANE, 32),
        ("bf16_cap32", real_bf16.view(np.uint8), RADIX_COMPRESS_BF16_PLANE, 32),
    ]:
        with tempfile.TemporaryDirectory(prefix="nc16_bench_spill_") as td:
            spill_file = Path(td) / "radix_spill.bin"
            cfg = RadixPrefixConfig(
                chunk_tokens=64,
                max_ram_bytes=cap_mib * 1024 * 1024,
                compression_mode=cmode,
                eviction_policy=RADIX_EVICT_COST_AWARE,
                spill_path=str(spill_file),
                max_spill_bytes=512 * 1024 * 1024,
                spill_use_o_direct=True,
                promote_on_spill_restore=False,
            )
            with RadixPrefixCache(cfg) as rc:
                # Shared 512-tok system prefix (pinned + high reuse)
                sys_toks = tok_pre[:512].copy()
                h_sys = [DsaPageHandle(l, p, (l * 8 + p) * 32768, 64, 1) for l in range(8) for p in range(8)]
                sys_nid = rc.insert_checkpoint(sys_toks, payload_u8, h_sys)
                rc.pin_checkpoint(sys_nid, True)
                # Touch sys prefix 5x to reflect multi-turn reuse
                for _ in range(5):
                    m0 = rc.match_longest_prefix(sys_toks)
                    assert m0.found

                # Insert 10 divergent branches at 64/128/256-tok boundaries (forcing spills!)
                branches = []
                for b in range(10):
                    btoks = np.concatenate([
                        sys_toks,
                        np.arange(100000 + b * 256, 100000 + b * 256 + (64 if b % 3 == 0 else (128 if b % 3 == 1 else 256)), dtype=np.int32),
                    ])
                    # Make unique 4-byte marker per branch so memcmp proves exact branch!
                    bpay = payload_u8.copy()
                    bpay[0] = (b * 37 + 11) & 0xFF
                    bpay[-1] = (b * 53 + 7) & 0xFF
                    bh = h_sys + [DsaPageHandle(l, 8 + b, (1000 + b * 8 + l) * 32768, 64, 1) for l in range(8)]
                    nid = rc.insert_checkpoint(btoks, bpay, bh)
                    branches.append((btoks, bpay, nid))

                # Also split an existing edge (insert a 576-tok mid-prefix inside a 768-tok branch)
                mid_toks = branches[2][0][:576].copy()
                mid_pay = payload_u8.copy()
                mid_pay[0] = 0xAA
                rc.insert_checkpoint(mid_toks, mid_pay, h_sys)

                # Verify RAM restore of pinned sys prefix + SSD restore of spilled branches
                tr0 = time.monotonic()
                msys = rc.match_longest_prefix(sys_toks)
                gsys, _ = rc.restore_checkpoint(msys)
                ram_rest_ms = (time.monotonic() - tr0) * 1e3
                assert np.array_equal(gsys, payload_u8)

                ssd_times = []
                ext_before = rc.stats_ext()
                for btoks, bpay, _ in branches:
                    t0 = time.monotonic()
                    mb = rc.match_longest_prefix(btoks)
                    assert mb.found and mb.matched_tokens == len(btoks)
                    e0 = rc.stats_ext()["ssd_restores"]
                    gb, _ = rc.restore_checkpoint(mb)
                    dt_ms = (time.monotonic() - t0) * 1e3
                    assert np.array_equal(gb, bpay), f"spill restore mismatch on {tag}"
                    if rc.stats_ext()["ssd_restores"] > e0:
                        ssd_times.append(dt_ms)

                st = rc.stats()
                ext = rc.stats_ext()
                assert st.resident_bytes <= cap_mib * 1024 * 1024
                assert st.crc_errors == 0
                assert rc.get_kv_refcount(0, 0) >= 2  # shared across branches!

                out["ssd_spill"][tag] = {
                    "cap_mib": cap_mib,
                    "peak_ram_mib": round(st.peak_resident_mib, 3),
                    "resident_ram_mib": round(st.resident_mib, 3),
                    "spills_to_ssd": ext["spills_to_ssd"],
                    "spilled_checkpoints": ext["spilled_checkpoints"],
                    "ssd_bytes_mib": round(ext["ssd_bytes_used"] / 1048576.0, 2),
                    "edge_splits": ext["edge_splits"],
                    "ram_restore_ms": round(ram_rest_ms, 2),
                    "ssd_restore_avg_ms": round(float(np.mean(ssd_times)), 2) if ssd_times else 0.0,
                    "ssd_read_avg_ms": round(ext["spill_read_ms_total"] / max(1, ext["ssd_restores"]), 2),
                    "ssd_restores": ext["ssd_restores"],
                    "live_kv_pages": rc.live_kv_pages(),
                    "crc_errors": st.crc_errors,
                }
                print(
                    f"  spill {tag:11s} (cap={cap_mib:2d} MiB): peak={st.peak_resident_mib:5.2f} MiB | "
                    f"spills={ext['spills_to_ssd']:2d}, splits={ext['edge_splits']} | "
                    f"ram_rest={ram_rest_ms:4.2f} ms, ssd_rest={out['ssd_spill'][tag]['ssd_restore_avg_ms']:5.2f} ms "
                    f"(io={out['ssd_spill'][tag]['ssd_read_avg_ms']:4.2f} ms) | crc=0 memcmp=0",
                    flush=True,
                )

    # 1C: Cost-Aware Utility Eviction vs Naive LRU on multi-turn agent workload (48 MiB cap, no spill)
    # 1 shared 2048-tok system+repo prefix + 12 ephemeral 256-tok tool/sub-agent turns interleaved
    sys2k = tok_pre[:2048].copy()
    pay_2k = sparse25_f32.view(np.uint8)  # ~19.8 MiB compressed -> 2 slots fit in 48 MiB!
    for pname, policy in [("lru", RADIX_EVICT_LRU), ("cost_aware", RADIX_EVICT_COST_AWARE)]:
        cfg = RadixPrefixConfig(
            chunk_tokens=64,
            max_ram_bytes=48 * 1024 * 1024,
            compression_mode=RADIX_COMPRESS_FP32_PLANE,
            eviction_policy=policy,
        )
        with RadixPrefixCache(cfg) as rc:
            rc.insert_checkpoint(sys2k, pay_2k)
            # Reuse sys2k twice early to establish its reuse value
            for _ in range(2):
                assert rc.match_longest_prefix(sys2k).found
            hits_on_sys = 0
            tokens_saved = 0
            for t in range(12):
                # Each agent turn has 2 ephemeral tool-output branches before next turn queries sys2k
                for sub in range(2):
                    ephem = np.arange(500000 + (t * 2 + sub) * 512, 500000 + (t * 2 + sub) * 512 + 256, dtype=np.int32)
                    rc.insert_checkpoint(ephem, pay_2k)
                q = np.concatenate([sys2k, np.arange(900000 + t * 64, 900000 + t * 64 + 64, dtype=np.int32)])
                m = rc.match_longest_prefix(q)
                if m.found and m.matched_tokens == 2048:
                    hits_on_sys += 1
                    tokens_saved += 2048
            out["eviction_ab"][pname] = {
                "sys2k_hits_of_12": hits_on_sys,
                "tokens_saved": tokens_saved,
                "evictions": rc.stats().evictions,
            }
            print(
                f"  evict {pname:10s} (48 MiB RAM cap): sys2k_hits={hits_on_sys:2d}/12, "
                f"tokens_saved={tokens_saved:5d}, evictions={rc.stats().evictions}",
                flush=True,
            )
    return out


# =============================================================================
# Experiment 2: Coalescing + Gap-Merge + QD Sweep LIVE on NC16-v5
# =============================================================================
def run_exp2_coalesce_live(
    nc16_path: Path,
    slabs_28l: np.ndarray,
    idx_pre: np.ndarray,
    idx_dec: np.ndarray,
) -> dict:
    print("\n" + "=" * 78)
    print("[EXP 2] Live NC16-v5 Coalescing + Gap-Merge + QD Sweep (B_delta=16..4096)")
    print("=" * 78, flush=True)
    lib = load_warm_prefill_lib()
    out: dict = {"qd_gap_ab": [], "b_delta_sweep": [], "nvme_temp_start_c": nvme_temps_c()}

    def run_v2_zb(
        ids_3d: np.ndarray,
        rmask: np.ndarray,
        qd: int,
        max_ext_mib: int,
        max_gap_mib: float,
        coalesce: bool,
    ) -> Tuple[WarmPrefillStats, int, int, int]:
        h = lib.nc16_warm_engine_open_nc16_v2(
            str(nc16_path).encode("utf-8"),
            ctypes.c_uint32(qd),
            ctypes.c_uint32(36),
            ctypes.c_uint64(MAX_STAGING_RING_BYTES),
            ctypes.c_uint32(16),
            ctypes.c_double(0.75),
            ctypes.c_uint64(int(max_ext_mib * 1048576)),
            ctypes.c_uint64(int(max_gap_mib * 1048576)),
            ctypes.c_uint32(1),
            ctypes.c_int32(1 if coalesce else 0),
            ctypes.c_int32(1),
            ctypes.c_int32(1),  # O_DIRECT
            ctypes.c_int32(1),  # verify_slab_magic
        )
        assert h, "nc16_warm_engine_open_nc16_v2 failed"
        try:
            ids = np.ascontiguousarray(ids_3d, dtype=np.int32)
            rm = np.ascontiguousarray(rmask, dtype=np.uint8)
            L, B, K = ids.shape
            sc = Nc16WarmPrefillStatsC()
            ce = ctypes.c_uint64(0)
            gb = ctypes.c_uint64(0)
            rio = ctypes.c_uint64(0)
            rc = int(
                lib.nc16_warm_engine_stream_zero_bubble_ext(
                    h,
                    ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_uint32(L),
                    ctypes.c_uint32(B),
                    ctypes.c_uint32(K),
                    rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(sc),
                    ctypes.byref(ce),
                    ctypes.byref(gb),
                    ctypes.byref(rio),
                )
            )
            assert rc == 0, f"stream_zero_bubble_ext failed rc={rc}"
            ws = WarmPrefillStats.from_c(sc)
            assert ws.io_errors == 0 and ws.slab_magic_verified == ws.cold_experts
            assert ws.decode_cache_evictions_delta == 0
            return ws, int(ce.value), int(gb.value), int(rio.value)
        finally:
            lib.nc16_warm_engine_close(h)

    # Pre-build strictly causal masks for B_delta = 16, 64, 128, 256, 1024, 4096
    masks_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for n_res in (3403, 3650):
        for bd in (16, 64, 128, 256, 1024):
            cutoff = 4096 - bd
            p, m, _ = build_causal_pinner_and_mask(slabs_28l, idx_pre, H_PREFILL_PATH, cutoff, n_res)
            p.close()
            masks_cache[(n_res, bd)] = m
        # B_full = 4096: strictly causal warmup on decode_cot_code (zero leakage from prefill_code!)
        p4k, m4k, _ = build_causal_pinner_and_mask(slabs_28l, idx_dec, H_DECODE_PATH, 4096, n_res)
        p4k.close()
        masks_cache[(n_res, 4096)] = m4k

    # 2A: Targeted QD / Coalescing / Gap-Bridge A/B at N=3,650 on B_delta = 64 & 256
    print("  --- [2A] QD & Gap-Bridging A/B on live NC16-v5 (N=3,650) ---", flush=True)
    with NpuPrefillStream.open_nc16(
        nc16_path, queue_depth=16, staging_slots=36, max_staging_bytes=MAX_STAGING_RING_BYTES,
        use_o_direct=True, verify_slab_magic=True,
    ) as stream_883:
        for bd in (64, 256):
            delta = idx_pre[:, 4096 - bd : 4096, :]
            rm = masks_cache[(3650, bd)]
            # #883 per-layer drain baseline
            st883 = stream_883.bench_cold_prompt(delta, rm)
            assert st883.io_errors == 0 and st883.slab_magic_verified == st883.cold_experts
            rec_883 = {
                "b_delta": bd, "config": "883_per_layer_QD16",
                "cold_experts": st883.cold_experts,
                "cold_gib": round(st883.cold_bytes_read / 1024**3, 4),
                "extents": st883.cold_experts, "gap_mib": 0.0,
                "wall_sec": round(st883.wall_sec, 4),
                "eff_gbps": round(st883.cold_gbps, 3),
                "raw_gbps": round(st883.cold_gbps, 3),
                "submit_wait": st883.wait_cqe_calls,
            }
            out["qd_gap_ab"].append(rec_883)
            print(
                f"    B={bd:3d} | {'883_per_layer_QD16':24s} | ext={rec_883['extents']:5d} | "
                f"cold={rec_883['cold_gib']:5.3f} GiB | wall={rec_883['wall_sec']:5.3f}s | "
                f"eff={rec_883['eff_gbps']:5.2f} GB/s | sw={rec_883['submit_wait']}",
                flush=True,
            )

            configs = [
                ("uncoal_ZB_QD16", 16, 8, 0.0, False),
                ("coal_ZB_QD16_8M_g0", 16, 8, 0.0, True),
                ("coal_ZB_QD32_8M_g0", 32, 8, 0.0, True),
                ("coal_ZB_QD64_8M_g0", 64, 8, 0.0, True),
                ("coal_ZB_QD32_16M_g0", 32, 16, 0.0, True),
                ("gap1_ZB_QD32_16M_g3M", 32, 16, 3.0, True),
            ]
            for cname, qd, mex, mgap, coal in configs:
                ws, cext, gbytes, riob = run_v2_zb(delta, rm, qd, mex, mgap, coal)
                raw_gbps = (riob / 1e9) / ws.wall_sec if ws.wall_sec > 0 else 0.0
                rec = {
                    "b_delta": bd, "config": cname,
                    "cold_experts": ws.cold_experts,
                    "cold_gib": round(ws.cold_bytes_read / 1024**3, 4),
                    "extents": cext,
                    "slabs_per_ext": round(ws.cold_experts / max(1, cext), 2),
                    "gap_mib": round(gbytes / 1048576.0, 1),
                    "io_amp_pct": round(100.0 * gbytes / max(1, ws.cold_bytes_read), 2),
                    "wall_sec": round(ws.wall_sec, 4),
                    "eff_gbps": round(ws.effective_gbps, 3),
                    "raw_gbps": round(raw_gbps, 3),
                    "submit_wait": ws.submit_and_wait_calls,
                }
                out["qd_gap_ab"].append(rec)
                print(
                    f"    B={bd:3d} | {cname:24s} | ext={cext:5d} ({rec['slabs_per_ext']:4.2f}/e) | "
                    f"gap=+{rec['io_amp_pct']:5.1f}% | wall={rec['wall_sec']:5.3f}s | "
                    f"eff={rec['eff_gbps']:5.2f} GB/s (raw={raw_gbps:5.2f}) | sw={ws.submit_and_wait_calls}",
                    flush=True,
                )

    wait_nvme_cool(45.0, 12.0)

    # 2B: Full B_delta = 16, 64, 128, 256, 1024, 4096 sweep at 3,403 and 3,650 slots (best QD=32, 8M, gap=0 vs #883!)
    print("  --- [2B] Full Live NC16-v5 B_delta Sweep (3,403 & 3,650 slots, Coalesced QD=32 vs #883) ---", flush=True)
    with NpuPrefillStream.open_nc16(
        nc16_path, queue_depth=16, staging_slots=36, max_staging_bytes=MAX_STAGING_RING_BYTES,
        use_o_direct=True, verify_slab_magic=True,
    ) as stream_883:
        for n_res in (3403, 3650):
            for bd in (16, 64, 128, 256, 1024, 4096):
                delta = idx_pre if bd == 4096 else idx_pre[:, 4096 - bd : 4096, :]
                rm = masks_cache[(n_res, bd)]
                ws, cext, gbytes, riob = run_v2_zb(delta, rm, 32, 8, 0.0, True)
                # Also measure #883 per-layer drain for 3650 slots on all B_delta
                base_wall = None
                base_gbps = None
                if n_res == 3650:
                    st883 = stream_883.bench_cold_prompt(delta, rm)
                    base_wall = round(st883.wall_sec, 4)
                    base_gbps = round(st883.cold_gbps, 3)
                rec = {
                    "resident_slots": n_res,
                    "b_delta": bd,
                    "active_experts": ws.active_experts,
                    "resident_experts": ws.resident_experts,
                    "cold_experts": ws.cold_experts,
                    "union_hit_pct": round(100.0 * ws.union_hit_rate, 2),
                    "touch_hit_pct": round(100.0 * ws.token_touch_hit_rate, 2),
                    "cold_gib": round(ws.cold_bytes_read / 1024**3, 4),
                    "extents": cext,
                    "sqe_reduction_x": round(ws.cold_experts / max(1, cext), 2),
                    "wall_sec": round(ws.wall_sec, 4),
                    "eff_gbps": round(ws.effective_gbps, 3),
                    "submit_wait": ws.submit_and_wait_calls,
                    "baseline_883_wall_sec": base_wall,
                    "baseline_883_gbps": base_gbps,
                    "nvme_temp_c": nvme_temps_c(),
                }
                out["b_delta_sweep"].append(rec)
                bstr = f" (vs #883 {base_wall:.3f}s / {base_gbps:.2f} GB/s)" if base_wall else ""
                print(
                    f"    N={n_res} B={bd:4d} | cold={ws.cold_experts:5d} ({rec['cold_gib']:6.3f} GiB, "
                    f"hit={rec['union_hit_pct']:5.1f}%) | ext={cext:5d} ({rec['sqe_reduction_x']:4.2f}x) | "
                    f"wall={rec['wall_sec']:5.3f}s | {rec['eff_gbps']:5.2f} GB/s{bstr}",
                    flush=True,
                )
            wait_nvme_cool(45.0, 12.0)

    out["nvme_temp_end_c"] = nvme_temps_c()
    return out


# =============================================================================
# Experiment 3: Cross-Layer Speculative Cold-Union Lookahead LIVE on NC16-v5
# =============================================================================
def run_exp3_lookahead_live(
    nc16_path: Path,
    slabs_28l: np.ndarray,
    idx_pre: np.ndarray,
    idx_dec: np.ndarray,
    tok_pre: np.ndarray,
    tok_dec: np.ndarray,
) -> dict:
    print("\n" + "=" * 78)
    print("[EXP 3] Cross-Layer Speculative Lookahead LIVE on NC16-v5: Dual-EMA vs Hybrid")
    print("=" * 78, flush=True)
    wait_nvme_cool(45.0, 12.0)
    lib = load_warm_prefill_lib()
    out: dict = {"rows": [], "nvme_temp_start_c": nvme_temps_c()}

    h_eng = lib.nc16_warm_engine_open_nc16_v2(
        str(nc16_path).encode("utf-8"),
        ctypes.c_uint32(32),
        ctypes.c_uint32(36),
        ctypes.c_uint64(MAX_STAGING_RING_BYTES),
        ctypes.c_uint32(16),
        ctypes.c_double(0.75),
        ctypes.c_uint64(8 * 1048576),
        ctypes.c_uint64(0),
        ctypes.c_uint32(1),
        ctypes.c_int32(1),
        ctypes.c_int32(1),  # enable L+2 lookahead
        ctypes.c_int32(1),  # O_DIRECT
        ctypes.c_int32(1),  # verify_slab_magic
    )
    assert h_eng, "open_nc16_v2 failed for exp3"

    try:
        for tname, idx_tr, tok_tr, H_path in [
            ("prefill_code", idx_pre, tok_pre, H_PREFILL_PATH),
            ("decode_cot_code", idx_dec, tok_dec, H_DECODE_PATH),
        ]:
            for bd in (16, 64, 128, 256):
                cutoff = 4096 - bd
                delta_ids = np.ascontiguousarray(idx_tr[:, cutoff:4096, :], dtype=np.int32)
                delta_toks = np.ascontiguousarray(tok_tr[cutoff:4096], dtype=np.int32)

                # Build strictly causal Hybrid predictor (trained on [0 : cutoff])
                hyb = lib.nc16_hybrid_create(28, 512, ctypes.c_double(0.75))
                sb_flat = np.ascontiguousarray(slabs_28l.ravel(), dtype=np.uint32)
                lib.nc16_hybrid_set_slab_sizes(
                    hyb, sb_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), sb_flat.size
                )
                tr_toks = np.ascontiguousarray(tok_tr[:cutoff], dtype=np.int32)
                tr_idx = np.ascontiguousarray(idx_tr[:, :cutoff, :], dtype=np.int32)
                lib.nc16_hybrid_observe_prompt(
                    hyb,
                    tr_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    tr_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_uint32(cutoff),
                    ctypes.c_uint32(10),
                )
                # Build shared 3,650-slot resident mask (identical for both Dual-EMA & Hybrid!)
                pinner, rmask, _ = build_causal_pinner_and_mask(
                    slabs_28l, idx_tr, H_path, cutoff, 3650
                )
                rm_c = np.ascontiguousarray(rmask, dtype=np.uint8)

                # 1) Dual-EMA lookahead alone
                sc_ema = Nc16WarmPrefillStatsC()
                rc = int(
                    lib.nc16_warm_engine_stream_causal_lookahead(
                        h_eng,
                        delta_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        28, bd, 10,
                        rm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        pinner.handle,
                        ctypes.byref(sc_ema),
                    )
                )
                assert rc == 0
                ws_ema = WarmPrefillStats.from_c(sc_ema)

                # 2) Hybrid lookahead (H-OPT M00..M05 + Cross-Layer CoAct + Dual-EMA + L+2)
                sc_hyb = Nc16WarmPrefillStatsC()
                ce_h = ctypes.c_uint64(0)
                hopt_s = ctypes.c_uint64(0)
                coact_s = ctypes.c_uint64(0)
                l2_s = ctypes.c_uint64(0)
                rc = int(
                    lib.nc16_warm_engine_stream_hybrid_lookahead(
                        h_eng,
                        delta_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        delta_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        28, bd, 10,
                        rm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        hyb,
                        ctypes.byref(sc_hyb),
                        ctypes.byref(ce_h),
                        ctypes.byref(hopt_s),
                        ctypes.byref(coact_s),
                        ctypes.byref(l2_s),
                    )
                )
                assert rc == 0
                ws_hyb = WarmPrefillStats.from_c(sc_hyb)
                assert ws_ema.io_errors == 0 and ws_hyb.io_errors == 0

                pinner.close()
                lib.nc16_hybrid_destroy(hyb)

                rec = {
                    "trace": tname,
                    "b_delta": bd,
                    "cold_experts": ws_hyb.cold_experts,
                    "ema_la_sub": ws_ema.lookahead_submitted,
                    "ema_la_hits": ws_ema.lookahead_hits,
                    "ema_la_misses": ws_ema.lookahead_misses,
                    "ema_prec_pct": round(100.0 * ws_ema.lookahead_precision, 2),
                    "ema_wall_sec": round(ws_ema.wall_sec, 4),
                    "ema_eff_gbps": round(ws_ema.effective_gbps, 3),
                    "hyb_la_sub": ws_hyb.lookahead_submitted,
                    "hyb_la_hits": ws_hyb.lookahead_hits,
                    "hyb_la_misses": ws_hyb.lookahead_misses,
                    "hyb_prec_pct": round(100.0 * ws_hyb.lookahead_precision, 2),
                    "hyb_hopt_sub": int(hopt_s.value),
                    "hyb_coact_sub": int(coact_s.value),
                    "hyb_l2_sub": int(l2_s.value),
                    "hyb_wasted_mib": round(ws_hyb.lookahead_wasted_bytes / 1048576.0, 1),
                    "hyb_wall_sec": round(ws_hyb.wall_sec, 4),
                    "hyb_eff_gbps": round(ws_hyb.effective_gbps, 3),
                    "hyb_cold_coverage_pct": round(
                        100.0 * ws_hyb.lookahead_hits / max(1, ws_hyb.cold_experts), 2
                    ),
                }
                out["rows"].append(rec)
                print(
                    f"  {tname:15s} B={bd:3d} (cold={ws_hyb.cold_experts:4d}) | "
                    f"EMA: {ws_ema.lookahead_hits:3d}/{ws_ema.lookahead_submitted:3d} ({rec['ema_prec_pct']:5.1f}%) "
                    f"{rec['ema_wall_sec']:5.3f}s | "
                    f"HYB: {ws_hyb.lookahead_hits:3d}/{ws_hyb.lookahead_submitted:3d} ({rec['hyb_prec_pct']:5.1f}%, "
                    f"hopt={hopt_s.value}, coact={coact_s.value}, l2={l2_s.value}) "
                    f"{rec['hyb_wall_sec']:5.3f}s ({rec['hyb_eff_gbps']:4.2f} GB/s)",
                    flush=True,
                )
    finally:
        lib.nc16_warm_engine_close(h_eng)
    out["nvme_temp_end_c"] = nvme_temps_c()
    return out


# =============================================================================
# Experiment 4: Co-Activation / Frequency Physical Re-Ordering Analysis
#   (Read-Only Extent Sim + LIVE SN5000S Read-Order Microbench on v5.nc16!)
# =============================================================================
def build_layer_permutations(
    train_idx: np.ndarray, rmask: np.ndarray
) -> Dict[str, np.ndarray]:
    """Builds strictly causal physical slot permutations [28, 512] where
    perm[l, pos] = expert_id placed at physical slot `pos` in layer `l`.
    """
    L, _, _ = train_idx.shape
    E = 512
    perm_id = np.tile(np.arange(E, dtype=np.int32), (L, 1))
    perm_zipf = np.zeros((L, E), dtype=np.int32)
    perm_coact = np.zeros((L, E), dtype=np.int32)

    for l in range(L):
        freq = np.bincount(train_idx[l].ravel(), minlength=E).astype(np.int64)
        res_exps = [e for e in range(E) if rmask[l, e] != 0]
        cold_exps = [e for e in range(E) if rmask[l, e] == 0]
        res_sorted = sorted(res_exps, key=lambda e: (-freq[e], e))
        cold_sorted = sorted(cold_exps, key=lambda e: (-freq[e], e))
        # Layout 1: Zipf Resident-First + Cold-By-Descending-Frequency
        perm_zipf[l] = np.array(res_sorted + cold_sorted, dtype=np.int32)

        # Layout 2: Zipf Resident-First + Cold Greedy Co-Activation TSP
        # Build within-layer token-window co-activation matrix (window = 32 tokens)
        n_tok = train_idx.shape[1]
        n_win = max(1, n_tok // 32)
        cold_set = np.zeros(E, dtype=np.uint8)
        for e in cold_sorted:
            cold_set[e] = 1
        # Active binary matrix [n_win, E] for cold experts
        W_mat = np.zeros((n_win, E), dtype=np.float32)
        for w in range(n_win):
            u = np.unique(train_idx[l, w * 32 : (w + 1) * 32, :])
            W_mat[w, u] = 1.0
        coact = (W_mat.T @ W_mat)  # [E, E]
        np.fill_diagonal(coact, 0.0)

        remaining = set(cold_sorted)
        ordered_cold: List[int] = []
        # Start from hottest cold expert
        cur = cold_sorted[0]
        ordered_cold.append(cur)
        remaining.remove(cur)
        while remaining:
            # Pick remaining cold expert maximizing coact[cur, nxt] + tiny freq tie-break
            rem_list = list(remaining)
            scores = coact[cur, rem_list] + 1e-4 * freq[rem_list]
            best = rem_list[int(np.argmax(scores))]
            ordered_cold.append(best)
            remaining.remove(best)
            cur = best
        perm_coact[l] = np.array(res_sorted + ordered_cold, dtype=np.int32)

    return {
        "current_expert_idx": perm_id,
        "zipf_freq": perm_zipf,
        "zipf_cold_coact_tsp": perm_coact,
    }


def simulate_coalesced_extents(
    delta_idx: np.ndarray,
    rmask: np.ndarray,
    perm: np.ndarray,
    orig_slabs: np.ndarray,
    max_ext_bytes: int = 8 * 1048576,
    max_gap_bytes: int = 0,
) -> dict:
    """Exact read-only coalescing simulation on a physical permutation `perm[l, pos] = exp`."""
    L = delta_idx.shape[0]
    total_cold = 0
    total_ext = 0
    total_cold_bytes = 0
    total_gap_bytes = 0
    for l in range(L):
        # Compute exact contiguous physical offsets under `perm[l]`
        pos_of_exp = np.empty(512, dtype=np.int32)
        pos_of_exp[perm[l]] = np.arange(512, dtype=np.int32)
        phys_sizes = orig_slabs[l, perm[l]].astype(np.int64)
        phys_offs = np.zeros(512, dtype=np.int64)
        phys_offs[1:] = np.cumsum(phys_sizes[:-1])

        active = np.unique(delta_idx[l])
        cold = [int(e) for e in active if rmask[l, e] == 0]
        if not cold:
            continue
        cold.sort(key=lambda e: int(pos_of_exp[e]))
        total_cold += len(cold)
        for e in cold:
            total_cold_bytes += int(orig_slabs[l, e])

        # Coalesce extents in physical order
        cur_s = int(phys_offs[pos_of_exp[cold[0]]])
        cur_e = cur_s + int(orig_slabs[l, cold[0]])
        total_ext += 1
        for e in cold[1:]:
            p = int(pos_of_exp[e])
            s = int(phys_offs[p])
            sz = int(orig_slabs[l, e])
            gap = s - cur_e
            if gap <= max_gap_bytes and (s + sz - cur_s) <= max_ext_bytes:
                total_gap_bytes += gap
                cur_e = s + sz
            else:
                total_ext += 1
                cur_s = s
                cur_e = s + sz
    return {
        "cold_experts": total_cold,
        "extents": total_ext,
        "slabs_per_ext": round(total_cold / max(1, total_ext), 2),
        "mean_ext_mib": round((total_cold_bytes + total_gap_bytes) / max(1, total_ext) / 1048576.0, 2),
        "cold_gib": round(total_cold_bytes / 1024**3, 4),
        "gap_amp_pct": round(100.0 * total_gap_bytes / max(1, total_cold_bytes), 2),
    }


def run_exp4_physical_reorder(
    nc16_path: Path,
    orig_offsets: np.ndarray,
    orig_slabs: np.ndarray,
    idx_pre: np.ndarray,
    idx_dec: np.ndarray,
) -> dict:
    print("\n" + "=" * 78)
    print("[EXP 4] Co-Activation / Frequency Physical Re-Ordering (Sim + LIVE SN5000S Microbench)")
    print("=" * 78, flush=True)
    wait_nvme_cool(45.0, 12.0)
    lib = load_warm_prefill_lib()
    out: dict = {"sim": [], "live_sn5000s": [], "nvme_temp_start_c": nvme_temps_c()}

    # Two strictly causal train -> eval regimes:
    #   (A) In-domain causal: train=prefill[:3072], eval=prefill[3072:] (B_delta=64, 256, 1024)
    #   (B) Cross-trace zero-leakage: train=decode_cot_code[:4096], eval=prefill_code[:4096] (B_delta=64, 256, 1024, 4096)
    regimes = [
        ("in_domain_causal", idx_pre, H_PREFILL_PATH, 3072, idx_pre, [64, 256, 1024]),
        ("cross_trace_dec2pre", idx_dec, H_DECODE_PATH, 4096, idx_pre, [64, 256, 1024, 4096]),
    ]

    for rname, tr_idx, tr_H, tr_cut, ev_idx, bds in regimes:
        p, rmask, _ = build_causal_pinner_and_mask(orig_slabs, tr_idx, tr_H, tr_cut, 3650)
        p.close()
        perms = build_layer_permutations(tr_idx[:, :tr_cut, :], rmask)

        print(f"  --- Regime: {rname} (N=3,650, strictly causal) ---", flush=True)
        for bd in bds:
            ev_slice = ev_idx if bd == 4096 else ev_idx[:, 4096 - bd : 4096, :]
            # Read-only sim for gap=0 and gap=3 MiB
            sim_row = {"regime": rname, "b_delta": bd, "layouts": {}}
            for lname, perm in perms.items():
                s0 = simulate_coalesced_extents(ev_slice, rmask, perm, orig_slabs, 8 * 1048576, 0)
                s3 = simulate_coalesced_extents(ev_slice, rmask, perm, orig_slabs, 16 * 1048576, 3 * 1048576)
                sim_row["layouts"][lname] = {"gap0_8M": s0, "gap3M_16M": s3}
            out["sim"].append(sim_row)
            c0 = sim_row["layouts"]["current_expert_idx"]["gap0_8M"]
            z0 = sim_row["layouts"]["zipf_freq"]["gap0_8M"]
            t0 = sim_row["layouts"]["zipf_cold_coact_tsp"]["gap0_8M"]
            print(
                f"    SIM B={bd:4d} (cold={c0['cold_experts']:5d}) | "
                f"curr: {c0['extents']:5d} ext ({c0['slabs_per_ext']:4.2f}/e) | "
                f"zipf: {z0['extents']:5d} ext ({z0['slabs_per_ext']:4.2f}/e, {c0['extents']/max(1,z0['extents']):.2f}x fewer IOs) | "
                f"coact-TSP: {t0['extents']:5d} ext ({t0['slabs_per_ext']:4.2f}/e, {c0['extents']/max(1,t0['extents']):.2f}x fewer IOs)",
                flush=True,
            )

        # LIVE SN5000S O_DIRECT read-order microbench on real v5.nc16 physical slab offsets!
        # Map expert `perm[l, pos]` -> real physical offset & size of slot `pos` in layer `l` of v5.nc16.
        live_bds = [64, 256, 1024] if rname == "in_domain_causal" else [256, 4096]
        for bd in live_bds:
            ev_slice = ev_idx if bd == 4096 else ev_idx[:, 4096 - bd : 4096, :]
            true_cold_bytes = 0
            for l in range(28):
                for e in np.unique(ev_slice[l]):
                    if rmask[l, e] == 0:
                        true_cold_bytes += int(orig_slabs[l, e])

            live_row = {
                "regime": rname, "b_delta": bd,
                "true_cold_gib": round(true_cold_bytes / 1024**3, 4),
                "layouts": {},
            }
            for lname, perm in perms.items():
                # Assign real contiguous physical slab (orig_offsets[l, pos], orig_slabs[l, pos]) to expert perm[l, pos]
                fo_perm = np.zeros((28, 512), dtype=np.uint64)
                sb_perm = np.zeros((28, 512), dtype=np.uint32)
                for l in range(28):
                    for pos in range(512):
                        e = int(perm[l, pos])
                        fo_perm[l, e] = orig_offsets[l, pos]
                        sb_perm[l, e] = orig_slabs[l, pos]

                with WarmPrefillEngine.create_synthetic(
                    n_layers=28,
                    n_experts=512,
                    file_offsets=fo_perm,
                    slab_bytes=sb_perm,
                    backing_path=nc16_path,
                    queue_depth=32,
                    staging_slots=36,
                    max_staging_bytes=MAX_STAGING_RING_BYTES,
                    max_lookahead=16,
                    lookahead_conf_thresh=0.75,
                    use_o_direct=True,
                ) as seng:
                    sc = Nc16WarmPrefillStatsC()
                    ce = ctypes.c_uint64(0)
                    gb = ctypes.c_uint64(0)
                    rio = ctypes.c_uint64(0)
                    ids_c = np.ascontiguousarray(ev_slice, dtype=np.int32)
                    rm_c = np.ascontiguousarray(rmask, dtype=np.uint8)
                    rc = int(
                        lib.nc16_warm_engine_stream_zero_bubble_ext(
                            seng._handle,
                            ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            28, bd, 10,
                            rm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.byref(sc),
                            ctypes.byref(ce),
                            ctypes.byref(gb),
                            ctypes.byref(rio),
                        )
                    )
                    assert rc == 0
                    ws = WarmPrefillStats.from_c(sc)
                    assert ws.io_errors == 0
                    adj_wall = (true_cold_bytes / 1e9) / ws.effective_gbps if ws.effective_gbps > 0 else ws.wall_sec
                    live_row["layouts"][lname] = {
                        "extents": int(ce.value),
                        "slabs_per_ext": round(ws.cold_experts / max(1, int(ce.value)), 2),
                        "submit_wait": ws.submit_and_wait_calls,
                        "live_wall_sec": round(ws.wall_sec, 4),
                        "live_gbps": round(ws.effective_gbps, 3),
                        "true_byte_adj_wall_sec": round(adj_wall, 4),
                    }
            c_l = live_row["layouts"]["current_expert_idx"]
            z_l = live_row["layouts"]["zipf_freq"]
            t_l = live_row["layouts"]["zipf_cold_coact_tsp"]
            print(
                f"    LIVE SN5000S B={bd:4d} | "
                f"curr: {c_l['live_gbps']:5.2f} GB/s ({c_l['true_byte_adj_wall_sec']:5.3f}s, ext={c_l['extents']:4d}, sw={c_l['submit_wait']:4d}) | "
                f"zipf: {z_l['live_gbps']:5.2f} GB/s ({z_l['true_byte_adj_wall_sec']:5.3f}s, ext={z_l['extents']:4d}, sw={z_l['submit_wait']:4d}) | "
                f"coact-TSP: {t_l['live_gbps']:5.2f} GB/s ({t_l['true_byte_adj_wall_sec']:5.3f}s, ext={t_l['extents']:4d}, sw={t_l['submit_wait']:4d})",
                flush=True,
            )
            out["live_sn5000s"].append(live_row)
        wait_nvme_cool(45.0, 12.0)

    out["nvme_temp_end_c"] = nvme_temps_c()
    return out


# =============================================================================
# Experiment 5: True 3-Stage Pipelined NVMe -> MT AVX-512 v5 Repack -> NPU
# =============================================================================
def run_exp5_3stage_pipeline(
    nc16_path: Path,
    slabs_28l: np.ndarray,
    idx_pre: np.ndarray,
    idx_dec: np.ndarray,
) -> dict:
    print("\n" + "=" * 78)
    print("[EXP 5] True 3-Stage Pipelined NVMe -> MT AVX-512 v5 Repack -> NPU (LIVE NC16-v5)")
    print("=" * 78, flush=True)
    wait_nvme_cool(45.0, 12.0)
    rlib = load_repack_lib()
    out: dict = {"in_ram_repack": {}, "serial_vs_3stage_b64": {}, "sweep": [], "nvme_temp_start_c": nvme_temps_c()}

    # 5A: Pure in-RAM MT AVX-512 / BMI2 v5 repack microbench (64 live v5.nc16 slabs)
    #     plus direct live serial O_DIRECT read -> repack comparison on Layer 0..27 B_delta=64!
    ctx24 = rlib.nc16_repack_open(str(nc16_path).encode("utf-8"), 24, 1)
    assert ctx24, f"nc16_repack_open failed: {rlib.nc16_repack_last_error()}"

    try:
        # Direct serial measurement on 64 real slabs from layer 0 (O_DIRECT read + batch repack)
        n_test = 64
        eids = np.arange(n_test, dtype=np.uint32)
        w1_bufs = [np.empty(3538944, dtype=np.uint8) for _ in range(n_test)]
        w2_bufs = [np.empty(3342336, dtype=np.uint8) for _ in range(n_test)]
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        w1_ptrs = (u8_p * n_test)(*[b.ctypes.data_as(u8_p) for b in w1_bufs])
        w2_ptrs = (u8_p * n_test)(*[b.ctypes.data_as(u8_p) for b in w2_bufs])
        io_ns = ctypes.c_uint64(0)
        rp_ns = ctypes.c_uint64(0)
        b_read = ctypes.c_uint64(0)
        rc = rlib.nc16_repack_read_slabs_odirect_mt(
            ctx24, 0, n_test, eids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            w1_ptrs, w2_ptrs, ctypes.byref(io_ns), ctypes.byref(rp_ns), ctypes.byref(b_read),
        )
        assert rc == 0, f"read_slabs_odirect_mt rc={rc}"
        out["in_ram_repack"] = {
            "n_slabs": n_test,
            "n_threads": 24,
            "bytes_read_mib": round(b_read.value / 1048576.0, 2),
            "io_ms": round(io_ns.value * 1e-6, 2),
            "repack_ms": round(rp_ns.value * 1e-6, 2),
            "repack_ms_per_slab": round((rp_ns.value * 1e-6) / n_test, 3),
            "speedup_vs_911_1p77ms": round(1.77 / ((rp_ns.value * 1e-6) / n_test), 2),
        }
        print(
            f"  [5A] 64 live NC16-v5 slabs (nt=24): io={out['in_ram_repack']['io_ms']:.2f} ms, "
            f"repack={out['in_ram_repack']['repack_ms']:.2f} ms "
            f"({out['in_ram_repack']['repack_ms_per_slab']:.3f} ms/slab, "
            f"{out['in_ram_repack']['speedup_vs_911_1p77ms']:.2f}x faster than #911 1.77 ms/slab!)",
            flush=True,
        )
        del w1_bufs, w2_bufs, w1_ptrs, w2_ptrs

        # Warm persistent 128 MiB bounded staging ring ONCE (and record first-call init overhead honestly)
        warm_ids = np.ascontiguousarray(idx_pre[:, :1, :], dtype=np.int32)
        warm_rm = np.ones((28, 512), dtype=np.uint8)
        warm_rm[0, int(warm_ids[0, 0, 0])] = 0
        st_warm = Nc16RepackPipelineStatsC()
        t_init0 = time.monotonic()
        rc = rlib.nc16_repack_pipeline_stream_prompt(
            ctx24, warm_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            28, 1, 10, warm_rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            32, 8 * 1048576, 0, MAX_STAGING_RING_BYTES, 1, None, None, ctypes.byref(st_warm),
        )
        assert rc == 0
        out["first_call_ring_init_ms"] = round((time.monotonic() - t_init0) * 1e3, 2)
        print(
            f"  [5B] Persistent 3-stage ring warmed: {st_warm.staging_ring_bytes / 1048576.0:.2f} MiB <= 128 MiB "
            f"(first-call mmap+fault={out['first_call_ring_init_ms']:.1f} ms)",
            flush=True,
        )

        # Quick thread count check (24 vs 30) on B_delta=64 N=3,650
        p64, rm64, _ = build_causal_pinner_and_mask(slabs_28l, idx_pre, H_PREFILL_PATH, 4096 - 64, 3650)
        p64.close()
        d64 = np.ascontiguousarray(idx_pre[:, 4096 - 64 : 4096, :], dtype=np.int32)
        st24 = Nc16RepackPipelineStatsC()
        assert rlib.nc16_repack_pipeline_stream_prompt(
            ctx24, d64.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            28, 64, 10, rm64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            32, 8 * 1048576, 0, MAX_STAGING_RING_BYTES, 1, None, None, ctypes.byref(st24),
        ) == 0

        ctx30 = rlib.nc16_repack_open(str(nc16_path).encode("utf-8"), 30, 1)
        assert ctx30
        try:
            # Warm ctx30 ring
            assert rlib.nc16_repack_pipeline_stream_prompt(
                ctx30, warm_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                28, 1, 10, warm_rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                32, 8 * 1048576, 0, MAX_STAGING_RING_BYTES, 1, None, None, ctypes.byref(st_warm),
            ) == 0
            st30 = Nc16RepackPipelineStatsC()
            assert rlib.nc16_repack_pipeline_stream_prompt(
                ctx30, d64.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                28, 64, 10, rm64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                32, 8 * 1048576, 0, MAX_STAGING_RING_BYTES, 1, None, None, ctypes.byref(st30),
            ) == 0
            print(
                f"  [5C] Thread check B=64 N=3650: nt=24 -> {st24.wall_sec:.3f}s ({st24.effective_repack_ms_per_slab:.3f} ms/slab), "
                f"nt=30 -> {st30.wall_sec:.3f}s ({st30.effective_repack_ms_per_slab:.3f} ms/slab)",
                flush=True,
            )
            best_ctx = ctx30 if st30.wall_sec < st24.wall_sec else ctx24
            best_nt = 30 if st30.wall_sec < st24.wall_sec else 24
            out["best_threads"] = best_nt
            out["thread_check_b64"] = {
                "nt24_sec": round(st24.wall_sec, 4),
                "nt30_sec": round(st30.wall_sec, 4),
            }

            # Full sweep: B_delta = 16, 64, 128, 256, 1024, 4096 at 3,403 and 3,650 slots (prefill_code)
            # + B_delta = 64, 256 at 3,650 slots on decode_cot_code!
            sweep_plan = []
            for n_res in (3403, 3650):
                for bd in (16, 64, 128, 256, 1024, 4096):
                    sweep_plan.append(("prefill_code", idx_pre, H_PREFILL_PATH, n_res, bd))
            for bd in (64, 256):
                sweep_plan.append(("decode_cot_code", idx_dec, H_DECODE_PATH, 3650, bd))

            for tname, idx_tr, H_path, n_res, bd in sweep_plan:
                if bd == 4096:
                    other_idx = idx_dec if tname == "prefill_code" else idx_pre
                    other_H = H_DECODE_PATH if tname == "prefill_code" else H_PREFILL_PATH
                    p, rm, _ = build_causal_pinner_and_mask(slabs_28l, other_idx, other_H, 4096, n_res)
                    delta = np.ascontiguousarray(idx_tr, dtype=np.int32)
                else:
                    p, rm, _ = build_causal_pinner_and_mask(slabs_28l, idx_tr, H_path, 4096 - bd, n_res)
                    delta = np.ascontiguousarray(idx_tr[:, 4096 - bd : 4096, :], dtype=np.int32)
                p.close()
                rm_c = np.ascontiguousarray(rm, dtype=np.uint8)
                st = Nc16RepackPipelineStatsC()
                rc = rlib.nc16_repack_pipeline_stream_prompt(
                    best_ctx,
                    delta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    28, bd, 10,
                    rm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    32, 8 * 1048576, 0, MAX_STAGING_RING_BYTES, 1, None, None, ctypes.byref(st),
                )
                assert rc == 0 and st.io_errors == 0
                assert st.slab_magic_verified == st.cold_experts
                assert st.staging_ring_bytes <= MAX_STAGING_RING_BYTES
                assert st.decode_cache_evictions_delta == 0

                # Compare vs #911 serial baseline: pure NVMe time (at 5.95 GB/s) + cold_experts * 1.77 ms
                serial_911_est_sec = (st.cold_bytes_read / 1e9) / 5.95 + st.cold_experts * 0.00177
                rec = {
                    "trace": tname,
                    "resident_slots": n_res,
                    "b_delta": bd,
                    "n_threads": best_nt,
                    "active_experts": int(st.active_experts),
                    "resident_experts": int(st.resident_experts),
                    "cold_experts": int(st.cold_experts),
                    "cold_gib": round(st.cold_bytes_read / 1024**3, 4),
                    "extents": int(st.coalesced_extents),
                    "ring_mib": round(st.staging_ring_bytes / 1048576.0, 2),
                    "decode_evictions": int(st.decode_cache_evictions_delta),
                    "wall_sec": round(st.wall_sec, 4),
                    "nvme_thread_sec": round(st.nvme_thread_sec, 4),
                    "eff_gbps": round(st.effective_gbps, 3),
                    "ms_per_slab": round(st.effective_repack_ms_per_slab, 3),
                    "serial_911_est_sec": round(serial_911_est_sec, 4),
                    "speedup_vs_911_serial": round(serial_911_est_sec / max(1e-9, st.wall_sec), 2),
                    "nvme_temp_c": nvme_temps_c(),
                }
                out["sweep"].append(rec)
                print(
                    f"    3-STAGE {tname:15s} N={n_res} B={bd:4d} | cold={st.cold_experts:5d} "
                    f"({rec['cold_gib']:6.3f} GiB) | wall={rec['wall_sec']:5.3f}s "
                    f"({rec['ms_per_slab']:.3f} ms/slab, {rec['eff_gbps']:4.2f} GB/s, "
                    f"ring={rec['ring_mib']:.1f} MiB, evict=0) | "
                    f"vs #911 serial {rec['serial_911_est_sec']:.3f}s -> {rec['speedup_vs_911_serial']:.2f}x",
                    flush=True,
                )
                if bd >= 1024:
                    wait_nvme_cool(45.0, 10.0)
        finally:
            rlib.nc16_repack_close(ctx30)
    finally:
        rlib.nc16_repack_close(ctx24)

    out["nvme_temp_end_c"] = nvme_temps_c()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc16", type=Path, default=V5_NC16_DEFAULT)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results" / "radix_prefill_floor_live.json")
    ap.add_argument("--exp", type=str, default="1,2,3,4,5", help="Comma-separated experiments to run")
    args = ap.parse_args()

    exps = {int(x.strip()) for x in args.exp.split(",") if x.strip()}
    assert args.nc16.is_file(), f"Missing live NC16-v5 archive: {args.nc16}"
    idx_pre, idx_dec, tok_pre, tok_dec = load_traces()
    orig_offsets, orig_slabs = read_v5_expert_toc(args.nc16)

    print(
        f"Live NC16-v5: {args.nc16} ({args.nc16.stat().st_size / 1024**3:.2f} GiB, "
        f"mean slab={orig_slabs.mean() / 1048576.0:.4f} MiB) | "
        f"NVMe temp={nvme_temps_c()} C | RSS={process_rss_gib():.3f} GiB",
        flush=True,
    )

    report: dict = {
        "nc16_path": str(args.nc16),
        "nc16_gib": round(args.nc16.stat().st_size / 1024**3, 3),
        "mean_slab_mib": round(float(orig_slabs.mean()) / 1048576.0, 4),
        "experiments": {},
    }

    if 1 in exps:
        report["experiments"]["exp1_radix"] = run_exp1_radix(tok_pre)
    if 2 in exps:
        report["experiments"]["exp2_coalesce_live"] = run_exp2_coalesce_live(
            args.nc16, orig_slabs, idx_pre, idx_dec
        )
    if 3 in exps:
        report["experiments"]["exp3_lookahead_live"] = run_exp3_lookahead_live(
            args.nc16, orig_slabs, idx_pre, idx_dec, tok_pre, tok_dec
        )
    if 4 in exps:
        report["experiments"]["exp4_physical_reorder"] = run_exp4_physical_reorder(
            args.nc16, orig_offsets, orig_slabs, idx_pre, idx_dec
        )
    if 5 in exps:
        report["experiments"]["exp5_3stage_pipeline"] = run_exp5_3stage_pipeline(
            args.nc16, orig_slabs, idx_pre, idx_dec
        )

    report["peak_rss_gib"] = round(process_hwm_gib(), 4)
    report["final_rss_gib"] = round(process_rss_gib(), 4)
    report["final_nvme_temp_c"] = nvme_temps_c()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(
        f"\n[DONE] Saved {args.out_json} | peak_rss={report['peak_rss_gib']:.3f} GiB (<= 8.00 GiB) | "
        f"NVMe temp={report['final_nvme_temp_c']} C",
        flush=True,
    )
    assert report["peak_rss_gib"] <= 8.0, f"peak_rss exceeded 8 GiB: {report['peak_rss_gib']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
