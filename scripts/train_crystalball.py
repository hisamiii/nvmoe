#!/usr/bin/env python3
"""Scale-prep Crystal-Ball r=256 trainer, calibrated INT8 exporter & OOS evaluator.

Upgrades #1018 for the scale-prep retrain while keeping 100% CB1018V1 binary/ABI
compatibility with `CrystalBallHead` (AVX-512 VNNI) and `models/crystalball_r256_int8.bin`:

  - Streams sharded `NCTRACE2` traces shard-by-shard and hidden-state window-by-window
    (bounded host RAM <= 6 GiB, zero swap; no full-dataset materialization).
  - Computes exact multi-horizon targets from per-token expert-ID streams:
    K=1 next-token top-10 plus block-union K=4/8/16, and stride-16/32 future-hit
    (p_next re-entry) targets.
  - Asymmetric/focal BCE + per-layer multi-positive top-k ranking loss, AdamW,
    cosine LR with linear warmup, global grad clipping, input channel normalization,
    optional v7.nc16 router-aligned initialization, input-quantization-aware final
    epochs, and calibrated INT8 export with per-channel clip-scale search + bias
    correction so FP32 vs INT8 delta is ~0.
  - Streams full held-out OOS evaluation: recall@10, precision@10, recall@16,
    block-union K=4/8/16, stride-32 p_next AUROC & Brier, FP32 vs INT8 parity/delta,
    baseline empirical comparison, and #1073 NVMe stall simulation.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Hard ROCm safety env (never allow expandable_segments:True on gfx1151).
os.environ["ROCFFT_RTC_PROCESS"] = "0"
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
for _alloc_var in ("PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    if "expandable_segments:true" in os.environ.get(_alloc_var, "").replace(" ", "").lower():
        raise RuntimeError(
            f"Refusing {_alloc_var} with expandable_segments:True (banned on flowz13 gfx1151)"
        )

from engine.config import (  # noqa: E402
    DEFAULT_NC16_PATH,
    assert_rss_within_cap,
    parse_layer_schedule,
    process_hwm_gib,
    process_rss_gib,
)
from engine.crystalball_head import (  # noqa: E402
    DEFAULT_RANK,
    DEFAULT_RMS_EPS,
    DEFAULT_THETA_FULL,
    DEFAULT_THETA_W1,
    H_DIM,
    MEAN_FULL_SLAB_BYTES,
    N_EXPERTS,
    N_MOE_LAYERS,
    TOPK_EXPERTS,
    CrystalBallHead,
    LookaheadCoActTable,
    StrideReentryTable,
    ThinkSnapshotTable,
    pack_crystalball_bin,
    quantize_per_channel_i8,
)
from scripts.capture_1m_npu_trace import (  # noqa: E402
    FLAG_THINK_END,
    FLAG_THINK_START,
    FLAG_TURN_END,
    H_DTYPE_BF16,
    H_DTYPE_FP8_SCALED,
    SHARD_HEADER_BYTES,
    TraceShardHeader,
    decode_bf16_u16,
    decode_fp8_e4m3fn_scaled,
    parse_shard_header,
)

DEFAULT_HORIZONS = (1, 4, 8, 16)
DEFAULT_HORIZON_WEIGHTS = (1.0, 0.10, 0.03, 0.01)
DEFAULT_STRIDE = 32


# ---------------------------------------------------------------------------
# Backend / Device Selection (Zero torch import & zero /dev/kfd in CPU mode)
# ---------------------------------------------------------------------------


def resolve_training_backend(requested: str) -> str:
    """Returns `'cpu_numpy'` or `'rocm_bf16'` without touching `/dev/kfd` on CPU."""
    req = requested.lower().strip()
    hip_vis = os.environ.get("HIP_VISIBLE_DEVICES")
    rocr_vis = os.environ.get("ROCR_VISIBLE_DEVICES")
    gpu_masked = (hip_vis == "") or (rocr_vis == "")
    if req == "cpu" or (req == "auto" and gpu_masked):
        return "cpu_numpy"
    if req in ("auto", "rocm", "cuda"):
        if gpu_masked:
            raise RuntimeError(
                "Requested GPU training while HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES is empty"
            )
        return "rocm_bf16"
    raise ValueError(f"unsupported --device={requested!r}")


# ---------------------------------------------------------------------------
# Bounded-RAM Streaming NCTRACE2 Readers
# ---------------------------------------------------------------------------


def discover_split_shards(trace_dir: Path) -> Dict[str, List[Path]]:
    """Discovers NCTRACE2 shards strictly grouped by split, with leakage assertion."""
    trace_dir = Path(trace_dir)
    manifest_p = trace_dir / "manifest.json"
    by_split: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    if manifest_p.is_file():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        for entry in man.get("shards", []):
            sp = str(entry["split"])
            p = trace_dir / str(entry["file"])
            if p.is_file() and sp in by_split:
                by_split[sp].append(p)
    else:
        for p in sorted(trace_dir.glob("*.nctrace2")):
            raw = p.open("rb").read(SHARD_HEADER_BYTES)
            hdr = parse_shard_header(raw)
            sp = {0: "train", 1: "val", 2: "test"}[hdr.split_id]
            by_split[sp].append(p)
    for sp in by_split:
        by_split[sp].sort(key=lambda x: x.name)
    s_tr, s_va, s_te = set(by_split["train"]), set(by_split["val"]), set(by_split["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "shard split leakage detected!"
    return by_split


class StreamingShardReader:
    """Reads one NCTRACE2 shard once, exposing expert streams and windowed hidden decode.

    Expert IDs/flags/domain/token IDs are tiny (~600 B/token) and kept in RAM; hidden
    rows are decoded on demand in windows so a 32K-65K token shard never materializes
    a full [N, 3072] float32 matrix.
    """

    def __init__(self, path: Path, verify_checksum: bool = True):
        self.path = Path(path)
        self.raw = self.path.read_bytes()
        self.hdr = parse_shard_header(self.raw[:SHARD_HEADER_BYTES])
        payload = memoryview(self.raw)[SHARD_HEADER_BYTES:]
        if len(payload) != self.hdr.payload_bytes:
            raise ValueError(f"payload size mismatch: {len(payload)} != {self.hdr.payload_bytes}")
        if verify_checksum:
            import hashlib
            import zlib

            if (zlib.crc32(payload) & 0xFFFFFFFF) != self.hdr.payload_crc32:
                raise ValueError(f"payload crc32 mismatch in {self.path}")
            if hashlib.sha256(payload).digest() != self.hdr.payload_sha256:
                raise ValueError(f"payload sha256 mismatch in {self.path}")

        hdr = self.hdr
        off = 0
        self.n_tokens = int(hdr.n_tokens)
        self.h_dim = int(hdr.h_dim)
        self.n_h_rows = int(hdr.n_h_rows)
        if hdr.h_dtype == H_DTYPE_FP8_SCALED:
            self._q_off = off
            self._q_len = hdr.n_h_rows * hdr.h_dim
            off += self._q_len
            self._sc_off = off
            self._sc_len = hdr.n_h_rows * 2
            off += self._sc_len
        elif hdr.h_dtype == H_DTYPE_BF16:
            self._bf_off = off
            self._bf_len = hdr.n_h_rows * hdr.h_dim * 2
            off += self._bf_len
        else:
            raise ValueError(f"unknown h_dtype={hdr.h_dtype}")

        e_len = self.n_tokens * hdr.n_moe_layers * hdr.topk * 2
        self.expert_ids = (
            np.frombuffer(payload[off : off + e_len], dtype=np.uint16)
            .reshape(self.n_tokens, hdr.n_moe_layers, hdr.topk)
            .copy()
        )
        off += e_len
        self.flags = np.frombuffer(payload[off : off + self.n_tokens], dtype=np.uint8).copy()
        off += self.n_tokens
        self.domain_ids = np.frombuffer(payload[off : off + self.n_tokens], dtype=np.uint8).copy()
        off += self.n_tokens
        self.token_ids = np.frombuffer(payload[off : off + self.n_tokens * 4], dtype=np.uint32).copy()
        off += self.n_tokens * 4
        if off != hdr.payload_bytes:
            raise ValueError("trailing/truncated shard payload")
        self._payload = payload

    def decode_h_rows(self, start_row: int, end_row: int) -> np.ndarray:
        start_row = max(0, int(start_row))
        end_row = min(self.n_h_rows, int(end_row))
        if end_row <= start_row:
            return np.empty((0, self.h_dim), dtype=np.float32)
        hdr = self.hdr
        if hdr.h_dtype == H_DTYPE_FP8_SCALED:
            q = np.frombuffer(
                self._payload[self._q_off + start_row * self.h_dim : self._q_off + end_row * self.h_dim],
                dtype=np.uint8,
            ).reshape(end_row - start_row, self.h_dim)
            sc = np.frombuffer(
                self._payload[self._sc_off + start_row * 2 : self._sc_off + end_row * 2],
                dtype=np.float16,
            )
            return decode_fp8_e4m3fn_scaled(q, sc)
        u16 = np.frombuffer(
            self._payload[self._bf_off + start_row * self.h_dim * 2 : self._bf_off + end_row * self.h_dim * 2],
            dtype=np.uint16,
        ).reshape(end_row - start_row, self.h_dim)
        return decode_bf16_u16(u16)

    def decode_h_rows_indices(self, row_indices: np.ndarray) -> np.ndarray:
        """Gathers arbitrary hidden rows directly from the in-memory payload."""
        idx = np.asarray(row_indices, dtype=np.int64)
        if idx.size == 0:
            return np.empty((0, self.h_dim), dtype=np.float32)
        hdr = self.hdr
        if hdr.h_dtype == H_DTYPE_FP8_SCALED:
            q_all = np.frombuffer(
                self._payload[self._q_off : self._q_off + self._q_len], dtype=np.uint8
            ).reshape(self.n_h_rows, self.h_dim)
            sc_all = np.frombuffer(
                self._payload[self._sc_off : self._sc_off + self._sc_len], dtype=np.float16
            )
            return decode_fp8_e4m3fn_scaled(q_all[idx], sc_all[idx])
        u16_all = np.frombuffer(
            self._payload[self._bf_off : self._bf_off + self._bf_len], dtype=np.uint16
        ).reshape(self.n_h_rows, self.h_dim)
        return decode_bf16_u16(u16_all[idx])

    def close(self) -> None:
        self.raw = b""
        self._payload = memoryview(b"")


def load_shard_expert_stream(path: Path, verify_checksum: bool = True) -> Tuple[TraceShardHeader, np.ndarray, np.ndarray]:
    """Lightweight read of `(header, expert_ids, flags)` without decoding hidden states."""
    reader = StreamingShardReader(path, verify_checksum=verify_checksum)
    try:
        return reader.hdr, reader.expert_ids, reader.flags
    finally:
        reader.close()


def build_aligned_xy_from_shard(
    data: Dict[str, np.ndarray],
    h_stride: int,
    target_offset: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible causal alignment helper `(h[hi], exp[hi*h_stride+offset])`."""
    h = data["h_block"]
    exp = data["expert_ids"]
    flags = data["flags"]
    n_tok = int(exp.shape[0])
    if target_offset == 0:
        idx = np.arange(0, n_tok, h_stride, dtype=np.int64)[: h.shape[0]]
        return h[: idx.size], exp[idx], flags[idx]
    valid_h: List[int] = []
    valid_y: List[int] = []
    for hi in range(h.shape[0]):
        t = hi * h_stride
        ty = t + target_offset
        if ty >= n_tok:
            break
        if np.any(flags[t:ty] & FLAG_TURN_END):
            continue
        valid_h.append(hi)
        valid_y.append(ty)
    if not valid_h:
        return (
            np.empty((0, h.shape[1]), dtype=np.float32),
            np.empty((0, N_MOE_LAYERS, TOPK_EXPERTS), dtype=np.uint16),
            np.empty((0,), dtype=np.uint8),
        )
    hi_arr = np.asarray(valid_h, dtype=np.int64)
    ty_arr = np.asarray(valid_y, dtype=np.int64)
    return h[hi_arr], exp[ty_arr], flags[ty_arr]


def _turn_end_prefix(flags: np.ndarray) -> np.ndarray:
    pref = np.zeros(flags.shape[0] + 1, dtype=np.int32)
    pref[1:] = np.cumsum((flags & FLAG_TURN_END) != 0, dtype=np.int32)
    return pref


def _horizon_valid_mask(
    flags: np.ndarray,
    anchors: np.ndarray,
    horizon: int,
    target_offset: int = 1,
) -> np.ndarray:
    """True where `anchors..anchors+offset+horizon-1` stays within shard and turn boundary.

    Mirrors legacy alignment: the final target token itself may carry FLAG_TURN_END;
    any FLAG_TURN_END between anchor and that final target invalidates the sample.
    """
    n_tok = int(flags.shape[0])
    a = np.asarray(anchors, dtype=np.int64)
    start = a + target_offset
    end_excl = start + horizon
    last_target = end_excl - 1  # inclusive final target token index
    pref = _turn_end_prefix(flags)
    safe_last = np.clip(last_target, 0, n_tok)
    safe_a = np.clip(a, 0, n_tok)
    turn_free = (pref[safe_last] - pref[safe_a]) == 0
    return (end_excl <= n_tok) & turn_free


def compute_multi_horizon_labels(
    expert_ids: np.ndarray,
    flags: np.ndarray,
    anchors: np.ndarray,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    horizon_weights: Sequence[float] = DEFAULT_HORIZON_WEIGHTS,
    target_offset: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds exact per-row multi-horizon soft targets from the expert-ID stream.

    For each anchor token `t` and horizon `K`, the binary target is the union
    (OR) of the top-10 expert IDs across causal tokens `[t+offset, t+offset+K)`.
    Targets are blended with `horizon_weights` (weights renormalized per row over
    horizons valid at document boundaries). Returns `(y_mix[M,28,512] f32,
    valid_weight[M] f32)`.
    """
    exp = expert_ids
    n_tok, n_layers, topk = exp.shape
    a = np.asarray(anchors, dtype=np.int64)
    m = int(a.shape[0])
    y_out = np.zeros((m, n_layers, N_EXPERTS), dtype=np.float32)
    row_w = np.zeros(m, dtype=np.float32)
    if m == 0:
        return y_out, row_w
    m_idx = np.arange(m, dtype=np.int64)[:, None, None]
    l_idx = np.arange(n_layers, dtype=np.int64)[None, :, None]
    w_arr = np.asarray(horizon_weights, dtype=np.float32)
    hz_arr = tuple(int(h) for h in horizons)
    for hi, k in enumerate(hz_arr):
        if k <= 0 or hi >= w_arr.size or w_arr[hi] <= 0.0:
            continue
        valid = _horizon_valid_mask(flags, a, k, target_offset=target_offset)
        if not np.any(valid):
            continue
        rows = np.nonzero(valid)[0]
        yk = np.zeros((rows.size, n_layers, N_EXPERTS), dtype=np.float32)
        r_idx = np.arange(rows.size, dtype=np.int64)[:, None, None]
        start = a[rows] + target_offset
        for j in range(k):
            tgt = exp[start + j].astype(np.int64)
            yk[r_idx, l_idx, tgt] = 1.0
        y_out[rows] += np.float32(w_arr[hi]) * yk
        row_w[rows] += np.float32(w_arr[hi])
    pos = row_w > 1e-8
    y_out[pos] /= row_w[pos, None, None]
    return y_out, row_w


# ---------------------------------------------------------------------------
# Auxiliary Tables: Exact Stride Future-Hit Targets + Calibration
# ---------------------------------------------------------------------------


def _iter_stride_hit_pairs(
    exp_i32: np.ndarray,
    flags: np.ndarray,
    stride: int,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yields per layer `(layer, active_experts[n*10], future_hit[n*10] u8)`.

    Target semantics: expert `e` active at token `t` is a stride-hit iff `e` is
    in the top-10 at token `t+stride`, with no FLAG_TURN_END in `[t, t+stride)`.
    """
    n_tok = int(exp_i32.shape[0])
    if n_tok <= stride:
        return
    pref = _turn_end_prefix(flags)
    t = np.arange(0, n_tok - stride, dtype=np.int64)
    valid = (pref[t + stride] - pref[t]) == 0
    rows = t[valid]
    if rows.size == 0:
        return
    future_rows = rows + stride
    row_idx = np.arange(rows.size, dtype=np.int64)[:, None]
    for l in range(N_MOE_LAYERS):
        active = exp_i32[rows, l, :].astype(np.int32)
        future = exp_i32[future_rows, l, :].astype(np.int32)
        bits = np.zeros((rows.size, 8), dtype=np.uint64)
        np.bitwise_or.at(
            bits,
            (row_idx, future >> 6),
            np.left_shift(np.uint64(1), (future & 63).astype(np.uint64)),
        )
        word = bits[row_idx, active >> 6]
        hit = ((word >> (active & 63).astype(np.uint64)) & np.uint64(1)).astype(np.uint8)
        yield l, active.reshape(-1), hit.reshape(-1)


def _fit_platt_binned(
    raw_bins: np.ndarray,
    pos_counts: np.ndarray,
    neg_counts: np.ndarray,
) -> Tuple[float, float]:
    """Fits weighted logistic calibration `sigmoid(a * logit(p_raw) + b)` via Newton."""
    tot = pos_counts.astype(np.float64) + neg_counts.astype(np.float64)
    keep = tot > 0
    if not np.any(keep):
        return 1.0, 0.0
    p = np.clip((raw_bins[keep].astype(np.float64) + 0.5) / 256.0, 1e-4, 1.0 - 1e-4)
    x = np.log(p / (1.0 - p))
    y = pos_counts[keep].astype(np.float64) / tot[keep]
    w = tot[keep]
    a, b = 1.0, 0.0
    lam = 1e-4
    for _ in range(50):
        z = np.clip(a * x + b, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        r = w * (q - y)
        g0 = float(np.sum(r * x) + lam * (a - 1.0))
        g1 = float(np.sum(r) + lam * b)
        h00 = float(np.sum(w * q * (1.0 - q) * x * x) + lam)
        h01 = float(np.sum(w * q * (1.0 - q) * x))
        h11 = float(np.sum(w * q * (1.0 - q)) + lam)
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-9:
            break
    if not np.isfinite(a) or not np.isfinite(b) or a <= 0.05:
        return 1.0, 0.0
    return float(a), float(b)


def _apply_platt_table(p_table: np.ndarray, a: float, b: float) -> np.ndarray:
    p = np.clip(p_table.astype(np.float64), 1e-4, 1.0 - 1e-4)
    logit = np.log(p / (1.0 - p))
    z = np.clip(a * logit + b, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def fit_stride_reentry_tables(
    train_shards: Sequence[Path],
    strides: Sequence[int] = (16, 32),
    *,
    prior_strength: float = 12.0,
    verify_checksum: bool = True,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[str, object]]:
    """Fits calibrated stride-16/32 future-hit (p_next re-entry) probability tables.

    Two passes over expert-ID streams only (no hidden decode):
      1. exact hit/opportunity counts on train shards -> smoothed per-(layer,expert) p,
      2. Platt calibration on a 10% row calibration slice of the same train shards
         (fit histograms -> monotone sigmoid calibration) then applied to the table.
    Returns `(prob_u8_by_stride, raw_prob_f32_by_stride, diagnostics)`.
    """
    strides = tuple(int(s) for s in strides)
    hits_tbl = {s: np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.float64) for s in strides}
    opp_tbl = {s: np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.float64) for s in strides}
    layer_hits = {s: np.zeros(N_MOE_LAYERS, dtype=np.float64) for s in strides}
    layer_opp = {s: np.zeros(N_MOE_LAYERS, dtype=np.float64) for s in strides}

    for sp in train_shards:
        _hdr, exp, flags = load_shard_expert_stream(sp, verify_checksum=verify_checksum)
        exp_i32 = exp.astype(np.int32)
        for stride in strides:
            for l, active, hit in _iter_stride_hit_pairs(exp_i32, flags, stride):
                opp_tbl[stride][l] += np.bincount(active, minlength=N_EXPERTS)
                hits_tbl[stride][l] += np.bincount(active[hit == 1], minlength=N_EXPERTS)
                layer_opp[stride][l] += float(active.size)
                layer_hits[stride][l] += float(hit.sum())
        del exp, flags, exp_i32

    raw_tables: Dict[int, np.ndarray] = {}
    for stride in strides:
        layer_prior = np.where(
            layer_opp[stride] > 0,
            (layer_hits[stride] + 1.0) / (layer_opp[stride] + 2.0),
            0.15,
        )
        prior = layer_prior[:, None]
        raw = (hits_tbl[stride] + prior_strength * prior) / (
            opp_tbl[stride] + prior_strength
        )
        raw_tables[stride] = np.clip(raw, 1e-4, 1.0 - 1e-4).astype(np.float32)

    # Second pass: calibration histograms on deterministic 10% rows per shard.
    bin_pos = {s: np.zeros(256, dtype=np.float64) for s in strides}
    bin_neg = {s: np.zeros(256, dtype=np.float64) for s in strides}
    for sp in train_shards:
        _hdr, exp, flags = load_shard_expert_stream(sp, verify_checksum=verify_checksum)
        exp_i32 = exp.astype(np.int32)
        n_tok = int(exp_i32.shape[0])
        for stride in strides:
            n_total = n_tok - stride
            if n_total <= 0:
                continue
            pref = _turn_end_prefix(flags)
            t = np.arange(0, n_total, dtype=np.int64)
            valid = (pref[t + stride] - pref[t]) == 0
            # deterministic calibration subset (~10% spread over rows)
            cal_rows = t[valid & ((t % 10) == 9)]
            if cal_rows.size == 0:
                continue
            future_rows = cal_rows + stride
            row_idx = np.arange(cal_rows.size, dtype=np.int64)[:, None]
            tbl = raw_tables[stride]
            for l in range(N_MOE_LAYERS):
                active = exp_i32[cal_rows, l, :].astype(np.int32)
                future = exp_i32[future_rows, l, :].astype(np.int32)
                bits = np.zeros((cal_rows.size, 8), dtype=np.uint64)
                np.bitwise_or.at(
                    bits,
                    (row_idx, future >> 6),
                    np.left_shift(np.uint64(1), (future & 63).astype(np.uint64)),
                )
                word = bits[row_idx, active >> 6]
                hit = ((word >> (active & 63).astype(np.uint64)) & np.uint64(1)).astype(np.int64)
                p_raw = tbl[l, active].reshape(-1)
                hit_f = hit.reshape(-1)
                bins = np.clip(np.rint(p_raw * 255.0), 0, 255).astype(np.int64)
                bin_pos[stride] += np.bincount(bins[hit_f == 1], minlength=256)
                bin_neg[stride] += np.bincount(bins[hit_f == 0], minlength=256)
        del exp, flags, exp_i32

    bins = np.arange(256, dtype=np.float64)
    diag: Dict[str, object] = {}
    out_u8: Dict[int, np.ndarray] = {}
    for stride in strides:
        a, b = _fit_platt_binned(bins, bin_pos[stride], bin_neg[stride])
        cal = _apply_platt_table(raw_tables[stride], a, b)
        out_u8[stride] = np.clip(np.rint(cal * 255.0), 0, 255).astype(np.uint8)
        n_opp = float(opp_tbl[stride].sum())
        n_hit = float(hits_tbl[stride].sum())
        diag[f"stride{stride}"] = {
            "target": f"future_hit at t+{stride} (no turn_end crossing)",
            "n_opportunities": int(n_opp),
            "base_rate": float(n_hit / n_opp) if n_opp > 0 else 0.0,
            "platt_a": a,
            "platt_b": b,
            "calibration_bin_pos_total": int(bin_pos[stride].sum()),
            "calibration_bin_neg_total": int(bin_neg[stride].sum()),
            "prior_strength": float(prior_strength),
        }
    return out_u8, raw_tables, diag


def fit_auxiliary_tables(
    train_shards: Sequence[Path],
    k_co: int = 4,
    deltas: Tuple[int, ...] = (2, 3, 4),
    *,
    coact_max_rows: int = 50_000,
    verify_checksum: bool = True,
) -> Tuple[LookaheadCoActTable, StrideReentryTable, ThinkSnapshotTable, np.ndarray, Dict[str, object]]:
    """Streams train shards to fit empirical base rates + all three auxiliary tables."""
    emp_counts = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.int64)
    total_tokens = 0
    co_counts: Dict[int, np.ndarray] = {
        d: np.zeros((N_MOE_LAYERS - d, N_EXPERTS, N_EXPERTS), dtype=np.uint32) for d in deltas
    }
    src_totals = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint32)
    think_ret_hits = np.zeros(N_MOE_LAYERS, dtype=np.float64)
    think_ret_opp = np.zeros(N_MOE_LAYERS, dtype=np.float64)
    post_think_counts = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint64)
    post_think_blocks = 0
    coact_rows_used = 0

    # Pre-count train tokens to distribute coact sampling budget deterministically.
    shard_sizes: List[int] = []
    for sp in train_shards:
        hdr, _exp, _flags = load_shard_expert_stream(sp, verify_checksum=verify_checksum)
        shard_sizes.append(int(hdr.n_tokens))
    total_all = max(1, sum(shard_sizes))

    for sp, n_sh in zip(train_shards, shard_sizes):
        _hdr, exp_u16, flags = load_shard_expert_stream(sp, verify_checksum=verify_checksum)
        exp = exp_u16.astype(np.int32)
        n = int(exp.shape[0])
        total_tokens += n
        for l in range(N_MOE_LAYERS):
            bc = np.bincount(exp[:, l, :].ravel(), minlength=N_EXPERTS)
            emp_counts[l] += bc
            src_totals[l] += bc.astype(np.uint32)

        budget = max(1, int(round(coact_max_rows * (n / float(total_all)))))
        step = max(1, n // budget) if n > budget else 1
        rows_sub = np.arange(0, n, step, dtype=np.int64)
        if rows_sub.size > budget:
            rows_sub = rows_sub[:budget]
        coact_rows_used += int(rows_sub.size)
        for d in deltas:
            if n <= d:
                continue
            rows_d = rows_sub[rows_sub + d < n]
            if rows_d.size == 0:
                continue
            for l in range(N_MOE_LAYERS - d):
                s_ids = exp[rows_d, l, :4].astype(np.int64)
                t_ids = exp[rows_d + d, l, :4].astype(np.int64)
                keys = (s_ids[:, :, None] * N_EXPERTS + t_ids[:, None, :]).reshape(-1)
                cnt = np.bincount(keys, minlength=N_EXPERTS * N_EXPERTS)
                co_counts[d][l] += cnt.reshape(N_EXPERTS, N_EXPERTS).astype(np.uint32)

        # Think-return snapshot events (only at explicit think_start/think_end flags).
        start_idx = np.nonzero(flags & FLAG_THINK_START)[0]
        end_idx = np.nonzero(flags & FLAG_THINK_END)[0]
        saved_pre: Optional[np.ndarray] = None
        s_i = e_i = 0
        for t in range(n):
            fl = int(flags[t])
            if fl & FLAG_TURN_END:
                saved_pre = None
            if fl & FLAG_THINK_START and t > 0:
                saved_pre = exp[t - 1]
            if fl & FLAG_THINK_END and t + 1 < n:
                end_win = min(n, t + 17)
                te_in = np.nonzero(flags[t + 1 : end_win] & FLAG_TURN_END)[0]
                if te_in.size > 0:
                    end_win = t + 1 + int(te_in[0]) + 1
                if end_win > t + 1:
                    post_think_blocks += 1
                    for l in range(N_MOE_LAYERS):
                        uniq_post = np.unique(exp[t + 1 : end_win, l, :])
                        post_think_counts[l, uniq_post] += 1
                        if saved_pre is not None:
                            pre_set = set(saved_pre[l].tolist())
                            hits = sum(1 for e in uniq_post.tolist() if e in pre_set)
                            think_ret_hits[l] += hits
                            think_ret_opp[l] += len(pre_set)
                saved_pre = None
        del exp, exp_u16, flags

    emp_rates = emp_counts.astype(np.float64) / max(1, total_tokens)

    la_ids: Dict[int, np.ndarray] = {}
    la_probs: Dict[int, np.ndarray] = {}
    for d in deltas:
        n_l = N_MOE_LAYERS - d
        ids_arr = np.zeros((n_l, N_EXPERTS, k_co), dtype=np.uint16)
        pr_arr = np.zeros((n_l, N_EXPERTS, k_co), dtype=np.uint8)
        tbl = co_counts[d]
        for l in range(n_l):
            denom = np.maximum(src_totals[l].astype(np.float32), 1.0) * 0.4 + 4.0
            probs = np.clip(tbl[l].astype(np.float32) / denom[:, None], 0.0, 1.0)
            top_idx = np.argpartition(probs, -k_co, axis=-1)[:, -k_co:]
            row_i = np.arange(N_EXPERTS)[:, None]
            top_v = probs[row_i, top_idx]
            order = np.argsort(-top_v, axis=-1)
            ids_arr[l] = top_idx[row_i, order].astype(np.uint16)
            pr_arr[l] = np.clip(np.rint(top_v[row_i, order] * 255.0), 0, 255).astype(np.uint8)
        la_ids[d] = ids_arr
        la_probs[d] = pr_arr
    lookahead = LookaheadCoActTable(k_co=k_co, deltas=deltas, ids=la_ids, probs=la_probs)

    stride_u8, stride_raw, stride_diag = fit_stride_reentry_tables(
        train_shards, strides=(16, 32), verify_checksum=verify_checksum
    )
    stride_tbl = StrideReentryTable(
        stride16_prob_u8=stride_u8[16],
        stride32_prob_u8=stride_u8[32],
    )

    alpha_ret = np.where(
        think_ret_opp > 0,
        np.clip(think_ret_hits / np.maximum(think_ret_opp, 1.0), 0.05, 0.95),
        0.35,
    ).astype(np.float16)
    post_p = (
        (post_think_counts.astype(np.float64) + emp_rates) / (post_think_blocks + 1.0)
        if post_think_blocks > 0
        else emp_rates
    )
    think_tbl = ThinkSnapshotTable(
        alpha_return=alpha_ret,
        post_think_prior_u8=np.clip(np.rint(post_p * 255.0), 0, 255).astype(np.uint8),
    )
    diag = {
        "total_train_tokens": int(total_tokens),
        "coact_sample_rows": int(coact_rows_used),
        "post_think_blocks": int(post_think_blocks),
        **stride_diag,
    }
    return lookahead, stride_tbl, think_tbl, emp_rates, diag


def compute_empirical_rates(train_shards: Sequence[Path], verify_checksum: bool = True) -> np.ndarray:
    emp_counts = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.int64)
    n_tok = 0
    for sp in train_shards:
        _hdr, exp, _flags = load_shard_expert_stream(sp, verify_checksum=verify_checksum)
        ex = exp.astype(np.int32)
        n_tok += int(ex.shape[0])
        for l in range(N_MOE_LAYERS):
            emp_counts[l] += np.bincount(ex[:, l, :].ravel(), minlength=N_EXPERTS)
    return emp_counts.astype(np.float64) / max(1, n_tok)


# ---------------------------------------------------------------------------
# Input Normalization & Optional v7.nc16 Router-Aligned Initialization
# ---------------------------------------------------------------------------


def compute_channel_scale(
    train_shards: Sequence[Path],
    max_rows: int = 32768,
    verify_checksum: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Streams train hidden windows to compute robust per-channel RMS normalization."""
    sum_sq = np.zeros(H_DIM, dtype=np.float64)
    count = 0
    for sp in train_shards:
        if count >= max_rows:
            break
        reader = StreamingShardReader(sp, verify_checksum=verify_checksum)
        try:
            h_rows = reader.n_h_rows
            step = max(1, h_rows // max(256, max_rows // max(1, len(train_shards))))
            for rs in range(0, h_rows, step):
                re = min(h_rows, rs + 1)
                x = reader.decode_h_rows(rs, re)[0]
                sum_sq += x.astype(np.float64) ** 2
                count += 1
                if count >= max_rows:
                    break
        finally:
            reader.close()
    if count == 0:
        return np.ones(H_DIM, dtype=np.float32), {"rows_sampled": 0, "rms_min": 1.0, "rms_max": 1.0}
    rms = np.sqrt(np.maximum(sum_sq / float(count), 1e-12))
    med = float(np.median(rms))
    clipped = np.clip(rms, max(med * 1e-3, 1e-6), max(med * 1e3, 1e-3))
    scale = (clipped / max(float(np.mean(clipped)), 1e-6)).astype(np.float32)
    diag = {
        "rows_sampled": int(count),
        "rms_min": float(rms.min()),
        "rms_max": float(rms.max()),
        "rms_median": med,
        "channel_scale_min": float(scale.min()),
        "channel_scale_max": float(scale.max()),
    }
    return scale, diag


def try_load_router_alignment_from_nc16(
    nc16_path: Path,
    rank: int,
    channel_scale: Optional[np.ndarray],
    *,
    n_iters: int = 8,
) -> Tuple[Optional[Dict[str, object]], Dict[str, object]]:
    """Reads v7.nc16 per-MoE `gate.weight`/`router_biases` if readable and builds aligned init.

    Cleanly reports skipped status if the v7 repack shared library or archive is unavailable.
    """
    p = Path(nc16_path)
    so_path = REPO_ROOT / "runtime" / "build" / "libnc16_v7_npu_repack.so"
    if not p.is_file():
        return None, {"applied": False, "reason": f"nc16 archive missing: {p}"}
    if not so_path.is_file():
        return None, {"applied": False, "reason": f"v7 dense decode library not built: {so_path}"}
    import ctypes

    try:
        cdll = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        f32_p = ctypes.POINTER(ctypes.c_float)
        cdll.nc16_v7_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        cdll.nc16_v7_repack_open.restype = vp
        cdll.nc16_v7_repack_close.argtypes = [vp]
        cdll.nc16_v7_repack_close.restype = None
        cdll.nc16_v7_repack_last_error.argtypes = []
        cdll.nc16_v7_repack_last_error.restype = ctypes.c_char_p
        cdll.nc16_v7_dense_shape.argtypes = [vp, ctypes.c_char_p, u32_p, u32_p]
        cdll.nc16_v7_dense_shape.restype = ctypes.c_int
        cdll.nc16_v7_decode_dense_f32.argtypes = [
            vp,
            ctypes.c_char_p,
            f32_p,
            ctypes.c_size_t,
            u32_p,
            u32_p,
        ]
        cdll.nc16_v7_decode_dense_f32.restype = ctypes.c_int
        ctx = cdll.nc16_v7_repack_open(str(p).encode("utf-8"), 8)
        if not ctx:
            err = cdll.nc16_v7_repack_last_error()
            raise RuntimeError(err.decode("utf-8", "replace") if err else "nc16_v7_repack_open failed")
    except Exception as exc:  # pragma: no cover - depends on live build artifacts
        return None, {"applied": False, "reason": f"failed to open v7 dense decoder: {exc}"}

    def _decode_dense_f32(name: str) -> np.ndarray:
        n_c = ctypes.c_uint32(0)
        k_c = ctypes.c_uint32(0)
        rc = cdll.nc16_v7_dense_shape(ctx, name.encode("utf-8"), ctypes.byref(n_c), ctypes.byref(k_c))
        if rc != 0:
            err = cdll.nc16_v7_repack_last_error()
            raise RuntimeError(f"dense_shape({name}) rc={rc}: {err.decode('utf-8', 'replace') if err else ''}")
        n_v, k_v = int(n_c.value), int(k_c.value)
        elems = n_v * max(1, k_v)
        buf = np.empty(elems, dtype=np.float32)
        rc = cdll.nc16_v7_decode_dense_f32(
            ctx,
            name.encode("utf-8"),
            buf.ctypes.data_as(f32_p),
            elems,
            ctypes.byref(n_c),
            ctypes.byref(k_c),
        )
        if rc != 0:
            err = cdll.nc16_v7_repack_last_error()
            raise RuntimeError(f"decode_dense_f32({name}) rc={rc}: {err.decode('utf-8', 'replace') if err else ''}")
        return buf.reshape(n_v, k_v) if k_v > 1 else buf.reshape(n_v)

    try:
        schedule = [s for s in parse_layer_schedule() if s.moe_idx >= 0]
        schedule.sort(key=lambda s: s.moe_idx)
        cov = np.zeros((H_DIM, H_DIM), dtype=np.float32)
        gates: List[np.ndarray] = []
        bias_shifts: List[np.ndarray] = []
        for spec in schedule:
            g = np.asarray(_decode_dense_f32(f"layers.{spec.sub_idx}.gate.weight"), dtype=np.float32)
            if g.shape != (N_EXPERTS, H_DIM):
                raise RuntimeError(f"unexpected gate shape {g.shape} at sublayer {spec.sub_idx}")
            if channel_scale is not None:
                g = g * channel_scale[None, :]
            cov += g.T @ g
            gates.append(g)
            try:
                rb = np.asarray(_decode_dense_f32(f"layers.{spec.sub_idx}.router_biases"), dtype=np.float32)
                if rb.size == N_EXPERTS:
                    rb = rb - float(np.mean(rb))
                    bias_shifts.append(rb)
                else:
                    bias_shifts.append(np.zeros(N_EXPERTS, dtype=np.float32))
            except Exception:
                bias_shifts.append(np.zeros(N_EXPERTS, dtype=np.float32))
        rng = np.random.default_rng(1018)
        q = rng.standard_normal((H_DIM, rank)).astype(np.float32)
        q, _ = np.linalg.qr(q)
        for _ in range(max(1, int(n_iters))):
            z = cov @ q
            q, _ = np.linalg.qr(z)
        small = q.T @ cov @ q
        evals, evecs = np.linalg.eigh(small)
        order = np.argsort(-evals)[:rank]
        u = q @ evecs[:, order]  # [dim, rank]
        w_shared = (u.T * math.sqrt(H_DIM)).astype(np.float32)  # [rank, dim]
        w_route = np.zeros((N_MOE_LAYERS, N_EXPERTS, rank), dtype=np.float32)
        target_std = 1.0 / math.sqrt(max(1, rank))
        for l in range(min(N_MOE_LAYERS, len(gates))):
            proj = gates[l] @ u  # [512, rank]
            sd = float(np.std(proj))
            if sd > 1e-8:
                proj = proj * np.float32(target_std / sd)
            w_route[l] = proj
        bias_shift = (
            np.stack(bias_shifts[:N_MOE_LAYERS], axis=0) * 0.5
            if len(bias_shifts) >= N_MOE_LAYERS
            else np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
        )
        return (
            {
                "w_shared": w_shared,
                "w_route": w_route.reshape(N_MOE_LAYERS * N_EXPERTS, rank),
                "bias_shift": bias_shift.reshape(N_MOE_LAYERS * N_EXPERTS),
            },
            {
                "applied": True,
                "reason": "v7.nc16 gate.weight/router_biases decoded via pure-CPU ctypes (no NPU/accel0)",
                "n_layers": len(gates),
                "rank": int(rank),
                "power_iters": int(n_iters),
            },
        )
    except Exception as exc:  # pragma: no cover
        return None, {"applied": False, "reason": f"router alignment failed: {exc}"}
    finally:
        try:
            cdll.nc16_v7_repack_close(ctx)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Pure-NumPy Trainer: Asymmetric/Focal BCE + Top-k Ranking + AdamW
# ---------------------------------------------------------------------------


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


def _fake_quant_rows_i8(x: np.ndarray) -> np.ndarray:
    """Exact per-row symmetric INT8 quantize-dequantize matching CrystalBallHead input."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    amax = np.max(np.abs(xf), axis=-1, keepdims=True)
    scale = np.where(amax > 1e-12, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    inv_s = np.where(amax > 1e-12, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(xf * inv_s), -127.0, 127.0).astype(np.float32)
    return (q * scale).astype(np.float32)


class NumpyCrystalBallTrainer:
    """Exact pure-NumPy factorized router-predictor with upgraded loss and AdamW."""

    def __init__(
        self,
        *,
        dim: int = H_DIM,
        rank: int = DEFAULT_RANK,
        n_moe_layers: int = N_MOE_LAYERS,
        n_experts: int = N_EXPERTS,
        rms_eps: float = DEFAULT_RMS_EPS,
        emp_rates: Optional[np.ndarray] = None,
        seed: int = 1018,
        channel_scale: Optional[np.ndarray] = None,
    ):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.rank = rank
        self.n_moe_layers = n_moe_layers
        self.n_experts = n_experts
        self.rms_eps = rms_eps
        self.out_dim = n_moe_layers * n_experts
        self.channel_scale = (
            np.asarray(channel_scale, dtype=np.float32) if channel_scale is not None else np.ones(dim, dtype=np.float32)
        )
        bound = math.sqrt(1.0 / dim)
        self.w_shared = rng.uniform(-bound, bound, size=(rank, dim)).astype(np.float32)
        self.norm_weight = np.ones(rank, dtype=np.float32)
        self.w_route = (rng.standard_normal((self.out_dim, rank)) / math.sqrt(rank)).astype(np.float32)
        if emp_rates is not None:
            p = np.clip(emp_rates.astype(np.float64), 1e-4, 1.0 - 1e-4)
            self.b_route = np.log(p / (1.0 - p)).astype(np.float32).reshape(self.out_dim)
        else:
            self.b_route = np.full(self.out_dim, -3.9, dtype=np.float32)
        self._m = [np.zeros_like(p) for p in self._params()]
        self._v = [np.zeros_like(p) for p in self._params()]
        self._step = 0

    def _params(self) -> List[np.ndarray]:
        return [self.w_shared, self.norm_weight, self.w_route, self.b_route]

    def clone_weights(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.w_shared.copy(),
            self.norm_weight.copy(),
            self.w_route.copy(),
            self.b_route.copy(),
        )

    def load_weights(self, state: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
        self.w_shared[:] = state[0]
        self.norm_weight[:] = state[1]
        self.w_route[:] = state[2]
        self.b_route[:] = state[3]

    def forward_and_cache(
        self,
        x: np.ndarray,
        *,
        fake_quant_input: bool = False,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        x_raw = np.ascontiguousarray(x, dtype=np.float32)
        if fake_quant_input:
            x_raw = _fake_quant_rows_i8(x_raw)
        x_use = (x_raw / self.channel_scale[None, :]).astype(np.float32)
        u = x_use @ self.w_shared.T
        rms = np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + self.rms_eps).astype(np.float32)
        u_hat = u / rms
        v = u_hat * self.norm_weight[None, :]
        sig_v = _sigmoid_np(v)
        z = (v * sig_v).astype(np.float32)
        logits = z @ self.w_route.T + self.b_route[None, :]
        return logits, (x_use, u_hat, rms, v, sig_v, z)

    def predict_batched(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        n = int(x.shape[0])
        out = np.empty((n, self.n_moe_layers, self.n_experts), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            lg, _ = self.forward_and_cache(x[s:e])
            out[s:e] = lg.reshape(e - s, self.n_moe_layers, self.n_experts)
        return out

    def loss_and_grads(
        self,
        x: np.ndarray,
        y_ids: Optional[np.ndarray] = None,
        layer_w_flat: Optional[np.ndarray] = None,
        *,
        y_soft: Optional[np.ndarray] = None,
        focal_gamma: float = 1.0,
        gamma_pos: Optional[float] = None,
        gamma_neg: Optional[float] = None,
        pos_weight: float = 1.5,
        neg_weight: float = 1.0,
        ranking_weight: float = 0.25,
        fake_quant_input: bool = False,
        resident_mask: Optional[np.ndarray] = None,
        ttnu: Optional[np.ndarray] = None,
        cold_tail_item: Optional[np.ndarray] = None,
        cold_tail_weight: float = 0.0,
        evict_rank_weight: float = 0.0,
        evict_horizon: int = 64,
        evict_temperature: float = 4.0,
    ) -> Tuple[float, List[np.ndarray]]:
        """Weighted asymmetric/focal BCE + ranking + cold-tail miss + Belady eviction losses."""
        B = int(x.shape[0])
        logits, (x_in, u_hat, rms, v, sig_v, z) = self.forward_and_cache(
            x, fake_quant_input=fake_quant_input
        )
        if y_soft is None:
            if y_ids is None:
                raise ValueError("provide y_ids or y_soft")
            y = np.zeros((B, self.n_moe_layers, self.n_experts), dtype=np.float32)
            bi = np.arange(B)[:, None, None]
            li = np.arange(self.n_moe_layers)[None, :, None]
            if y_ids.ndim == 3 and y_ids.shape[-1] == self.n_experts:
                y = (y_ids > 0).astype(np.float32)
            else:
                y[bi, li, y_ids.astype(np.int64)] = 1.0
        else:
            y = np.ascontiguousarray(y_soft, dtype=np.float32)
        y_flat = y.reshape(B, self.out_dim)
        lw = (
            np.ones(self.out_dim, dtype=np.float32)
            if layer_w_flat is None
            else np.asarray(layer_w_flat, dtype=np.float32).reshape(self.out_dim)
        )
        gp = float(focal_gamma if gamma_pos is None else gamma_pos)
        gn = float(focal_gamma if gamma_neg is None else gamma_neg)

        z_clip = np.clip(logits, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z_clip))
        q = 1.0 - p
        logp = -np.logaddexp(0.0, -z_clip)
        logq = -np.logaddexp(0.0, z_clip)
        loss_pos = np.float32(pos_weight) * y_flat * (q ** gp) * (-logp)
        loss_neg = np.float32(neg_weight) * (1.0 - y_flat) * (p ** gn) * (-logq)
        bce_item = (loss_pos + loss_neg) * lw[None, :]
        bce_loss = float(np.mean(bce_item))
        dpos = np.float32(pos_weight) * (q ** gp) * (gp * p * logp - q)
        dneg = np.float32(neg_weight) * (p ** gn) * (p - gn * q * logq)
        inv_n = np.float32(1.0 / max(1, B * self.out_dim))
        dbce_item = (y_flat * dpos + (1.0 - y_flat) * dneg) * lw[None, :]
        dlogits = (dbce_item * inv_n).astype(np.float32)

        rank_loss = 0.0
        if ranking_weight > 0.0:
            z3 = logits.reshape(B, self.n_moe_layers, self.n_experts)
            y3 = y
            pos_mask = y3 > 0.5
            has_pos = np.any(pos_mask, axis=-1)
            lse_all = np.logaddexp.reduce(z3, axis=-1)
            neg_inf = np.float32(-1e30)
            masked = np.where(pos_mask, z3, neg_inf)
            lse_pos = np.logaddexp.reduce(masked, axis=-1)
            valid = has_pos.astype(np.float32)
            loss_rank = (lse_all - lse_pos) * valid  # [B,L]
            lw_l = lw.reshape(self.n_moe_layers, self.n_experts).mean(axis=1)
            rank_denom = float(max(1, B * self.n_moe_layers))
            rank_loss = float(
                (loss_rank * lw_l[None, :]).sum() / (rank_denom * float(self.n_experts))
            )
            soft_all = np.exp(z3 - lse_all[:, :, None]).astype(np.float32)
            pos_soft = np.where(pos_mask, np.exp(z3 - lse_pos[:, :, None]), 0.0).astype(np.float32)
            d_rank = (soft_all - pos_soft) * valid[:, :, None] * lw_l[None, :, None]
            dlogits += (
                np.float32(ranking_weight / (rank_denom * float(self.n_experts))) * d_rank
            ).reshape(B, self.out_dim)

        # Miss-only cold-tail prefetch masking: auxiliary BCE restricted to
        # cold-tail experts that are not resident in the simulated cache.
        cold_loss = 0.0
        if (
            cold_tail_weight > 0.0
            and resident_mask is not None
            and cold_tail_item is not None
        ):
            res = np.asarray(resident_mask, dtype=np.float32).reshape(
                B, self.n_moe_layers, self.n_experts
            )
            ct = np.asarray(cold_tail_item, dtype=np.float32).reshape(
                self.n_moe_layers, self.n_experts
            )
            cold_mask = ((1.0 - res) * ct[None, :, :]).reshape(B, self.out_dim)
            denom = float(max(1.0, float(cold_mask.sum())))
            cold_loss = float(np.sum(cold_mask * bce_item) / denom)
            dlogits += (
                np.float32(cold_tail_weight)
                * (cold_mask * dbce_item / np.float32(denom))
            ).astype(np.float32)

        # Resident Belady time-to-next-use eviction ranking loss: listwise
        # cross-entropy over resident experts with target softmax(-ttnu/T).
        evict_loss = 0.0
        if (
            evict_rank_weight > 0.0
            and resident_mask is not None
            and ttnu is not None
        ):
            res = np.asarray(resident_mask, dtype=np.float32).reshape(
                B, self.n_moe_layers, self.n_experts
            )
            tt = np.asarray(ttnu, dtype=np.float32).reshape(
                B, self.n_moe_layers, self.n_experts
            )
            tt = np.minimum(tt, np.float32(evict_horizon + 1))
            res_bool = res > 0.5
            valid = np.any(res_bool, axis=-1)
            n_valid = int(valid.sum())
            if n_valid > 0:
                z3 = logits.reshape(B, self.n_moe_layers, self.n_experts)
                neg_inf = np.float32(-1e30)
                masked_logits = np.where(res_bool, z3, neg_inf)
                lse = np.logaddexp.reduce(masked_logits, axis=-1)
                model_logp = masked_logits - lse[:, :, None]
                model_soft = np.where(
                    res_bool, np.exp(model_logp), 0.0
                ).astype(np.float32)
                target_logits = np.where(
                    res_bool, -tt / np.float32(max(1e-6, evict_temperature)), neg_inf
                )
                lse_t = np.logaddexp.reduce(target_logits, axis=-1)
                target = np.where(
                    res_bool, np.exp(target_logits - lse_t[:, :, None]), 0.0
                ).astype(np.float32)
                valid_f = valid.astype(np.float32)
                evict_loss = float(
                    -np.sum(target * model_logp * valid_f[:, :, None]) / float(n_valid)
                )
                d_evict = (
                    (model_soft - target)
                    * valid_f[:, :, None]
                    / np.float32(n_valid)
                ).reshape(B, self.out_dim)
                dlogits += (
                    np.float32(evict_rank_weight) * d_evict
                ).astype(np.float32)

        loss = (
            bce_loss
            + float(ranking_weight) * rank_loss
            + float(cold_tail_weight) * cold_loss
            + float(evict_rank_weight) * evict_loss
        )
        db_route = dlogits.sum(axis=0)
        dW_route = dlogits.T @ z
        dz = dlogits @ self.w_route
        dsilu = sig_v * (1.0 + v * (1.0 - sig_v))
        dv = (dz * dsilu).astype(np.float32)
        dnorm_w = np.sum(dv * u_hat, axis=0)
        du_hat = dv * self.norm_weight[None, :]
        dot_mean = np.mean(du_hat * u_hat, axis=-1, keepdims=True)
        du = ((du_hat - u_hat * dot_mean) / rms).astype(np.float32)
        dW_shared = du.T @ x_in
        return loss, [dW_shared, dnorm_w, dW_route, db_route]

    def step_adamw(
        self,
        grads: Sequence[np.ndarray],
        lr: float,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        norm_sq = sum(float(np.sum(g * g)) for g in grads)
        gnorm = math.sqrt(norm_sq)
        scale = (max_grad_norm / (gnorm + 1e-6)) if gnorm > max_grad_norm else 1.0
        self._step += 1
        bc1 = 1.0 - beta1 ** self._step
        bc2 = 1.0 - beta2 ** self._step
        step_size = lr / bc1
        params = self._params()
        decays = (weight_decay, 0.0, weight_decay, 0.0)
        for i, (p, g, wd) in enumerate(zip(params, grads, decays)):
            if scale != 1.0:
                g = g * np.float32(scale)
            if wd > 0.0:
                p *= np.float32(1.0 - lr * wd)
            m = self._m[i]
            v = self._v[i]
            m *= np.float32(beta1)
            m += np.float32(1.0 - beta1) * g
            v *= np.float32(beta2)
            v += np.float32(1.0 - beta2) * (g * g)
            denom = np.sqrt(v / np.float32(bc2)) + np.float32(eps)
            p -= np.float32(step_size) * (m / denom)


# ---------------------------------------------------------------------------
# Streaming Evaluation Accumulators & Exact Metrics
# ---------------------------------------------------------------------------


class StreamingEvalAccum:
    """Memory-constant streaming Recall@K, Precision@K, and BCE accumulator."""

    def __init__(self, ks: Tuple[int, ...] = (10, 16, 20, 32)):
        self.ks = ks
        self.max_k = max(ks)
        self.recall_sums = {k: 0.0 for k in ks}
        self.prec_sums = {k: 0.0 for k in ks}
        self.bce_sum = 0.0
        self.total_rows = 0

    def update(self, lg: np.ndarray, ex: np.ndarray) -> None:
        c = int(lg.shape[0])
        if c == 0:
            return
        ex_i = ex.astype(np.int64)
        y = np.zeros((c, N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
        ci = np.arange(c)[:, None, None]
        li = np.arange(N_MOE_LAYERS)[None, :, None]
        y[ci, li, ex_i] = 1.0
        lg32 = lg.astype(np.float32)
        bce = np.maximum(lg32, 0.0) - lg32 * y + np.log1p(np.exp(-np.abs(lg32)))
        self.bce_sum += float(bce.mean() * (c * N_MOE_LAYERS))
        part = np.argpartition(lg32, -self.max_k, axis=-1)[:, :, -self.max_k :]
        vals = lg32[ci, li, part]
        order = np.argsort(-vals, axis=-1)
        top_sorted = part[ci, li, order]
        hits_sorted = y[ci, li, top_sorted]
        cum_hits = np.cumsum(hits_sorted, axis=-1)
        for k in self.ks:
            h_k = cum_hits[:, :, k - 1]
            self.recall_sums[k] += float(np.sum(h_k / float(TOPK_EXPERTS)))
            self.prec_sums[k] += float(np.sum(h_k / float(k)))
        self.total_rows += c * N_MOE_LAYERS

    def finalize(self) -> Dict[str, float]:
        denom = max(1, self.total_rows)
        out: Dict[str, float] = {"bce": self.bce_sum / denom}
        for k in self.ks:
            out[f"recall@{k}"] = self.recall_sums[k] / denom
            out[f"precision@{k}"] = self.prec_sums[k] / denom
        return out


def evaluate_predictions(
    logits_np: np.ndarray,
    expert_ids: np.ndarray,
    ks: Tuple[int, ...] = (10, 16, 20, 32),
) -> Dict[str, float]:
    acc = StreamingEvalAccum(ks=ks)
    n = int(logits_np.shape[0])
    for s in range(0, n, 256):
        e = min(n, s + 256)
        acc.update(logits_np[s:e], expert_ids[s:e])
    return acc.finalize()


def evaluate_block_union_recall(
    head: CrystalBallHead,
    x_h: np.ndarray,
    y_exp: np.ndarray,
    block_k: int = 16,
    theta_w1: float = DEFAULT_THETA_W1,
) -> Dict[str, float]:
    """Backward-compatible in-memory block-union evaluation helper."""
    n = int(x_h.shape[0])
    n_blocks = n // block_k
    if n_blocks == 0:
        return {"union_recall": 0.0, "union_precision": 0.0, "n_blocks": 0}
    rec_list: List[float] = []
    prec_list: List[float] = []
    w_ones = np.ones(block_k, dtype=np.float32)
    l_idx = np.arange(N_MOE_LAYERS, dtype=np.int64)[None, :, None]
    for bi in range(n_blocks):
        s = bi * block_k
        e = s + block_k
        ls, es, _ps, _ = head.score_cold_union(x_h[s:e], path_weights=w_ones, theta_w1=theta_w1)
        true_mask = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=bool)
        true_mask[l_idx, y_exp[s:e].astype(np.int64)] = True
        true_size = int(true_mask.sum())
        hits = int(np.count_nonzero(true_mask[ls.astype(np.int64), es.astype(np.int64)]))
        rec_list.append(hits / max(1, true_size))
        prec_list.append(hits / max(1, int(ls.size)))
    return {
        "union_recall": float(statistics.mean(rec_list)),
        "union_precision": float(statistics.mean(prec_list)),
        "n_blocks": int(n_blocks),
    }


def _iter_k1_eval_windows(
    shards: Sequence[Path],
    *,
    window_rows: int = 1024,
    target_offset: int = 1,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yields `(x[rows], y_ids[rows])` batches for strictly causal K=1 evaluation."""
    for sp in shards:
        key = str(sp)
        do_verify = verify_checksum and (verified_paths is None or key not in verified_paths)
        reader = StreamingShardReader(sp, verify_checksum=do_verify)
        if verified_paths is not None:
            verified_paths.add(key)
        try:
            h_stride = int(reader.hdr.h_stride)
            n_tok = reader.n_tokens
            for rs in range(0, reader.n_h_rows, window_rows):
                re = min(reader.n_h_rows, rs + window_rows)
                h_rows = np.arange(rs, re, dtype=np.int64)
                tok_anchor = h_rows * h_stride
                valid = _horizon_valid_mask(reader.flags, tok_anchor, 1, target_offset=target_offset)
                if not np.any(valid):
                    continue
                sel = np.nonzero(valid)[0]
                x = reader.decode_h_rows(rs, re)[sel]
                tgt_tok = tok_anchor[sel] + target_offset
                yield x, reader.expert_ids[tgt_tok]
        finally:
            reader.close()


def evaluate_streaming_split(
    shards: Sequence[Path],
    predict_fn: Callable[[np.ndarray], np.ndarray],
    *,
    batch_size: int = 256,
    target_offset: int = 1,
    max_rows: int = 0,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
    return_logits_stats: Optional[Dict[str, float]] = None,
    compare_logits_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    secondary_metrics_out: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Streams all shards, batching model forward and accumulating OOS metrics."""
    acc = StreamingEvalAccum(ks=(10, 16, 20, 32))
    secondary_acc = (
        StreamingEvalAccum(ks=(10, 16, 20, 32))
        if (compare_logits_fn is not None and secondary_metrics_out is not None)
        else None
    )
    total = 0
    parity: Dict[str, float] = {}
    if compare_logits_fn is not None:
        if return_logits_stats is not None:
            parity = return_logits_stats
        parity.setdefault("dot", 0.0)
        parity.setdefault("norm_a2", 0.0)
        parity.setdefault("norm_b2", 0.0)
        parity.setdefault("abs_diff_sum", 0.0)
        parity.setdefault("abs_diff_cnt", 0.0)
        parity.setdefault("abs_diff_max", 0.0)
    for x_win, y_win in _iter_k1_eval_windows(
        shards,
        window_rows=max(256, batch_size),
        target_offset=target_offset,
        verify_checksum=verify_checksum,
        verified_paths=verified_paths,
    ):
        n = int(x_win.shape[0])
        for s in range(0, n, batch_size):
            if max_rows > 0 and total >= max_rows:
                break
            e = min(n, s + batch_size)
            if max_rows > 0:
                e = min(e, s + (max_rows - total))
            bx = x_win[s:e]
            by = y_win[s:e]
            lg = predict_fn(bx)
            acc.update(lg, by)
            if compare_logits_fn is not None:
                lg2 = compare_logits_fn(bx)
                if secondary_acc is not None:
                    secondary_acc.update(lg2, by)
                a = lg.astype(np.float64).ravel()
                b = lg2.astype(np.float64).ravel()
                parity["dot"] += float(np.dot(a, b))
                parity["norm_a2"] += float(np.dot(a, a))
                parity["norm_b2"] += float(np.dot(b, b))
                d = np.abs(lg - lg2)
                parity["abs_diff_sum"] += float(d.sum())
                parity["abs_diff_cnt"] += float(d.size)
                parity["abs_diff_max"] = max(float(parity["abs_diff_max"]), float(d.max()))
            total += int(e - s)
        if max_rows > 0 and total >= max_rows:
            break
    out = acc.finalize()
    out["n_rows"] = int(acc.total_rows // max(1, N_MOE_LAYERS))
    if secondary_acc is not None and secondary_metrics_out is not None:
        sec = secondary_acc.finalize()
        sec["n_rows"] = int(secondary_acc.total_rows // max(1, N_MOE_LAYERS))
        secondary_metrics_out.update(sec)
    if compare_logits_fn is not None:
        out["_parity"] = parity
    return out


def _auroc_brier_from_hist(
    pos: np.ndarray,
    neg: np.ndarray,
    brier_sum: float,
    n: int,
) -> Dict[str, float]:
    pos = pos.astype(np.float64)
    neg = neg.astype(np.float64)
    p_tot = float(pos.sum())
    n_tot = float(neg.sum())
    if p_tot <= 0.0 or n_tot <= 0.0:
        auroc = 0.5
    else:
        neg_cum = 0.0
        conc = 0.0
        for b in range(256):
            conc += pos[b] * (neg_cum + 0.5 * neg[b])
            neg_cum += neg[b]
        auroc = conc / (p_tot * n_tot)
    return {
        "auroc": float(auroc),
        "brier": float(brier_sum / max(1, n)),
        "n_samples": int(n),
        "base_rate": float(p_tot / max(1, p_tot + n_tot)),
    }


def evaluate_stride_p_next_streaming(
    shards: Sequence[Path],
    head: CrystalBallHead,
    *,
    stride: int = 32,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
) -> Dict[str, float]:
    """Streams OOS stride-p_next AUROC/Brier against exact future-hit targets."""
    if stride <= 16:
        tbl = head.stride_reentry.stride16_prob_u8 if head.stride_reentry is not None else None
    else:
        tbl = head.stride_reentry.stride32_prob_u8 if head.stride_reentry is not None else None
    if tbl is None:
        return {"auroc": 0.5, "brier": 0.0, "n_samples": 0, "base_rate": 0.0, "available": False}
    pos = np.zeros(256, dtype=np.float64)
    neg = np.zeros(256, dtype=np.float64)
    brier_sum = 0.0
    n = 0
    for sp in shards:
        key = str(sp)
        do_verify = verify_checksum and (verified_paths is None or key not in verified_paths)
        _hdr, exp_u16, flags = load_shard_expert_stream(sp, verify_checksum=do_verify)
        if verified_paths is not None:
            verified_paths.add(key)
        exp_i32 = exp_u16.astype(np.int32)
        for l, active, hit in _iter_stride_hit_pairs(exp_i32, flags, stride):
            scores_u8 = tbl[l, active]
            pos += np.bincount(scores_u8[hit == 1], minlength=256)
            neg += np.bincount(scores_u8[hit == 0], minlength=256)
            p = scores_u8.astype(np.float32) / 255.0
            brier_sum += float(np.sum((p - hit.astype(np.float32)) ** 2))
            n += int(hit.size)
        del exp_u16, exp_i32, flags
    out = _auroc_brier_from_hist(pos, neg, brier_sum, n)
    out["available"] = True
    out["stride"] = int(stride)
    return out


def evaluate_block_union_streaming(
    shards: Sequence[Path],
    head: CrystalBallHead,
    *,
    block_k: int = 16,
    theta_w1: float = DEFAULT_THETA_W1,
    target_offset: int = 1,
    batch_blocks: int = 32,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
) -> Dict[str, float]:
    """Streams live verify_k-style block-union recall/precision for horizon `block_k`."""
    rec_sum = 0.0
    prec_sum = 0.0
    n_blocks = 0
    true_size_sum = 0
    pred_size_sum = 0
    for sp in shards:
        key = str(sp)
        do_verify = verify_checksum and (verified_paths is None or key not in verified_paths)
        reader = StreamingShardReader(sp, verify_checksum=do_verify)
        if verified_paths is not None:
            verified_paths.add(key)
        try:
            h_stride = int(reader.hdr.h_stride)
            for rs in range(0, reader.n_h_rows, max(block_k * 16, 512)):
                re = min(reader.n_h_rows, rs + max(block_k * 16, 512))
                h_rows = np.arange(rs, re, dtype=np.int64)
                tok_anchor = h_rows * h_stride
                valid = _horizon_valid_mask(reader.flags, tok_anchor, 1, target_offset=target_offset)
                # also require the full block target window stays turn-free
                block_valid = _horizon_valid_mask(
                    reader.flags, tok_anchor, block_k, target_offset=target_offset
                )
                use = valid & block_valid
                # Only take runs of >= block_k consecutive usable rows.
                i = 0
                while i + block_k <= h_rows.size:
                    if not np.all(use[i : i + block_k]):
                        i += 1
                        continue
                    rows_b = h_rows[i : i + block_k]
                    h_b = reader.decode_h_rows(int(rows_b[0]), int(rows_b[-1]) + 1)
                    if h_b.shape[0] != block_k:
                        i += 1
                        continue
                    anchor0 = int(rows_b[0]) * h_stride
                    tgt_start = anchor0 + target_offset
                    tgt_end = tgt_start + block_k
                    block_exp = reader.expert_ids[tgt_start:tgt_end].astype(np.int64)
                    true_mask = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=bool)
                    l_idx = np.arange(N_MOE_LAYERS, dtype=np.int64)[None, :, None]
                    true_mask[l_idx, block_exp] = True
                    true_size = int(true_mask.sum())
                    w_ones = np.ones(block_k, dtype=np.float32)
                    ls, es, _ps, _ = head.score_cold_union(
                        h_b, path_weights=w_ones, theta_w1=theta_w1
                    )
                    hits = int(np.count_nonzero(true_mask[ls.astype(np.int64), es.astype(np.int64)]))
                    pred_size = int(ls.size)
                    rec_sum += hits / max(1, true_size)
                    prec_sum += hits / max(1, pred_size)
                    true_size_sum += true_size
                    pred_size_sum += pred_size
                    n_blocks += 1
                    i += block_k
        finally:
            reader.close()
    if n_blocks == 0:
        return {
            "union_recall": 0.0,
            "union_precision": 0.0,
            "n_blocks": 0,
            "mean_true_union_size": 0.0,
            "mean_pred_union_size": 0.0,
            "block_k": int(block_k),
        }
    return {
        "union_recall": float(rec_sum / n_blocks),
        "union_precision": float(prec_sum / n_blocks),
        "n_blocks": int(n_blocks),
        "mean_true_union_size": float(true_size_sum / n_blocks),
        "mean_pred_union_size": float(pred_size_sum / n_blocks),
        "block_k": int(block_k),
    }


def evaluate_multi_horizon_target_stats(
    shards: Sequence[Path],
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    *,
    max_rows: int = 4096,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
) -> Dict[str, object]:
    """Computes exact union-target size statistics from expert-ID streams."""
    sizes = {int(k): [] for k in horizons}
    for sp in shards:
        key = str(sp)
        do_verify = verify_checksum and (verified_paths is None or key not in verified_paths)
        _hdr, exp_u16, flags = load_shard_expert_stream(sp, verify_checksum=do_verify)
        if verified_paths is not None:
            verified_paths.add(key)
        n_tok = int(exp_u16.shape[0])
        anchors = np.arange(0, max(0, n_tok - max(horizons) - 1), dtype=np.int64)
        if anchors.size > max_rows:
            step = max(1, anchors.size // max_rows)
            anchors = anchors[::step][:max_rows]
        for k in horizons:
            valid = _horizon_valid_mask(flags, anchors, int(k), target_offset=1)
            rows = anchors[valid]
            if rows.size == 0:
                continue
            per_row = np.zeros(rows.size, dtype=np.float32)
            for l in range(N_MOE_LAYERS):
                y = np.zeros((rows.size, N_EXPERTS), dtype=np.float32)
                r_idx = np.arange(rows.size)[:, None]
                for j in range(int(k)):
                    y[r_idx, exp_u16[rows + 1 + j, l, :].astype(np.int64)] = 1.0
                per_row += y.sum(axis=-1)
            per_row /= float(N_MOE_LAYERS)
            sizes[int(k)].append(per_row)
        del exp_u16, flags
    out: Dict[str, object] = {}
    for k in horizons:
        if sizes[int(k)]:
            arr = np.concatenate(sizes[int(k)])
            out[f"k{int(k)}"] = {
                "mean_union_size_per_layer": float(arr.mean()),
                "p95_union_size_per_layer": float(np.percentile(arr, 95)),
                "n_rows": int(arr.size),
            }
        else:
            out[f"k{int(k)}"] = {"mean_union_size_per_layer": 0.0, "p95_union_size_per_layer": 0.0, "n_rows": 0}
    return out


# ---------------------------------------------------------------------------
# #1073 NVMe Stall Simulator (verbatim physics from e3ecd8b)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SimResult:
    cache_hit_rate: float
    pred_recall: float
    expected_accepted: float
    block_k: int
    gpu_ms: float
    nvme_bw_gbs: float
    base_stall_ms: float
    cb_stall_ms: float
    stall_reduction_ms: float
    stall_reduction_pct: float
    base_tok_s: float
    cb_tok_s: float
    tok_s_lift: float
    tok_s_lift_pct: float


def simulate_crystalball_nvme_stall(
    *,
    cache_hit_rate: float,
    pred_recall: float,
    expected_accepted: float = 8.0,
    block_k: int = 16,
    nvme_bw_gbs: float = 5.20,
    slab_full_mib: float = MEAN_FULL_SLAB_BYTES / (1024.0 * 1024.0),
    n_blocks_mc: int = 120,
    seed: int = 1018,
) -> SimResult:
    rng = random.Random(
        seed
        + int(cache_hit_rate * 1000) * 31
        + int(pred_recall * 1000) * 17
        + int(expected_accepted * 100) * 7
    )
    gpu_ms = 31.6 if block_k <= 4 else (48.4 if block_k >= 16 else 31.6 + 16.8 * ((block_k - 4.0) / 12.0))
    nvme_mib_per_ms = nvme_bw_gbs * (1e6 / (1024.0 * 1024.0))
    slab_mib = float(slab_full_mib)
    npu_draft_ms = 4.00
    pred_head_ms = 0.35
    dense_prologue_ms = 4.0
    lookahead_recall = 0.72
    overlap_eff = 0.78
    partial_reject_topic_reuse = 0.30

    def _sample_misses() -> List[int]:
        eff_unique = min(float(N_EXPERTS), TOPK_EXPERTS * (block_k ** 0.742))
        miss_p = max(0.0, min(1.0, 1.0 - cache_hit_rate))
        out: List[int] = []
        for l in range(N_MOE_LAYERS):
            mult = 1.25 if l < 6 else (0.93 if l >= 18 else 1.0)
            lam = eff_unique * miss_p * mult
            if lam <= 1e-6:
                out.append(0)
                continue
            rate = rng.gammavariate(3.0, lam / 3.0)
            if rate < 30.0:
                L_exp = math.exp(-rate)
                cnt = 0
                p = 1.0
                while p > L_exp:
                    cnt += 1
                    p *= rng.random()
                out.append(min(N_EXPERTS, cnt - 1))
            else:
                out.append(max(0, min(N_EXPERTS, int(round(rng.gauss(rate, math.sqrt(rate)))))))
        return out

    def _sim_barrier(layer_misses: Sequence[int]) -> Tuple[float, float]:
        per_layer_gpu = max(1.0, gpu_ms - dense_prologue_ms) / N_MOE_LAYERS
        per_layer_budget = per_layer_gpu * nvme_mib_per_ms * overlap_eff
        exposed = 0.0
        busy = 0.0
        carry = dense_prologue_ms * nvme_mib_per_ms * 0.25
        for m in layer_misses:
            need = m * slab_mib
            busy += need / nvme_mib_per_ms
            hidden = min(need * lookahead_recall, carry)
            rem = max(0.0, need - hidden)
            in_layer = per_layer_gpu * nvme_mib_per_ms * 0.45
            stall = max(0.0, rem - in_layer)
            exposed += stall / nvme_mib_per_ms
            carry = max(0.0, per_layer_budget - min(rem, in_layer) * 0.5)
        return exposed, busy

    p_match = min(1.0, (expected_accepted / float(block_k)) ** 0.65)
    eff_cb_recall = pred_recall * (p_match + (1.0 - p_match) * partial_reject_topic_reuse)
    precision = min(0.95, max(0.55, pred_recall + 0.05))
    cost_per_useful = slab_mib * (0.85 / precision)
    base_stalls: List[float] = []
    cb_stalls: List[float] = []
    prev_idle = max(0.0, gpu_ms - npu_draft_ms - pred_head_ms)
    for _ in range(n_blocks_mc):
        lm = _sample_misses()
        bw, _ = _sim_barrier(lm)
        base_stalls.append(bw)
        budget_left = (prev_idle * nvme_mib_per_ms) / cost_per_useful
        rem_m: List[int] = []
        for m in lm:
            if m == 0:
                rem_m.append(0)
                continue
            cov = min(m * eff_cb_recall, budget_left)
            budget_left = max(0.0, budget_left - cov)
            rf = max(0.0, m - cov)
            rem_m.append(int(rf) + (1 if rng.random() < (rf - int(rf)) else 0))
        cw, cb_busy = _sim_barrier(rem_m)
        cb_stalls.append(cw)
        wall = gpu_ms + cw
        win_after = max(0.0, wall - (npu_draft_ms + pred_head_ms))
        dem_after = max(0.0, cb_busy - (npu_draft_ms + pred_head_ms) * 0.5)
        prev_idle = max(0.0, win_after - dem_after)
    mb = statistics.mean(base_stalls)
    mc = statistics.mean(cb_stalls)
    red_ms = mb - mc
    red_pct = (100.0 * red_ms / mb) if mb > 1e-9 else 0.0
    exp_draft = (1.0 - p_match) * npu_draft_ms * 0.5
    base_tps = (expected_accepted / (gpu_ms + mb + exp_draft)) * 1000.0
    cb_tps = (expected_accepted / (gpu_ms + mc + exp_draft)) * 1000.0
    lift = cb_tps - base_tps
    lift_pct = (100.0 * lift / base_tps) if base_tps > 1e-9 else 0.0
    return SimResult(
        cache_hit_rate=cache_hit_rate,
        pred_recall=pred_recall,
        expected_accepted=expected_accepted,
        block_k=block_k,
        gpu_ms=gpu_ms,
        nvme_bw_gbs=nvme_bw_gbs,
        base_stall_ms=mb,
        cb_stall_ms=mc,
        stall_reduction_ms=red_ms,
        stall_reduction_pct=red_pct,
        base_tok_s=base_tps,
        cb_tok_s=cb_tps,
        tok_s_lift=lift,
        tok_s_lift_pct=lift_pct,
    )


# ---------------------------------------------------------------------------
# Calibrated INT8 Quantization & Reference Forward
# ---------------------------------------------------------------------------


def calibrate_quantize_per_channel_i8(
    w_f32: np.ndarray,
    clip_grid: Sequence[float] = (1.0, 0.98, 0.95, 0.90, 0.85, 0.80),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Per-output-channel symmetric INT8 with MSE-optimal clipping scale search."""
    wf = np.ascontiguousarray(w_f32, dtype=np.float32)
    amax = np.max(np.abs(wf), axis=-1)
    best_err = np.full(amax.shape, np.inf, dtype=np.float64)
    best_q = np.zeros(wf.shape, dtype=np.int8)
    best_s = np.ones(amax.shape, dtype=np.float16)
    chosen_alpha = np.ones(amax.shape, dtype=np.float32)
    for alpha in clip_grid:
        a = np.float32(alpha)
        scale_f32 = np.maximum(amax * a / np.float32(127.0), np.float32(1e-8))
        scale_f16 = np.maximum(scale_f32.astype(np.float16), np.float16(6.1035e-5))
        s32 = scale_f16.astype(np.float32)
        inv_s = (np.float32(1.0) / s32)[..., None]
        q = np.clip(np.rint(wf * inv_s), -127.0, 127.0).astype(np.int8)
        rec = q.astype(np.float32) * s32[..., None]
        err = np.sum((wf - rec).astype(np.float64) ** 2, axis=-1)
        better = err < best_err
        if np.any(better):
            best_err = np.where(better, err, best_err)
            best_q = np.where(better[..., None], q, best_q).astype(np.int8)
            best_s = np.where(better, scale_f16, best_s).astype(np.float16)
            chosen_alpha = np.where(better, np.float32(alpha), chosen_alpha)
    diag = {
        "clip_grid": [float(x) for x in clip_grid],
        "alpha_counts": {
            f"{float(a):.2f}": int(np.count_nonzero(chosen_alpha == np.float32(a)))
            for a in clip_grid
        },
        "mean_mse": float(best_err.mean()),
        "max_mse": float(best_err.max()),
    }
    return np.ascontiguousarray(best_q, dtype=np.int8), np.ascontiguousarray(best_s, dtype=np.float16), diag


def forward_logits_int8_reference(
    x_raw: np.ndarray,
    *,
    w_shared_i8: np.ndarray,
    w_shared_scale: np.ndarray,
    norm_weight_f16: np.ndarray,
    w_route_i8: np.ndarray,
    w_route_scale: np.ndarray,
    b_route_f16: np.ndarray,
    rms_eps: float = DEFAULT_RMS_EPS,
) -> np.ndarray:
    """Bit-identical integer math to CrystalBallHead VNNI/NumPy forward."""
    hf = np.ascontiguousarray(x_raw, dtype=np.float32)
    if hf.ndim == 1:
        hf = hf[None, :]
    B = int(hf.shape[0])
    amax = np.max(np.abs(hf), axis=-1)
    s_h = np.where(amax > 1e-12, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    inv_s = np.where(amax > 1e-12, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
    h_q = np.clip(np.rint(hf * inv_s[:, None]), -127.0, 127.0).astype(np.int8)
    ws_sc = np.asarray(w_shared_scale, dtype=np.float16).astype(np.float32)
    acc1 = h_q.astype(np.int32) @ w_shared_i8.astype(np.int32).T
    u = acc1.astype(np.float32) * (s_h[:, None] * ws_sc[None, :])
    inv_rms = 1.0 / np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + rms_eps)
    v = u * inv_rms * np.asarray(norm_weight_f16, dtype=np.float16).astype(np.float32)[None, :]
    vc = np.clip(v, -18.0, 18.0)
    z = v / (1.0 + np.exp(-vc))
    z_amax = np.max(np.abs(z), axis=-1)
    s_z = np.where(z_amax > 1e-12, z_amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    z_inv = np.where(z_amax > 1e-12, np.float32(127.0) / z_amax, np.float32(0.0)).astype(np.float32)
    z_q = np.clip(np.rint(z * z_inv[:, None]), -127.0, 127.0).astype(np.int8)
    wr2d = w_route_i8.reshape(N_MOE_LAYERS * N_EXPERTS, -1)
    acc2 = z_q.astype(np.int32) @ wr2d.astype(np.int32).T
    acc2 = acc2.reshape(B, N_MOE_LAYERS, N_EXPERTS)
    wr_sc = np.asarray(w_route_scale, dtype=np.float16).astype(np.float32).reshape(N_MOE_LAYERS, N_EXPERTS)
    br = np.asarray(b_route_f16, dtype=np.float16).astype(np.float32).reshape(N_MOE_LAYERS, N_EXPERTS)
    return (
        acc2.astype(np.float32) * (s_z[:, None, None] * wr_sc[None, :, :]) + br[None, :, :]
    ).astype(np.float32)


def sample_calibration_x(
    train_shards: Sequence[Path],
    max_rows: int = 512,
    *,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
) -> np.ndarray:
    rows: List[np.ndarray] = []
    total = 0
    rng = np.random.default_rng(1018)
    for sp in train_shards:
        if total >= max_rows:
            break
        key = str(sp)
        do_verify = verify_checksum and (verified_paths is None or key not in verified_paths)
        reader = StreamingShardReader(sp, verify_checksum=do_verify)
        if verified_paths is not None:
            verified_paths.add(key)
        try:
            take = min(max_rows - total, reader.n_h_rows)
            if take <= 0:
                break
            idx = np.sort(rng.choice(reader.n_h_rows, size=take, replace=False))
            # decode contiguous span in windows
            for rs in range(int(idx[0]), int(idx[-1]) + 1, 512):
                re = min(int(idx[-1]) + 1, rs + 512)
                h = reader.decode_h_rows(rs, re)
                sel = idx[(idx >= rs) & (idx < re)] - rs
                if sel.size:
                    rows.append(h[sel])
                    total += int(sel.size)
        finally:
            reader.close()
    if not rows:
        return np.zeros((0, H_DIM), dtype=np.float32)
    return np.concatenate(rows, axis=0)[:max_rows]


# ---------------------------------------------------------------------------
# Streaming Training Batch Iterator + ROCm BF16 Trainer
# ---------------------------------------------------------------------------


def _simulate_lru_resident_snapshots(
    expert_ids: np.ndarray, cache_slots: int
) -> List[List[int]]:
    """Causal LRU cache simulation over one shard's token-major request stream.

    Returns one snapshot per token: a list of 28 Python int bitsets (512 bits
    each) marking which experts are resident *before* that token's requests.
    """
    n_tok = int(expert_ids.shape[0])
    snapshots: List[List[int]] = []
    od: "collections.OrderedDict[int, None]" = collections.OrderedDict()
    layer_bits = [0] * N_MOE_LAYERS
    for t in range(n_tok):
        snapshots.append(layer_bits.copy())
        tok = expert_ids[t].tolist()
        for l in range(N_MOE_LAYERS):
            base = l * N_EXPERTS
            for e in tok[l]:
                iid = base + int(e)
                if iid in od:
                    od.move_to_end(iid)
                else:
                    if len(od) >= cache_slots:
                        old, _ = od.popitem(last=False)
                        old_l = old // N_EXPERTS
                        old_e = old % N_EXPERTS
                        layer_bits[old_l] &= ~(1 << old_e)
                    od[iid] = None
                    layer_bits[l] |= 1 << int(e)
    return snapshots


def _snapshots_to_mask(
    snapshots: Sequence[Sequence[int]], token_rows: np.ndarray
) -> np.ndarray:
    """Unpacks per-token bitset snapshots into a float32 [B,28,512] mask."""
    rows = np.asarray(token_rows, dtype=np.int64)
    out = np.empty((rows.size, N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
    for bi, r in enumerate(rows.tolist()):
        snap = snapshots[int(r)]
        raw = b"".join(int(v).to_bytes(64, "little") for v in snap)
        bits = np.unpackbits(
            np.frombuffer(raw, dtype=np.uint8).reshape(N_MOE_LAYERS, 64), axis=1
        )
        out[bi] = bits
    return out


def _compute_ttnu_for_rows(
    expert_ids: np.ndarray, anchors: np.ndarray, horizon: int
) -> np.ndarray:
    """Exact time-to-next-use (tokens, 1..horizon, else horizon+1) per expert."""
    n_tok = int(expert_ids.shape[0])
    a = np.asarray(anchors, dtype=np.int64)
    B = int(a.size)
    h = max(1, int(horizon))
    ttnu = np.full((B, N_MOE_LAYERS, N_EXPERTS), float(h + 1), dtype=np.float32)
    row_idx = np.arange(B, dtype=np.int64)[:, None, None]
    layer_idx = np.arange(N_MOE_LAYERS, dtype=np.int64)[None, :, None]
    for k in range(1, h + 1):
        tok_idx = a + k
        valid = tok_idx < n_tok
        if not np.any(valid):
            break
        safe_idx = np.clip(tok_idx, 0, n_tok - 1)
        ids = expert_ids[safe_idx].astype(np.int64)
        cur = ttnu[row_idx, layer_idx, ids]
        need = (cur > float(h)) & valid[:, None, None]
        if np.any(need):
            ttnu[row_idx, layer_idx, ids] = np.where(need, float(k), cur)
    return ttnu


def iter_training_batches(
    train_shards: Sequence[Path],
    *,
    batch_size: int,
    target_offset: int,
    horizons: Sequence[int],
    horizon_weights: Sequence[float],
    seed: int,
    epoch: int,
    window_rows: int = 1024,
    verify_checksum: bool = True,
    verified_paths: Optional[set[str]] = None,
    cache_slots: int = 0,
    evict_horizon: int = 64,
    return_cache_targets: bool = False,
) -> Iterator[Tuple]:
    """Yields `(x_raw[B,3072], y_mix[B,28,512])` batches streamed from shards.

    Rows are globally shuffled across each shard (old trainer parity) and
    gathered directly from the in-memory payload, so batch composition mixes
    documents/domains without materializing full hidden-state matrices.
    """
    rng = np.random.default_rng(seed + 7919 * int(epoch))
    order = list(train_shards)
    rng.shuffle(order)
    for sp in order:
        key = str(sp)
        do_verify = verify_checksum and (verified_paths is None or key not in verified_paths)
        reader = StreamingShardReader(sp, verify_checksum=do_verify)
        if verified_paths is not None:
            verified_paths.add(key)
        try:
            snapshots = None
            if return_cache_targets and cache_slots > 0:
                snapshots = _simulate_lru_resident_snapshots(
                    reader.expert_ids, cache_slots
                )
            h_stride = int(reader.hdr.h_stride)
            h_rows_all = np.arange(reader.n_h_rows, dtype=np.int64)
            tok_anchor_all = h_rows_all * h_stride
            valid = _horizon_valid_mask(
                reader.flags, tok_anchor_all, 1, target_offset=target_offset
            )
            valid_rows = h_rows_all[valid]
            if valid_rows.size == 0:
                continue
            perm = rng.permutation(valid_rows.size)
            valid_rows = valid_rows[perm]
            for bi in range(0, valid_rows.size, batch_size):
                batch_rows = valid_rows[bi : bi + batch_size]
                if batch_rows.size == 0:
                    continue
                bx = reader.decode_h_rows_indices(batch_rows)
                anchors = batch_rows * h_stride
                y_mix, row_w = compute_multi_horizon_labels(
                    reader.expert_ids,
                    reader.flags,
                    anchors,
                    horizons=horizons,
                    horizon_weights=horizon_weights,
                    target_offset=target_offset,
                )
                keep = row_w > 0
                if not np.any(keep):
                    continue
                if return_cache_targets and snapshots is not None:
                    token_rows = batch_rows * h_stride
                    resident_mask = _snapshots_to_mask(snapshots, token_rows)
                    ttnu = _compute_ttnu_for_rows(
                        reader.expert_ids, anchors, evict_horizon
                    )
                    yield bx[keep], y_mix[keep], {
                        "resident_mask": resident_mask[keep],
                        "ttnu": ttnu[keep],
                    }
                else:
                    yield bx[keep], y_mix[keep]
        finally:
            reader.close()

def _train_rocm_eager_bf16(
    *,
    train_shards: Sequence[Path],
    val_shards: Sequence[Path],
    emp_rates: np.ndarray,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    target_offset: int,
    early_layer_weight: float,
    horizons: Sequence[int],
    horizon_weights: Sequence[float],
    focal_gamma: float,
    gamma_pos: float,
    gamma_neg: float,
    pos_weight: float,
    neg_weight: float,
    ranking_weight: float,
    warmup_frac: float,
    min_lr_frac: float,
    max_grad_norm: float,
    qat_final_epochs: int,
    channel_scale: np.ndarray,
    router_init_state: Optional[Dict[str, object]],
    seed: int,
    max_rss_gib: float,
    verify_checksum: bool = True,
    cold_tail_weight: float = 0.0,
    evict_rank_weight: float = 0.0,
    evict_horizon: int = 64,
    evict_temperature: float = 4.0,
    cold_tail_item: Optional[np.ndarray] = None,
    cache_slots: int = 3392,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, float]], str, Dict[str, object]]:
    """Trains in eager ROCm BF16 (`gfx1151`, no torch.compile, bounded RSS)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _banned_torch_compile(*a: object, **k: object) -> None:
        raise RuntimeError(
            "torch.compile is banned for #1018 ROCm BF16 training on gfx1151 (eager mandatory)"
        )

    torch.compile = _banned_torch_compile
    # Hard redline: never open /dev/accel/accel0 and /dev/kfd in the same process.
    for _fd_name in os.listdir("/proc/self/fd"):
        try:
            _target = os.readlink(f"/proc/self/fd/{_fd_name}")
        except OSError:
            continue
        if "/dev/accel" in _target:
            raise RuntimeError(f"Refusing ROCm init while NPU device fd is open: {_target}")
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU requested but torch.cuda.is_available() is False")
    device = torch.device("cuda")
    torch.manual_seed(seed)
    ch_scale_t = torch.from_numpy(np.asarray(channel_scale, dtype=np.float32)).to(device)

    class _TorchCrystalBall(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_shared = nn.Parameter(torch.empty(rank, H_DIM))
            self.norm_weight = nn.Parameter(torch.ones(rank))
            self.w_route = nn.Parameter(torch.empty(N_MOE_LAYERS, N_EXPERTS, rank))
            self.b_route = nn.Parameter(torch.full((N_MOE_LAYERS, N_EXPERTS), -3.9))
            nn.init.kaiming_uniform_(self.w_shared, a=math.sqrt(5.0))
            nn.init.normal_(self.w_route, mean=0.0, std=1.0 / math.sqrt(rank))
            p = np.clip(emp_rates.astype(np.float64), 1e-4, 1.0 - 1e-4)
            with torch.no_grad():
                self.b_route.copy_(torch.from_numpy(np.log(p / (1.0 - p)).astype(np.float32)))
            if router_init_state is not None:
                with torch.no_grad():
                    self.w_shared.copy_(torch.from_numpy(router_init_state["w_shared"]))
                    self.w_route.copy_(
                        torch.from_numpy(
                            router_init_state["w_route"].reshape(N_MOE_LAYERS, N_EXPERTS, rank)
                        )
                    )
                    self.b_route.add_(torch.from_numpy(router_init_state["bias_shift"]).reshape(N_MOE_LAYERS, N_EXPERTS))

        def forward(self, h_raw: torch.Tensor, fake_quant_input: bool = False) -> torch.Tensor:
            if fake_quant_input:
                amax = h_raw.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                scale = amax / 127.0
                q = torch.round((h_raw / scale).clamp(-127.0, 127.0)) * scale
                h_raw = q
            h = h_raw / ch_scale_t
            u = F.linear(h, self.w_shared)
            inv_rms = torch.rsqrt(u.float().pow(2).mean(dim=-1, keepdim=True) + DEFAULT_RMS_EPS).to(u.dtype)
            z = F.silu(u * inv_rms * self.norm_weight)
            w_flat = self.w_route.reshape(N_MOE_LAYERS * N_EXPERTS, rank)
            return F.linear(z, w_flat).reshape(-1, N_MOE_LAYERS, N_EXPERTS) + self.b_route

    model = _TorchCrystalBall().to(device)
    layer_w = torch.ones((N_MOE_LAYERS, N_EXPERTS), device=device, dtype=torch.float32)
    layer_w[:6, :] = float(early_layer_weight)
    layer_w = layer_w / layer_w.mean()
    cold_tail_t = (
        torch.from_numpy(np.asarray(cold_tail_item, dtype=np.float32)).to(device)
        if cold_tail_item is not None
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Estimate update count for warmup+cosine.
    total_samples = 0
    for sp in train_shards:
        hdr, _exp, _flags = load_shard_expert_stream(sp, verify_checksum=False)
        total_samples += max(1, hdr.n_h_rows - target_offset)
    steps_per_epoch = max(1, (total_samples + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(round(total_steps * max(0.0, min(0.5, warmup_frac))))

    def _cur_lr(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        span = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, (step - warmup_steps) / float(span)))
        return lr * (min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    @torch.no_grad()
    def _predict_val(x_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        for s in range(0, x_np.shape[0], batch_size):
            e = min(x_np.shape[0], s + batch_size)
            bx = torch.from_numpy(x_np[s:e]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(bx)
            out.append(lg.float().cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)

    verified_paths: set[str] = set()
    history: List[Dict[str, float]] = []
    best_score = -1.0
    best_val_bce = float("inf")
    best_state = None
    step_idx = 0
    for ep in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        use_qat = ep >= max(0, epochs - int(qat_final_epochs))
        ep_loss = 0.0
        ep_steps = 0
        use_cache_targets = (
            (cold_tail_weight > 0.0 or evict_rank_weight > 0.0)
            and cache_slots > 0
        )
        for batch in iter_training_batches(
            train_shards,
            batch_size=batch_size,
            target_offset=target_offset,
            horizons=horizons,
            horizon_weights=horizon_weights,
            seed=seed,
            epoch=ep,
            verify_checksum=verify_checksum,
            verified_paths=verified_paths,
            cache_slots=cache_slots,
            evict_horizon=evict_horizon,
            return_cache_targets=use_cache_targets,
        ):
            if use_cache_targets:
                bx_np, by_np, cache_targets = batch
            else:
                bx_np, by_np = batch
                cache_targets = None
            bx = torch.from_numpy(np.ascontiguousarray(bx_np, dtype=np.float32)).to(device)
            by = torch.from_numpy(np.ascontiguousarray(by_np, dtype=np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx, fake_quant_input=use_qat)
            lg = logits.float()
            p = torch.sigmoid(lg)
            q = 1.0 - p
            logp = F.logsigmoid(lg)
            logq = F.logsigmoid(-lg)
            loss_bce_map = (
                pos_weight * by * (q ** gamma_pos) * (-logp)
                + neg_weight * (1.0 - by) * (p ** gamma_neg) * (-logq)
            ) * layer_w.unsqueeze(0)
            loss_bce = loss_bce_map.mean()
            loss_rank = torch.zeros((), device=device)
            if ranking_weight > 0.0:
                pos_mask = by > 0.5
                has_pos = pos_mask.any(dim=-1)
                lse_all = torch.logsumexp(lg, dim=-1)
                lse_pos = torch.logsumexp(lg.masked_fill(~pos_mask, -1e30), dim=-1)
                lw_l = layer_w.mean(dim=-1)
                rank_map = (lse_all - lse_pos) * has_pos.float()
                loss_rank = (rank_map * lw_l.unsqueeze(0)).sum() / float(
                    max(1, bx.shape[0] * N_MOE_LAYERS * N_EXPERTS)
                )
            loss_cold = torch.zeros((), device=device)
            if (
                cold_tail_weight > 0.0
                and cache_targets is not None
                and cold_tail_t is not None
            ):
                res = torch.from_numpy(
                    np.ascontiguousarray(cache_targets["resident_mask"], dtype=np.float32)
                ).to(device)
                cold_mask = (1.0 - res) * cold_tail_t.unsqueeze(0)
                denom = cold_mask.sum().clamp_min(1.0)
                loss_cold = (cold_mask * loss_bce_map).sum() / denom
            loss_evict = torch.zeros((), device=device)
            if (
                evict_rank_weight > 0.0
                and cache_targets is not None
            ):
                res = torch.from_numpy(
                    np.ascontiguousarray(cache_targets["resident_mask"], dtype=np.float32)
                ).to(device)
                tt = torch.from_numpy(
                    np.ascontiguousarray(cache_targets["ttnu"], dtype=np.float32)
                ).to(device)
                tt = torch.clamp(tt, max=float(evict_horizon + 1))
                res_bool = res > 0.5
                valid = res_bool.any(dim=-1)
                n_valid = valid.sum().clamp_min(1)
                z3 = lg.reshape(bx.shape[0], N_MOE_LAYERS, N_EXPERTS)
                masked_logits = z3.masked_fill(~res_bool, -1e30)
                lse = torch.logsumexp(masked_logits, dim=-1)
                model_logp = masked_logits - lse.unsqueeze(-1)
                model_soft = torch.where(
                    res_bool, torch.exp(model_logp), torch.zeros_like(model_logp)
                )
                target_logits = torch.where(
                    res_bool,
                    -tt / float(max(1e-6, evict_temperature)),
                    torch.full_like(tt, -1e30),
                )
                lse_t = torch.logsumexp(target_logits, dim=-1)
                target = torch.where(
                    res_bool,
                    torch.exp(target_logits - lse_t.unsqueeze(-1)),
                    torch.zeros_like(target_logits),
                )
                valid_f = valid.float().unsqueeze(-1)
                loss_evict = -(target * model_logp * valid_f).sum() / n_valid.float()
            loss = (
                loss_bce
                + float(ranking_weight) * loss_rank
                + float(cold_tail_weight) * loss_cold
                + float(evict_rank_weight) * loss_evict
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            cur_lr = _cur_lr(step_idx)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.step()
            step_idx += 1
            ep_loss += float(loss.item())
            ep_steps += 1
        assert_rss_within_cap(max_rss_gib, tag=f"rocm_train_ep{ep}")
        model.eval()
        val_m = evaluate_streaming_split(
            val_shards,
            _predict_val,
            batch_size=batch_size,
            target_offset=target_offset,
            verify_checksum=verify_checksum,
            verified_paths=verified_paths,
        ) if val_shards else {"bce": 0.0, "recall@10": 0.0}
        history.append(
            {
                "epoch": float(ep + 1),
                "train_loss": ep_loss / max(1, ep_steps),
                "val_bce": float(val_m.get("bce", 0.0)),
                "val_recall@10": float(val_m.get("recall@10", 0.0)),
                "val_precision@10": float(val_m.get("precision@10", 0.0)),
                "val_recall@16": float(val_m.get("recall@16", 0.0)),
                "val_rows": int(val_m.get("n_rows", 0)),
                "lr_last": float(_cur_lr(max(0, step_idx - 1))),
                "qat_input": bool(use_qat),
                "steps": int(ep_steps),
            }
        )
        score = float(val_m.get("recall@10", 0.0))
        if score > best_score or (abs(score - best_score) < 1e-9 and float(val_m.get("bce", 0.0)) < best_val_bce):
            best_score = score
            best_val_bce = float(val_m.get("bce", 0.0))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[rocm_ep {ep + 1}/{epochs}] loss={ep_loss / max(1, ep_steps):.5f} "
            f"val_R@10={val_m.get('recall@10', 0.0) * 100:.2f}% "
            f"val_R@16={val_m.get('recall@16', 0.0) * 100:.2f}% "
            f"val_bce={val_m.get('bce', 0.0):.5f} lr={_cur_lr(max(0, step_idx - 1)):.2e} "
            f"qat={int(use_qat)} dt={time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ws = model.w_shared.detach().cpu().float().numpy()
    nw = model.norm_weight.detach().cpu().float().numpy()
    wr = model.w_route.detach().cpu().float().numpy().reshape(N_MOE_LAYERS * N_EXPERTS, rank)
    br = model.b_route.detach().cpu().float().numpy().reshape(N_MOE_LAYERS * N_EXPERTS)
    dev_name = torch.cuda.get_device_name(0)
    extra = {"total_steps": total_steps, "warmup_steps": warmup_steps, "best_val_recall@10": best_score}
    return ws, nw, wr, br, history, f"rocm_bf16({dev_name})", extra


# ---------------------------------------------------------------------------
# End-to-End Train, Calibrate, Export & Full OOS Report
# ---------------------------------------------------------------------------


def _parse_horizons(horizons: Sequence[int], weights: Sequence[float]) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    hz = tuple(int(h) for h in horizons)
    if any(h <= 0 for h in hz):
        raise ValueError(f"horizons must be positive, got {hz}")
    ws = tuple(float(w) for w in weights)
    if len(ws) != len(hz):
        raise ValueError(f"horizon weights length {len(ws)} != horizons length {len(hz)}")
    if any(w < 0 for w in ws) or sum(ws) <= 0:
        raise ValueError(f"invalid horizon weights {ws}")
    return hz, ws


def train_and_export(
    *,
    trace_dir: Path,
    out_bin: Path,
    rank: int = DEFAULT_RANK,
    epochs: int = 4,
    batch_size: int = 128,
    lr: float = 6e-3,
    weight_decay: float = 1e-4,
    target_offset: int = 1,
    early_layer_weight: float = 1.35,
    with_aux_tables: bool = True,
    device_req: str = "auto",
    seed: int = 1018,
    max_rss_gib: float = 6.0,
    slab_full_mib: float = MEAN_FULL_SLAB_BYTES / (1024.0 * 1024.0),
    report_json: Optional[Path] = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    horizon_weights: Sequence[float] = DEFAULT_HORIZON_WEIGHTS,
    focal_gamma: float = 0.0,
    gamma_pos: Optional[float] = None,
    gamma_neg: Optional[float] = None,
    pos_weight: float = 1.5,
    neg_weight: float = 1.0,
    ranking_weight: float = 0.1,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.05,
    max_grad_norm: float = 2.0,
    qat_final_epochs: int = 1,
    input_norm: bool = True,
    input_norm_max_rows: int = 16384,
    router_init: str = "auto",
    nc16_path: Path = DEFAULT_NC16_PATH,
    int8_calibrate: bool = True,
    int8_clip_grid: Sequence[float] = (1.0, 0.98, 0.95, 0.90, 0.85, 0.80),
    int8_bias_calibrate: bool = True,
    int8_calib_rows: int = 512,
    eval_batch_size: int = 256,
    max_val_rows: int = 0,
    max_test_rows: int = 0,
    verify_checksum: bool = True,
    block_union_ks: Sequence[int] = (4, 8, 16),
    cold_tail_weight: float = 0.25,
    evict_rank_weight: float = 0.10,
    evict_horizon: int = 64,
    evict_temperature: float = 4.0,
    cold_tail_quantile: float = 0.5,
    cache_slots: int = 3392,
) -> Dict[str, object]:
    """Trains upgraded Crystal-Ball head, exports compatible CB1018V1 INT8 bin, evaluates OOS."""
    t0 = time.perf_counter()
    np.random.seed(seed)
    horizons_t, horizon_weights_t = _parse_horizons(horizons, horizon_weights)
    gp = focal_gamma if gamma_pos is None else float(gamma_pos)
    gn = focal_gamma if gamma_neg is None else float(gamma_neg)

    backend_mode = resolve_training_backend(device_req)
    shards_by_split = discover_split_shards(Path(trace_dir))
    if not shards_by_split["train"] or not shards_by_split["test"]:
        raise RuntimeError(f"Missing train/test shards in {trace_dir}: {shards_by_split}")
    verified_paths: set[str] = set()

    manifest_mode = ""
    manifest_p = Path(trace_dir) / "manifest.json"
    if manifest_p.is_file():
        try:
            manifest_mode = str(json.loads(manifest_p.read_text(encoding="utf-8")).get("mode", ""))
        except Exception:
            manifest_mode = ""

    # 1. Streaming aux tables + empirical rates + calibrated stride tables.
    if with_aux_tables:
        lookahead, stride_tbl, think_tbl, emp_rates, aux_diag = fit_auxiliary_tables(
            shards_by_split["train"], verify_checksum=verify_checksum
        )
        verified_paths.update(str(p) for p in shards_by_split["train"])
    else:
        emp_rates = compute_empirical_rates(shards_by_split["train"], verify_checksum=verify_checksum)
        lookahead, stride_tbl, think_tbl = None, None, None
        aux_diag = {"total_train_tokens": None, "aux_tables": False}

    # Cold-tail item mask for miss-only prefetch loss: bottom-quantile experts
    # per layer by empirical routing rate.
    if cold_tail_weight > 0.0:
        q = float(max(0.0, min(1.0, cold_tail_quantile)))
        thresh = np.quantile(emp_rates, q, axis=1, keepdims=True)
        cold_tail_item = (emp_rates <= thresh).astype(np.float32)
    else:
        cold_tail_item = None

    # 2. Input channel normalization stats (per-channel RMS, folded into export W_shared).
    if input_norm:
        channel_scale, input_norm_diag = compute_channel_scale(
            shards_by_split["train"],
            max_rows=input_norm_max_rows,
            verify_checksum=verify_checksum,
        )
    else:
        channel_scale = np.ones(H_DIM, dtype=np.float32)
        input_norm_diag = {"enabled": False, "rows_sampled": 0}
    input_norm_diag["enabled"] = bool(input_norm)

    # 3. Optional router-weight-aligned init (only clean/readable v7.nc16 + real trace).
    router_diag: Dict[str, object] = {"requested": router_init, "applied": False, "reason": "disabled"}
    router_state: Optional[Dict[str, object]] = None
    ri = router_init.lower().strip()
    if ri in ("auto", "nc16"):
        if manifest_mode == "dry_run_synthetic" and ri == "auto":
            router_diag["reason"] = "synthetic dry-run trace; router alignment skipped in auto mode"
        else:
            router_state, router_diag = try_load_router_alignment_from_nc16(
                Path(nc16_path), rank, channel_scale if input_norm else None
            )
            router_diag["requested"] = router_init
    elif ri not in ("none", "off"):
        router_diag["reason"] = f"unknown router_init={router_init!r}"

    # 4. Train on CPU NumPy or eager ROCm BF16.
    layer_w = np.ones((N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
    layer_w[:6, :] = float(early_layer_weight)
    layer_w /= float(layer_w.mean())
    lw_flat = layer_w.reshape(N_MOE_LAYERS * N_EXPERTS)
    schedule_info: Dict[str, object] = {}

    if backend_mode == "cpu_numpy":
        trainer = NumpyCrystalBallTrainer(
            dim=H_DIM,
            rank=rank,
            emp_rates=emp_rates,
            seed=seed,
            channel_scale=channel_scale,
        )
        if router_state is not None:
            trainer.w_shared[:] = router_state["w_shared"]
            trainer.w_route[:] = router_state["w_route"]
            trainer.b_route[:] = trainer.b_route + router_state["bias_shift"]
        total_train = 0
        for sp in shards_by_split["train"]:
            hdr, _exp, _flags = load_shard_expert_stream(sp, verify_checksum=False)
            total_train += max(1, hdr.n_h_rows - target_offset)
        est_steps = max(1, epochs * max(1, (total_train + batch_size - 1) // batch_size))
        warmup_steps = int(round(est_steps * max(0.0, min(0.5, warmup_frac))))

        def _cur_lr(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return lr * float(step + 1) / float(warmup_steps)
            span = max(1, est_steps - warmup_steps)
            prog = min(1.0, max(0.0, (step - warmup_steps) / float(span)))
            return lr * (min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))

        train_history: List[Dict[str, float]] = []
        best_score = -1.0
        best_val_bce = float("inf")
        best_state = None
        step_idx = 0
        for ep in range(epochs):
            use_qat = ep >= max(0, epochs - int(qat_final_epochs))
            ep_loss = 0.0
            ep_batches = 0
            use_cache_targets = (
                (cold_tail_weight > 0.0 or evict_rank_weight > 0.0)
                and cache_slots > 0
            )
            for batch in iter_training_batches(
                shards_by_split["train"],
                batch_size=batch_size,
                target_offset=target_offset,
                horizons=horizons_t,
                horizon_weights=horizon_weights_t,
                seed=seed,
                epoch=ep,
                verify_checksum=verify_checksum,
                verified_paths=verified_paths,
                cache_slots=cache_slots,
                evict_horizon=evict_horizon,
                return_cache_targets=use_cache_targets,
            ):
                if use_cache_targets:
                    bx_np, by_np, cache_targets = batch
                else:
                    bx_np, by_np = batch
                    cache_targets = None
                cur_lr = _cur_lr(step_idx)
                loss, grads = trainer.loss_and_grads(
                    bx_np,
                    y_soft=by_np,
                    layer_w_flat=lw_flat,
                    focal_gamma=focal_gamma,
                    gamma_pos=gp,
                    gamma_neg=gn,
                    pos_weight=pos_weight,
                    neg_weight=neg_weight,
                    ranking_weight=ranking_weight,
                    fake_quant_input=use_qat,
                    resident_mask=(
                        cache_targets["resident_mask"] if cache_targets else None
                    ),
                    ttnu=cache_targets["ttnu"] if cache_targets else None,
                    cold_tail_item=cold_tail_item,
                    cold_tail_weight=cold_tail_weight,
                    evict_rank_weight=evict_rank_weight,
                    evict_horizon=evict_horizon,
                    evict_temperature=evict_temperature,
                )
                trainer.step_adamw(
                    grads,
                    lr=cur_lr,
                    weight_decay=weight_decay,
                    max_grad_norm=max_grad_norm,
                )
                ep_loss += loss
                ep_batches += 1
                step_idx += 1
            assert_rss_within_cap(max_rss_gib, tag=f"cpu_train_ep{ep}")

            if shards_by_split["val"]:
                def _pred_cpu(x: np.ndarray) -> np.ndarray:
                    lg, _ = trainer.forward_and_cache(x)
                    return lg.reshape(x.shape[0], N_MOE_LAYERS, N_EXPERTS)

                val_m = evaluate_streaming_split(
                    shards_by_split["val"],
                    _pred_cpu,
                    batch_size=eval_batch_size,
                    target_offset=target_offset,
                    max_rows=max_val_rows,
                    verify_checksum=verify_checksum,
                    verified_paths=verified_paths,
                )
            else:
                val_m = {"bce": 0.0, "recall@10": 0.0}
            train_history.append(
                {
                    "epoch": float(ep + 1),
                    "train_loss": ep_loss / max(1, ep_batches),
                    "val_bce": float(val_m.get("bce", 0.0)),
                    "val_recall@10": float(val_m.get("recall@10", 0.0)),
                    "val_precision@10": float(val_m.get("precision@10", 0.0)),
                    "val_recall@16": float(val_m.get("recall@16", 0.0)),
                    "val_rows": int(val_m.get("n_rows", 0)),
                    "lr_last": float(_cur_lr(max(0, step_idx - 1))),
                    "qat_input": bool(use_qat),
                    "steps": int(ep_batches),
                }
            )
            score = float(val_m.get("recall@10", 0.0))
            if score > best_score or (
                abs(score - best_score) < 1e-9 and float(val_m.get("bce", 0.0)) < best_val_bce
            ):
                best_score = score
                best_val_bce = float(val_m.get("bce", 0.0))
                best_state = trainer.clone_weights()
            assert_rss_within_cap(max_rss_gib, tag=f"cpu_val_ep{ep}")
        if best_state is not None:
            trainer.load_weights(best_state)
        ws_norm = trainer.w_shared.copy()
        nw_f32 = trainer.norm_weight.copy()
        wr_norm = trainer.w_route.reshape(N_MOE_LAYERS, N_EXPERTS, rank).copy()
        br_f32 = trainer.b_route.reshape(N_MOE_LAYERS, N_EXPERTS).copy()
        dev_label = "cpu"
        use_bf16 = False
        schedule_info = {
            "total_steps_est": est_steps,
            "warmup_steps_est": warmup_steps,
            "steps_run": step_idx,
            "best_val_recall@10": best_score,
        }
    else:
        ws_norm, nw_f32, wr_norm_flat, br_f32, train_history, dev_label, schedule_info = (
            _train_rocm_eager_bf16(
                train_shards=shards_by_split["train"],
                val_shards=shards_by_split["val"],
                emp_rates=emp_rates,
                rank=rank,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                target_offset=target_offset,
                early_layer_weight=early_layer_weight,
                horizons=horizons_t,
                horizon_weights=horizon_weights_t,
                focal_gamma=focal_gamma,
                gamma_pos=gp,
                gamma_neg=gn,
                pos_weight=pos_weight,
                neg_weight=neg_weight,
                ranking_weight=ranking_weight,
                warmup_frac=warmup_frac,
                min_lr_frac=min_lr_frac,
                max_grad_norm=max_grad_norm,
                qat_final_epochs=qat_final_epochs,
                channel_scale=channel_scale,
                router_init_state=router_state,
                seed=seed,
                max_rss_gib=max_rss_gib,
                verify_checksum=verify_checksum,
                cold_tail_weight=cold_tail_weight,
                evict_rank_weight=evict_rank_weight,
                evict_horizon=evict_horizon,
                evict_temperature=evict_temperature,
                cold_tail_item=cold_tail_item,
                cache_slots=cache_slots,
            )
        )
        wr_norm = wr_norm_flat.reshape(N_MOE_LAYERS, N_EXPERTS, rank).copy()
        br_f32 = br_f32.reshape(N_MOE_LAYERS, N_EXPERTS).copy()
        dev_label = str(dev_label)
        use_bf16 = True

    # Fold channel normalization into exported W_shared: x_raw @ (W_norm / scale)^T.
    if input_norm:
        ws_export = (ws_norm / channel_scale[None, :]).astype(np.float32)
    else:
        ws_export = ws_norm.astype(np.float32)

    # FP32 evaluation trainer operating on raw x with the same folded weights.
    trainer_fp32 = NumpyCrystalBallTrainer(
        dim=H_DIM,
        rank=rank,
        emp_rates=emp_rates,
        seed=seed,
        channel_scale=np.ones(H_DIM, dtype=np.float32),
    )
    trainer_fp32.load_weights(
        (
            ws_export.copy(),
            nw_f32.copy(),
            wr_norm.reshape(N_MOE_LAYERS * N_EXPERTS, rank).copy(),
            br_f32.reshape(N_MOE_LAYERS * N_EXPERTS).copy(),
        )
    )

    # 5. Calibrated INT8 export with per-channel clip-scale search + bias correction.
    nw_f16 = nw_f32.astype(np.float16)
    br_export_f32 = br_f32.copy()
    if int8_calibrate:
        ws_i8, ws_sc, ws_qdiag = calibrate_quantize_per_channel_i8(ws_export, int8_clip_grid)
        wr_i8, wr_sc, wr_qdiag = calibrate_quantize_per_channel_i8(
            wr_norm.reshape(N_MOE_LAYERS, N_EXPERTS, rank), int8_clip_grid
        )
    else:
        ws_i8, ws_sc = quantize_per_channel_i8(ws_export)
        wr_i8, wr_sc = quantize_per_channel_i8(wr_norm.reshape(N_MOE_LAYERS, N_EXPERTS, rank))
        ws_qdiag = {"clip_grid": [1.0]}
        wr_qdiag = {"clip_grid": [1.0]}
    bias_diag: Dict[str, object] = {"enabled": bool(int8_bias_calibrate)}
    if int8_bias_calibrate:
        calib_x = sample_calibration_x(
            shards_by_split["train"],
            max_rows=int8_calib_rows,
            verify_checksum=verify_checksum,
            verified_paths=verified_paths,
        )
        if calib_x.shape[0] > 0:
            lg_fp = trainer_fp32.forward_and_cache(calib_x)[0].reshape(
                calib_x.shape[0], N_MOE_LAYERS, N_EXPERTS
            )
            br_probe = br_f32.astype(np.float16)
            lg_i8 = forward_logits_int8_reference(
                calib_x,
                w_shared_i8=ws_i8,
                w_shared_scale=ws_sc,
                norm_weight_f16=nw_f16,
                w_route_i8=wr_i8,
                w_route_scale=wr_sc,
                b_route_f16=br_probe,
            )
            delta = np.mean(lg_fp - lg_i8, axis=0).astype(np.float32)
            br_export_f32 = br_f32 + delta
            bias_diag.update(
                {
                    "rows": int(calib_x.shape[0]),
                    "delta_rms": float(np.sqrt(np.mean(delta ** 2))),
                    "delta_max_abs": float(np.max(np.abs(delta))),
                }
            )
        else:
            bias_diag["reason"] = "no calibration rows available"
    br_f16 = br_export_f32.astype(np.float16)

    hdr, file_bytes = pack_crystalball_bin(
        out_bin,
        w_shared_i8=ws_i8,
        w_shared_scale=ws_sc,
        norm_weight=nw_f16,
        w_route_i8=wr_i8,
        w_route_scale=wr_sc,
        b_route=br_f16,
        rms_eps=DEFAULT_RMS_EPS,
        theta_full=DEFAULT_THETA_FULL,
        theta_w1=DEFAULT_THETA_W1,
        lookahead=lookahead,
        stride_reentry=stride_tbl,
        think_snapshot=think_tbl,
    )

    # 6. Reload exported bin via zero-PyTorch CrystalBallHead and stream OOS evaluation.
    head = CrystalBallHead.load(out_bin, verify_checksum=True, use_vnni=True)
    base_log_odds = np.log(
        np.clip(emp_rates, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(emp_rates, 1e-4, 1.0 - 1e-4))
    ).astype(np.float32)
    parity_holder: Dict[str, float] = {}

    def _pred_fp32(x: np.ndarray) -> np.ndarray:
        lg, _ = trainer_fp32.forward_and_cache(x)
        return lg.reshape(x.shape[0], N_MOE_LAYERS, N_EXPERTS)

    def _pred_int8(x: np.ndarray) -> np.ndarray:
        return head.forward_logits(x)

    def _pred_base(x: np.ndarray) -> np.ndarray:
        return np.broadcast_to(base_log_odds[None, :, :], (x.shape[0], N_MOE_LAYERS, N_EXPERTS))

    test_shards = shards_by_split["test"]
    fp32_metrics_holder: Dict[str, float] = {}
    int8_metrics = evaluate_streaming_split(
        test_shards,
        _pred_int8,
        batch_size=eval_batch_size,
        target_offset=target_offset,
        max_rows=max_test_rows,
        verify_checksum=verify_checksum,
        verified_paths=verified_paths,
        compare_logits_fn=_pred_fp32,
        return_logits_stats=parity_holder,
        secondary_metrics_out=fp32_metrics_holder,
    )
    int8_metrics.pop("_parity", None)
    fp32_metrics = dict(fp32_metrics_holder)
    base_metrics = evaluate_streaming_split(
        test_shards,
        _pred_base,
        batch_size=eval_batch_size,
        target_offset=target_offset,
        max_rows=max_test_rows,
        verify_checksum=verify_checksum,
        verified_paths=verified_paths,
    )
    # Parity stats were accumulated in the INT8 pass against FP32 logits.
    par = parity_holder
    parity_cos = float(
        float(par.get("dot", 0.0))
        / (math.sqrt(float(par.get("norm_a2", 0.0))) * math.sqrt(float(par.get("norm_b2", 0.0))) + 1e-12)
    )
    diff_mean = float(par.get("abs_diff_sum", 0.0)) / max(1.0, float(par.get("abs_diff_cnt", 0.0)))
    diff_max = float(par.get("abs_diff_max", 0.0))

    block_union_metrics: Dict[str, object] = {}
    for k in block_union_ks:
        block_union_metrics[f"k{int(k)}"] = evaluate_block_union_streaming(
            test_shards,
            head,
            block_k=int(k),
            theta_w1=DEFAULT_THETA_W1,
            target_offset=target_offset,
            verify_checksum=verify_checksum,
            verified_paths=verified_paths,
        )
    union_k16 = block_union_metrics.get("k16", {"union_recall": 0.0})

    stride32_p = evaluate_stride_p_next_streaming(
        test_shards,
        head,
        stride=DEFAULT_STRIDE,
        verify_checksum=verify_checksum,
        verified_paths=verified_paths,
    )
    stride16_p = evaluate_stride_p_next_streaming(
        test_shards,
        head,
        stride=16,
        verify_checksum=verify_checksum,
        verified_paths=verified_paths,
    )
    mh_stats = evaluate_multi_horizon_target_stats(
        test_shards,
        horizons=horizons_t,
        verify_checksum=verify_checksum,
        verified_paths=verified_paths,
    )

    fp32_vs_int8_delta = {
        "recall@10_delta": float(fp32_metrics.get("recall@10", 0.0) - int8_metrics.get("recall@10", 0.0)),
        "precision@10_delta": float(fp32_metrics.get("precision@10", 0.0) - int8_metrics.get("precision@10", 0.0)),
        "recall@16_delta": float(fp32_metrics.get("recall@16", 0.0) - int8_metrics.get("recall@16", 0.0)),
        "bce_delta": float(fp32_metrics.get("bce", 0.0) - int8_metrics.get("bce", 0.0)),
        "relative_recall@10_delta": float(
            (fp32_metrics.get("recall@10", 0.0) - int8_metrics.get("recall@10", 0.0))
            / max(1e-9, fp32_metrics.get("recall@10", 0.0))
        ),
    }
    sim_recall = float(max(int8_metrics.get("recall@20", 0.0), union_k16.get("union_recall", 0.0)))
    sim_rows = [
        dataclasses.asdict(
            simulate_crystalball_nvme_stall(
                cache_hit_rate=hit,
                pred_recall=min(0.95, max(0.10, sim_recall)),
                expected_accepted=8.0,
                block_k=16,
                nvme_bw_gbs=5.20,
                slab_full_mib=slab_full_mib,
            )
        )
        for hit in (0.75, 0.85, 0.90)
    ]

    elapsed = time.perf_counter() - t0
    swap_gib = 0.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                swap_gib = float(line.split()[1]) / (1024.0 * 1024.0)
                break
    except OSError:
        pass
    report: Dict[str, object] = {
        "schema": "cb-scale-report-v2",
        "device": dev_label,
        "bf16_autocast": use_bf16,
        "rank": rank,
        "out_bin": str(out_bin),
        "bin_bytes": file_bytes,
        "bin_mib": file_bytes / (1024.0 * 1024.0),
        "head_weight_ram_mib": head.weight_ram_bytes / (1024.0 * 1024.0),
        "head_backend": head.backend_name,
        "header_crc32c": f"{hdr.header_crc32c:08x}",
        "payload_crc32c": f"{hdr.payload_crc32c:08x}",
        "payload_sha256": hdr.payload_sha256.hex(),
        "with_aux_tables": with_aux_tables,
        "trace_dir": str(trace_dir),
        "trace_manifest_mode": manifest_mode,
        "n_train_shards": len(shards_by_split["train"]),
        "n_val_shards": len(shards_by_split["val"]),
        "n_test_shards": len(shards_by_split["test"]),
        "n_val_rows": int(max((int(h.get("val_rows", 0)) for h in train_history), default=0)),
        "n_test_rows": int(base_metrics.get("n_rows", 0)),
        "train_history": train_history,
        "baseline_empirical_test": base_metrics,
        "fp32_test": fp32_metrics,
        "int8_test": int8_metrics,
        "int8_block16_union_test": block_union_metrics.get("k16", {}),
        "multi_horizon_block_union_test": block_union_metrics,
        "multi_horizon_target_union_stats": mh_stats,
        "stride32_p_next": stride32_p,
        "stride16_p_next": stride16_p,
        "fp32_vs_int8_parity": {
            "cosine": parity_cos,
            "mean_abs_diff": float(diff_mean),
            "max_abs_diff": float(diff_max),
        },
        "fp32_vs_int8_delta": fp32_vs_int8_delta,
        "int8_calibration": {
            "enabled": bool(int8_calibrate),
            "w_shared": ws_qdiag,
            "w_route": wr_qdiag,
            "bias_correction": bias_diag,
        },
        "input_normalization": input_norm_diag,
        "router_init": router_diag,
        "aux_tables": aux_diag,
        "loss_config": {
            "focal_gamma": float(focal_gamma),
            "gamma_pos": float(gp),
            "gamma_neg": float(gn),
            "pos_weight": float(pos_weight),
            "neg_weight": float(neg_weight),
            "ranking_weight": float(ranking_weight),
            "cold_tail_weight": float(cold_tail_weight),
            "cold_tail_quantile": float(cold_tail_quantile),
            "evict_rank_weight": float(evict_rank_weight),
            "evict_horizon": int(evict_horizon),
            "evict_temperature": float(evict_temperature),
            "cache_slots": int(cache_slots),
        },
        "lr_schedule": {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "warmup_frac": float(warmup_frac),
            "min_lr_frac": float(min_lr_frac),
            "max_grad_norm": float(max_grad_norm),
            **schedule_info,
        },
        "targets": {
            "target_offset": int(target_offset),
            "horizons": [int(h) for h in horizons_t],
            "horizon_weights": [float(w) for w in horizon_weights_t],
            "stride": DEFAULT_STRIDE,
            "stride32_definition": "p_next = P(expert active at t is active at t+32, no turn_end crossing)",
        },
        "qat_final_epochs": int(qat_final_epochs),
        "sim_nvme_stall_reduction": sim_rows,
        "slab_full_mib": float(slab_full_mib),
        "elapsed_sec": elapsed,
        "peak_rss_gib": process_hwm_gib(),
        "rss_gib": process_rss_gib(),
        "swap_gib": float(swap_gib),
        "max_rss_gib": float(max_rss_gib),
    }
    if report_json is not None:
        report_json = Path(report_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scale-prep Crystal-Ball r=256 Trainer, Calibrated INT8 Exporter & OOS Evaluator"
    )
    ap.add_argument("--trace-dir", type=Path, default=Path("/home/q/Development/Scratch/trace_1m_v7"))
    ap.add_argument(
        "--out-bin",
        type=Path,
        default=Path("/home/q/Development/Scratch/trace_1m_v7/crystalball_r256_int8.bin"),
    )
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK, choices=(128, 256, 512))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--target-offset", type=int, default=1)
    ap.add_argument("--early-layer-weight", type=float, default=1.35)
    ap.add_argument("--no-aux-tables", action="store_true")
    ap.add_argument("--device", choices=("auto", "cpu", "rocm"), default="auto")
    ap.add_argument("--no-compile", action="store_true", default=True,
                    help="eager mode is mandatory; accepted for CLI compatibility")
    ap.add_argument("--slab-full-mib", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1018)
    ap.add_argument("--max-rss-gib", type=float, default=6.0)
    ap.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    ap.add_argument("--horizon-weights", type=float, nargs="+", default=list(DEFAULT_HORIZON_WEIGHTS))
    ap.add_argument("--focal-gamma", type=float, default=0.0)
    ap.add_argument("--gamma-pos", type=float, default=None)
    ap.add_argument("--gamma-neg", type=float, default=None)
    ap.add_argument("--pos-weight", type=float, default=1.5)
    ap.add_argument("--neg-weight", type=float, default=1.0)
    ap.add_argument("--ranking-weight", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=2.0)
    ap.add_argument("--qat-final-epochs", type=int, default=1)
    ap.add_argument("--no-input-norm", action="store_true")
    ap.add_argument("--input-norm-max-rows", type=int, default=16384)
    ap.add_argument("--router-init", choices=("auto", "nc16", "none", "off"), default="auto")
    ap.add_argument("--nc16-path", type=Path, default=DEFAULT_NC16_PATH)
    ap.add_argument("--no-int8-calibrate", action="store_true")
    ap.add_argument("--no-int8-bias-calibrate", action="store_true")
    ap.add_argument("--int8-calib-rows", type=int, default=512)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--max-val-rows", type=int, default=0)
    ap.add_argument("--max-test-rows", type=int, default=0)
    ap.add_argument("--no-verify-checksums", action="store_true")
    ap.add_argument("--block-union-ks", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--cold-tail-weight", type=float, default=0.25)
    ap.add_argument("--cold-tail-quantile", type=float, default=0.5)
    ap.add_argument("--evict-rank-weight", type=float, default=0.10)
    ap.add_argument("--evict-horizon", type=int, default=64)
    ap.add_argument("--evict-temperature", type=float, default=4.0)
    ap.add_argument("--cache-slots", type=int, default=3392)
    args = ap.parse_args(argv)
    rep = train_and_export(
        trace_dir=args.trace_dir,
        out_bin=args.out_bin,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        target_offset=args.target_offset,
        early_layer_weight=args.early_layer_weight,
        with_aux_tables=not args.no_aux_tables,
        device_req=args.device,
        seed=args.seed,
        max_rss_gib=args.max_rss_gib,
        slab_full_mib=(
            args.slab_full_mib
            if args.slab_full_mib is not None
            else MEAN_FULL_SLAB_BYTES / (1024.0 * 1024.0)
        ),
        report_json=args.report_json,
        horizons=args.horizons,
        horizon_weights=args.horizon_weights,
        focal_gamma=args.focal_gamma,
        gamma_pos=args.gamma_pos,
        gamma_neg=args.gamma_neg,
        pos_weight=args.pos_weight,
        neg_weight=args.neg_weight,
        ranking_weight=args.ranking_weight,
        warmup_frac=args.warmup_frac,
        min_lr_frac=args.min_lr_frac,
        max_grad_norm=args.max_grad_norm,
        qat_final_epochs=args.qat_final_epochs,
        input_norm=not args.no_input_norm,
        input_norm_max_rows=args.input_norm_max_rows,
        router_init=args.router_init,
        nc16_path=args.nc16_path,
        int8_calibrate=not args.no_int8_calibrate,
        int8_bias_calibrate=not args.no_int8_bias_calibrate,
        int8_calib_rows=args.int8_calib_rows,
        eval_batch_size=args.eval_batch_size,
        max_val_rows=args.max_val_rows,
        max_test_rows=args.max_test_rows,
        verify_checksum=not args.no_verify_checksums,
        block_union_ks=args.block_union_ks,
        cold_tail_weight=args.cold_tail_weight,
        cold_tail_quantile=args.cold_tail_quantile,
        evict_rank_weight=args.evict_rank_weight,
        evict_horizon=args.evict_horizon,
        evict_temperature=args.evict_temperature,
        cache_slots=args.cache_slots,
    )
    i8 = rep["int8_test"]
    bs = rep["baseline_empirical_test"]
    fp = rep["fp32_test"]
    delta = rep["fp32_vs_int8_delta"]
    par = rep["fp32_vs_int8_parity"]
    s32 = rep["stride32_p_next"]
    print(
        f"[train_crystalball] device={rep['device']} r={rep['rank']} "
        f"bin={rep['bin_mib']:.3f} MiB ram={rep['head_weight_ram_mib']:.3f} MiB ({rep['head_backend']}) "
        f"sha256={rep['payload_sha256'][:12]} "
        f"test_R@10={i8['recall@10']*100:.2f}% (fp32 {fp['recall@10']*100:.2f}%, base {bs['recall@10']*100:.2f}%) "
        f"R@16={i8['recall@16']*100:.2f}% P@10={i8['precision@10']*100:.2f}% "
        f"int8_delta_R@10={delta['recall@10_delta']*100:+.3f}pp parity_cos={par['cosine']:.6f} "
        f"stride32 AUROC={s32.get('auroc', 0.5):.4f} Brier={s32.get('brier', 0.0):.4f} "
        f"wall={rep['elapsed_sec']:.2f}s rss={rep['peak_rss_gib']:.3f} GiB swap={rep.get('swap_gib', 0.0):.3f} GiB"
    )
    print("  #1073 NVMe stall simulation (5.20 GB/s thermal cap, E[acc]=8.0, K=16):")
    for row in rep["sim_nvme_stall_reduction"]:
        print(
            f"    hit={row['cache_hit_rate']*100:4.0f}% recall={row['pred_recall']*100:5.1f}%: "
            f"stall {row['base_stall_ms']:5.2f} -> {row['cb_stall_ms']:5.2f} ms (-{row['stall_reduction_pct']:4.1f}%), "
            f"{row['base_tok_s']:5.1f} -> {row['cb_tok_s']:5.1f} tok/s (+{row['tok_s_lift_pct']:4.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
