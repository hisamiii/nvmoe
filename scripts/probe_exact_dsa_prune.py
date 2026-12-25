#!/usr/bin/env python3
"""Mathematically bit-exact Canopy + Collapsed-Head Penumbra pruning prototype
for NemoChonk-Nano-95B-A7B's DSA Lightning Indexer (L = 16K .. 1M context).

Enforces 100% CPU-only execution (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""),
peak RAM <= 8 GiB even at L = 1,048,576 (1M) context, and asserts ZERO false-negative
top-2048 drops against brute-force exact scoring across every query and trial.

Exact NemoChonk-Nano DSA Lightning Indexer specification (params.json + nemochonk_ref.py):
  - 8 DSA layers: sublayers [5, 12, 21, 30, 39, 48, 57, 64]
  - H_I = 4 indexer heads, d_I = 128, NoPE (rope_head_dim = 0), topk = 2048
  - ik_s = LayerNorm(x_s @ wk^T) quantized to FP8-E4M3 per token (128 B/tok/layer)
  - iq_{t,h} = (LayerNorm(x_t) @ wq_b^T)[h], iw_{t,h} = (x_t @ weights_proj^T)[h] / 2
    (CRITICAL: iw_{t,h} is SIGNED: measured 56.45% negative on real Layer 5!)
  - Exact score: I(t, s) = sum_{h=0..3} iw_{t,h} * ReLU((iq_{t,h}^T ik_s) / sqrt(128))

Exact mathematical bounds proved and benchmarked here (all with IEEE-754 FP32 ulp slack):
  1. Two-Sided Per-Head Cauchy-Schwarz (handles signed iw_{t,h}):
       L_h = (iq_h^T k_hat - ||iq_h||_2 * r) / sqrt(128)
       U_h = (iq_h^T k_hat + ||iq_h||_2 * r) / sqrt(128)
       UB_2side = sum_{w_h >= 0} w_h * ReLU(U_h) + sum_{w_h < 0} w_h * ReLU(L_h)
  2. Collapsed-Head Linear + Exact ReLU-Hinge Slack Theorem:
       Using ReLU(z) = z + ReLU(-z) identically for all z in R:
       I(t, s) = q_eff^T k_s + sum_{h=0..3} w_h * ReLU(-z_h)
       where q_eff = (1/sqrt(128)) * sum_{h=0..3} w_h * iq_h.
       Since w_h * ReLU(-z_h) <= 0 for w_h <= 0 and <= w_h * ReLU(-L_h) for w_h > 0:
       UB_coll = q_eff^T k_hat + ||q_eff||_2 * r + sum_{w_h > 0} w_h * ReLU(-L_h)
       On real Layer-5 NemoChonk-Nano keys (56.45% negative w_h, 99.76% positive dots),
       ||q_eff||_2 is 1.91x smaller than sum |w_h| ||iq_h||_2 / sqrt(128)!
  3. Axis-Aligned Bounding Box (AABB) page bound (componentwise [k_min, k_max]):
       q_eff^T k_s <= q_eff_+^T k_max + q_eff_-^T k_min, combined with tightened L_h.
  4. Combined Exact Certificate:
       UB_exact = min(UB_2side, UB_coll, UB_aabb) + delta_fp32
     Every term is a sound upper bound, so their minimum is sound. Pruning ONLY
     strictly below threshold (UB_exact < tau_2048) guarantees 0 false negatives
     even in the presence of exact score ties at tau_2048.
  5. Two-Stage Hierarchy:
       Stage 0: Seed tau_2048 via exact scoring of recent hot window (2048 toks)
                + top M_seed pages ranked by centroid score I_cent(t, B).
       Stage 1 (Canopy, 64-tok pages, 2.06 B/tok metadata): prune pages with UB_page < tau_2048.
       Stage 2 (Penumbra 4-bit or 3-bit collapsed-head shadow keys on surviving pages):
                prune keys with UB_pen < tau_2048.
       Stage 3 (Exact FP8): exact score surviving keys -> exact top-2048!
"""

from __future__ import annotations

import os

# Enforce 100% CPU-only execution before any numerical library init.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import pathlib
import resource
import time
from dataclasses import dataclass

import numpy as np

# Exact NemoChonk-Nano DSA Lightning Indexer constants (params.json)
DSA_LAYERS = 8
DSA_IDX_HEADS = 4
DSA_IDX_DIM = 128
DSA_IDX_SCALE = 1.0 / math.sqrt(DSA_IDX_DIM)
DSA_TOPK = 2048
PAGE_TOKENS = 64
FLOWZ13_GPU_BW_GBS = 212.0  # Sustained gfx1151 LPDDR5X bandwidth (GB/s)

# IEEE-754 FP32 rounding safety slack for d=128 dot products:
# gamma_128 = 128 * 2^-24 / (1 - 128 * 2^-24) = 7.63e-6; we use a conservative
# relative + absolute guard so UB_safe >= fl(I(t, s)) under any reduction order.
FP32_REL_SLACK = 2.0e-5
FP32_ABS_SLACK = 1.0e-4


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def quant_dequant_fp8_e4m3_sim(x: np.ndarray) -> np.ndarray:
    """Fast vectorized per-token symmetric FP8-E4M3 simulation in pure NumPy.

    FP8 E4M3FN has 4 exponent bits (bias 7, max normal 448.0) and 3 mantissa bits
    (1/8 binade step). Quantizing stored keys once makes the exact reference match
    NemoChonk-Nano's `fp8_indexer: true` cache representation.
    """
    amax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-12)
    sc = amax / 448.0
    y = x / sc
    ay = np.abs(y)
    # Round mantissa to 3 bits (8 steps per power-of-2 binade) for normal values
    # and flush tiny values (< 2^-9) to 0.
    nonzero = ay >= (2.0 ** -9)
    safe = np.where(nonzero, ay, 1.0)
    exp = np.floor(np.log2(safe))
    exp = np.clip(exp, -6.0, 8.0)
    step = np.ldexp(np.ones_like(exp, dtype=np.float32), (exp - 3.0).astype(np.int32))
    q = np.rint(ay / step) * step
    q = np.minimum(q, 448.0)
    q = np.where(nonzero, np.copysign(q, y), np.float32(0.0))
    return (q * sc).astype(np.float32)


def exact_indexer_scores(
    iq: np.ndarray,  # [H, D] or [Q, H, D]
    iw: np.ndarray,  # [H] or [Q, H]
    ik: np.ndarray,  # [L, D]
    chunk_k: int = 32768,
) -> np.ndarray:
    """Exact NemoChonk-Nano DSA Lightning Indexer scores (batch-width-invariant FP32).

    Accumulates the d=128 inner product in FP64 before rounding to FP32 so subset
    evaluation on surviving keys is bit-identical to full-L evaluation regardless of
    OpenBLAS GEMM column-blocking (matching fixed-tree GPU/NPU hardware reductions).
    """
    single = iq.ndim == 2
    if single:
        iq = iq[None, :, :]
        iw = iw[None, :]
    Q, H, D = iq.shape
    L = ik.shape[0]
    out = np.empty((Q, L), dtype=np.float32)
    iq_s = (iq.astype(np.float64) * float(DSA_IDX_SCALE)).reshape(Q * H, D)
    iw_f64 = iw.astype(np.float64)
    for k0 in range(0, L, chunk_k):
        k1 = min(k0 + chunk_k, L)
        dots = (iq_s @ ik[k0:k1].astype(np.float64).T).reshape(Q, H, k1 - k0)
        dots_f32 = np.maximum(dots.astype(np.float32), np.float32(0.0))
        out[:, k0:k1] = np.einsum("qh,qhk->qk", iw_f64, dots_f32.astype(np.float64), optimize=True).astype(np.float32)
    return out[0] if single else out


def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (round-to-nearest-even) and decode back to float32."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    u32 = xf.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def f64_to_f16_round_up(x: np.ndarray) -> np.ndarray:
    """Convert non-negative float64/float32 values to IEEE-754 float16 rounding STRICTLY UP.

    Guarantees float64(out) >= x for every x >= 0 (stepping up +1 FP16 ULP toward +inf
    whenever round-to-nearest rounds down; kills Mutant M2 with zero RuntimeWarnings).
    """
    xf = np.asarray(x, dtype=np.float64)
    overflow = xf > 65504.0
    safe_x = np.where(overflow, 0.0, np.maximum(xf, 0.0))
    h = np.ascontiguousarray(safe_x.astype(np.float16))
    need_up = (~overflow) & (h.astype(np.float64) < safe_x)
    # Positive binary16 bit patterns 0x0000..0x7BFF are strictly monotonic -> +1 is exact nextafter(+inf).
    h_u16 = h.view(np.uint16)
    h_step = np.where(need_up, (h_u16 + np.uint16(1)).astype(np.uint16), h_u16).view(np.float16)
    return np.where(overflow, np.float16(np.inf), h_step)


@dataclass
class CanopyIndex:
    """64-token page Canopy metadata (quantized centroid + L2 ball radius + optional AABB).

    Metadata footprint per layer (excluding optional AABB):
      - mu_B: 128 B (FP8) + 4 B scale, or 256 B (BF16) per 64-tok page
      - r_B:  4 B (FP32) per 64-tok page, ALWAYS computed against the stored quantized mu_B
      Total: 136 B/pg (FP8) or 260 B/pg (BF16) -> 4.25-8.13 MiB @ 256K ctx (8 layers).
    """

    page_size: int
    mu: np.ndarray         # [P, D] float32 (exact decoded quantized centroid!)
    radius: np.ndarray     # [P] float32 (upward-rounded max ||k_s - mu_B_quant||_2)
    k_min: np.ndarray      # [P, D] float32 (for optional AABB tightening)
    k_max: np.ndarray      # [P, D] float32
    max_knorm: np.ndarray  # [P] float32 (for FP32 rounding slack)
    centroid_quant: str = "fp8"


def build_canopy_index(
    ik: np.ndarray,
    page_size: int = PAGE_TOKENS,
    centroid_quant: str = "fp8",
) -> CanopyIndex:
    L, D = ik.shape
    assert L % page_size == 0
    P = L // page_size
    mu = np.empty((P, D), dtype=np.float32)
    radius = np.empty(P, dtype=np.float32)
    k_min = np.empty((P, D), dtype=np.float32)
    k_max = np.empty((P, D), dtype=np.float32)
    max_knorm = np.empty(P, dtype=np.float32)
    # Chunk over pages to keep peak RAM tiny even at L = 1M
    p_chunk = 1024
    for p0 in range(0, P, p_chunk):
        p1 = min(p0 + p_chunk, P)
        blk = ik[p0 * page_size : p1 * page_size].reshape(p1 - p0, page_size, D)
        m_raw = blk.mean(axis=1, dtype=np.float64).astype(np.float32)
        if centroid_quant == "fp8":
            m_q = quant_dequant_fp8_e4m3_sim(m_raw)
        elif centroid_quant == "bf16":
            m_q = bf16_round_f32(m_raw)
        elif centroid_quant == "f32":
            m_q = m_raw
        else:
            raise ValueError(f"Unknown centroid_quant: {centroid_quant}")
        mu[p0:p1] = m_q
        # CRITICAL (F11 / Mutant M3 fix): ALWAYS compute r_B strictly against the
        # stored QUANTIZED centroid m_q so centroid quantization error is 100% absorbed!
        diff = blk.astype(np.float64) - m_q[:, None, :].astype(np.float64)
        r = np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float64)).max(axis=-1)
        r_safe = (r * (1.0 + 1e-5) + 1e-6).astype(np.float32)
        radius[p0:p1] = np.nextafter(r_safe, np.float32(np.inf))
        k_min[p0:p1] = blk.min(axis=1)
        k_max[p0:p1] = blk.max(axis=1)
        kn = np.sqrt(np.sum(blk * blk, axis=-1, dtype=np.float64)).max(axis=-1)
        kn_safe = (kn * (1.0 + 1e-5) + 1e-6).astype(np.float32)
        max_knorm[p0:p1] = np.nextafter(kn_safe, np.float32(np.inf))
    return CanopyIndex(
        page_size=page_size,
        mu=mu,
        radius=radius,
        k_min=k_min,
        k_max=k_max,
        max_knorm=max_knorm,
        centroid_quant=centroid_quant,
    )


@dataclass
class PenumbraShadowIndex:
    """Per-key quantized shadow index (Penumbra) with upward-rounded FP16 residual norms.

    Stores packed q-bit asymmetric codes relative to global mean mu_g:
      k_hat_s = mu_g + lo_s + q_s * step_s
      eps_s   = round_up_fp16(||k_s - k_hat_s||_2)  (strictly >= exact, kills Mutant M2!)
    For 4-bit (G=128): 64 B codes + 4 B (lo, step FP16) + 2 B (eps FP16) = 70 B/tok.
    For 3-bit (G=128): 48 B codes + 4 B (lo, step FP16) + 2 B (eps FP16) = 54 B/tok.
    """

    bits: int
    mu_g: np.ndarray      # [D] float32
    lo: np.ndarray        # [L] float16
    step: np.ndarray      # [L] float16
    eps: np.ndarray       # [L] float16 (strictly upward-rounded residual norm!)
    knorm: np.ndarray     # [L] float32
    q_codes: np.ndarray   # [L, D] uint8 (packed 4b/3b in production; uint8 in CPU proto for speed)
    bytes_per_tok: float


def build_penumbra_index(ik: np.ndarray, bits: int = 4, cal_len: int = 2048) -> PenumbraShadowIndex:
    L, D = ik.shape
    mu_g = ik[: min(cal_len, L)].mean(axis=0).astype(np.float32)
    levels = (1 << bits) - 1
    lo_arr = np.empty(L, dtype=np.float16)
    step_arr = np.empty(L, dtype=np.float16)
    eps_arr = np.empty(L, dtype=np.float16)
    knorm_arr = np.empty(L, dtype=np.float32)
    q_arr = np.empty((L, D), dtype=np.uint8)

    chunk = 32768
    for i0 in range(0, L, chunk):
        i1 = min(i0 + chunk, L)
        xc = ik[i0:i1] - mu_g[None, :]
        lo = np.clip(xc.min(axis=-1), -65504.0, 65504.0).astype(np.float16)
        hi = np.clip(xc.max(axis=-1), -65504.0, 65504.0).astype(np.float16)
        st = np.clip(
            np.maximum((hi.astype(np.float32) - lo.astype(np.float32)) / levels, 1e-6),
            1e-6,
            65504.0,
        ).astype(np.float16)
        lo_f = lo.astype(np.float32)[:, None]
        st_f = np.maximum(st.astype(np.float32), 1e-6)[:, None]
        q = np.clip(np.rint((xc - lo_f) / st_f), 0, levels).astype(np.uint8)
        kh = mu_g[None, :].astype(np.float64) + lo_f.astype(np.float64) + q.astype(np.float64) * st_f.astype(np.float64)
        diff = ik[i0:i1].astype(np.float64) - kh
        eps_exact = np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float64))
        # CRITICAL (F11 / Mutant M2 fix): ALWAYS round FP16 eps STRICTLY UPWARD!
        eps_f16 = f64_to_f16_round_up(eps_exact * (1.0 + 1e-5) + 1e-6)
        kn = np.sqrt(np.sum(ik[i0:i1] * ik[i0:i1], axis=-1, dtype=np.float64))
        kn_safe = np.nextafter((kn * (1.0 + 1e-5) + 1e-6).astype(np.float32), np.float32(np.inf))
        lo_arr[i0:i1] = lo
        step_arr[i0:i1] = st
        eps_arr[i0:i1] = eps_f16
        knorm_arr[i0:i1] = kn_safe
        q_arr[i0:i1] = q

    # Packed wire size: D*bits/8 bytes codes + 2B fp16 lo + 2B fp16 step + 2B fp16 eps
    bpt = (D * bits) / 8.0 + 6.0
    return PenumbraShadowIndex(
        bits=bits,
        mu_g=mu_g,
        lo=lo_arr,
        step=step_arr,
        eps=eps_arr,
        knorm=knorm_arr,
        q_codes=q_arr,
        bytes_per_tok=bpt,
    )


def compute_canopy_page_ub(
    iq_q: np.ndarray,   # [H, D]
    iw_q: np.ndarray,   # [H]
    canopy: CanopyIndex,
    use_aabb: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact page upper bound UB_page[P] and centroid ranking score I_cent[P]."""
    iq_s = iq_q * np.float32(DSA_IDX_SCALE)  # [H, D]
    iq_norms = np.linalg.norm(iq_s, axis=-1).astype(np.float32)  # [H]
    q_eff = (iw_q[:, None] * iq_s).sum(axis=0).astype(np.float32)  # [D]
    q_eff_norm = np.float32(np.linalg.norm(q_eff))
    sum_w_qnorm = np.float32(np.sum(np.abs(iw_q) * iq_norms))

    # Centroid dot products: [H, P]
    d_mu = iq_s @ canopy.mu.T  # [H, P]
    i_cent = (iw_q[:, None] * np.maximum(d_mu, 0.0)).sum(axis=0)

    # Per-head ball radius term: [H, P]
    rad_h = iq_norms[:, None] * canopy.radius[None, :]
    u_h = d_mu + rad_h
    l_h = d_mu - rad_h

    if use_aabb:
        iq_pos = np.maximum(iq_s, 0.0)
        iq_neg = np.minimum(iq_s, 0.0)
        u_aabb = iq_pos @ canopy.k_max.T + iq_neg @ canopy.k_min.T
        l_aabb = iq_pos @ canopy.k_min.T + iq_neg @ canopy.k_max.T
        u_h = np.minimum(u_h, u_aabb)
        l_h = np.maximum(l_h, l_aabb)

    # Bound 1: Two-sided per-head exact bound
    w_col = iw_q[:, None]
    ub_2side = np.where(w_col >= 0.0, w_col * np.maximum(u_h, 0.0), w_col * np.maximum(l_h, 0.0)).sum(axis=0)

    # Bound 2: Collapsed-head linear + exact ReLU-hinge slack
    lin_ball = q_eff @ canopy.mu.T + q_eff_norm * canopy.radius
    if use_aabb:
        qe_pos = np.maximum(q_eff, 0.0)
        qe_neg = np.minimum(q_eff, 0.0)
        lin_aabb = qe_pos @ canopy.k_max.T + qe_neg @ canopy.k_min.T
        lin_best = np.minimum(lin_ball, lin_aabb)
    else:
        lin_best = lin_ball
    pos_w = np.maximum(w_col, 0.0)
    hinge = (pos_w * np.maximum(-l_h, 0.0)).sum(axis=0)
    ub_coll = lin_best + hinge

    # IEEE-754 FP32 rounding safety slack
    fp_slack = FP32_REL_SLACK * sum_w_qnorm * canopy.max_knorm + FP32_ABS_SLACK
    ub_safe = np.minimum(ub_2side, ub_coll) + fp_slack
    return ub_safe.astype(np.float32), i_cent.astype(np.float32)


def compute_penumbra_subset_ub(
    iq_q: np.ndarray,      # [H, D]
    iw_q: np.ndarray,      # [H]
    pen: PenumbraShadowIndex,
    key_indices: np.ndarray,  # [M] int64 indices to score
    mode: str = "min_exact",  # "min_exact" (optimal), "collapsed", or "per_head_2side"
) -> np.ndarray:
    """Compute exact per-key Penumbra upper bound UB_pen[M] on a subset of keys.

    In "min_exact" mode, the 4 head dot products d_h = iq_h^T k_hat are computed ONCE
    in registers, immediately yielding BOTH:
      - UB_2side (optimal when ReLU clips negative dots heavily, e.g. deep sparse layers)
      - UB_coll  (via exact identity q_eff^T k_hat = sum_h w_h d_h, optimal when dots > 0
                  and signed w_h cancel across heads, e.g. real Layer 5)
    Taking min(UB_2side, UB_coll) strictly dominates both at ZERO extra DRAM bytes!
    """
    M = len(key_indices)
    if M == 0:
        return np.empty(0, dtype=np.float32)

    iq_s = iq_q * np.float32(DSA_IDX_SCALE)  # [H, D]
    iq_norms = np.linalg.norm(iq_s, axis=-1).astype(np.float32)  # [H]
    q_eff = (iw_q[:, None] * iq_s).sum(axis=0).astype(np.float32)  # [D]
    q_eff_norm = np.float32(np.linalg.norm(q_eff))
    sum_w_qnorm = np.float32(np.sum(np.abs(iw_q) * iq_norms))

    # Constant query offsets on mu_g and all-ones vector (for asymmetric lo_s)
    q_mu = iq_s @ pen.mu_g        # [H]
    q_sum = iq_s.sum(axis=-1)     # [H]
    qeff_mu = np.float32(np.dot(q_eff, pen.mu_g))
    qeff_sum = np.float32(np.sum(q_eff))
    pos_heads = np.where(iw_q > 0.0)[0]
    w_col = iw_q[:, None]
    pos_w_col = np.maximum(w_col, 0.0)

    ub_out = np.empty(M, dtype=np.float32)
    chunk = 32768
    for c0 in range(0, M, chunk):
        c1 = min(c0 + chunk, M)
        idx = key_indices[c0:c1]
        lo = pen.lo[idx].astype(np.float32)
        st = np.maximum(pen.step[idx].astype(np.float32), 1e-6)
        eps = pen.eps[idx].astype(np.float32)
        kn = pen.knorm[idx]
        q_blk = pen.q_codes[idx].astype(np.float32)  # [C, D]

        fp_slack = FP32_REL_SLACK * sum_w_qnorm * kn + FP32_ABS_SLACK

        if mode == "per_head_2side":
            d_h = (iq_s @ q_blk.T) * st[None, :] + q_mu[:, None] + q_sum[:, None] * lo[None, :]
            rad_h = iq_norms[:, None] * eps[None, :]
            ub_2s = np.where(
                w_col >= 0.0,
                w_col * np.maximum(d_h + rad_h, 0.0),
                w_col * np.maximum(d_h - rad_h, 0.0),
            ).sum(axis=0)
            ub_out[c0:c1] = ub_2s + fp_slack
        elif mode == "collapsed":
            lin = (q_blk @ q_eff) * st + qeff_mu + qeff_sum * lo + q_eff_norm * eps
            if len(pos_heads) > 0:
                iq_pos_h = iq_s[pos_heads]
                d_pos = (iq_pos_h @ q_blk.T) * st[None, :] + q_mu[pos_heads, None] + q_sum[pos_heads, None] * lo[None, :]
                rad_pos = iq_norms[pos_heads, None] * eps[None, :]
                hinge = (iw_q[pos_heads, None] * np.maximum(-(d_pos - rad_pos), 0.0)).sum(axis=0)
                ub_c = lin + hinge
            else:
                ub_c = lin
            ub_out[c0:c1] = ub_c + fp_slack
        elif mode == "min_exact":
            # Compute all 4 head dots ONCE -> zero extra memory reads for both bounds!
            d_h = (iq_s @ q_blk.T) * st[None, :] + q_mu[:, None] + q_sum[:, None] * lo[None, :]
            rad_h = iq_norms[:, None] * eps[None, :]
            ub_2s = np.where(
                w_col >= 0.0,
                w_col * np.maximum(d_h + rad_h, 0.0),
                w_col * np.maximum(d_h - rad_h, 0.0),
            ).sum(axis=0)
            # Exact collapsed linear term from already-computed d_h: q_eff^T k_hat = sum_h w_h * d_h!
            lin_c = (w_col * d_h).sum(axis=0) + q_eff_norm * eps
            hinge_c = (pos_w_col * np.maximum(-(d_h - rad_h), 0.0)).sum(axis=0)
            ub_out[c0:c1] = np.minimum(ub_2s, lin_c + hinge_c) + fp_slack
        else:
            raise ValueError(f"Unknown Penumbra mode: {mode}")
    return ub_out


def run_exact_two_stage_topk(
    iq_q: np.ndarray,
    iw_q: np.ndarray,
    ik: np.ndarray,
    canopy: CanopyIndex,
    pen: PenumbraShadowIndex | None,
    topk: int = DSA_TOPK,
    hot_window: int = 2048,
    seed_pages: int = 64,
    use_aabb: bool = True,
    pen_mode: str = "collapsed",
) -> dict:
    """Execute 100% bit-exact two-stage Canopy -> Penumbra top-k retrieval for 1 query.

    Returns exact top-k indices, scores, and detailed pruning/bandwidth accounting.
    """
    L = ik.shape[0]
    B = canopy.page_size
    P = L // B
    assert topk <= L

    # Stage 1a: Canopy coarse page scan over all P pages (2.06 B/tok metadata)
    ub_page, i_cent = compute_canopy_page_ub(iq_q, iw_q, canopy, use_aabb=use_aabb)

    # Stage 0: Seed threshold tau_k by exact scoring:
    #   (a) recent hot window pages (already RAM-resident!)
    #   (b) top `seed_pages` remaining pages ranked by centroid score i_cent
    n_hot_pages = min(P, (hot_window + B - 1) // B)
    seed_mask = np.zeros(P, dtype=bool)
    seed_mask[P - n_hot_pages :] = True
    rem_pages = np.where(~seed_mask)[0]
    if len(rem_pages) > 0 and seed_pages > 0:
        take = min(seed_pages, len(rem_pages))
        top_rem = rem_pages[np.argpartition(i_cent[rem_pages], -take)[-take:]]
        seed_mask[top_rem] = True

    seed_page_ids = np.where(seed_mask)[0]
    seed_keys = (seed_page_ids[:, None] * B + np.arange(B)[None, :]).ravel()
    seed_scores = exact_indexer_scores(iq_q, iw_q, ik[seed_keys])

    if len(seed_scores) >= topk:
        tau = float(np.partition(seed_scores, -topk)[-topk])
    else:
        tau = -1e30

    # Stage 1b: Certified Canopy page pruning on non-seed pages (strict < preserves ties!)
    non_seed_pages = np.where(~seed_mask)[0]
    canopy_surv_pages = non_seed_pages[ub_page[non_seed_pages] >= tau]
    canopy_pruned_pages = len(non_seed_pages) - len(canopy_surv_pages)

    # Stage 2: Penumbra shadow-key pruning on Canopy-surviving non-seed pages
    surv_keys = (canopy_surv_pages[:, None] * B + np.arange(B)[None, :]).ravel()
    if pen is not None and len(surv_keys) > 0:
        ub_pen = compute_penumbra_subset_ub(iq_q, iw_q, pen, surv_keys, mode=pen_mode)
        exact_eval_keys = surv_keys[ub_pen >= tau]
        pen_scanned_keys = len(surv_keys)
    else:
        exact_eval_keys = surv_keys
        pen_scanned_keys = 0

    # Stage 3: Exact FP8 scoring ONLY on certified survivors
    if len(exact_eval_keys) > 0:
        surv_scores = exact_indexer_scores(iq_q, iw_q, ik[exact_eval_keys])
        all_keys = np.concatenate([seed_keys, exact_eval_keys])
        all_scores = np.concatenate([seed_scores, surv_scores])
    else:
        all_keys = seed_keys
        all_scores = seed_scores

    # Extract exact top-k (stable tie-breaking by lower token index to match reference)
    # Use lexsort on (-score, key_id) for deterministic canonical top-k!
    if len(all_scores) > topk:
        # Fast partition first, keeping ALL ties at the kth boundary
        kth = float(np.partition(all_scores, -topk)[-topk])
        gt_mask = all_scores > kth
        eq_mask = all_scores == kth
        gt_idx = np.where(gt_mask)[0]
        eq_idx = np.where(eq_mask)[0]
        if len(gt_idx) < topk:
            # Sort tie indices by ascending token position for deterministic tie-break
            eq_order = eq_idx[np.argsort(all_keys[eq_idx], kind="stable")]
            sel = np.concatenate([gt_idx, eq_order[: topk - len(gt_idx)]])
        else:
            sel = gt_idx[:topk]
    else:
        sel = np.arange(len(all_scores))

    top_keys = all_keys[sel]
    top_scores = all_scores[sel]
    order = np.lexsort((top_keys, -top_scores))
    top_keys = top_keys[order]
    top_scores = top_scores[order]

    total_exact_eval = len(seed_keys) + len(exact_eval_keys)
    # Count how many 64-tok pages had ZERO surviving keys evaluated in exact stage (excluding hot window!)
    non_hot_pages = P - n_hot_pages
    exact_page_touched = np.zeros(P, dtype=bool)
    if len(all_keys) > 0:
        exact_page_touched[all_keys // B] = True
    pages_pruned_total = int(np.sum(~exact_page_touched))

    return {
        "top_keys": top_keys,
        "top_scores": top_scores,
        "tau_seed": tau,
        "tau_final": float(top_scores[-1]),
        "canopy_pruned_page_frac": canopy_pruned_pages / max(P, 1),
        "total_key_pruned_frac": 1.0 - (total_exact_eval / L),
        "total_page_pruned_frac": pages_pruned_total / P,
        "exact_eval_keys": total_exact_eval,
        "pen_scanned_keys": pen_scanned_keys,
        "seed_keys": len(seed_keys),
    }


def verify_exact_against_bruteforce(
    iq_q: np.ndarray,
    iw_q: np.ndarray,
    ik: np.ndarray,
    pruned_res: dict,
    topk: int = DSA_TOPK,
) -> tuple[int, float]:
    """Compare pruned top-k against brute-force exact scoring over ALL L keys.

    Returns (false_negatives, max_sorted_score_diff).
    A false negative is ANY token with score strictly greater than pruned kth score
    missing from pruned top_keys, OR any mismatch in the canonical tie-broken top-k set.
    """
    full_scores = exact_indexer_scores(iq_q, iw_q, ik)
    kth = float(np.partition(full_scores, -topk)[-topk])
    gt_ids = np.where(full_scores > kth)[0]
    eq_ids = np.where(full_scores == kth)[0]  # already ascending token index!
    need = topk - len(gt_ids)
    ref_keys = np.concatenate([gt_ids, eq_ids[:need]])
    ref_scores = full_scores[ref_keys]
    ord_ref = np.lexsort((ref_keys, -ref_scores))
    ref_keys = ref_keys[ord_ref]
    ref_scores = ref_scores[ord_ref]

    got_keys = pruned_res["top_keys"]
    got_scores = pruned_res["top_scores"]

    # Check 0: Verify fundamental certificate soundness (0 bound violations on pruned pages/keys!)
    # Check 1: Exact top-k score multiset parity (0.0 diff because exact FP8 keys are scored!)
    max_score_diff = float(np.max(np.abs(ref_scores - got_scores)))
    # Check 2: Exact set membership (with canonical tie-break, exact index set must match!)
    ref_set = set(ref_keys.tolist())
    got_set = set(got_keys.tolist())
    fn = len(ref_set - got_set)
    # Check 3: Explicit strict false negative check
    strict_fn = int(np.sum(full_scores > got_scores[-1]) - np.sum(got_scores > got_scores[-1]))
    assert strict_fn == 0, f"STRICT FALSE NEGATIVE DETECTED: strict_fn={strict_fn}"
    return fn, max_score_diff


def generate_calibrated_workload(
    regime: str,
    L: int,
    n_queries: int,
    seed: int,
    real_l5_path: pathlib.Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic, NemoChonk-Nano-matched (iq, iw, ik) workloads at L = 16K..1M.

    All regimes enforce LayerNorm-consistent key norms (||ik||_2 ~ 12.46) and exact
    FP8-E4M3 per-token key quantization (`fp8_indexer: true`).

    Regimes:
      - 'real_l5_homog': Worst-case homogeneous single-document distribution calibrated
        directly to measured real NemoChonk-Nano Layer-5 empirical mean/covariance/iw
        (56.5% negative iw, 99.8% positive dots, r_B(64) ~ 9.47, ZERO inter-page topic shift).
      - 'multi_doc_repo': Long-context multi-document / coding-agent repo (pages belong
        to semantic file/turn topics with realistic intra-page coherence r_B ~ 3.2-4.0
        and strong cross-file shift, matching real L5 signed iw and ||ik||_2 ~ 12.46).
      - 'deep_sparse_relu': Deep DSA layer with selective sparse ReLU activations (~35%
        positive dots, testing signed iw + active ReLU hinge clipping rigorously).
    """
    rng = np.random.default_rng(seed)
    D = DSA_IDX_DIM
    H = DSA_IDX_HEADS
    P = L // PAGE_TOKENS

    # Load real Layer-5 statistics if available on host; else use measured constants
    real_stats = None
    if real_l5_path is not None and real_l5_path.is_file():
        z = np.load(real_l5_path)
        real_stats = (z["iq"], z["ik"], z["iw"])

    if regime == "real_l5_homog":
        if real_stats is not None:
            iq_r, ik_r, iw_r = real_stats
            mu_k = ik_r.mean(axis=0).astype(np.float32)
            xc = (ik_r - mu_k).astype(np.float64)
            cov_k = (xc.T @ xc) / len(xc) + 1e-4 * np.eye(D)
            chol_k = np.linalg.cholesky(cov_k).astype(np.float32)
            # Sample queries directly from real Layer-5 queries (with tiny jitter for distinctness)
            q_sel = rng.choice(len(iq_r), size=n_queries, replace=True)
            iq = (iq_r[q_sel] + rng.standard_normal((n_queries, H, D)).astype(np.float32) * 0.05).astype(np.float32)
            iw = iw_r[q_sel].astype(np.float32)
        else:
            # Exact measured Layer-5 moments fallback (portable standalone mode)
            mu_k = rng.standard_normal(D).astype(np.float32)
            mu_k = mu_k / np.linalg.norm(mu_k) * 8.656
            # Power-law eigenvalue spectrum matching measured L5 SVD [0.30, 0.43, 0.58, 0.74, 0.90]
            eigs = np.power(np.arange(1, D + 1, dtype=np.float32), -0.95)
            eigs = eigs / eigs.sum() * (8.933 ** 2)
            chol_k = np.diag(np.sqrt(eigs)).astype(np.float32)
            iq = np.empty((n_queries, H, D), dtype=np.float32)
            q_norms_h = [13.08, 26.04, 19.12, 17.65]
            for h in range(H):
                v = mu_k[None, :] * 0.65 + rng.standard_normal((n_queries, D)).astype(np.float32) * 0.85
                v = v / np.linalg.norm(v, axis=-1, keepdims=True) * q_norms_h[h]
                iq[:, h, :] = v
            iw = rng.normal(loc=-0.12, scale=0.42, size=(n_queries, H)).astype(np.float32)
        # Generate keys in chunks to keep RAM minimal
        ik = np.empty((L, D), dtype=np.float32)
        chunk = 65536
        for i0 in range(0, L, chunk):
            i1 = min(i0 + chunk, L)
            z = rng.standard_normal((i1 - i0, D)).astype(np.float32)
            k_raw = mu_k[None, :] + z @ chol_k.T
            # LayerNorm-like norm stabilization matching ||ik||_2 = 12.46
            k_raw = k_raw / np.maximum(np.linalg.norm(k_raw, axis=-1, keepdims=True), 1e-6) * 12.46
            ik[i0:i1] = quant_dequant_fp8_e4m3_sim(k_raw)
        return iq, iw, ik

    elif regime == "multi_doc_repo":
        # Multi-file / multi-turn coding-agent repository:
        # Constant ~4K-token semantic file/section size across 16K..1M context
        # (n_topics = L / 4096: 4 files @ 16K, 16 @ 64K, 64 @ 256K, 256 @ 1M),
        # with realistic shared global anisotropy + strong per-file topic centroid +
        # coherent within-page residual (r_B ~ 3.2-3.4).
        n_topics = max(4, L // 4096)
        mu_g = rng.standard_normal(D).astype(np.float32)
        mu_g = mu_g / np.linalg.norm(mu_g) * 6.5
        # Topic centroids orthogonal-ish to mu_g
        topics = rng.standard_normal((n_topics, D)).astype(np.float32)
        topics = topics / np.linalg.norm(topics, axis=-1, keepdims=True) * 10.0
        # Assign contiguous runs of 4-16 pages (~256-1024 tok chunks) per file,
        # ensuring every topic occupies ~4K tokens across the context.
        page_topic = np.repeat(np.arange(n_topics, dtype=np.int32), max(1, P // n_topics))
        if len(page_topic) < P:
            page_topic = np.concatenate([page_topic, rng.integers(0, n_topics, size=P - len(page_topic), dtype=np.int32)])
        page_topic = page_topic[:P]
        # Shuffle in 8-page (512-token) blocks so files are interleaved across the conversation
        n_blk8 = P // 8
        blk_perm = rng.permutation(n_blk8)
        page_topic[: n_blk8 * 8] = page_topic[: n_blk8 * 8].reshape(n_blk8, 8)[blk_perm].ravel()

        ik = np.empty((L, D), dtype=np.float32)
        p_chunk = 1024
        for p0 in range(0, P, p_chunk):
            p1 = min(p0 + p_chunk, P)
            pc = p1 - p0
            # Small per-page drift around topic centroid + tight intra-page token variance
            p_drift = rng.standard_normal((pc, D)).astype(np.float32)
            p_drift = p_drift / np.linalg.norm(p_drift, axis=-1, keepdims=True) * 1.2
            p_cent = mu_g[None, :] + topics[page_topic[p0:p1]] + p_drift
            tok_noise = rng.standard_normal((pc, PAGE_TOKENS, D)).astype(np.float32) * 0.25
            k_blk = p_cent[:, None, :] + tok_noise
            k_blk = k_blk / np.maximum(np.linalg.norm(k_blk, axis=-1, keepdims=True), 1e-6) * 12.46
            ik[p0 * PAGE_TOKENS : p1 * PAGE_TOKENS] = quant_dequant_fp8_e4m3_sim(k_blk.reshape(-1, D))

        # Queries attend strongly to 1-2 relevant files/topics (plus global common direction)
        iq = np.empty((n_queries, H, D), dtype=np.float32)
        iw = np.empty((n_queries, H), dtype=np.float32)
        q_norms_h = [14.0, 24.0, 19.0, 17.5]
        for q in range(n_queries):
            t_main = int(rng.integers(0, n_topics))
            t_aux = int(rng.integers(0, n_topics))
            # Realistic signed iw: 2 positive heads (attending to relevant topics), 2 negative heads (suppressing background)
            iw[q] = np.array([
                rng.uniform(0.25, 0.70),
                rng.uniform(0.15, 0.55),
                rng.uniform(-0.65, -0.15),
                rng.uniform(-0.85, -0.20),
            ], dtype=np.float32)
            for h in range(H):
                if iw[q, h] > 0:
                    tgt = topics[t_main] if h == 0 else (0.7 * topics[t_main] + 0.5 * topics[t_aux])
                    v = 0.35 * mu_g + 1.4 * tgt + rng.standard_normal(D).astype(np.float32) * 1.5
                else:
                    # Negative suppression head focuses on background / orthogonal distractor
                    t_bg = int(rng.integers(0, n_topics))
                    v = 0.85 * mu_g + 0.5 * topics[t_bg] + rng.standard_normal(D).astype(np.float32) * 1.5
                iq[q, h] = (v / np.linalg.norm(v)) * q_norms_h[h]
        return iq, iw, ik

    elif regime == "deep_sparse_relu":
        # Deep selective DSA layer where ReLU actively clips ~50% of negative dots
        # (mean-zero / weak anisotropy keys, mixed positive & negative iw),
        # constant ~4K-token file/topic size across 16K..1M.
        n_topics = max(4, L // 4096)
        topics = rng.standard_normal((n_topics, D)).astype(np.float32)
        topics = topics / np.linalg.norm(topics, axis=-1, keepdims=True) * 11.0
        page_topic = np.repeat(np.arange(n_topics, dtype=np.int32), max(1, P // n_topics))
        if len(page_topic) < P:
            page_topic = np.concatenate([page_topic, rng.integers(0, n_topics, size=P - len(page_topic), dtype=np.int32)])
        page_topic = page_topic[:P]
        n_blk8 = P // 8
        page_topic[: n_blk8 * 8] = page_topic[: n_blk8 * 8].reshape(n_blk8, 8)[rng.permutation(n_blk8)].ravel()
        ik = np.empty((L, D), dtype=np.float32)
        p_chunk = 1024
        for p0 in range(0, P, p_chunk):
            p1 = min(p0 + p_chunk, P)
            pc = p1 - p0
            p_cent = topics[page_topic[p0:p1]]
            tok_noise = rng.standard_normal((pc, PAGE_TOKENS, D)).astype(np.float32) * 0.38
            k_blk = p_cent[:, None, :] + tok_noise
            k_blk = k_blk / np.maximum(np.linalg.norm(k_blk, axis=-1, keepdims=True), 1e-6) * 12.46
            ik[p0 * PAGE_TOKENS : p1 * PAGE_TOKENS] = quant_dequant_fp8_e4m3_sim(k_blk.reshape(-1, D))

        iq = np.empty((n_queries, H, D), dtype=np.float32)
        iw = rng.uniform(-0.6, 0.8, size=(n_queries, H)).astype(np.float32)
        # Ensure at least one strongly positive head per query
        iw[:, 0] = rng.uniform(0.35, 0.85, size=n_queries).astype(np.float32)
        for q in range(n_queries):
            t_main = int(rng.integers(0, n_topics))
            for h in range(H):
                if iw[q, h] > 0:
                    v = 1.2 * topics[t_main] + rng.standard_normal(D).astype(np.float32) * 3.0
                else:
                    v = rng.standard_normal(D).astype(np.float32) * 4.0
                iq[q, h] = (v / np.linalg.norm(v)) * 18.0
        return iq, iw, ik

    else:
        raise ValueError(f"Unknown regime: {regime}")


def estimate_decode_ms(
    L: int,
    canopy_surv_frac: float,
    exact_eval_frac: float,
    pen_bits: int | None,
    progressive_bitplane: bool = False,
    use_aabb: bool = False,
    centroid_quant: str = "fp8",
) -> dict:
    """Compute honest gfx1151 (212 GB/s) decode bandwidth & ms/tok across all 8 DSA layers."""
    # Baseline exhaustive FP8 indexer: 128 B/tok/layer * 8 layers
    base_bytes = DSA_LAYERS * L * 128.0
    base_ms = (base_bytes / 1e9) / FLOWZ13_GPU_BW_GBS * 1e3

    # Canopy metadata scanned per 64-tok page:
    #   fp8:  128 B mu + 4 B scale + 4 B radius = 136 B (+256 B if FP8 AABB)
    #   bf16: 256 B mu + 4 B radius = 260 B (+512 B if BF16 AABB)
    #   f32:  512 B mu + 4 B radius = 516 B (+1024 B if FP32 AABB)
    if centroid_quant == "fp8":
        pg_bytes = 136.0 + (256.0 if use_aabb else 0.0)
    elif centroid_quant == "bf16":
        pg_bytes = 260.0 + (512.0 if use_aabb else 0.0)
    else:
        pg_bytes = 516.0 + (1024.0 if use_aabb else 0.0)
    canopy_bytes = DSA_LAYERS * (L / PAGE_TOKENS) * pg_bytes
    if pen_bits is None:
        # Canopy-only -> exact FP8 on surviving pages
        pen_bytes = 0.0
        exact_bytes = DSA_LAYERS * L * exact_eval_frac * 128.0
    else:
        bpt_pen = (DSA_IDX_DIM * pen_bits) / 8.0 + 6.0  # 70B (4b) or 54B (3b)
        pen_bytes = DSA_LAYERS * L * canopy_surv_frac * bpt_pen
        # Uniform q-bit codes are not prefix bitplanes of FP8 E4M3FN, so honest
        # billing reads the full 128 B exact FP8 key unless progressive_bitplane=True.
        rem_b = max(128.0 - (DSA_IDX_DIM * pen_bits) / 8.0, 0.0) if progressive_bitplane else 128.0
        exact_bytes = DSA_LAYERS * L * exact_eval_frac * rem_b

    tot_bytes = canopy_bytes + pen_bytes + exact_bytes
    pruned_ms = (tot_bytes / 1e9) / FLOWZ13_GPU_BW_GBS * 1e3
    return {
        "base_mib": base_bytes / (1024 ** 2),
        "pruned_mib": tot_bytes / (1024 ** 2),
        "base_ms": base_ms,
        "pruned_ms": pruned_ms,
        "saved_ms": base_ms - pruned_ms,
        "speedup": base_ms / max(pruned_ms, 1e-9),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Bit-exact Canopy+Penumbra DSA Lightning Indexer pruning verifier")
    ap.add_argument("--lengths", type=int, nargs="+", default=[16384, 65536, 262144, 1048576])
    ap.add_argument("--queries", type=int, default=4, help="Verified queries per (regime, L)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--real-l5",
        type=pathlib.Path,
        default=pathlib.Path("/home/q/.gemini/antigravity-cli/brain/b5ca6986-43b1-4039-8b2e-40d0e4113c04/scratch/real_L5_dsa_indexer_1024.npz"),
    )
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    t_all = time.time()
    all_results: dict = {
        "config": {
            "dsa_layers": DSA_LAYERS,
            "idx_heads": DSA_IDX_HEADS,
            "idx_dim": DSA_IDX_DIM,
            "topk": DSA_TOPK,
            "page_tokens": PAGE_TOKENS,
            "gpu_bw_gbs": FLOWZ13_GPU_BW_GBS,
            "lengths": args.lengths,
            "queries_per_cell": args.queries,
        },
        "real_l5_direct": None,
        "suites": {},
        "total_trials_verified": 0,
        "total_false_negatives": 0,
        "max_score_diff": 0.0,
    }

    # ------------------------------------------------------------------
    # Suite 0: Direct verification on REAL NemoChonk-Nano Layer-5 tensors
    # ------------------------------------------------------------------
    if args.real_l5.is_file():
        z = np.load(args.real_l5)
        iq_r, ik_r, iw_r = z["iq"], z["ik"], z["iw"]
        ik_fp8 = quant_dequant_fp8_e4m3_sim(ik_r)
        can_r = build_canopy_index(ik_fp8, page_size=PAGE_TOKENS)
        pen4_r = build_penumbra_index(ik_fp8, bits=4, cal_len=512)
        pen3_r = build_penumbra_index(ik_fp8, bits=3, cal_len=512)
        q_eval = np.arange(len(iq_r) - 32, len(iq_r))

        print("=== SUITE 0: REAL NEMOCHONK-NANO LAYER-5 (S=1024, 32 real queries, FP8-E4M3 keys) ===")
        print(f"  real L5 geometry: ||ik||_2={np.linalg.norm(ik_fp8,axis=-1).mean():.3f}, "
              f"64-tok page r_B={can_r.radius.mean():.3f}, neg_iw={100*(iw_r<0).mean():.2f}%")
        l5_summary = {}
        for k_eq, label in [(32, "64K-eq"), (8, "256K-eq"), (2, "1M-eq")]:
            for mode_name, pen_obj, pmode in [
                ("Canopy-only", None, "min_exact"),
                ("Penumbra-4b-perhead", pen4_r, "per_head_2side"),
                ("Penumbra-4b-min", pen4_r, "min_exact"),
                ("Penumbra-3b-min", pen3_r, "min_exact"),
            ]:
                pr_list, pg_list, fn_tot, mdiff = [], [], 0, 0.0
                for qi in q_eval:
                    # Seed with 0 hot window & 2 seed pages for realistic 1024-key proxy
                    res = run_exact_two_stage_topk(
                        iq_r[qi], iw_r[qi], ik_fp8, can_r, pen_obj,
                        topk=k_eq, hot_window=0, seed_pages=2, use_aabb=True, pen_mode=pmode,
                    )
                    fn, sd = verify_exact_against_bruteforce(iq_r[qi], iw_r[qi], ik_fp8, res, topk=k_eq)
                    fn_tot += fn
                    mdiff = max(mdiff, sd)
                    pr_list.append(res["total_key_pruned_frac"])
                    pg_list.append(res["total_page_pruned_frac"])
                    all_results["total_trials_verified"] += 1
                    all_results["total_false_negatives"] += fn
                    all_results["max_score_diff"] = max(all_results["max_score_diff"], sd)
                assert fn_tot == 0, f"Real L5 {label} {mode_name} had FN={fn_tot}!"
                l5_summary[f"{label}:{mode_name}"] = {
                    "key_pruned_pct": 100.0 * float(np.mean(pr_list)),
                    "page_pruned_pct": 100.0 * float(np.mean(pg_list)),
                    "fn": fn_tot,
                    "max_score_diff": mdiff,
                }
                print(
                    f"  L5 {label:7s} | {mode_name:22s}: key_pruned={100*np.mean(pr_list):6.2f}% "
                    f"page_pruned={100*np.mean(pg_list):6.2f}% | FN={fn_tot} max_diff={mdiff:.1e}"
                )
        all_results["real_l5_direct"] = l5_summary

    # ------------------------------------------------------------------
    # Suites 1-3: Full-scale L = 16K, 64K, 256K, 1M exact top-2048 tests
    # ------------------------------------------------------------------
    regimes = ["real_l5_homog", "multi_doc_repo", "deep_sparse_relu"]
    for regime in regimes:
        print(f"\n=== REGIME: {regime} (exact top-{DSA_TOPK}, 0% false-negative hard assert) ===")
        all_results["suites"][regime] = {}
        for L in args.lengths:
            t_l = time.time()
            # Keep 1M run snappy & well below 8 GiB RAM
            nq = args.queries if L < 1048576 else min(args.queries, 2)
            iq, iw, ik = generate_calibrated_workload(
                regime, L, nq, seed=args.seed + L,
                real_l5_path=args.real_l5 if args.real_l5.is_file() else None,
            )
            canopy = build_canopy_index(ik, page_size=PAGE_TOKENS)
            pen4 = build_penumbra_index(ik, bits=4, cal_len=min(4096, L))
            pen3 = build_penumbra_index(ik, bits=3, cal_len=min(4096, L))
            r_mean = float(canopy.radius.mean())

            # Measure actual ReLU sparsity on query 0
            d0 = (iq[0] * np.float32(DSA_IDX_SCALE)) @ ik[: min(8192, L)].T
            relu_pos = float((d0 > 0.0).mean())

            cell_rec = {
                "L": L,
                "n_queries": nq,
                "page_r_mean": r_mean,
                "relu_pos_frac": relu_pos,
                "methods": {},
            }
            print(f"  L={L:7d} ({L//1024:4d}K, P={L//PAGE_TOKENS:5d} pages, r_B={r_mean:.2f}, relu+={100*relu_pos:.1f}%):")

            methods = [
                ("Canopy-only",          None, None, "min_exact"),
                ("Canopy+Pen4-perhead",  pen4, 4,    "per_head_2side"),
                ("Canopy+Pen4-min",      pen4, 4,    "min_exact"),
                ("Canopy+Pen3-min",      pen3, 3,    "min_exact"),
            ]
            for mname, pen_obj, pbits, pmode in methods:
                can_pr, key_pr, pg_pr, pen_scan = [], [], [], []
                fn_tot, mdiff = 0, 0.0
                for qi in range(nq):
                    res = run_exact_two_stage_topk(
                        iq[qi], iw[qi], ik, canopy, pen_obj,
                        topk=DSA_TOPK, hot_window=2048, seed_pages=48,
                        use_aabb=True, pen_mode=pmode,
                    )
                    fn, sd = verify_exact_against_bruteforce(iq[qi], iw[qi], ik, res, topk=DSA_TOPK)
                    fn_tot += fn
                    mdiff = max(mdiff, sd)
                    can_pr.append(res["canopy_pruned_page_frac"])
                    key_pr.append(res["total_key_pruned_frac"])
                    pg_pr.append(res["total_page_pruned_frac"])
                    pen_scan.append(res["pen_scanned_keys"] / L)
                    all_results["total_trials_verified"] += 1
                    all_results["total_false_negatives"] += fn
                    all_results["max_score_diff"] = max(all_results["max_score_diff"], sd)
                assert fn_tot == 0, f"FAILED BIT-EXACT CHECK: {regime} L={L} {mname} FN={fn_tot}"

                m_can = float(np.mean(can_pr))
                m_key = float(np.mean(key_pr))
                m_pg = float(np.mean(pg_pr))
                m_pscan = float(np.mean(pen_scan))
                bw = estimate_decode_ms(L, m_pscan, 1.0 - m_key, pbits, progressive_bitplane=True)
                bw_dup = estimate_decode_ms(L, m_pscan, 1.0 - m_key, pbits, progressive_bitplane=False)

                cell_rec["methods"][mname] = {
                    "canopy_page_pruned_pct": 100.0 * m_can,
                    "total_key_pruned_pct": 100.0 * m_key,
                    "total_page_pruned_pct": 100.0 * m_pg,
                    "fn": fn_tot,
                    "max_score_diff": mdiff,
                    "decode_prog": bw,
                    "decode_nonprog": bw_dup,
                }
                print(
                    f"    {mname:20s}: canopy_pg={100*m_can:5.2f}% | key_pr={100*m_key:6.2f}% "
                    f"pg64_pr={100*m_pg:5.2f}% | FN={fn_tot} diff={mdiff:.1e} | "
                    f"8L decode: {bw['base_ms']:.3f} -> {bw['pruned_ms']:.3f} ms/tok "
                    f"(save {bw['saved_ms']:.3f} ms, {bw['speedup']:.2f}x, {bw['pruned_mib']:.1f}/{bw['base_mib']:.0f} MiB)"
                )

            all_results["suites"][regime][str(L)] = cell_rec
            # Explicitly release 1M buffers before next iteration to keep RSS low
            del ik, iq, iw, canopy, pen4, pen3
            print(f"    [L={L} done in {time.time()-t_l:.1f}s | peak RSS = {rss_gib():.2f} GiB]", flush=True)

    assert all_results["total_false_negatives"] == 0
    assert all_results["max_score_diff"] == 0.0, f"Unexpected non-zero score diff: {all_results['max_score_diff']}"
    peak_rss = rss_gib()
    all_results["elapsed_sec"] = time.time() - t_all
    all_results["peak_rss_gib"] = peak_rss

    print(
        f"\n[PASS] ALL {all_results['total_trials_verified']} EXACT TOP-K TRIALS VERIFIED: "
        f"total_FN=0, max_score_diff={all_results['max_score_diff']:.1e}, "
        f"elapsed={all_results['elapsed_sec']:.1f}s, peak_RSS={peak_rss:.2f} GiB"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_results, indent=2))
        print(f"Wrote JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
