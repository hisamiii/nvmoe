#!/usr/bin/env python3
"""Offline anti-correlated column permutation (anti_greedy) for bit-exact 2:4 sparse w2.

Implements the offline column permutation verified in results/npu_dsa_frontier.md (#862):
  For any column permutation pi of {0, ..., K-1}, MoE / MLP w2 satisfies the exact
  bit-identical invariance:
      a @ W2.T == (a @ P_pi) @ (W2 @ P_pi).T
               == a_perm^(1) @ W2_perm.T + a_perm^(2) @ W2_perm.T
  where every 4-tuple of a_perm^(1) and a_perm^(2) has <= 2 non-zeros (valid 2:4 sparse),
  and a_perm^(1) + a_perm^(2) == a_perm with split_err == 0.000e+00 (0.0% dropped neurons).

Packing columns offline with `anti_greedy` (greedy co-firing 4-tuple packing) minimizes
>2/4 overflow (measured 2.46% -> 1.57% held-out on real NemoChonk-Nano-95B experts,
-36.2% overall and -47.6% on M00) and integrates losslessly with .nc16's 12-bit
`orig_col_map` scatter (NC16_SLAB_FLAG_W1_SCATTER).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class PermStats:
    """Bit-exact 2:4 sparsity and overflow metrics for a column permutation."""

    n_tokens: int
    n_cols: int
    zero_frac: float
    gt2_frac: float        # Fraction of 4-tuples with >= 3 non-zeros (>2/4 overflow)
    ovf_nz_frac: float     # Overflow elements / total non-zero elements
    ovf_tot_frac: float    # Overflow elements / total (N * K) elements
    az8_frac: float        # Fraction of 1-tok x 8-col blocks that are all-zero
    az16_frac: float       # Fraction of 1-tok x 16-col blocks that are all-zero
    ovf_t8x16_frac: float  # Fraction of 8-tok x 16-col tiles with >= 1 overflow
    split_max_err: float   # Exact max |a_perm - (a_pass1 + a_pass2)| (must be 0.0)


def validate_perm(perm: np.ndarray, k: Optional[int] = None) -> np.ndarray:
    """Verify `perm` is an exact bijection of 0..K-1 and return int32 view."""
    p = np.asarray(perm, dtype=np.int32)
    if p.ndim != 1:
        raise ValueError(f"perm must be 1D, got shape {p.shape}")
    n = int(p.shape[0])
    if k is not None and n != k:
        raise ValueError(f"perm length {n} != expected {k}")
    if n == 0:
        return p
    if int(p.min()) != 0 or int(p.max()) != n - 1:
        raise ValueError(f"perm out of range [0, {n - 1}]")
    seen = np.zeros(n, dtype=np.bool_)
    seen[p] = True
    if not bool(seen.all()):
        raise ValueError("perm is not a bijection (duplicate entries detected)")
    return p


def invert_perm(perm: np.ndarray) -> np.ndarray:
    """Return exact inverse permutation `inv` such that `perm[inv] == inv[perm] == arange(K)`."""
    p = validate_perm(perm)
    inv = np.empty_like(p)
    inv[p] = np.arange(p.shape[0], dtype=p.dtype)
    return inv


def permute_weight_cols(w: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Permute the last axis (columns) of weight tensor `w`: `W_perm = W[..., perm]`."""
    p = validate_perm(perm, w.shape[-1])
    return np.ascontiguousarray(w[..., p])


def unpermute_weight_cols(w_perm: np.ndarray, inv_perm: np.ndarray) -> np.ndarray:
    """Invert column permutation: `W_orig = W_perm[..., inv_perm]` (bit-exact)."""
    inv = validate_perm(inv_perm, w_perm.shape[-1])
    return np.ascontiguousarray(w_perm[..., inv])


def permute_w1_rows(w1: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Permute output rows (axis 0) of `w1` to match `w2` column permutation."""
    p = validate_perm(perm, w1.shape[0])
    return np.ascontiguousarray(w1[p, ...])


def compose_nc16_orig_col_map(
    perm: np.ndarray,
    alive_idx: Optional[np.ndarray] = None,
    max_cols: int = 4096,
) -> np.ndarray:
    """Build `.nc16`-compatible uint16 `orig_col_map` (12-bit scatter slots 0..4095).

    Compatible directly with `pack_mxfp4_rows_w64_c(..., orig_col_map=...)` and
    `NC16_SLAB_FLAG_W1_SCATTER`:
      - If `alive_idx` is None: returns `perm.astype(np.uint16)` mapping permuted slot `r`
        to original hidden index `perm[r]`.
      - If `alive_idx` is provided (length `n_alive`): `perm` permutes the `n_alive` live
        columns, and `orig_col_map[r] = alive_idx[perm[r]]` maps packed row `r` back to
        its original column index in `0..4095`.
    """
    p = validate_perm(perm)
    if alive_idx is not None:
        a = np.asarray(alive_idx, dtype=np.int32)
        if a.ndim != 1 or a.shape[0] != p.shape[0]:
            raise ValueError(f"alive_idx shape {a.shape} incompatible with perm {p.shape}")
        mapped = a[p]
    else:
        mapped = p
    if mapped.size > 0 and (int(mapped.min()) < 0 or int(mapped.max()) >= max_cols):
        raise ValueError(f"orig_col_map values must lie in [0, {max_cols - 1}]")
    return np.ascontiguousarray(mapped.astype(np.uint16))


def split_2_4_exact(
    a: np.ndarray,
    group_size: int = 4,
    mode: str = "topk",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-identical additive 2-pass 2:4 sparse decomposition (`split_err == 0.0`).

    Splits `a` (shape `[..., K]`, K divisible by `group_size=4`) into `(a_pass1, a_pass2)`
    such that:
      1. Every 4-tuple in `a_pass1` has <= 2 non-zeros.
      2. Every 4-tuple in `a_pass2` has <= 2 non-zeros.
      3. `a_pass1 + a_pass2 == a` BIT-IDENTICALLY (disjoint support, zero rounding!).
    """
    if group_size != 4:
        raise ValueError(f"2:4 split requires group_size=4, got {group_size}")
    arr = np.asarray(a)
    if arr.shape[-1] % 4 != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be divisible by 4")

    orig_shape = arr.shape
    g = arr.reshape(-1, orig_shape[-1] // 4, 4)
    nz = g != 0

    if mode == "topk":
        # Keep the 2 largest-magnitude entries per 4-tuple in Pass 1 (ties broken by index).
        mag = np.abs(g)
        # Put zeros strictly below any non-zero entry.
        score = np.where(nz, mag, -1.0)
        order = np.argsort(-score, axis=-1, kind="stable")
        keep_mask = np.zeros_like(nz, dtype=np.bool_)
        top2_idx = order[..., :2]
        np.put_along_axis(keep_mask, top2_idx, True, axis=-1)
        pass1_mask = nz & keep_mask
    elif mode == "first2":
        # Keep the first 2 non-zero entries in each 4-tuple in Pass 1.
        csum = np.cumsum(nz.astype(np.int8), axis=-1)
        pass1_mask = nz & (csum <= 2)
    else:
        raise ValueError(f"Unknown split mode: {mode}")

    pass2_mask = nz & (~pass1_mask)
    zero = np.zeros((), dtype=arr.dtype)
    a1 = np.where(pass1_mask, g, zero).reshape(orig_shape)
    a2 = np.where(pass2_mask, g, zero).reshape(orig_shape)
    return a1, a2


def _as_binary_active(activations: np.ndarray) -> np.ndarray:
    arr = np.asarray(activations)
    if arr.ndim != 2:
        raise ValueError(f"activations must be 2D [N, K], got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return arr
    return arr != 0


def fit_fold4_perm(activations: np.ndarray) -> np.ndarray:
    """4-way snake rate-fold permutation (fast baseline from results/npu_dsa_frontier.md)."""
    active = _as_binary_active(activations)
    k = active.shape[1]
    rates = active.mean(axis=0)
    order = np.argsort(-rates, kind="stable").astype(np.int32)
    n_groups = k // 4
    rem = k % 4
    if n_groups == 0:
        return order
    # Partition sorted columns into 4 quartiles; reverse odd quartiles for snake folding.
    q = order[: n_groups * 4].reshape(4, n_groups)
    q[1] = q[1, ::-1]
    q[3] = q[3, ::-1]
    perm = q.T.reshape(-1)
    if rem > 0:
        perm = np.concatenate([perm, order[n_groups * 4 :]])
    return validate_perm(perm, k)


def fit_cold_sort_perm(activations: np.ndarray) -> np.ndarray:
    """Ascending firing-rate sort (maximizes az8/az16, increases >2/4 overflow)."""
    active = _as_binary_active(activations)
    rates = active.mean(axis=0)
    return validate_perm(np.argsort(rates, kind="stable").astype(np.int32), active.shape[1])


def fit_hybrid_reg_perm(
    activations: np.ndarray,
    cold_frac: float = 0.25,
    reg: float = 0.15,
) -> np.ndarray:
    """Pareto-optimal hybrid permutation (hyb25_reg / hyb37_reg from npu_dsa_frontier.md):
    Clusters the coldest `cold_frac` columns (rounded to multiple of 16 for exact 16-col
    K-strip all-zero skip) at the prefix in ascending firing-rate order, and packs the
    remaining hot columns with regularized anti_greedy to minimize >2/4 overflow!
    """
    active = _as_binary_active(activations)
    k = active.shape[1]
    rates = active.mean(axis=0)
    n_cold = int((k * cold_frac) // 16) * 16
    order = np.argsort(rates, kind="stable").astype(np.int32)
    cold_cols = order[:n_cold]
    hot_cols = order[n_cold:]
    if hot_cols.size >= 4:
        local_hot = _anti_greedy_core(active[:, hot_cols], reg=reg)
        hot_perm = hot_cols[local_hot]
    else:
        hot_perm = hot_cols
    perm = np.concatenate([cold_cols, hot_perm])
    return validate_perm(perm, k)


def _anti_greedy_core(
    active_sub: np.ndarray,
    reg: float = 0.0,
) -> np.ndarray:
    """Greedy co-firing 4-tuple packing on binary matrix `active_sub` [N, M].

    Constructs M // 4 4-tuples sequentially:
      - Seed c0 with the hottest remaining unassigned column.
      - Pick c1 minimizing pairwise co-firing C_eff[c0, j] (anti-correlated pairing).
      - Pick c2 and c3 minimizing exact >=3/4 overflow tokens (occ >= 2) first and
        regularized pairwise overlap second, breaking ties deterministically.
    Returns local permutation of 0..M-1.
    """
    n_tok, m = active_sub.shape
    if m < 4 or n_tok == 0:
        return np.arange(m, dtype=np.int32)

    b_f32 = active_sub.astype(np.float32, copy=False)
    b_u8 = active_sub.astype(np.uint8, copy=False)
    rates = b_f32.mean(axis=0)  # [M]

    # Single BLAS SGEMM for exact pairwise co-firing counts [M, M].
    cofire = b_f32.T @ b_f32
    if reg > 0.0:
        indep = float(n_tok) * np.outer(rates, rates).astype(np.float32)
        cofire_eff = (1.0 - reg) * cofire + reg * indep
    else:
        cofire_eff = cofire

    # Process hottest columns first so high-firing columns get first pick of
    # anti-correlated partners before the pool shrinks.
    hot_order = np.argsort(-rates, kind="stable").astype(np.int32)
    used = np.zeros(m, dtype=np.bool_)
    n_groups = m // 4
    perm = np.empty(m, dtype=np.int32)

    inf = np.float32(1e30)
    pair_reg_w = np.float32(0.05 if reg > 0.0 else 0.01)
    # Tiny rate tie-breaker: prefer pairing non-conflicting hot columns together
    # rather than wasting dead/cold columns prematurely.
    rate_tie = np.float32(1e-3) * rates

    hot_ptr = 0
    for g in range(n_groups):
        while used[hot_order[hot_ptr]]:
            hot_ptr += 1
        c0 = int(hot_order[hot_ptr])
        used[c0] = True

        # Slot 1: minimize pairwise co-firing with c0.
        score1 = cofire_eff[c0] - rate_tie
        score1 = np.where(used, inf, score1)
        c1 = int(np.argmin(score1))
        used[c1] = True

        # Occupancy across tokens for {c0, c1}
        occ = b_u8[:, c0] + b_u8[:, c1]
        pair_sum = cofire_eff[c0] + cofire_eff[c1]

        # Slot 2: exact >=3/4 overflow tokens (where occ == 2) + pairwise overlap
        idx2 = np.flatnonzero(occ >= 2)
        if idx2.size > 0:
            ovf2 = b_f32[idx2].sum(axis=0)
            score2 = np.float32(100.0) * ovf2 + pair_sum - rate_tie
        else:
            score2 = pair_sum - rate_tie
        score2 = np.where(used, inf, score2)
        c2 = int(np.argmin(score2))
        used[c2] = True

        # Slot 3: exact >=3/4 overflow tokens (where occ >= 2) + light pairwise guard
        occ = occ + b_u8[:, c2]
        pair_sum = pair_sum + cofire_eff[c2]
        idx3 = np.flatnonzero(occ >= 2)
        if idx3.size > 0:
            ovf3 = b_f32[idx3].sum(axis=0)
            score3 = np.float32(100.0) * ovf3 + pair_reg_w * pair_sum - rate_tie
        else:
            score3 = pair_reg_w * pair_sum - rate_tie
        score3 = np.where(used, inf, score3)
        c3 = int(np.argmin(score3))
        used[c3] = True

        base = g * 4
        perm[base + 0] = c0
        perm[base + 1] = c1
        perm[base + 2] = c2
        perm[base + 3] = c3

    # Append any trailing m % 4 columns deterministically.
    tail = np.flatnonzero(~used).astype(np.int32)
    if tail.size > 0:
        perm[n_groups * 4 :] = tail
    return perm


def fit_anti_greedy_perm(
    activations: np.ndarray,
    *,
    reg: float = 0.0,
    cold_frac: float = 0.0,
    strip_size: int = 16,
) -> np.ndarray:
    """Fit offline `anti_greedy` (or Pareto hybrid `hyb25_reg`/`hyb37_reg`) column permutation.

    Args:
      activations: Calibration activations `[N, K]` (float or bool; non-zero = active).
      reg: Shrinkage toward independent firing model in `[0.0, 1.0]` (0.0 = raw
        empirical co-firing `anti_greedy`; 0.15-0.25 = regularized hybrid).
      cold_frac: Fraction of coldest columns placed in a contiguous cold prefix
        aligned to `strip_size` (0.0 = pure `anti_greedy`; 0.25 = `hyb25_reg`;
        0.375 = `hyb37_reg`).
      strip_size: Alignment for cold prefix (16 = AIE2P 2:4 sparse K-strip width).

    Returns:
      `perm` (`int32`, shape `[K]`) such that `a_perm = a[:, perm]` and
      `W2_perm = W2[:, perm]`.
    """
    if not (0.0 <= reg <= 1.0):
        raise ValueError(f"reg must be in [0, 1], got {reg}")
    if not (0.0 <= cold_frac <= 1.0):
        raise ValueError(f"cold_frac must be in [0, 1], got {cold_frac}")

    active = _as_binary_active(activations)
    _, k = active.shape
    if k == 0:
        return np.empty(0, dtype=np.int32)

    n_cold = 0
    if cold_frac > 0.0:
        n_cold = (int(round(k * cold_frac)) // strip_size) * strip_size
        n_cold = max(0, min(k, n_cold))

    if n_cold == 0:
        perm = _anti_greedy_core(active, reg=reg)
        return validate_perm(perm, k)

    rates = active.mean(axis=0)
    cold_order = np.argsort(rates, kind="stable").astype(np.int32)
    cold_cols = cold_order[:n_cold]
    hot_cols = cold_order[n_cold:]

    if hot_cols.size == 0:
        return validate_perm(cold_cols, k)

    hot_local_perm = _anti_greedy_core(active[:, hot_cols], reg=reg)
    perm = np.concatenate([cold_cols, hot_cols[hot_local_perm]])
    return validate_perm(perm, k)


def measure_2_4_overflow(
    activations: np.ndarray,
    perm: Optional[np.ndarray] = None,
) -> PermStats:
    """Measure exact 2:4 overflow, zero-block skip rates, and 2-pass split error."""
    arr = np.asarray(activations)
    if arr.ndim != 2:
        raise ValueError(f"activations must be 2D [N, K], got {arr.shape}")
    if perm is not None:
        p = validate_perm(perm, arr.shape[1])
        arr = arr[:, p]

    n_tok, k = arr.shape
    if k % 4 != 0:
        raise ValueError(f"K={k} must be divisible by 4 for 2:4 stats")

    nz = arr != 0
    zero_frac = float(1.0 - nz.mean())
    tot_nz = int(nz.sum())

    # 4-tuple counts
    g4 = nz.reshape(n_tok, k // 4, 4).sum(axis=-1)
    gt2 = g4 >= 3
    gt2_frac = float(gt2.mean())
    ovf_elems = int(np.maximum(g4 - 2, 0).sum())
    ovf_nz_frac = float(ovf_elems / max(tot_nz, 1))
    ovf_tot_frac = float(ovf_elems / max(n_tok * k, 1))

    # All-zero 8-elem and 16-elem strip fractions
    az8_frac = float((nz.reshape(n_tok, k // 8, 8).sum(axis=-1) == 0).mean()) if k % 8 == 0 else 0.0
    az16_frac = float((nz.reshape(n_tok, k // 16, 16).sum(axis=-1) == 0).mean()) if k % 16 == 0 else 0.0

    # 8-tok x 16-col tile overflow fraction (AIE2P mma.bfp16ebs8.sparse granularity)
    if n_tok >= 8 and k % 16 == 0:
        n8 = (n_tok // 8) * 8
        t_ovf = gt2[:n8].reshape(n8 // 8, 8, k // 16, 4).any(axis=(1, 3))
        ovf_t8x16_frac = float(t_ovf.mean())
    else:
        ovf_t8x16_frac = 0.0

    # Verify exact 0.0 additive 2-pass split on float activations
    if arr.dtype != np.bool_:
        a1, a2 = split_2_4_exact(arr)
        split_max_err = float(np.max(np.abs(arr - (a1 + a2)))) if arr.size > 0 else 0.0
    else:
        split_max_err = 0.0

    return PermStats(
        n_tokens=n_tok,
        n_cols=k,
        zero_frac=zero_frac,
        gt2_frac=gt2_frac,
        ovf_nz_frac=ovf_nz_frac,
        ovf_tot_frac=ovf_tot_frac,
        az8_frac=az8_frac,
        az16_frac=az16_frac,
        ovf_t8x16_frac=ovf_t8x16_frac,
        split_max_err=split_max_err,
    )
