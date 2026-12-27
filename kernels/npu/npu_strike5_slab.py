#!/usr/bin/env python3
"""Grouped variable-count routed-expert slab packing helpers for Strike 5 4K NPU kernels.

Allows #1085 (`runtime/nc16_v7_npu_repack.cc` / `engine/npu_prefill_child.py`) to dispatch
real `v7.nc16` variable-count routed experts (`m_tokens` in 1..61440, N=768) directly onto
Strike 5's high-utilization `N=768` 4K kernels (`dense_n768_k384`, `w2_2pass`, `w2_2pass_sub6`)
instead of issuing dozens of tiny `M=64` dispatches per hot expert.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_4k_dense_sparse as gds
import gen_4k_w2_2pass_fast as gw2

# Supported Strike 5 N=768 kernel M shapes (sorted ascending)
DENSE_N768_SHAPES = (1920, 3840, 15360, 30720, 49152)
W2_K512_SHAPES = (1920, 3840, 15360, 30720, 61440)
W2_SUB6_SHAPES = (3840, 15360, 30720, 61440)


def select_strike5_shape(m_tokens: int, kind: str, k_p1: int = 3584) -> dict:
    """Pick the smallest Strike 5 N=768 kernel shape covering `m_tokens` with minimal padding.

    kind: "dense_n768" | "w2_2pass" | "w2_sub6"
    Returns dict with keys: kernel_name, M_pad, M_tile, N, K, n_chunks, pad_tokens, pad_frac.
    """
    assert m_tokens >= 1, f"m_tokens must be >= 1, got {m_tokens}"
    if kind == "dense_n768":
        shapes, m_tile, N, K = DENSE_N768_SHAPES, 192, 768, 3072
        fmt = lambda m: f"nc16_4k_dense_m{m}_n768_k3072"
    elif kind == "w2_2pass":
        shapes, m_tile, N, K = W2_K512_SHAPES, 192, 768, 4096
        fmt = lambda m: f"nc16_4k_w2_2pass_m{m}_n768_k{k_p1}_p256"
    elif kind == "w2_sub6":
        shapes, m_tile, N, K = W2_SUB6_SHAPES, 384, 768, 4096
        fmt = lambda m: f"nc16_4k_w2_2pass_sub6_m{m}_n768_k{k_p1}_p256"
    else:
        raise ValueError(f"Unknown kind: {kind}")

    max_m = shapes[-1]
    if m_tokens <= max_m:
        m_pad = next(s for s in shapes if s >= m_tokens)
        n_chunks = 1
        total_pad = m_pad - m_tokens
    else:
        n_chunks = (m_tokens + max_m - 1) // max_m
        m_pad = max_m
        total_pad = n_chunks * max_m - m_tokens

    return {
        "kernel_name": fmt(m_pad),
        "M_pad": m_pad,
        "M_tile": m_tile,
        "N": N,
        "K": K,
        "n_chunks": n_chunks,
        "pad_tokens": total_pad,
        "pad_frac": float(total_pad) / float(n_chunks * m_pad),
    }


def pad_and_pack_dense_n768_a(A_mxk: np.ndarray, m_pad: int | None = None) -> tuple[np.ndarray, int, dict]:
    """Zero-pad variable-length activation A [m, 3072] to a Strike 5 dense N=768 shape and pack."""
    m, K = A_mxk.shape
    assert K == 3072, f"Expected K=3072, got {K}"
    spec = select_strike5_shape(m, "dense_n768")
    target_m = m_pad if m_pad is not None else spec["M_pad"]
    assert target_m >= m and target_m % 192 == 0
    if target_m > m:
        padded = np.zeros((target_m, K), dtype=np.float32)
        padded[:m] = A_mxk.astype(np.float32, copy=False)
    else:
        padded = np.ascontiguousarray(A_mxk, dtype=np.float32)
    packed = gds.pack_vshare_dense_a(padded, m_blk=3, k_blk=384)
    return packed, target_m, spec


def pad_and_pack_w2_slab_a(
    A_mxk: np.ndarray,
    kind: str = "w2_sub6",
    k_p1: int = 3584,
    k_p2: int = 256,
    m_pad: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, dict]:
    """Zero-pad variable-length ReLU^2 hidden A [m, 4096] and pack for Strike 5 2-pass W2."""
    m, K = A_mxk.shape
    assert K == 4096, f"Expected K=4096, got {K}"
    spec = select_strike5_shape(m, kind, k_p1=k_p1)
    target_m = m_pad if m_pad is not None else spec["M_pad"]
    assert target_m >= m and target_m % spec["M_tile"] == 0
    if target_m > m:
        padded = np.zeros((target_m, K), dtype=np.float32)
        padded[:m] = A_mxk.astype(np.float32, copy=False)
    else:
        padded = np.ascontiguousarray(A_mxk, dtype=np.float32)
    if kind == "w2_sub6":
        qex_u8, a_dq, st = gw2.pack_qex_fused_2pass_sub6(padded, k_p1=k_p1, k_p2=k_p2, G=6)
    else:
        qex_u8, a_dq, st = gw2.pack_qex_fused_2pass(padded, m_blk=3, k_blk=512, k_p1=k_p1, k_p2=k_p2)
    spec = {**spec, **st}
    return qex_u8, a_dq[:m], target_m, spec


def unpack_slab_c_slice(raw_c: np.ndarray, m_valid: int, m_pad: int, kind: str) -> np.ndarray:
    """Unpack Strike 5 N=768 pair-coalesced BF16 output and slice back to [m_valid, 768] FP32."""
    c_u16 = raw_c.view(np.uint16) if raw_c.dtype == np.uint8 else np.asarray(raw_c, dtype=np.uint16)
    if kind == "w2_sub6":
        full = gw2.unpack_sub6_pair_c(c_u16, M=m_pad, N=768, G=6)
    elif kind == "dense_n768":
        full = gds.unpack_coalesced_pair_c(c_u16, M=m_pad, N=768, m_blk=3, tile_transposed=False, share_a=True)
    elif kind == "w2_2pass":
        full = gds.unpack_coalesced_pair_c(c_u16, M=m_pad, N=768, m_blk=3, tile_transposed=True, share_a=True)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return np.ascontiguousarray(full[:m_valid])
