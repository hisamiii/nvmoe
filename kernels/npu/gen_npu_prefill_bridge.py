#!/usr/bin/env python3
"""Generate companion 32-core AIE2P NPU prefill bridge kernels (0 spills, 0 hazards, 0% GPU):

  1. `nc16_npu_gemm_bfp16.loom`:
       - @nc16_gemm_m64_n512_k768(%a_in, %b_in, %c_out)
           Dense bfp16ebs8 GEMM: C[64, 512] = A[64, 768] @ B[512, 768]^T (FP32 out).
           Covers K in {768, 1536, 3072} (GDP in_proj/wo, DSA qkv/idx, MLP w1,
           MoE gate/down/up/shared_w1).
       - @nc16_gemm_m64_n1024_k768(%a_in, %b_in, %c_out)
           Dense bfp16ebs8 GEMM: C[64, 1024] = A[64, 768] @ B[1024, 768]^T (FP32 out).
           2x higher A reuse and 2x fewer dispatches on wide N >= 1024 projections!
       - @nc16_gemm_m64_n512_k512(%a_in, %b_in, %c_out)
           Dense bfp16ebs8 GEMM: C[64, 512] = A[64, 512] @ B[512, 512]^T (FP32 out).
           Covers K in {4096, 12288} (DSA wo, MLP w2, MoE shared_w2).

  2. `nc16_npu_moe_2pass.loom`:
       - @nc16_moe_w1_act_pack_2pass_32core(%h_in, %w1_in, %qex12_out)
           Exact 2-pass zero-drop Stage-1 MoE (64 x 768 @ 4096 x 768 -> clamped_relu2 ->
           BOTH Pass-1 top-2 QEX AND Pass-2 residual other-2 QEX per 4-tuple!).
           Guarantees 0.0% active neurons are EVER dropped (even when 3 or 4 neurons fire
           in a 4-tuple!). Pairs directly with #837's unmodified @nc16_moe_w2_sparse_32core
           for Pass 1 + conditional Pass 2 overflow accumulation.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_kernels as gk
import gen_moe_prefill as gm


# ---------------------------------------------------------------------------
# Vectorized fast host packing / unpacking for NPU GEMM & 2-pass MoE
# ---------------------------------------------------------------------------

def quant_bfp16_ebs8_vec(mat: np.ndarray) -> np.ndarray:
    """Fast vectorized exact AIE2P bfp16ebs8 quantization for shape (..., 8) -> (..., 9) uint8.
    Uses float64 scaling so small normal FP32 values (max_exp <= 5, -sh >= 128) NEVER overflow to inf/NaN!
    """
    orig = mat.shape[:-1]
    x = np.ascontiguousarray(mat, dtype=np.float32).reshape(-1, 8)
    # Flush subnormals matching AIE2P DAZ and quant_bfp16_block
    x = np.where(np.abs(x) < np.float32(2.0**-126), np.float32(0.0), x)
    u = x.view(np.uint32)
    exp = ((u >> 23) & 0xFF).astype(np.int32)
    max_exp = np.max(np.where(exp == 0, 0, exp), axis=-1)
    sh = np.where(max_exp > 0, max_exp - 133, 0)
    xf = x.astype(np.float64)
    scale = np.ldexp(np.ones_like(sh, dtype=np.float64), -sh)
    q = np.rint(xf * scale[:, None]).astype(np.int32)
    overflow = np.any(q >= 128, axis=-1) | np.any(q < -128, axis=-1)
    if np.any(overflow):
        max_exp = np.where(overflow, np.minimum(max_exp + 1, 255), max_exp)
        sh2 = np.where(max_exp > 0, max_exp - 133, 0)
        scale2 = np.ldexp(np.ones_like(sh2, dtype=np.float64), -sh2)
        q = np.rint(xf * scale2[:, None]).astype(np.int32)
    q = np.clip(q, -128, 127).astype(np.int8)
    q = np.where(max_exp[:, None] == 0, np.int8(0), q)
    out = np.empty((x.shape[0], 9), dtype=np.uint8)
    out[:, 0] = max_exp.astype(np.uint8)
    out[:, 1:] = q.view(np.uint8)
    return out.reshape(*orig, 9)


def quant_bfp16_ebs16_vec(mat: np.ndarray) -> np.ndarray:
    """Fast vectorized exact AIE2P bfp16ebs16 quantization for shape (..., 16) -> (..., 17) uint8."""
    orig = mat.shape[:-1]
    x = np.ascontiguousarray(mat, dtype=np.float32).reshape(-1, 16)
    x = np.where(np.abs(x) < np.float32(2.0**-126), np.float32(0.0), x)
    u = x.view(np.uint32)
    exp = ((u >> 23) & 0xFF).astype(np.int32)
    max_exp = np.max(np.where(exp == 0, 0, exp), axis=-1)
    sh = np.where(max_exp > 0, max_exp - 133, 0)
    xf = x.astype(np.float64)
    scale = np.ldexp(np.ones_like(sh, dtype=np.float64), -sh)
    q = np.rint(xf * scale[:, None]).astype(np.int32)
    overflow = np.any(q >= 128, axis=-1) | np.any(q < -128, axis=-1)
    if np.any(overflow):
        max_exp = np.where(overflow, np.minimum(max_exp + 1, 255), max_exp)
        sh2 = np.where(max_exp > 0, max_exp - 133, 0)
        scale2 = np.ldexp(np.ones_like(sh2, dtype=np.float64), -sh2)
        q = np.rint(xf * scale2[:, None]).astype(np.int32)
    q = np.clip(q, -128, 127).astype(np.int8)
    q = np.where(max_exp[:, None] == 0, np.int8(0), q)
    out = np.empty((x.shape[0], 17), dtype=np.uint8)
    out[:, 0] = max_exp.astype(np.uint8)
    out[:, 1:] = q.view(np.uint8)
    return out.reshape(*orig, 17)


def pack_dense_64xk_ebs8_fast(A_64xk: np.ndarray) -> np.ndarray:
    """Pack A [64, K] (K%32==0) -> 4 M-groups x (K/8)*144 B dense bfp16ebs8."""
    M, K = A_64xk.shape
    assert M == 64 and K % 32 == 0
    k_steps = K // 8
    # [4_mg, 2_half, 8_r, k_steps, 8_k] -> [4_mg, k_steps, 2_half, 8_r, 8_k]
    blks = A_64xk.reshape(4, 2, 8, k_steps, 8).transpose(0, 3, 1, 2, 4)
    return np.ascontiguousarray(quant_bfp16_ebs8_vec(blks)).ravel()


def pack_weight_nxk_ebs8_fast(W_nxk: np.ndarray) -> np.ndarray:
    """Pack W [N, K] (N%128==0, K%32==0) -> [8 cols, N/128 strips, (K/8)*144 B] bfp16ebs8."""
    N, K = W_nxk.shape
    assert N % 128 == 0 and K % 32 == 0
    n_strips = N // 128
    k_steps = K // 8
    # [8_col, n_strips, 2_half, 8_r, k_steps, 8_k] -> [8_col, n_strips, k_steps, 2_half, 8_r, 8_k]
    blks = W_nxk.reshape(8, n_strips, 2, 8, k_steps, 8).transpose(0, 1, 4, 2, 3, 5)
    return np.ascontiguousarray(quant_bfp16_ebs8_vec(blks)).ravel()


def pack_moe_w2_fast(W2_768x4096: np.ndarray) -> np.ndarray:
    """Vectorized exact pack matching gen_moe_prefill.pack_moe_w2 (3,342,336 B bfp16ebs16)."""
    assert W2_768x4096.shape == (768, 4096)
    # [8_col, 6_rs, 4_q4, 4_r, 8_kc, 32_s, 16_k] -> [8_col, 8_kc, 6_rs, 32_s, 4_q4, 4_r, 16_k]
    blks = W2_768x4096.reshape(8, 6, 4, 4, 8, 32, 16).transpose(0, 4, 1, 5, 2, 3, 6)
    return np.ascontiguousarray(quant_bfp16_ebs16_vec(blks)).ravel()


def pack_mxfp4_w1_to_ebs8_fast(nibs_4096x768: np.ndarray, scales_4096x24: np.ndarray) -> np.ndarray:
    """Zero-error MXFP4 E2M1 nibbles + E8M0 scales -> exact W1 [8 cols, 32 strips, 13,824 B] bfp16ebs8.
    Exact: E_bfp16 = S_e8m0 + 2, m_i = int8(E2M1 * 16) (0.000e+00 quantization error!).
    """
    assert nibs_4096x768.shape == (4096, 768) and scales_4096x24.shape == (4096, 24)
    # E2M1 * 16 in int8: exact integers in [-96, 96]
    e2m1_i8 = np.array([0, 8, 16, 24, 32, 48, 64, 96, 0, -8, -16, -24, -32, -48, -64, -96], dtype=np.int8)
    m_i8 = e2m1_i8[nibs_4096x768].view(np.uint8)  # [4096, 768]
    # Each MXFP4 block of 32 shares one E8M0 scale -> 4 bfp16ebs8 blocks of 8 share E = scale + 2
    e_u8 = np.repeat((scales_4096x24.astype(np.uint16) + 2).clip(0, 255).astype(np.uint8), 4, axis=1)  # [4096, 96]
    # Zero out exponent where all 8 mantissas are zero
    m_blk = m_i8.reshape(4096, 96, 8)
    all_zero = np.all(m_blk == 0, axis=-1)
    e_u8 = np.where(all_zero, np.uint8(0), e_u8)
    # Layout: [8_col, 32_st, 2_half, 8_r, 96_s, 9] -> [8_col, 32_st, 96_s, 2_half, 8_r, 9]
    packed = np.empty((4096, 96, 9), dtype=np.uint8)
    packed[:, :, 0] = e_u8
    packed[:, :, 1:] = m_blk
    return np.ascontiguousarray(packed.reshape(8, 32, 2, 8, 96, 9).transpose(0, 1, 4, 2, 3, 5)).ravel()


def pack_mxfp4_w2_to_ebs16_fast(nibs_768x4096: np.ndarray, scales_768x128: np.ndarray) -> np.ndarray:
    """Zero-error MXFP4 E2M1 nibbles + E8M0 scales -> exact W2 [8 cols, 8 kc, 6 rs, 8,704 B] bfp16ebs16.
    Exact: E_bfp16 = S_e8m0 + 2, m_i = int8(E2M1 * 16) (0.000e+00 quantization error!).
    """
    assert nibs_768x4096.shape == (768, 4096) and scales_768x128.shape == (768, 128)
    e2m1_i8 = np.array([0, 8, 16, 24, 32, 48, 64, 96, 0, -8, -16, -24, -32, -48, -64, -96], dtype=np.int8)
    m_i8 = e2m1_i8[nibs_768x4096].view(np.uint8)  # [768, 4096]
    # Each MXFP4 block of 32 -> 2 bfp16ebs16 blocks of 16 sharing E = scale + 2
    e_u8 = np.repeat((scales_768x128.astype(np.uint16) + 2).clip(0, 255).astype(np.uint8), 2, axis=1)  # [768, 256]
    m_blk = m_i8.reshape(768, 256, 16)
    all_zero = np.all(m_blk == 0, axis=-1)
    e_u8 = np.where(all_zero, np.uint8(0), e_u8)
    packed = np.empty((768, 256, 17), dtype=np.uint8)
    packed[:, :, 0] = e_u8
    packed[:, :, 1:] = m_blk
    # [8_col, 6_rs, 4_q4, 4_r, 8_kc, 32_s, 17] -> [8_col, 8_kc, 6_rs, 32_s, 4_q4, 4_r, 17]
    return np.ascontiguousarray(packed.reshape(8, 6, 4, 4, 8, 32, 17).transpose(0, 4, 1, 5, 2, 3, 6)).ravel()


def unpack_gemm_c_64xn(c_raw_f32: np.ndarray, N: int) -> np.ndarray:
    """Unpack [4 M-groups, 8 cols, N/128 strips, 4 DM tiles, 8x8] FP32 -> C [64, N] FP32."""
    n_strips = N // 128
    arr = c_raw_f32.reshape(4, 8, n_strips, 2, 2, 8, 8)
    # arr[mg, col, st, r_half, c_half, r8, c8] -> C[mg*16 + r_half*8 + r8, col*n_strips*16 + st*16 + c_half*8 + c8]
    return np.ascontiguousarray(arr.transpose(0, 3, 5, 1, 2, 4, 6).reshape(64, N))


def large_m_gemm_tile_params(M: int, N_tile: int, K: int, k_blk: int = 256) -> tuple[int, int, int, int, int]:
    """Returns (m_strips, M_tile, n_m_outer, n_strips, n_k) for large-M 32-core AIE2P GEMM."""
    assert M > 0 and M % 64 == 0, f"M={M} must be multiple of 64"
    assert N_tile in (512, 1024), f"N_tile={N_tile} must be 512 or 1024"
    assert k_blk in (128, 256) and K > 0 and K % k_blk == 0, f"K={K} must be multiple of k_blk={k_blk}"
    if M % 256 == 0:
        m_strips = 4
    elif M % 128 == 0:
        m_strips = 2
    else:
        m_strips = 1
    M_tile = 64 * m_strips
    n_m_outer = M // M_tile
    n_strips = N_tile // 128
    n_k = K // k_blk
    return m_strips, M_tile, n_m_outer, n_strips, n_k


def pack_large_m_a_fast(A_mxk: np.ndarray, k_blk: int = 256) -> np.ndarray:
    """Pack A [M, K] (M%64==0, K%k_blk==0) into zero-duplication large-M 32-core bfp16ebs8 layout:
    [4_row, n_m_outer, n_k, m_strips, k_blk/8, 2_half, 8_r, 9_b].
    """
    M, K = A_mxk.shape
    m_strips = 4 if (M % 256 == 0) else (2 if (M % 128 == 0) else 1)
    n_m_outer = M // (64 * m_strips)
    n_k = K // k_blk
    ks = k_blk // 8
    # [n_m_outer, 4_row, m_strips, 2_half, 8_r, n_k, ks, 8_k]
    # -> [4_row, n_m_outer, n_k, m_strips, ks, 2_half, 8_r, 8_k]
    blks = A_mxk.reshape(n_m_outer, 4, m_strips, 2, 8, n_k, ks, 8).transpose(1, 0, 5, 2, 6, 3, 4, 7)
    return np.ascontiguousarray(quant_bfp16_ebs8_vec(blks)).ravel()


def pack_large_m_b_fast(W_nxk: np.ndarray, N_tile: int = 1024, k_blk: int = 256) -> np.ndarray:
    """Pack W [N, K] (N%N_tile==0, K%k_blk==0) into zero-duplication large-M 32-core bfp16ebs8 layout:
    [8_col, n_nb, n_k, n_strips, k_blk/8, 2_half, 8_r, 9_b].
    """
    N, K = W_nxk.shape
    assert N % N_tile == 0 and K % k_blk == 0
    n_nb = N // N_tile
    n_strips = N_tile // 128
    n_k = K // k_blk
    ks = k_blk // 8
    # [n_nb, 8_col, n_strips, 2_half, 8_r, n_k, ks, 8_k]
    # -> [8_col, n_nb, n_k, n_strips, ks, 2_half, 8_r, 8_k]
    blks = W_nxk.reshape(n_nb, 8, n_strips, 2, 8, n_k, ks, 8).transpose(1, 0, 5, 2, 6, 3, 4, 7)
    return np.ascontiguousarray(quant_bfp16_ebs8_vec(blks)).ravel()


def unpack_large_m_c_fast(
    c_raw_f32: np.ndarray, M: int, N_tile: int, n_nb: int = 1
) -> np.ndarray:
    """Unpack [n_nb, n_m_outer, 4_row, 8_col, m_strips, n_strips, 2_rh, 2_ch, 8_r8, 8_c8]
    -> C [M, n_nb * N_tile] FP32."""
    m_strips = 4 if (M % 256 == 0) else (2 if (M % 128 == 0) else 1)
    n_m_outer = M // (64 * m_strips)
    n_strips = N_tile // 128
    arr = c_raw_f32.reshape(n_nb, n_m_outer, 4, 8, m_strips, n_strips, 2, 2, 8, 8)
    # Output M axis: (n_m_outer, 4_row, m_strips, 2_rh, 8_r8) -> axes (1, 2, 4, 6, 8)
    # Output N axis: (n_nb, 8_col, n_strips, 2_ch, 8_c8)       -> axes (0, 3, 5, 7, 9)
    return np.ascontiguousarray(
        arr.transpose(1, 2, 4, 6, 8, 0, 3, 5, 7, 9).reshape(M, n_nb * N_tile)
    )


def split_qex12_buffer(qex12_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Split combined 2-pass Stage-1 output [4_mg, 8_col, 2_pass, 5632] -> (qex1, qex2, has_overflow).
    Checks exponent bytes of qex2 to determine if Pass 2 has ANY nonzero active neuron.
    """
    arr = qex12_u8.reshape(4, 8, 2, 5632)
    qex1 = np.ascontiguousarray(arr[:, :, 0, :]).ravel()
    qex2 = np.ascontiguousarray(arr[:, :, 1, :]).ravel()
    # Every 11-byte QEX entry has shared exponent E at offset 2 (0 iff all 8 values == 0).
    exp2 = qex2.reshape(-1, 11)[:, 2]
    has_overflow = bool(np.any(exp2 != 0))
    return qex1, qex2, has_overflow


# ---------------------------------------------------------------------------
# 1. Dense 32-core BFP16EBS8 GEMM module (nc16_npu_gemm_bfp16.loom)
# ---------------------------------------------------------------------------

def _emit_dense_mma_off(lines: list[str], core_sym: str, fn_name: str, k_steps: int) -> None:
    """Dense 2x2 bfp16ebs8 MMA (16xK @ 16xK -> 16x16 FP32 at c_base + c_off, hardware zero-acc ctrl=781)."""
    assert k_steps % 4 == 0 and k_steps >= 4
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>) asm {"
    )
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_ptr = padda.modifier %c_base, %c_mod")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = mova.i32 781")
    e("  %m256 = mova.modifier 256")
    e("  %ap_i = mov.load-fifo.pointer %a_ptr")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %ap_i, %apos_i")
    e("  %bp_i = mov.load-fifo.pointer %b_ptr")
    e("  %bpos_i = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bp_i, %bpos_i")

    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"

    def pop_step(s: int) -> tuple[str, str, str, str]:
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        if s % 4 == 3 and s + 1 < k_steps:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%a0_{s}", f"%a1_{s}", f"%b0_{s}", f"%b1_{s}"

    buf = {0: pop_step(0), 1: pop_step(1)}
    c00 = c01 = c10 = c11 = ""
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_step(s + 2)
        a0, a1, b0, b1 = buf.pop(s)
        if s == 0:
            e(f"  %c00_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b0}, %ctrl0")
            e(f"  %c01_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b1}, %ctrl0")
            e(f"  %c10_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b0}, %ctrl0")
            e(f"  %c11_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b1}, %ctrl0")
        else:
            e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, %ctrl")
            e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, %ctrl")
            e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, %ctrl")
            e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, %ctrl")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

    e("  %c_st0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")
    e("  return")
    e("}")
    e("")


def _emit_gemm_kernel(
    L: list[str], kernel_name: str, mma_fn: str, N: int, K: int, pfx: str
) -> None:
    """Emit one 32-core dense GEMM pipeline: C[64, N] = A[64, K] @ B[N, K]^T (FP32)."""
    assert N % 128 == 0 and K % 32 == 0
    e = L.append
    n_strips = N // 128
    k_steps = K // 8
    a_bytes = k_steps * 144
    b_bytes = k_steps * 144
    c_core_bytes = n_strips * 1024
    # Pad Bank 0 to 16,384 B so b_local lands cleanly in Bank 1 (zero bank conflict with a_local!)
    pad_bytes = 16384 - a_bytes
    assert pad_bytes >= 64, f"a_bytes={a_bytes} too large for Bank 0"
    a_i32 = a_bytes // 4
    b_i32 = b_bytes // 4
    c_i32 = c_core_bytes // 4
    ta = f"tile<{a_i32}xi32>"
    tb = f"tile<{b_i32}xi32>"
    tc = f"tile<{c_i32}xi32>"

    e(f"func.def inline @{pfx}_b_ing(%src: buffer, %base: offset, %dst_ch: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_strips} : index")
    e(f"  %step = index.constant {b_bytes} : offset")
    e("  scf.for %st = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %st, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @{pfx}_a_dist4(%src: channel<{ta}>, %d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  func.return")
    e("}")
    e(f"func.def inline @{pfx}_b_dist4(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>, %d2: channel<{tb}>, %d3: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_strips} : index")
    e("  scf.for %st = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>, read<{tb}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tb}>, write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @{pfx}_c_fwd1(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"  %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"  channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%a_in: buffer, %b_in: buffer, %c_out: buffer) {"
    )
    e("  %au, %bu, %cu = buffer.assume.noalias %a_in, %b_in, %c_out : buffer, buffer, buffer")
    e("  %ag, %bg, %cg = buffer.assume.alignment %au, %bu, %cu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sza = index.constant {a_bytes} : offset")
    e(f"  %szb = index.constant {b_bytes} : offset")
    e(f"  %szb2 = index.constant {2 * b_bytes} : offset")
    e(f"  %szp = index.constant {pad_bytes} : offset")
    e(f"  %szc = index.constant {c_core_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sza : buffer")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szb2 : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<1x{a_i32}xi32>")
        e(f"  %mt_bv_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<2x{b_i32}xi32>")
        e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap1 : view<1x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bv_{col}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sza : buffer")
            e(f"  %pl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szp : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szb : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<1x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<1x{b_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap1 : view<1x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap1 : view<1x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    for col in range(8):
        mg = col % 4
        cbase = 0 if col < 4 else 4
        adsts = ", ".join(f"%ach_{(cbase + i) * 4 + mg}" for i in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_dist4(%mt_ach_{col}, {adsts}) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")
        e(f"  %bo_{col} = index.constant {col * n_strips * b_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_b_ing(%bg, %bo_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb}>) }}")
        bdsts = ", ".join(f"%bch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_b_dist4(%mt_bch_{col}, {bdsts}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_c_fwd1(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for col in range(8):
        mg = col % 4
        e(f"    %ao_{col} = index.constant {mg * a_bytes} : offset")
        e(f"    %aext_{col} = buffer.view %ag[%ao_{col}] : buffer -> view<{a_i32}xi32>")
        e(f"    %aw_{col}, %ad_{col} = channel.reserve %mt_ach_{col} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"    %at_{col} = kernel.async.copy %aext_{col} to %ad_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e(f"    %agp_{col} = kernel.async.group %at_{col} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %agp_{col} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %aw_{col} : write<{ta}>")
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            g_off = r * (8 * c_core_bytes) + col * c_core_bytes
            e(f"    %coff_{tid} = index.constant {g_off} : offset")
            e(f"    %cext_{tid} = buffer.view %cg[%coff_{tid}] : buffer -> view<{c_i32}xi32>")
            e(f"    %cr_{tid}, %cv_{tid} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
            e(f"    %ct_{tid} = kernel.async.copy %cv_{tid} to %cext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
            e(f"    %cgp_{tid} = kernel.async.group %ct_{tid} : kernel.async.token -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{tid} {{newer_groups = 0}} : kernel.async.group")
            e(f"    channel.release %cr_{tid} : read<{tc}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e(f"    %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %cn = index.constant {n_strips} : index")
            e("    %c1024 = scalar.constant 1024 : i32")
            e("    scf.for %st = [%c0 to %cn step %c1] {")
            e(f"      %br, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
            e("      %sti = index.cast %st : index to i32")
            e("      %co = scalar.muli %sti, %c1024 : i32")
            e(f"      low.invoke @{mma_fn}(%al_{tid}, %bl_{tid}, %cl_{tid}, %co) : (buffer, buffer, buffer, i32)")
            e(f"      channel.release %br : read<{tb}>")
            e("    }")
            e(f"    channel.release %ar : read<{ta}>")
            e(f"    channel.publish %cw : write<{tc}>")
            e("  }")
    e("}")
    e("")


def generate_gemm_bfp16_module() -> str:
    """Generate 32-core AIE2P dense BFP16EBS8 GEMM module (m64_n512_k768, m64_n1024_k768, m64_n512_k512)."""
    L: list[str] = []
    e = L.append
    e("// Auto-generated 32-core AIE2P dense BFP16EBS8 GEMM kernels for NemoChonk-Nano NPU prefill")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_dense_mma_off(L, "tile", "dense_mma_k96", k_steps=96)
    _emit_dense_mma_off(L, "tile", "dense_mma_k64", k_steps=64)
    _emit_gemm_kernel(L, "nc16_gemm_m64_n512_k768", "dense_mma_k96", N=512, K=768, pfx="g512k768")
    _emit_gemm_kernel(L, "nc16_gemm_m64_n1024_k768", "dense_mma_k96", N=1024, K=768, pfx="g1024k768")
    _emit_gemm_kernel(L, "nc16_gemm_m64_n512_k512", "dense_mma_k64", N=512, K=512, pfx="g512k512")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 1b. Large-M Weight-Reused / Output-Stationary 32-core Full-K GEMM
#     Crushes #899's M=64 unbatched 0.335 TF bottleneck by:
#       - 8-column CONCURRENT Shim DMA ingress (MM2S0=A, MM2S1=B) + 16-ch egress (S2MM0/1=C)
#       - Full K-reduction inside core SRAM (C written to DRAM ONCE, 0 host K-accumulation!)
#       - Full M & N_blocks outer loops in ONE XDNA dispatch (eliminates 128x-2432x launch overhead!)
#       - 256-token weight reuse (4 rows x 4 m_strips) & 512-col activation reuse (4 cols x 8 n_strips)
# ---------------------------------------------------------------------------

def _emit_dense_mma_ab_off_acc(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int
) -> None:
    """Dense 2x2 bfp16ebs8 MMA with dynamic A/B/C byte offsets and zflag (0=acc, 1=zero_acc)."""
    assert k_steps % 4 == 0 and k_steps >= 4
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  %a_mod = mov.modifier %a_off")
    e("  %a_ptr = padda.modifier %a_base, %a_mod")
    e("  %b_mod = mov.modifier %b_off")
    e("  %b_ptr = padda.modifier %b_base, %b_mod")
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_ptr = padda.modifier %c_base, %c_mod")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %m256 = mova.modifier 256")
    e("  %c_ld0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        ptr = f"%c_ld{ti}"
        for q in range(4):
            e(f"  %c{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %c{ti}_init = concat(%c{ti}_q0, %c{ti}_q1, %c{ti}_q2, %c{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 3:
            e(f"  %c_ld{ti + 1} = padda.modifier {ptr}, %m256")

    e("  %ap_i = mov.load-fifo.pointer %a_ptr")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %ap_i, %apos_i")
    e("  %bp_i = mov.load-fifo.pointer %b_ptr")
    e("  %bpos_i = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bp_i, %bpos_i")

    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"

    def pop_step(s: int) -> tuple[str, str, str, str]:
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        if s % 4 == 3 and s + 1 < k_steps:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%a0_{s}", f"%a1_{s}", f"%b0_{s}", f"%b1_{s}"

    buf = {0: pop_step(0), 1: pop_step(1)}
    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_step(s + 2)
        a0, a1, b0, b1 = buf.pop(s)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, {cf}")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, {cf}")
        e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, {cf}")
        e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, {cf}")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

    e("  %c_st0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")
    e("  return")
    e("}")
    e("")


def generate_large_m_gemm_module(
    M: int,
    N_tile: int,
    K: int,
    n_nb: int = 1,
    k_blk: int = 256,
    kernel_name: str = "nc16_gemm_ws_32core",
) -> str:
    """Generate a single-dispatch large-M 32-core AIE2P dense BFP16EBS8 GEMM module:
    C[M, n_nb * N_tile] = A[M, K] @ B[n_nb * N_tile, K]^T (FP32 output).
    Zero host duplication on both A and B:
      - n_m_outer == 1 (M <= 256): supports arbitrary n_nb >= 1 via index.rem on A.
      - n_m_outer > 1 (M >= 512): uses n_nb == 1 via index.rem on B.
    """
    m_strips, M_tile, n_m_outer, n_strips, n_k = large_m_gemm_tile_params(M, N_tile, K, k_blk)
    assert n_nb >= 1 and n_strips % 2 == 0
    assert n_m_outer == 1 or n_nb == 1, (
        f"zero-dup Shim DMA requires n_m_outer==1 or n_nb==1 (got {n_m_outer}, {n_nb})"
    )
    k_steps = k_blk // 8
    strip_bytes = k_steps * 144
    a_pkt_bytes = m_strips * strip_bytes
    b_pkt_bytes = strip_bytes
    c_core_bytes = m_strips * n_strips * 1024
    # Pad Bank 0 when A fits in <= 16 KB so B lands in Bank 1 (0 bank conflicts)
    pad_bytes = (16384 - a_pkt_bytes) if (a_pkt_bytes < 16384 and (16384 + 2 * b_pkt_bytes + c_core_bytes) <= 61440) else 0
    total_core_sram = a_pkt_bytes + pad_bytes + 2 * b_pkt_bytes + c_core_bytes
    assert total_core_sram <= 61440, f"Core SRAM {total_core_sram} B > 61440 B!"

    a_i32 = a_pkt_bytes // 4
    b_i32 = b_pkt_bytes // 4
    c_i32 = c_core_bytes // 4
    ta = f"tile<{a_i32}xi32>"
    tb = f"tile<{b_i32}xi32>"
    tc = f"tile<{c_i32}xi32>"
    mma_fn = f"dense_mma_acc_k{k_steps}"

    L: list[str] = []
    e = L.append
    flops = 2 * M * (n_nb * N_tile) * K
    e(
        f"// Auto-generated 32-core AIE2P Large-M Weight-Reused Full-K GEMM: "
        f"M={M} (M_tile={M_tile}x{n_m_outer}), N={n_nb}x{N_tile}, K={K} (k_blk={k_blk}x{n_k})"
    )
    e(f"// Total FLOPs = {flops / 1e9:.6f} GFLOPs | Core SRAM = {total_core_sram} B")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_dense_mma_ab_off_acc(L, "tile", mma_fn, k_steps=k_steps)

    # Concurrent per-column Shim ingress / MemTile fanout / Shim egress helpers.
    # Zero host duplication: A is [4_row, n_m_outer * n_k, a_pkt_bytes], wrapped by index.rem across n_nb;
    # B is [8_col, n_nb, n_k * n_strips, b_pkt_bytes], wrapped by index.div + index.rem across n_m_outer!
    a_row_pkts = n_m_outer * n_k
    total_a_iters = n_nb * a_row_pkts
    e(f"func.def inline @ws_a_ing(%src: buffer, %base: offset, %dst_ch: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    if n_nb > 1:
        e(f"  %cmod = index.constant {a_row_pkts} : index")
    e(f"  %step = index.constant {a_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    if n_nb > 1:
        e("    %pm = index.rem %p, %cmod : index")
        e("    %rel = index.scale %pm, %step : index, offset -> offset")
    else:
        e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @ws_a_dist4(%src: channel<{ta}>, %d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    # B layout: [8_col, n_nb, n_k * n_strips, b_pkt_bytes]
    b_ks_count = n_k * n_strips
    b_nb_pkts = n_m_outer * b_ks_count
    total_b_iters = n_nb * b_nb_pkts
    b_col_stride = n_nb * b_ks_count * b_pkt_bytes
    e(f"func.def inline @ws_b_ing(%src: buffer, %base: offset, %dst_ch: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_b_iters} : index")
    if n_m_outer > 1:
        e(f"  %cks = index.constant {b_ks_count} : index")
        if n_nb > 1:
            e(f"  %cnbp = index.constant {b_nb_pkts} : index")
    e(f"  %step = index.constant {b_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    if n_m_outer == 1:
        e("    %rel = index.scale %p, %step : index, offset -> offset")
    elif n_nb == 1:
        e("    %ks = index.rem %p, %cks : index")
        e("    %rel = index.scale %ks, %step : index, offset -> offset")
    else:
        e("    %nb = index.div %p, %cnbp : index")
        e("    %ks = index.rem %p, %cks : index")
        e("    %nb_ks = index.mul %nb, %cks : index")
        e("    %idx = index.add %nb_ks, %ks : index")
        e("    %rel = index.scale %idx, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @ws_b_dist4(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>, %d2: channel<{tb}>, %d3: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_b_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>, read<{tb}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tb}>, write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    total_c_iters = n_nb * n_m_outer
    e(f"func.def inline @ws_c_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_c_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%a_in: buffer, %b_in: buffer, %c_out: buffer) {"
    )
    e("  %au, %bu, %cu = buffer.assume.noalias %a_in, %b_in, %c_out : buffer, buffer, buffer")
    e("  %ag, %bg, %cg = buffer.assume.alignment %au, %bu, %cu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sza = index.constant {a_pkt_bytes} : offset")
    e(f"  %sza2 = index.constant {2 * a_pkt_bytes} : offset")
    e(f"  %szb2 = index.constant {2 * b_pkt_bytes} : offset")
    if pad_bytes > 0:
        e(f"  %szp = index.constant {pad_bytes} : offset")
    e(f"  %szc = index.constant {c_core_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sza2 : buffer")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szb2 : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
        e(f"  %mt_bv_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<2x{b_i32}xi32>")
        e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bv_{col}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sza : buffer")
            if pad_bytes > 0:
                e(f"  %pl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szp : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szb2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<1x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap1 : view<1x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    # 8 concurrent columns: A ingress (MM2S0), B ingress (MM2S1), A/B 4-way fanouts, 4x C fwd
    a_col_stride = a_row_pkts * a_pkt_bytes
    for col in range(8):
        mg = col % 4
        cbase = 0 if col < 4 else 4
        e(f"  %ao_{col} = index.constant {mg * a_col_stride} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ws_a_ing(%ag, %ao_{col}, %mt_ach_{col}) : (buffer, offset, channel<{ta}>) }}")
        adsts = ", ".join(f"%ach_{(cbase + i) * 4 + mg}" for i in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ws_a_dist4(%mt_ach_{col}, {adsts}) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")
        e(f"  %bo_{col} = index.constant {col * b_col_stride} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ws_b_ing(%bg, %bo_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb}>) }}")
        bdsts = ", ".join(f"%bch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ws_b_dist4(%mt_bch_{col}, {bdsts}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ws_c_fwd(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")

    # Unrolled ERT C egress strand: 16 concurrent Shim S2MM transfers (8 cols x 2 rows per batch)!
    c_iter_stride = 32 * c_core_bytes
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for it in range(total_c_iters):
        for pair in range(2):
            toks = []
            r_pair = (pair * 2, pair * 2 + 1)
            for r in r_pair:
                for col in range(8):
                    tid = col * 4 + r
                    g_off = it * c_iter_stride + (r * 8 + col) * c_core_bytes
                    tag = f"{it}_{tid}"
                    e(f"    %coff_{tag} = index.constant {g_off} : offset")
                    e(f"    %cext_{tag} = buffer.view %cg[%coff_{tag}] : buffer -> view<{c_i32}xi32>")
                    e(f"    %cr_{tag}, %cv_{tag} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                    e(f"    %ct_{tag} = kernel.async.copy %cv_{tag} to %cext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
                    toks.append(f"%ct_{tag}")
            tok_types = ", ".join(["kernel.async.token"] * len(toks))
            e(f"    %cgp_{it}_{pair} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{it}_{pair} {{newer_groups = 0}} : kernel.async.group")
            for r in r_pair:
                for col in range(8):
                    tid = col * 4 + r
                    e(f"    channel.release %cr_{it}_{tid} : read<{tc}>")
    e("  }")

    # 32 compute strands!
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %cnt_out = index.constant {total_c_iters} : index")
            e(f"    %cnk = index.constant {n_k} : index")
            e(f"    %cnst = index.constant {n_strips} : index")
            e(f"    %cmst = index.constant {m_strips} : index")
            e("    %z0 = scalar.constant 0 : i32")
            e("    %z1 = scalar.constant 1 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e(f"    %i_sb = scalar.constant {strip_bytes} : i32")
            e(f"    %i_bb = scalar.constant {b_pkt_bytes} : i32")
            e(f"    %i_ns = scalar.constant {n_strips} : i32")
            e("    %i_1024 = scalar.constant 1024 : i32")
            e("    scf.for %it = [%c0 to %cnt_out step %c1] {")
            e(f"      %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("      scf.for %k = [%c0 to %cnk step %c1] {")
            e("        %is_k0 = index.cmp eq, %k, %c0 : index")
            e("        %zf = scf.select %is_k0, %z1, %z0 : i32")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        scf.for %st = [%c0 to %cnst step %c1] {")
            e(f"          %br, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
            e("          %st_i = index.cast %st : index to i32")
            e("          %slot = scalar.andi %st_i, %i1 : i32")
            e("          %b_off = scalar.muli %slot, %i_bb : i32")
            e("          scf.for %m = [%c0 to %cmst step %c1] {")
            e("            %m_i = index.cast %m : index to i32")
            e("            %a_off = scalar.muli %m_i, %i_sb : i32")
            e("            %m_ns = scalar.muli %m_i, %i_ns : i32")
            e("            %c_idx = scalar.addi %m_ns, %st_i : i32")
            e("            %c_off = scalar.muli %c_idx, %i_1024 : i32")
            e(f"            low.invoke @{mma_fn}(%al_{tid}, %a_off, %bl_{tid}, %b_off, %cl_{tid}, %c_off, %zf) : (buffer, i32, buffer, i32, buffer, i32, i32)")
            e("          }")
            e(f"          channel.release %br : read<{tb}>")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")
            e(f"      channel.publish %cw : write<{tc}>")
            e("    }")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 2. Exact 2-Pass Zero-Drop Stage-1 MoE module (nc16_npu_moe_2pass.loom)
# ---------------------------------------------------------------------------

def _emit_clamped_relu2_and_qex_2pass(lines: list[str], core_sym: str, qex12_total_bytes: int = 11264) -> None:
    """Emit on-tile hardware vtanh clamped_relu2 + EXACT 2-pass QEX packer (0.0% active neurons dropped!).
    For each 16-element row:
      - Pass 1 QEX (11 B at qex12[st*176 + tok*11])      : top-2 per 4-tuple
      - Pass 2 QEX (11 B at qex12[5632 + st*176 + tok*11]): exact residual other-2 per 4-tuple (0 iff <=2 active)
    """
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmul_bf16x64_f32("
        "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %a_lo = slice %a[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %b_lo = slice %b[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %p_lo4 = vmul.bf16x32 %a_lo, %b_lo, %ctrl")
    e("  %r_lo = slice %p_lo4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %a_hi = slice %a[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %b_hi = slice %b[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %p_hi4 = vmul.bf16x32 %a_hi, %b_hi, %ctrl")
    e("  %r_hi = slice %p_hi4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %r = concat(%r_lo, %r_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  return %r")
    e("}")
    e("")

    e("func.def inline @quant_pos_u32_to_i32(%u: i32, %E: i32) -> (i32) {")
    e("  %c0 = scalar.constant 0 : i32")
    e("  %c1 = scalar.constant 1 : i32")
    e("  %c17 = scalar.constant 17 : i32")
    e("  %c23 = scalar.constant 23 : i32")
    e("  %c25 = scalar.constant 25 : i32")
    e("  %cmask = scalar.constant 8388607 : i32")
    e("  %cimp = scalar.constant 8388608 : i32")
    e("  %ej = scalar.shrui %u, %c23 : i32")
    e("  %de = scalar.subi %E, %ej : i32")
    e("  %sh = scalar.addi %de, %c17 : i32")
    e("  %nz_e = scalar.cmpi sgt, %ej, %c0 : i32")
    e("  %in_rng = scalar.cmpi slt, %sh, %c25 : i32")
    e("  %ok = scalar.andi %nz_e, %in_rng : i1")
    e("  %res = scf.if %ok -> (i32) {")
    e("    %frac = scalar.andi %u, %cmask : i32")
    e("    %sig = scalar.ori %frac, %cimp : i32")
    e("    %base = scalar.shrui %sig, %sh : i32")
    e("    %shm1 = scalar.subi %sh, %c1 : i32")
    e("    %half = scalar.shli %c1, %shm1 : i32")
    e("    %full = scalar.shli %c1, %sh : i32")
    e("    %rmask = scalar.subi %full, %c1 : i32")
    e("    %rem = scalar.andi %sig, %rmask : i32")
    e("    %gt_h = scalar.cmpi sgt, %rem, %half : i32")
    e("    %eq_h = scalar.cmpi eq, %rem, %half : i32")
    e("    %odd = scalar.andi %base, %c1 : i32")
    e("    %is_odd = scalar.cmpi ne, %odd, %c0 : i32")
    e("    %tie_up = scalar.andi %eq_h, %is_odd : i1")
    e("    %rup = scalar.ori %gt_h, %tie_up : i1")
    e("    %bp1 = scalar.addi %base, %c1 : i32")
    e("    %q = scf.select %rup, %bp1, %base : i32")
    e("    scf.yield %q : i32")
    e("  } else {")
    e("    scf.yield %c0 : i32")
    e("  }")
    e("  func.return %res : i32")
    e("}")
    e("")

    # Out-of-line shared helper to pack 8 positive FP32 bit-values + 16-bit mask -> 11 B QEX!
    # Sharing this helper for Pass 1 & Pass 2 keeps code size well below 16 KB!
    e(
        f"func.def @pack_qex11("
        f"%v0: i32, %v1: i32, %v2: i32, %v3: i32, %v4: i32, %v5: i32, %v6: i32, %v7: i32, "
        f"%mask: i32, %dst: view<{qex12_total_bytes}xi8>, %off: index) {{"
    )
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i8 = scalar.constant 8 : i32")
    e("  %i23 = scalar.constant 23 : i32")
    e("  %i128 = scalar.constant 128 : i32")
    e("  %i255 = scalar.constant 255 : i32")
    e("  %idx1 = index.constant 1 : index")
    e("  %idx2 = index.constant 2 : index")
    vs = [f"%v{j}" for j in range(8)]
    cur_max = vs[0]
    for j in range(1, 8):
        e(f"  %mgt_{j} = scalar.cmpi sgt, {vs[j]}, {cur_max} : i32")
        e(f"  %mx_{j} = scf.select %mgt_{j}, {vs[j]}, {cur_max} : i32")
        cur_max = f"%mx_{j}"
    e(f"  %e0 = scalar.shrui {cur_max}, %i23 : i32")
    q0s = []
    ov = None
    for j in range(8):
        e(f"  %q0_{j} = func.call @quant_pos_u32_to_i32({vs[j]}, %e0) : (i32, i32) -> (i32)")
        q0s.append(f"%q0_{j}")
        e(f"  %ov_{j} = scalar.cmpi sge, %q0_{j}, %i128 : i32")
        if ov is None:
            ov = f"%ov_{j}"
        else:
            e(f"  %ovc_{j} = scalar.ori {ov}, %ov_{j} : i1")
            ov = f"%ovc_{j}"
    e("  %ep1 = scalar.addi %e0, %i1 : i32")
    e(f"  %e_fin = scf.select {ov}, %ep1, %e0 : i32")
    qfs = []
    for j in range(8):
        e(f"  %qf_{j} = scf.if {ov} -> (i32) {{")
        e(f"    %qr = func.call @quant_pos_u32_to_i32({vs[j]}, %ep1) : (i32, i32) -> (i32)")
        e("    scf.yield %qr : i32")
        e("  } else {")
        e(f"    scf.yield {q0s[j]} : i32")
        e("  }")
        qfs.append(f"%qf_{j}")
    e("  %mlo_i = scalar.andi %mask, %i255 : i32")
    e("  %mhi_i = scalar.shrui %mask, %i8 : i32")
    e("  %mlo = scalar.trunci %mlo_i : i32 to i8")
    e("  %mhi = scalar.trunci %mhi_i : i32 to i8")
    e("  %eb = scalar.trunci %e_fin : i32 to i8")
    e(f"  view.store %mlo, %dst[%off] : i8, view<{qex12_total_bytes}xi8>")
    e("  %o1 = index.add %off, %idx1 : index")
    e(f"  view.store %mhi, %dst[%o1] : i8, view<{qex12_total_bytes}xi8>")
    e("  %o2 = index.add %off, %idx2 : index")
    e(f"  view.store %eb, %dst[%o2] : i8, view<{qex12_total_bytes}xi8>")
    for j in range(8):
        e(f"  %idx_m{j} = index.constant {3 + j} : index")
        e(f"  %om_{j} = index.add %off, %idx_m{j} : index")
        e(f"  %mb_{j} = scalar.trunci {qfs[j]} : i32 to i8")
        e(f"  view.store %mb_{j}, %dst[%om_{j}] : i8, view<{qex12_total_bytes}xi8>")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def @clamped_relu2_and_pack_qex_2pass("
        f"%c_f32: view<256xf32>, %qex12_i8: view<{qex12_total_bytes}xi8>, %st: index) {{"
    )
    e("  %c_i32 = view.bitcast %c_f32 : view<256xf32> -> view<256xi32>")
    e("  %idx0 = index.constant 0 : index")
    e("  %idx1 = index.constant 1 : index")
    e("  %idx8 = index.constant 8 : index")
    e("  %idx11 = index.constant 11 : index")
    e("  %idx16 = index.constant 16 : index")
    e("  %idx64 = index.constant 64 : index")
    e("  %idx128 = index.constant 128 : index")
    e("  %idx176 = index.constant 176 : index")
    e("  %idx256 = index.constant 256 : index")
    e("  %idx5632 = index.constant 5632 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e("  %i3 = scalar.constant 3 : i32")
    e("  %i6 = scalar.constant 6 : i32")
    e("  %ineg1 = scalar.constant -1 : i32")
    e("  %isub = scalar.constant 8388608 : i32")

    # 1) Exact ReLU on C_z[0..255]
    e("  scf.for %ii = [%idx0 to %idx256 step %idx1] {")
    e("    %zi = view.load %c_i32[%ii] : view<256xi32> -> i32")
    e("    %pos = scalar.cmpi sgt, %zi, %i0 : i32")
    e("    %zp = scf.select %pos, %zi, %i0 : i32")
    e("    view.store %zp, %c_i32[%ii] : i32, view<256xi32>")
    e("  }")

    # 2) Hardware vector clamped_relu2
    e("  %inv16_b = vector.splatf 0.0625 : vector<64xbf16>")
    e("  %c16_b = vector.splatf 16.0 : vector<64xbf16>")
    e("  scf.for %vo = [%idx0 to %idx256 step %idx64] {")
    e("    %vz = vector.load %c_f32[%vo] : view<256xf32> -> vector<64xf32>")
    e("    %vz_b = vector.fptrunc<daz> %vz : vector<64xf32> to vector<64xbf16>")
    e("    %vu = low.invoke @vmul_bf16x64_f32(%vz_b, %inv16_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vth = vector.tanhf<afn> %vu : vector<64xf32>")
    e("    %vth_b = vector.fptrunc<daz> %vth : vector<64xf32> to vector<64xbf16>")
    e("    %vcl = low.invoke @vmul_bf16x64_f32(%vth_b, %c16_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vcl_b = vector.fptrunc<daz> %vcl : vector<64xf32> to vector<64xbf16>")
    e("    %vsq = low.invoke @vmul_bf16x64_f32(%vcl_b, %vcl_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    vector.store %vsq, %c_f32[%vo] : vector<64xf32>, view<256xf32>")
    e("  }")

    # 3) Exact 2-pass split: Pass 1 = top-2 per 4-tuple, Pass 2 = exact complement {0..3}\{pa, pb}!
    e("  %st_off = index.mul %st, %idx176 : index")
    e("  scf.for %tok = [%idx0 to %idx16 step %idx1] {")
    e("    %half = index.div %tok, %idx8 : index")
    e("    %r = index.rem %tok, %idx8 : index")
    e("    %h128 = index.mul %half, %idx128 : index")
    e("    %r8 = index.mul %r, %idx8 : index")
    e("    %b0 = index.add %h128, %r8 : index")
    e("    %b1 = index.add %b0, %idx64 : index")
    e("    %tok_off1 = index.madd %tok, %idx11, %st_off : index")
    e("    %tok_off2 = index.add %tok_off1, %idx5632 : index")

    p1_vars = []
    p2_vars = []
    mask1_var = "%i0"
    mask2_var = "%i0"

    for g in range(4):
        base = "%b0" if g < 2 else "%b1"
        sub = (g % 2) * 4
        vs = []
        for k in range(4):
            e(f"    %ix_{g}_{k} = index.constant {sub + k} : index")
            e(f"    %ad_{g}_{k} = index.add {base}, %ix_{g}_{k} : index")
            e(f"    %raw_{g}_{k} = view.load %c_i32[%ad_{g}_{k}] : view<256xi32> -> i32")
            e(f"    %ok_{g}_{k} = scalar.cmpi sge, %raw_{g}_{k}, %isub : i32")
            e(f"    %v_{g}_{k} = scf.select %ok_{g}_{k}, %raw_{g}_{k}, %i0 : i32")
            vs.append(f"%v_{g}_{k}")
        # Find top-1 (m1, val1)
        e(f"    %gt1_{g} = scalar.cmpi sgt, {vs[1]}, {vs[0]} : i32")
        e(f"    %mv1_{g} = scf.select %gt1_{g}, {vs[1]}, {vs[0]} : i32")
        e(f"    %mi1_{g} = scf.select %gt1_{g}, %i1, %i0 : i32")
        e(f"    %gt2_{g} = scalar.cmpi sgt, {vs[2]}, %mv1_{g} : i32")
        e(f"    %mv2_{g} = scf.select %gt2_{g}, {vs[2]}, %mv1_{g} : i32")
        e(f"    %mi2_{g} = scf.select %gt2_{g}, %i2, %mi1_{g} : i32")
        e(f"    %gt3_{g} = scalar.cmpi sgt, {vs[3]}, %mv2_{g} : i32")
        e(f"    %val1_{g} = scf.select %gt3_{g}, {vs[3]}, %mv2_{g} : i32")
        e(f"    %m1_{g} = scf.select %gt3_{g}, %i3, %mi2_{g} : i32")
        # Mask out m1 to find top-2 (m2, val2)
        ws = []
        for k in range(4):
            ci = f"%i{k}"
            e(f"    %eqm_{g}_{k} = scalar.cmpi eq, %m1_{g}, {ci} : i32")
            e(f"    %w_{g}_{k} = scf.select %eqm_{g}_{k}, %ineg1, {vs[k]} : i32")
            ws.append(f"%w_{g}_{k}")
        e(f"    %sgt1_{g} = scalar.cmpi sgt, {ws[1]}, {ws[0]} : i32")
        e(f"    %smv1_{g} = scf.select %sgt1_{g}, {ws[1]}, {ws[0]} : i32")
        e(f"    %smi1_{g} = scf.select %sgt1_{g}, %i1, %i0 : i32")
        e(f"    %sgt2_{g} = scalar.cmpi sgt, {ws[2]}, %smv1_{g} : i32")
        e(f"    %smv2_{g} = scf.select %sgt2_{g}, {ws[2]}, %smv1_{g} : i32")
        e(f"    %smi2_{g} = scf.select %sgt2_{g}, %i2, %smi1_{g} : i32")
        e(f"    %sgt3_{g} = scalar.cmpi sgt, {ws[3]}, %smv2_{g} : i32")
        e(f"    %val2_{g} = scf.select %sgt3_{g}, {ws[3]}, %smv2_{g} : i32")
        e(f"    %m2_{g} = scf.select %sgt3_{g}, %i3, %smi2_{g} : i32")
        # Sort Pass-1 indices: pa < pb
        e(f"    %ord_{g} = scalar.cmpi slt, %m1_{g}, %m2_{g} : i32")
        e(f"    %pa_{g} = scf.select %ord_{g}, %m1_{g}, %m2_{g} : i32")
        e(f"    %pb_{g} = scf.select %ord_{g}, %m2_{g}, %m1_{g} : i32")
        e(f"    %va_{g} = scf.select %ord_{g}, %val1_{g}, %val2_{g} : i32")
        e(f"    %vb_{g} = scf.select %ord_{g}, %val2_{g}, %val1_{g} : i32")
        # Exact complement indices pc < pd in {0,1,2,3} \ {pa, pb}:
        # pc = (pa > 0) ? 0 : ((pb > 1) ? 1 : 2); pd = 6 - pa - pb - pc
        e(f"    %pagt0_{g} = scalar.cmpi sgt, %pa_{g}, %i0 : i32")
        e(f"    %pbgt1_{g} = scalar.cmpi sgt, %pb_{g}, %i1 : i32")
        e(f"    %pc_b_{g} = scf.select %pbgt1_{g}, %i1, %i2 : i32")
        e(f"    %pc_{g} = scf.select %pagt0_{g}, %i0, %pc_b_{g} : i32")
        e(f"    %sp1_{g} = scalar.addi %pa_{g}, %pb_{g} : i32")
        e(f"    %sp2_{g} = scalar.addi %sp1_{g}, %pc_{g} : i32")
        e(f"    %pd_{g} = scalar.subi %i6, %sp2_{g} : i32")
        # Select vc = vs[pc], vd = vs[pd] (pc in {0,1,2}, pd in {1,2,3})
        e(f"    %pce0_{g} = scalar.cmpi eq, %pc_{g}, %i0 : i32")
        e(f"    %pce1_{g} = scalar.cmpi eq, %pc_{g}, %i1 : i32")
        e(f"    %vc_12_{g} = scf.select %pce1_{g}, {vs[1]}, {vs[2]} : i32")
        e(f"    %vc_{g} = scf.select %pce0_{g}, {vs[0]}, %vc_12_{g} : i32")
        e(f"    %pde1_{g} = scalar.cmpi eq, %pd_{g}, %i1 : i32")
        e(f"    %pde2_{g} = scalar.cmpi eq, %pd_{g}, %i2 : i32")
        e(f"    %vd_23_{g} = scf.select %pde2_{g}, {vs[2]}, {vs[3]} : i32")
        e(f"    %vd_{g} = scf.select %pde1_{g}, {vs[1]}, %vd_23_{g} : i32")

        p1_vars.extend([f"%va_{g}", f"%vb_{g}"])
        p2_vars.extend([f"%vc_{g}", f"%vd_{g}"])
        e(f"    %gsh_{g} = scalar.constant {g * 4} : i32")
        e(f"    %ka_{g} = scalar.addi %pa_{g}, %gsh_{g} : i32")
        e(f"    %kb_{g} = scalar.addi %pb_{g}, %gsh_{g} : i32")
        e(f"    %ba_{g} = scalar.shli %i1, %ka_{g} : i32")
        e(f"    %bb_{g} = scalar.shli %i1, %kb_{g} : i32")
        e(f"    %bm1_{g} = scalar.ori %ba_{g}, %bb_{g} : i32")
        e(f"    %mk1_{g} = scalar.ori {mask1_var}, %bm1_{g} : i32")
        mask1_var = f"%mk1_{g}"

        e(f"    %kc_{g} = scalar.addi %pc_{g}, %gsh_{g} : i32")
        e(f"    %kd_{g} = scalar.addi %pd_{g}, %gsh_{g} : i32")
        e(f"    %bc_{g} = scalar.shli %i1, %kc_{g} : i32")
        e(f"    %bd_{g} = scalar.shli %i1, %kd_{g} : i32")
        e(f"    %bm2_{g} = scalar.ori %bc_{g}, %bd_{g} : i32")
        e(f"    %mk2_{g} = scalar.ori {mask2_var}, %bm2_{g} : i32")
        mask2_var = f"%mk2_{g}"

    p1_arg = ", ".join(p1_vars)
    p2_arg = ", ".join(p2_vars)
    sig = f"(i32, i32, i32, i32, i32, i32, i32, i32, i32, view<{qex12_total_bytes}xi8>, index)"
    e(f"    func.call @pack_qex11({p1_arg}, {mask1_var}, %qex12_i8, %tok_off1) : {sig}")
    e(f"    func.call @pack_qex11({p2_arg}, {mask2_var}, %qex12_i8, %tok_off2) : {sig}")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def generate_moe_2pass_module() -> str:
    """Generate 32-core exact 2-pass Stage-1 MoE Loom module (0.0% active neurons dropped)."""
    L: list[str] = []
    e = L.append
    e("// Auto-generated 32-core AIE2P EXACT 2-PASS BFP16 MoE Stage-1 (M=64, 768 -> 4096)")
    e("// Emits BOTH Pass-1 (top-2/4) AND Pass-2 (exact complement 2/4) QEX -> 0.0% dropped active neurons!")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    gm._emit_w1_dense_mma(L, "tile", k_steps=96)
    _emit_clamped_relu2_and_qex_2pass(L, "tile", qex12_total_bytes=11264)

    h_bytes = 96 * 144              # 13,824 B
    w1_strip_bytes = 96 * 144       # 13,824 B
    c1_alloc_bytes = 16384 - h_bytes  # 2,560 B (fills Bank 0)
    qex12_core_bytes = 2 * 32 * 176   # 11,264 B (Pass 1 + Pass 2!)
    h_i32 = h_bytes // 4
    w1_i32 = w1_strip_bytes // 4
    q_i32 = qex12_core_bytes // 4
    th = f"tile<{h_i32}xi32>"
    tw1 = f"tile<{w1_i32}xi32>"
    tq = f"tile<{q_i32}xi32>"

    e(f"func.def inline @w1_2p_w_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tw1}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c32 = index.constant 32 : index")
    e(f"  %step = index.constant {w1_strip_bytes} : offset")
    e("  scf.for %st = [%c0 to %c32 step %c1] {")
    e("    %rel = index.scale %st, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w1_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw1}> -> (write<{tw1}>, view<{w1_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w1_i32}xi32> to view<{w1_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw1}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_2p_h_dist4(%src: channel<{th}>, %d0: channel<{th}>, %d1: channel<{th}>, %d2: channel<{th}>, %d3: channel<{th}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{th}> -> (read<{th}>, read<{th}>, read<{th}>, read<{th}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{th}>, write<{th}>")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_2p_w_dist4(%src: channel<{tw1}>, %d0: channel<{tw1}>, %d1: channel<{tw1}>, %d2: channel<{tw1}>, %d3: channel<{tw1}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c32 = index.constant 32 : index")
    e("  scf.for %st = [%c0 to %c32 step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tw1}> -> (read<{tw1}>, view<{w1_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tw1}> -> (read<{tw1}>, read<{tw1}>, read<{tw1}>, read<{tw1}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw1}> -> (write<{tw1}>, view<{w1_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tw1}>, write<{tw1}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_2p_q_fwd1(%src: channel<{tq}>, %dst: channel<{tq}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
    e(f"  %w, %d = channel.reserve %dst : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    e(f"  channel.copy %r -> %w : read<{tq}>, write<{tq}>")
    e("  func.return")
    e("}")
    e("")

    e(
        "pipeline.def<kernel> public retain target(@array_8col) @nc16_moe_w1_act_pack_2pass_32core() "
        "run(%h_in: buffer, %w1_in: buffer, %qex12_out: buffer) {"
    )
    e("  %hu, %wu, %qu = buffer.assume.noalias %h_in, %w1_in, %qex12_out : buffer, buffer, buffer")
    e("  %hg, %wg, %qg = buffer.assume.alignment %hu, %wu, %qu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %szh = index.constant {h_bytes} : offset")
    e(f"  %szw = index.constant {w1_strip_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w1_strip_bytes} : offset")
    e(f"  %szca = index.constant {c1_alloc_bytes} : offset")
    e(f"  %szq = index.constant {qex12_core_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_h_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szh : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szw2 : buffer")
        e(f"  %mt_hv_{col} = buffer.view %mt_h_{col}[%o] : buffer -> view<1x{h_i32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<2x{w1_i32}xi32>")
        e(f"  %mt_hch_{col} = channel.bind<fifo> %mt_hv_{col}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap2 : view<2x{w1_i32}xi32>, index -> channel<{tw1}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_q_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szq : buffer")
            e(f"  %mt_qv_{tid} = buffer.view %mt_q_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %mt_qch_{tid} = channel.bind<fifo> %mt_qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %hl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szh : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szca : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szw : buffer")
            e(f"  %ql_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szq : buffer")
            e(f"  %hv_{tid} = buffer.view %hl_{tid}[%o] : buffer -> view<1x{h_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<1x{w1_i32}xi32>")
            e(f"  %qv_{tid} = buffer.view %ql_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %hch_{tid} = channel.bind<fifo> %hv_{tid}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap1 : view<1x{w1_i32}xi32>, index -> channel<{tw1}>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")

    for col in range(8):
        mg = col % 4
        cbase = 0 if col < 4 else 4
        dsts = ", ".join(f"%hch_{(cbase + i) * 4 + mg}" for i in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_2p_h_dist4(%mt_hch_{col}, {dsts}) : (channel<{th}>, channel<{th}>, channel<{th}>, channel<{th}>, channel<{th}>) }}")
        e(f"  %wo_{col} = index.constant {col * 32 * w1_strip_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_2p_w_ingress(%wg, %wo_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw1}>) }}")
        wdsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_2p_w_dist4(%mt_wch_{col}, {wdsts}) : (channel<{tw1}>, channel<{tw1}>, channel<{tw1}>, channel<{tw1}>, channel<{tw1}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_2p_q_fwd1(%qch_{tid}, %mt_qch_{tid}) : (channel<{tq}>, channel<{tq}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for col in range(8):
        mg = col % 4
        e(f"    %ho_{col} = index.constant {mg * h_bytes} : offset")
        e(f"    %hext_{col} = buffer.view %hg[%ho_{col}] : buffer -> view<{h_i32}xi32>")
        e(f"    %hw_{col}, %hd_{col} = channel.reserve %mt_hch_{col} : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
        e(f"    %ht_{col} = kernel.async.copy %hext_{col} to %hd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{h_i32}xi32> to view<{h_i32}xi32> -> kernel.async.token")
        e(f"    %hgp_{col} = kernel.async.group %ht_{col} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %hgp_{col} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %hw_{col} : write<{th}>")
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            g_off = r * (8 * qex12_core_bytes) + col * qex12_core_bytes
            e(f"    %qoff_{tid} = index.constant {g_off} : offset")
            e(f"    %qext_{tid} = buffer.view %qg[%qoff_{tid}] : buffer -> view<{q_i32}xi32>")
            e(f"    %qr_{tid}, %qv_{tid} = channel.acquire %mt_qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e(f"    %qt_{tid} = kernel.async.copy %qv_{tid} to %qext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{q_i32}xi32> to view<{q_i32}xi32> -> kernel.async.token")
            e(f"    %qgp_{tid} = kernel.async.group %qt_{tid} : kernel.async.token -> kernel.async.group")
            e(f"    kernel.async.wait %qgp_{tid} {{newer_groups = 0}} : kernel.async.group")
            e(f"    channel.release %qr_{tid} : read<{tq}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %hr, %hv = channel.acquire %hch_{tid} : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
            e(f"    %qw, %qv = channel.reserve %qch_{tid} : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
            e(f"    %cf32 = buffer.view %cl_{tid}[%o] : buffer -> view<256xf32>")
            e(f"    %qi8 = view.bitcast %qv : view<{q_i32}xi32> -> view<{qex12_core_bytes}xi8>")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c32 = index.constant 32 : index")
            e("    scf.for %st = [%c0 to %c32 step %c1] {")
            e(f"      %wr, %wv = channel.acquire %wch_{tid} : channel<{tw1}> -> (read<{tw1}>, view<{w1_i32}xi32>)")
            e(f"      low.invoke @w1_dense_mma_2x2(%hl_{tid}, %wl_{tid}, %cl_{tid}) : (buffer, buffer, buffer)")
            e(f"      channel.release %wr : read<{tw1}>")
            e(f"      func.call @clamped_relu2_and_pack_qex_2pass(%cf32, %qi8, %st) : (view<256xf32>, view<{qex12_core_bytes}xi8>, index)")
            e("    }")
            e(f"    channel.release %hr : read<{th}>")
            e(f"    channel.publish %qw : write<{tq}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gemm_src = generate_gemm_bfp16_module()
    gemm_out = args.out_dir / "nc16_npu_gemm_bfp16.loom"
    gemm_out.write_text(gemm_src)
    moe2_src = generate_moe_2pass_module()
    moe2_out = args.out_dir / "nc16_npu_moe_2pass.loom"
    moe2_out.write_text(moe2_src)
    print(f"Wrote {gemm_out} ({len(gemm_src)} B) and {moe2_out} ({len(moe2_src)} B)")


if __name__ == "__main__":
    main()
