#!/usr/bin/env python3
"""32-Core AIE2P MXFP4 + 2:4 Sparse Wide-N / Full-N W2 Kernels (perf/npu-100tf-mxfp4).

Breaks the N=768 MemTile capacity wall of uncompressed bfp16ebs16 (17/16 B/wt) using
native MXFP4 weights (17/32 B/wt = 0.53125 B/wt -> EXACTLY 2.000x smaller in DRAM & MemTile!):

  1. Weight-Stationary MemTile MXFP4 N=1536 (`generate_mxfp4_wstat_sparse_w2`):
     - Fits full N=1536, K=4096 MXFP4 weights (3,342,336 B = 417,792 B/col <= 524,288 B/col!)
       stationary in MemTile (same MemTile footprint as old N=768 bfp16ebs16, 2x fewer A reads!).
     - Cuts full N=3072 DRAM traffic from 1,083 MB -> 730.2 MB (2,118 FLOPs/B -> 116-122 TF roof!).
     - On-core MXFP4 -> bfp16ebs16 (EY) dequant uses hardware `vldb.unpack.u4.to.u8x128` +
       8-op `vmaxdiff_lt.u8x64` E2M1 decode (with E = S_e8m0 + 5, mant in {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}
       -> 0.000000 bit-exact hardware parity!) + hardware `vst.push.bfp16ebs16` store-FIFO!

  2. A-Stationary MemTile Full-N=3072 MXFP4 Weight-Streaming (`generate_mxfp4_astat_fulln_sparse_w2`):
     - Holds QEX activations for M_super tokens across full K=4096 stationary in MemTile
       (read from DRAM ONCE across all N=3072 -> 4x fewer A reads!).
     - Streams raw MXFP4 weights across all N=3072 in groups of S_local=2 strips/core (4 strips/col),
       unpacking each 16x512 MXFP4 strip ONCE and reusing it across M_pair=256..320 tokens
       (2,048..2,560 MMAs per unpacked strip -> 3x-4x lower dequant overhead than m_blk=3!).

  3. High-K-Reuse bfp16ebs16 N=768 k_blk=1024 (`generate_ey_k1024_sparse_w2`):
     - Halves C load/store & vertical-neighbor sync overhead vs k_blk=512 (n_k=4 vs 8).

  4. Real Fast Exact 2-Pass (0.0% drop) + ReLU^2 Zero-Skip (`generate_4k_sparse_2pass_exact`):
     - Single-kernel fused 2-pass sparse accumulation (QEX1 + compacted active QEX2) into
       the SAME Core SRAM C tile (C written to DRAM ONCE, W read ONCE!), with per-k16 bitmask
       zero-skip for both Pass-1 (az16 ReLU^2 zeros) and Pass-2 (~1.66% gt2 overflow)!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_4k_dense_sparse as gds
import gen_npu_prefill_bridge as gb
import gen_zero_cpu_mxfp4 as gz


# ---------------------------------------------------------------------------
# Bit-exact MXFP4 packers & references (0 CPU weight repack in runtime;
# used to lay out on-disk MXFP4 strips and verify 0.0-drop parity)
# ---------------------------------------------------------------------------

def pack_mxfp4_vshare_sparse_w(
    nibs_nxk: np.ndarray,
    scales_nxk32: np.ndarray,
    k_blk: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack raw MXFP4 weights [N, K] into two halves (W_ev for rows 2,4; W_od for rows 3,5).
    Zero dequantization, zero expansion (exact 17/32 B/wt = 0.53125 B/wt!).

    Layout per half: [8_col, n_k, half_strips, strip_bytes] where each strip (16 rows x k_blk cols) is:
      - nibbles: [k_blk/32 k32_grp, 2 sub16, 4 q4, 4 row, 8 B] = 8 * k_blk B  (4,096 B for k_blk=512)
      - scales : [k_blk/32 k32_grp, 4 q4, 4 row]              = k_blk / 2 B  (  256 B for k_blk=512)
      Total strip_bytes = 8 * k_blk + k_blk // 2 = 4,352 B for k_blk=512!

    Returns (w_ev_u8, w_od_u8, w_f32_exact_ref).
    """
    N, K = nibs_nxk.shape
    assert N % 256 == 0 and K % k_blk == 0 and k_blk % 64 == 0
    half_strips = (N // 128) // 2
    n_k = K // k_blk
    n_k32 = k_blk // 32

    w_ref = gz.mxfp4_to_f32_exact(nibs_nxk, scales_nxk32)
    packed_nibs = gz.pack_raw_mxfp4_nibbles_le(nibs_nxk)  # [N, K//2]
    # [8_col, 2_eo, half_strips, 4_q4, 4_row, n_k, n_k32, 2_sub16, 8_B]
    nb = packed_nibs.reshape(8, 2, half_strips, 4, 4, n_k, n_k32, 2, 8)
    # -> [8_col, 2_eo, n_k, half_strips, n_k32, 2_sub16, 4_q4, 4_row, 8_B]
    nb_t = nb.transpose(0, 1, 5, 2, 6, 7, 3, 4, 8)
    # scales: [8_col, 2_eo, half_strips, 4_q4, 4_row, n_k, n_k32]
    # -> [8_col, 2_eo, n_k, half_strips, n_k32, 4_q4, 4_row]
    sc = scales_nxk32.reshape(8, 2, half_strips, 4, 4, n_k, n_k32).transpose(0, 1, 5, 2, 6, 3, 4)

    nb_ev = np.ascontiguousarray(nb_t[:, 0]).reshape(8, n_k, half_strips, -1)
    nb_od = np.ascontiguousarray(nb_t[:, 1]).reshape(8, n_k, half_strips, -1)
    sc_ev = np.ascontiguousarray(sc[:, 0]).reshape(8, n_k, half_strips, -1)
    sc_od = np.ascontiguousarray(sc[:, 1]).reshape(8, n_k, half_strips, -1)

    w_ev = np.ascontiguousarray(np.concatenate([nb_ev, sc_ev], axis=-1)).ravel()
    w_od = np.ascontiguousarray(np.concatenate([nb_od, sc_od], axis=-1)).ravel()
    return w_ev, w_od, w_ref


def pack_mxfp4_astat_sparse_w(
    nibs_nxk: np.ndarray,
    scales_nxk32: np.ndarray,
    k_blk: int = 512,
    s_local: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack raw MXFP4 weights [N, K] for A-Stationary Full-N streaming kernel.
    Interleaves (W_ev, W_od) into ONE 8,704 B pair packet per (ngrp, k_blk, s_local)
    so each column uses only 1 Shim MM2S channel for W (100% pure-DMA, 0 ERT!):
      Order: [8_col, n_ngrp, n_k, s_local, 2_eo, strip_bytes].
    """
    N, K = nibs_nxk.shape
    assert N % 256 == 0 and K % k_blk == 0 and k_blk % 64 == 0
    half_strips = (N // 128) // 2
    assert half_strips % s_local == 0
    n_ngrp = half_strips // s_local
    n_k = K // k_blk
    n_k32 = k_blk // 32

    w_ref = gz.mxfp4_to_f32_exact(nibs_nxk, scales_nxk32)
    packed_nibs = gz.pack_raw_mxfp4_nibbles_le(nibs_nxk)
    nb = packed_nibs.reshape(8, 2, n_ngrp, s_local, 4, 4, n_k, n_k32, 2, 8)
    # -> [8_col, n_ngrp, n_k, s_local, 2_eo, n_k32, 2_sub16, 4_q4, 4_row, 8_B]
    nb_t = nb.transpose(0, 2, 6, 3, 1, 7, 8, 4, 5, 9).reshape(8, n_ngrp, n_k, s_local, 2, -1)
    sc = scales_nxk32.reshape(8, 2, n_ngrp, s_local, 4, 4, n_k, n_k32).transpose(0, 2, 6, 3, 1, 7, 4, 5).reshape(8, n_ngrp, n_k, s_local, 2, -1)
    w_pair = np.ascontiguousarray(np.concatenate([nb_t, sc], axis=-1)).ravel()
    return w_pair, w_ref


def pack_qex_astat(
    A_mxk: np.ndarray,
    M_super: int,
    m_blk: int,
    k_blk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Pack A [M, K] into 2-pass bit-exact QEX for A-Stationary kernel:
    Layout: [4_row, n_sup, n_k, n_msub, m_blk, k_blk/16, 2_mh, 8_tok, 11 B]
    matching MemTile stationary replay across n_ngrp!
    """
    M, K = A_mxk.shape
    M_tile = 4 * m_blk * 16
    assert M % M_super == 0 and M_super % M_tile == 0 and K % k_blk == 0
    n_sup = M // M_super
    n_msub = M_super // M_tile
    n_k = K // k_blk
    ks = k_blk // 16

    # Bit-exact 2:4 split
    g = A_mxk.astype(np.float32).reshape(M, K // 4, 4)
    nz = g != 0.0
    nz_cnt = nz.sum(axis=-1)
    gt2_frac = float(np.mean(nz_cnt >= 3))
    ovf_tot = float(np.maximum(nz_cnt - 2, 0).sum() / g.size)
    score = np.where(nz, np.abs(g), -1.0)
    order = np.argsort(-score, axis=-1, kind="stable")
    p1_idx = np.sort(order[..., :2], axis=-1)
    p2_idx = np.sort(order[..., 2:], axis=-1)
    v1 = np.take_along_axis(g, p1_idx, axis=-1)
    v2 = np.take_along_axis(g, p2_idx, axis=-1)

    def _enc(vals_2: np.ndarray, idxs_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v8 = vals_2.reshape(M, K // 16, 8)
        ix8 = idxs_2.reshape(M, K // 16, 4, 2)
        g_off = (np.arange(4, dtype=np.int32) * 4)[None, None, :, None]
        bit_pos = ix8 + g_off
        mask = np.bitwise_or.reduce(
            (np.uint16(1) << bit_pos.astype(np.uint16)).reshape(M, K // 16, 8), axis=-1
        )
        q9 = gb.quant_bfp16_ebs8_vec(v8)
        q11 = np.empty((M, K // 16, 11), dtype=np.uint8)
        q11[:, :, 0] = (mask & 0xFF).astype(np.uint8)
        q11[:, :, 1] = ((mask >> 8) & 0xFF).astype(np.uint8)
        q11[:, :, 2:] = q9
        e = q9[:, :, 0:1].astype(np.int32)
        m = q9[:, :, 1:].view(np.int8).astype(np.float32)
        dq8 = np.where(e == 0, 0.0, m * np.ldexp(np.ones_like(m), e - 133))
        dq_full = np.zeros((M, K // 16, 16), dtype=np.float32)
        np.put_along_axis(dq_full, bit_pos.reshape(M, K // 16, 8), dq8, axis=-1)
        # M order: [n_sup, n_msub, 4_row, m_blk, 2_mh, 8_tok]
        # Wait: keep M contiguous inside each super-tile: [n_sup, 4_row, n_msub, m_blk, 2_mh, 8_tok]
        # To match A-Share (pair = rows (0,1) and (2,3)), row ordering is [n_sup, n_msub, 2_pair, 2_eo, m_blk, 2_mh, 8_tok]:
        # Let's use standard [n_sup, n_msub, 4_row, m_blk, 2_mh, 8_tok] -> transpose to [4_row, n_sup, n_k, n_msub, m_blk, ks, 2_mh, 8_tok, 11]
        q11_t = (
            q11.reshape(n_sup, n_msub, 4, m_blk, 2, 8, n_k, ks, 11)
            .transpose(2, 0, 6, 1, 3, 7, 4, 5, 8)
        )
        return np.ascontiguousarray(q11_t).ravel(), dq_full.reshape(M, K)

    q1, dq1 = _enc(v1, p1_idx)
    q2, dq2 = _enc(v2, p2_idx)
    return q1, q2, (dq1 + dq2), {"gt2_frac": gt2_frac, "ovf_tot": ovf_tot}


def unpack_astat_pair_c(
    c_raw_u16: np.ndarray,
    M: int,
    N: int,
    M_super: int,
    m_blk: int,
    s_local: int = 2,
) -> np.ndarray:
    """Unpack 16-S2MM flat coalesced pair output from A-Stationary kernel."""
    M_tile = 4 * m_blk * 16
    n_sup = M // M_super
    n_msub = M_super // M_tile
    half_strips = (N // 128) // 2
    n_ngrp = half_strips // s_local
    # Pair pid = col*2 + pair emits [n_sup, n_ngrp, 2_eo_c, n_msub, 2_mhalf, m_blk, s_local, 2_n8, 2_m8, 8_n, 8_m]
    # Note: inside C_core, layout is [n_msub, 2_mhalf, m_blk, s_local, 2_n8, 2_m8, 8_n, 8_m] (tile_transposed=True for sparse!)
    arr = c_raw_u16.reshape(8, 2, n_sup, n_ngrp, 2, n_msub, 2, m_blk, s_local, 2, 2, 8, 8)
    f32 = gds.bf16_u16_to_f32(arr)
    # Output M: (n_sup[2], n_msub[5], pair[1], mhalf[6], m_blk[7], m8[10], m_in8[12])
    # Output N: (col[0], eo_c[4], n_ngrp[3], s_local[8], n8[9], n_in8[11])
    return np.ascontiguousarray(f32.transpose(2, 5, 1, 6, 7, 10, 12, 0, 4, 3, 8, 9, 11).reshape(M, N))


# ---------------------------------------------------------------------------
# Fast on-core MXFP4 -> bfp16ebs16 (EY) dequantizer (0.000000 exact parity!)
# ---------------------------------------------------------------------------

def _emit_unpack_mxfp4_to_ey(lines: list[str], core_sym: str, fn_name: str, k_blk: int = 512) -> None:
    """Unpack 1 raw MXFP4 weight strip (16 rows x k_blk cols = 4,352 B for k_blk=512)
    into native bfp16ebs16 (EY) buffer (8,704 B for k_blk=512) using:
      - hardware `vldb.unpack.u4.to.u8x128` (128 nibbles/load!)
      - 8-op `vmaxdiff_lt.u8x64` E2M1 decode -> {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}
      - E_bfp16 = S_e8m0 + 5 (bit-exact 0.000000 error!)
      - 6-op scalar scale expand (exploiting `vst.push.bfp16ebs16` reading bytes 0 & 2 of lo/hi!)
      - hardware `vst.push.bfp16ebs16` store-FIFO (1,088 B = 17*64 B exact per 2 k32 groups!)
    """
    assert k_blk % 64 == 0
    n_iter = k_blk // 64
    nib_bytes = 8 * k_blk
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%w_base: reg<aie2p.ep>, %w_slot_off: reg<aie2p.er>, %ey_dst: reg<aie2p.ep>) asm {"
    )
    e("  set.unpack-size 0")
    e("  %wm = mov.modifier %w_slot_off")
    e("  %w0 = padda.modifier %w_base, %wm")
    for n, v in [("0", 0), ("4", 4), ("7", 7), ("8", 8)]:
        e(f"  %s{n} = mov.short {v}")
        e(f"  %v{n} = vbcst.8 %s{n}")
    e("  %c_eadd = mov.i32 84215045")       # 0x05050505
    e("  %c_ff = mov.i32 255")
    e("  %c_ff0000 = mov.i32 16711680")     # 0x00FF0000
    e("  %c_sh8 = mov.short 8")
    e("  %c_n8 = mov.short -8")
    e("  %c_n16 = mov.short -16")
    e(f"  %r_nb = mov.i32 {nib_bytes}")
    e("  %m_nb = mov.modifier %r_nb")
    e("  %w_sc0 = copy %w0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %sc0 = padda.modifier %w_sc0, %m_nb")
    e("  %m512 = mova.modifier 512")
    e("  %m32 = mova.modifier 32")
    e("  %r1088 = mov.i32 1088")
    e("  %m1088 = mov.modifier %r1088")
    e(f"  %cnt0 = mova.i32 {n_iter}")
    e("  low.br ^uloop(%cnt0: reg<aie2p.er>, %w0: reg<aie2p.ep>, %sc0: reg<aie2p.ep>, %ey_dst: reg<aie2p.ep>)")
    e("^uloop(%rem: reg<aie2p.er>, %wp: reg<aie2p.ep>, %scp: reg<aie2p.ep>, %ep: reg<aie2p.ep>):")
    e("  low.cond_br %rem, ^ubody, ^uexit : reg<aie2p.er>")
    e("^ubody:")
    e("  %ep_c = copy %ep : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pst0 = mov.store-fifo.pointer %ep_c")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    p_idx = 0
    for kg in range(2):
        elo, ehi = [], []
        for wi in range(4):
            t = f"g{kg}_w{wi}"
            e(f"  %si_{t} = mov.static-address-index {kg * 16 + wi * 4}")
            e(f"  %sr_{t} = lda.i32.index %scp, %si_{t}")
            e(f"  %se_{t} = add.nc %sr_{t}, %c_eadd")
            e(f"  %l0_{t} = and %se_{t}, %c_ff")
            e(f"  %l1a_{t} = lshl %se_{t}, %c_sh8")
            e(f"  %l1_{t} = and %l1a_{t}, %c_ff0000")
            e(f"  %lo_{t} = or %l0_{t}, %l1_{t}")
            e(f"  %h0a_{t} = lshl %se_{t}, %c_n16")
            e(f"  %h0_{t} = and %h0a_{t}, %c_ff")
            e(f"  %h1a_{t} = lshl %se_{t}, %c_n8")
            e(f"  %h1_{t} = and %h1a_{t}, %c_ff0000")
            e(f"  %hi_{t} = or %h0_{t}, %h1_{t}")
            elo.append(f"%lo_{t}")
            ehi.append(f"%hi_{t}")
        for sub in range(2):
            base_off = (kg * 2 + sub) * 128
            e(f"  %ua_{kg}_{sub} = vldb.unpack.u4.to.u8x128 %wp, {base_off}")
            e(f"  %ub_{kg}_{sub} = vldb.unpack.u4.to.u8x128 %wp, {base_off + 64}")
            us = [f"%u{q}_{kg}_{sub}" for q in range(4)]
            e(f"  {us[0]} = slice %ua_{kg}_{sub}[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
            e(f"  {us[1]} = slice %ua_{kg}_{sub}[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
            e(f"  {us[2]} = slice %ub_{kg}_{sub}[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
            e(f"  {us[3]} = slice %ub_{kg}_{sub}[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
            for q in range(4):
                t = f"k{kg}_s{sub}_q{q}"
                u = us[q]
                e(f"  %m_{t} = vband {u}, %v7")
                e(f"  %d4_{t}, %_p4_{t} = vmaxdiff_lt.u8x64 %m_{t}, %v4")
                e(f"  %s1_{t} = vadd.8 %m_{t}, %d4_{t}")
                e(f"  %d8_{t}, %_p8_{t} = vmaxdiff_lt.u8x64 %s1_{t}, %v8")
                e(f"  %mag_{t} = vadd.8 %s1_{t}, %d8_{t}")
                e(f"  %neg_{t} = vsub.8 %v0, %mag_{t}")
                e(f"  %pn_{t} = vlt.u8x64.native %v7, {u}")
                e(f"  %out_{t} = vsel.8.native %mag_{t}, %neg_{t}, %pn_{t}")
                e(f"  %bm_{t} = bfp.mantissas.from.vector512 %out_{t}")
                e(f"  %bl_{t} = bfp.exponents.low32.from.scalar {elo[q]}, %bm_{t}")
                e(f"  %bh_{t} = bfp.exponents.high32.from.scalar {ehi[q]}, %bl_{t}")
                if p_idx == 0:
                    e(f"  %sf_{p_idx}, %sp_{p_idx}, %spos_{p_idx} = vst.push.bfp16ebs16.empty %bh_{t}, {pp}, {posp}")
                else:
                    e(f"  %sf_{p_idx}, %sp_{p_idx}, %spos_{p_idx} = vst.push.bfp16ebs16 {fp}, %bh_{t}, {pp}, {posp}")
                fp, pp, posp = f"%sf_{p_idx}", f"%sp_{p_idx}", f"%spos_{p_idx}"
                p_idx += 1
    e(f"  %sff, %spf, %sposf = vst.flush.512 {fp}, {pp}, {posp}")
    e("  %wp_n = padda.modifier %wp, %m512")
    e("  %scp_n = padda.modifier %scp, %m32")
    e("  %ep_n = padda.modifier %ep, %m1088")
    e("  %rem_n = add.nc.immediate %rem, -1")
    e("  low.br ^uloop(%rem_n: reg<aie2p.er>, %wp_n: reg<aie2p.ep>, %scp_n: reg<aie2p.ep>, %ep_n: reg<aie2p.ep>)")
    e("^uexit:")
    e("  return")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Architecture 1: N=1536 MXFP4 Weight-Stationary in MemTile (2x fewer A reads!)
# ---------------------------------------------------------------------------

def generate_mxfp4_wstat_sparse_w2(
    M: int = 61440,
    N: int = 1536,
    K: int = 4096,
    m_blk: int = 3,
    k_blk: int = 512,
    kernel_name: str = "nc16_4k_mxfp4_w2_m61440_n1536_k4096",
    skip_unpack_for_ablation: bool = False,
) -> str:
    """32-core A-Share Weight-Stationary MemTile MXFP4 2:4 Sparse W2 GEMM.

    Fits N=1536, K=4096 raw MXFP4 weights in MemTile (417,792 B/col <= 524,288 B/col)!
    When `skip_unpack_for_ablation=True`, skips @unpack_mxfp4_to_ey call so we can measure
    the EXACT live silicon MAC+DMA ceiling vs dequant overhead (per hisami's note!).
    """
    assert N % 256 == 0 and K % k_blk == 0 and k_blk % 64 == 0
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // k_blk
    n_strips = N // 128
    half_strips = n_strips // 2
    n_b_half_recs = n_k * half_strips
    assert n_b_half_recs <= 48, f"n_b_half_recs={n_b_half_recs} > 48"

    k_steps = k_blk // 16
    a_strip_bytes = k_steps * 176       # QEX (5,632 B for k_blk=512)
    a_pkt_bytes = m_blk * a_strip_bytes
    w_rec_bytes = 8 * k_blk + (k_blk // 2)  # raw MXFP4 strip (4,352 B for k_blk=512)
    ey_strip_bytes = k_steps * 272      # unpacked EY strip in Core SRAM (8,704 B for k_blk=512)
    c_bf16_bytes = m_blk * n_strips * 512

    mt_b_half_bytes = n_b_half_recs * w_rec_bytes
    mt_b_bytes = 2 * mt_b_half_bytes

    # Core SRAM budget (<= 64,000 B): al (a_cap), bl (b_cap), eyl (1), cl (1)
    a_core_cap = 2 if (2 * a_pkt_bytes + 2 * w_rec_bytes + ey_strip_bytes + c_bf16_bytes <= 64000) else 1
    b_core_cap = 2 if (a_core_cap * a_pkt_bytes + 2 * w_rec_bytes + ey_strip_bytes + c_bf16_bytes <= 64000) else 1
    core_tot = a_core_cap * a_pkt_bytes + b_core_cap * w_rec_bytes + ey_strip_bytes + c_bf16_bytes
    assert core_tot <= 64000, f"Core overflow: {core_tot} (a={a_pkt_bytes}, w={w_rec_bytes}, ey={ey_strip_bytes}, c={c_bf16_bytes})"

    mt_c_cap = 2 if (mt_b_bytes + 2 * a_pkt_bytes + 4 * c_bf16_bytes <= 524288) else 1
    mt_a_cap = 2 if (mt_b_bytes + 2 * a_pkt_bytes + 2 * mt_c_cap * c_bf16_bytes <= 524288) else 1
    mt_tot = mt_b_bytes + mt_a_cap * a_pkt_bytes + 2 * mt_c_cap * c_bf16_bytes
    assert mt_tot <= 524288, f"MT overflow: {mt_tot} (mt_b={mt_b_bytes}, mt_a={mt_a_cap*a_pkt_bytes}, mt_c={2*mt_c_cap*c_bf16_bytes})"

    a_i32, b_i32, c_i32 = a_pkt_bytes // 4, w_rec_bytes // 4, c_bf16_bytes // 4
    ta, tb, tc = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{c_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(
        f"// 32-core A-Share MXFP4 W-Stat Sparse W2: M={M} (m_blk={m_blk}x{n_mo}) N={N} K={K} (k_blk={k_blk}x{n_k}) "
        f"n_b_half={n_b_half_recs} Core={core_tot}B (a={a_core_cap},b={b_core_cap}) "
        f"MT={mt_tot}B (mta={mt_a_cap},mtc={mt_c_cap}) skip_unpack={skip_unpack_for_ablation}"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    gds._emit_memcpy_512(L, "tile", "v3_copy_c", c_bf16_bytes)
    if not skip_unpack_for_ablation:
        _emit_unpack_mxfp4_to_ey(L, "tile", "unpack_mxfp4_to_ey", k_blk=k_blk)
    c_row_stride_ashare = half_strips * 512
    gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_mmul", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=True)
    gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_acc", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=False)

    total_a_iters = n_mo * n_k
    e(f"func.def inline @v3_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {a_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    dst8 = ", ".join(f"%d{i}: channel<{ta}>" for i in range(8))
    e(f"func.def inline @v3_a_dist8(%src: channel<{ta}>, {dst8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    rs = ", ".join(f"%r{i}" for i in range(8))
    rts = ", ".join(f"read<{ta}>" for _ in range(8))
    e(f"    {rs} = channel.fanout %r : read<{ta}> -> ({rts})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_b_bcast2_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @v3_b_replay_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_mo} : index")
    for ri in range(n_b_half_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_b_half_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(n_b_half_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(n_b_half_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_b_half_recs):
        e(f"    %nx_{ri} = func.call @v3_b_bcast2_keep(%h_{ri}, %d0, %d1) : (read<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_b_half_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_b_half_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_b_ing_flat(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_half_recs} : index")
    e(f"  %step = index.constant {w_rec_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_c_pair_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_c_pair_egress(%src: channel<{tc}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e(f"  %step = index.constant {c_bf16_bytes} : offset")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{c_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %bev_in: buffer, %bod_in: buffer, %c_out: buffer) {{")
    e("  %au, %beu, %bou, %cu = buffer.assume.noalias %a_in, %bev_in, %bod_in, %c_out : buffer, buffer, buffer, buffer")
    e("  %ag, %beg, %bog, %cg = buffer.assume.alignment %au, %beu, %bou, %cu {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mta = index.constant {mt_a_cap} : index")
    e(f"  %cap_mtbh = index.constant {n_b_half_recs} : index")
    e(f"  %cap_mtc = index.constant {mt_c_cap} : index")
    e(f"  %cap_ca = index.constant {a_core_cap} : index")
    e(f"  %cap_cb = index.constant {b_core_cap} : index")
    e(f"  %sz_mta = index.constant {mt_a_cap * a_pkt_bytes} : offset")
    e(f"  %sz_mtbh = index.constant {mt_b_half_bytes} : offset")
    e(f"  %sz_mtc = index.constant {mt_c_cap * c_bf16_bytes} : offset")
    e(f"  %sz_ca = index.constant {a_core_cap * a_pkt_bytes} : offset")
    e(f"  %sz_cb = index.constant {b_core_cap * w_rec_bytes} : offset")
    e(f"  %sz_ey = index.constant {ey_strip_bytes} : offset")
    e(f"  %sz_cc = index.constant {c_bf16_bytes} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if 2 <= col <= 5:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mta : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<{mt_a_cap}x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap_mta : view<{mt_a_cap}x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_bev_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtbh : buffer")
        e(f"  %mt_bod_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtbh : buffer")
        e(f"  %mt_bevv_{col} = buffer.view %mt_bev_{col}[%o] : buffer -> view<{n_b_half_recs}x{b_i32}xi32>")
        e(f"  %mt_bodv_{col} = buffer.view %mt_bod_{col}[%o] : buffer -> view<{n_b_half_recs}x{b_i32}xi32>")
        e(f"  %mt_bevch_{col} = channel.bind<fifo> %mt_bevv_{col}, %cap_mtbh : view<{n_b_half_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        e(f"  %mt_bodch_{col} = channel.bind<fifo> %mt_bodv_{col}, %cap_mtbh : view<{n_b_half_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_cp_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtc : buffer")
            e(f"  %mt_cpv_{pid} = buffer.view %mt_cp_{pid}[%o] : buffer -> view<{mt_c_cap}x{c_i32}xi32>")
            e(f"  %mt_cpch_{pid} = channel.bind<fifo> %mt_cpv_{pid}, %cap_mtc : view<{mt_c_cap}x{c_i32}xi32>, index -> channel<{tc}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            # Bank-disjoint layout: al (QEX), cl (C), eyl (unpacked EY), bl (raw MXFP4)
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_ca : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cc : buffer")
            e(f"  %eyl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_ey : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cb : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<{a_core_cap}x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<{b_core_cap}x{b_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap_ca : view<{a_core_cap}x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap_cb : view<{b_core_cap}x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if is_ev:
                e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    a_row_stride = total_a_iters * a_pkt_bytes
    ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @v3_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @v3_a_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch8_tys}) }}")

    for col in range(8):
        t0, t1, t2, t3 = col * 4 + 0, col * 4 + 1, col * 4 + 2, col * 4 + 3
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_replay_dist2(%mt_bevch_{col}, %bch_{t0}, %bch_{t2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_replay_dist2(%mt_bodch_{col}, %bch_{t1}, %bch_{t3}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")

    pair_out_bytes = 2 * n_mo * c_bf16_bytes
    for col in range(8):
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %c_poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_c_pair_fwd(%cch_{ev_tid}, %mt_cpch_{pid}) : (channel<{tc}>, channel<{tc}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_c_pair_egress(%mt_cpch_{pid}, %cg, %c_poff_{pid}) : (channel<{tc}>, buffer, offset) }}")

    for col in (0, 1, 6, 7):
        e(f"  %b_off_{col} = index.constant {col * mt_b_half_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_ing_flat(%beg, %b_off_{col}, %mt_bevch_{col}) : (buffer, offset, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_ing_flat(%bog, %b_off_{col}, %mt_bodch_{col}) : (buffer, offset, channel<{tb}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for ri in range(n_b_half_recs):
        toks, wrs = [], []
        for half_tag, gbuf, ch_pref in [("ev", "%beg", "%mt_bevch"), ("od", "%bog", "%mt_bodch")]:
            for col in (2, 3, 4, 5):
                g_off = col * mt_b_half_bytes + ri * w_rec_bytes
                tag = f"b_{half_tag}_{ri}_{col}"
                e(f"    %boff_{tag} = index.constant {g_off} : offset")
                e(f"    %bext_{tag} = buffer.view {gbuf}[%boff_{tag}] : buffer -> view<{b_i32}xi32>")
                e(f"    %bw_{tag}, %bv_{tag} = channel.reserve {ch_pref}_{col} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
                e(f"    %bt_{tag} = kernel.async.copy %bext_{tag} to %bv_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
                toks.append(f"%bt_{tag}")
                wrs.append(f"%bw_{tag}")
        tok_types = ", ".join(["kernel.async.token"] * len(toks))
        e(f"    %bgp_{ri} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
        e(f"    kernel.async.wait %bgp_{ri} {{newer_groups = 0}} : kernel.async.group")
        for w in wrs:
            e(f"    channel.publish {w} : write<{tb}>")
    e("  }")

    c_mhalf_off = m_blk * half_strips * 512
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            ev_tid = col * 4 + (r & ~1)
            od_tid = col * 4 + (r | 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nh = index.constant {half_strips} : index")
            e(f"    %i_apkt = scalar.constant {a_pkt_bytes} : i32")
            e(f"    %i_bpkt = scalar.constant {w_rec_bytes} : i32")
            e("    %i_zero = scalar.constant 0 : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e(f"    %i_cmh = scalar.constant {c_mhalf_off} : i32")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            if is_ev:
                e(f"      %cw0, %cv0 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("      %a_base_idx = index.mul %mo, %nk : index")
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %a_tot = index.add %a_base_idx, %ki : index")
            if a_core_cap == 2:
                e("        %a_sl = index.rem %a_tot, %c2 : index")
                e("        %a_sl_i = index.cast %a_sl : index to i32")
                e("        %a_slot_off = scalar.muli %a_sl_i, %i_apkt : i32")
            else:
                e("        %a_slot_off = scalar.constant 0 : i32")
            e(f"        %ws, %wsv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
            e("        channel.publish %ws : write<tile<1xi32>>")
            e(f"        %rs, %rsv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("        %b_k_base = index.mul %a_tot, %nh : index")
            e("        scf.for %gi = [%c0 to %nh step %c1] {")
            e(f"          %br, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
            if b_core_cap == 2:
                e("          %b_tot = index.add %b_k_base, %gi : index")
                e("          %b_sl = index.rem %b_tot, %c2 : index")
                e("          %b_sl_i = index.cast %b_sl : index to i32")
                e("          %b_slot_off = scalar.muli %b_sl_i, %i_bpkt : i32")
            else:
                e("          %b_slot_off = scalar.constant 0 : i32")
            if not skip_unpack_for_ablation:
                e(f"          low.invoke @unpack_mxfp4_to_ey(%bl_{tid}, %b_slot_off, %eyl_{tid}) : (buffer, i32, buffer)")
            e(f"          channel.release %br : read<{tb}>")
            e("          %gi_i = index.cast %gi : index to i32")
            e("          %c_m0 = scalar.muli %gi_i, %i_512 : i32")
            e("          %c_m1 = scalar.addi %c_m0, %i_cmh : i32")
            e("          scf.if %is_k0 {")
            if is_ev:
                e(f"            low.invoke @v3_uk_mmul(%eyl_{tid}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %c_m0) : (buffer, i32, buffer, i32, buffer, i32)")
                e(f"            low.invoke @v3_uk_mmul(%eyl_{tid}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %c_m1) : (buffer, i32, buffer, i32, buffer, i32)")
            else:
                e(f"            low.invoke @v3_uk_mmul(%eyl_{tid}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %c_m1) : (buffer, i32, buffer, i32, buffer, i32)")
                e(f"            low.invoke @v3_uk_mmul(%eyl_{tid}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %c_m0) : (buffer, i32, buffer, i32, buffer, i32)")
            e("          } else {")
            if is_ev:
                e(f"            low.invoke @v3_uk_acc(%eyl_{tid}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %c_m0) : (buffer, i32, buffer, i32, buffer, i32)")
                e(f"            low.invoke @v3_uk_acc(%eyl_{tid}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %c_m1) : (buffer, i32, buffer, i32, buffer, i32)")
            else:
                e(f"            low.invoke @v3_uk_acc(%eyl_{tid}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %c_m1) : (buffer, i32, buffer, i32, buffer, i32)")
                e(f"            low.invoke @v3_uk_acc(%eyl_{tid}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %c_m0) : (buffer, i32, buffer, i32, buffer, i32)")
            e("          }")
            e("        }")
            e("        channel.release %rs : read<tile<1xi32>>")
            e(f"        %wd, %wdv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
            e("        channel.publish %wd : write<tile<1xi32>>")
            e(f"        %rd, %rdv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("        channel.release %rd : read<tile<1xi32>>")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")
            if is_ev:
                e(f"      channel.publish %cw0 : write<{tc}>")
                e(f"      %cw1, %cv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e(f"      %rc_od, %rc_odv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      low.invoke @v3_copy_c(%cl_{peer_tid}, %cl_{tid}, %i_zero) : (buffer, buffer, i32)")
                e("      channel.release %rc_od : read<tile<1xi32>>")
                e(f"      %wd_c, %wd_cv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wd_c : write<tile<1xi32>>")
                e(f"      channel.publish %cw1 : write<{tc}>")
            else:
                e(f"      %ws_c, %ws_cv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %ws_c : write<tile<1xi32>>")
                e(f"      %rd_c, %rd_cv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rd_c : read<tile<1xi32>>")
            e("    }")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Architecture 2: A-Stationary Full-N=3072 MXFP4 Weight-Streaming!
# ---------------------------------------------------------------------------

def generate_mxfp4_astat_fulln_sparse_w2(
    M: int = 30720,
    N: int = 3072,
    K: int = 4096,
    M_super: int = 512,
    m_blk: int = 2,
    k_blk: int = 512,
    s_local: int = 2,
    kernel_name: str = "nc16_4k_mxfp4_astat_m30720_n3072_k4096",
    skip_unpack_for_ablation: bool = False,
) -> str:
    """32-Core A-Stationary Full-N=3072 MXFP4 Weight-Streaming Sparse W2 GEMM!

    Key physics:
      - MemTiles (cols 2..5, 1 per row) hold QEX for M_super=512 (or 640) tokens across
        FULL K=4096 (360,448 B <= 524,288 B/col; 32 records <= 48!).
      - QEX is read from DRAM ONCE per M_super across ALL N=3072 (4x fewer A DRAM reads!).
      - Raw MXFP4 weights stream across all N=3072 in groups of `s_local=2` strips/core
        (n_ngrp = half_strips // s_local = 6 groups across N=3072).
      - For EACH (n_ngrp, ki), the core unpacks `s_local=2` MXFP4 strips ONCE into `eyl0, eyl1`
        and reuses BOTH unpacked EY strips across ALL `M_pair = M_super / 2` = 256..320 tokens
        (2,048..2,560 MMAs per unpacked strip -> 3x-4x lower dequant overhead than m_blk=3!).
    """
    assert N % 256 == 0 and K % k_blk == 0 and k_blk % 64 == 0
    M_tile = 4 * m_blk * 16
    assert M % M_super == 0 and M_super % M_tile == 0
    n_sup = M // M_super
    n_msub = M_super // M_tile
    n_k = K // k_blk
    half_strips = (N // 128) // 2
    assert half_strips % s_local == 0
    n_ngrp = half_strips // s_local

    n_a_recs = n_k * n_msub
    assert n_a_recs <= 48, f"n_a_recs={n_a_recs} > 48"

    k_steps = k_blk // 16
    a_strip_bytes = k_steps * 176       # 5,632 B
    a_pkt_bytes = m_blk * a_strip_bytes # 11,264 B for m_blk=2
    w_strip_bytes = 8 * k_blk + (k_blk // 2)  # 4,352 B raw MXFP4 (1 half)
    w_pair_bytes = 2 * w_strip_bytes    # 8,704 B (W_ev + W_od combined -> 1 Shim MM2S/col!)
    ey_strip_bytes = k_steps * 272      # 8,704 B unpacked EY
    c_msub_bytes = m_blk * (2 * s_local) * 512  # 2_mhalf * m_blk * s_local * 512
    c_grp_bytes = n_msub * c_msub_bytes # 16,384 B for M_super=512, s_local=2!

    # Core SRAM check (cap=1 for w_pair saves 8.7 KiB so a_core_cap=2 fits!)
    b_core_cap = 1
    a_core_cap = 2 if (2 * a_pkt_bytes + w_pair_bytes + s_local * ey_strip_bytes + c_grp_bytes <= 64000) else 1
    core_tot = a_core_cap * a_pkt_bytes + b_core_cap * w_pair_bytes + s_local * ey_strip_bytes + c_grp_bytes
    assert core_tot <= 64000, f"Core overflow: {core_tot}"

    # MemTile check (cols 2..5 hold mt_a + mt_w_pair + 2*mt_c_pair)
    mt_a_bytes = n_a_recs * a_pkt_bytes
    mt_w_cap = 2
    mt_c_cap = 2 if (mt_a_bytes + mt_w_cap * w_pair_bytes + 4 * c_grp_bytes <= 524288) else 1
    mt_tot = mt_a_bytes + mt_w_cap * w_pair_bytes + 2 * mt_c_cap * c_grp_bytes
    assert mt_tot <= 524288, f"MT overflow: {mt_tot} (mt_a={mt_a_bytes}, mt_w={mt_w_cap*w_pair_bytes}, mt_c={2*mt_c_cap*c_grp_bytes})"

    a_i32, b_i32, c_i32 = a_pkt_bytes // 4, w_pair_bytes // 4, c_grp_bytes // 4
    ta, tb, tc = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{c_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(
        f"// 32-core A-Stationary Full-N MXFP4 Sparse W2: M={M} (M_super={M_super}x{n_sup}, n_msub={n_msub}, m_blk={m_blk}) "
        f"N={N} (n_ngrp={n_ngrp}x{s_local}) K={K} (k_blk={k_blk}x{n_k}) "
        f"Core={core_tot}B (a={a_core_cap},b={b_core_cap}) MT={mt_tot}B (n_a_recs={n_a_recs}, mtc={mt_c_cap})"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    gds._emit_memcpy_512(L, "tile", "v3_copy_c", c_grp_bytes)
    if not skip_unpack_for_ablation:
        _emit_unpack_mxfp4_to_ey(L, "tile", "unpack_mxfp4_to_ey", k_blk=k_blk)
    c_row_stride_ashare = s_local * 512
    gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_mmul", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=True)
    gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_acc", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=False)

    # A ingress: streams n_sup * n_a_recs packets sequentially into MemTile FIFO (cap = n_a_recs)!
    total_a_dram = n_sup * n_a_recs
    e(f"func.def inline @as_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_dram} : index")
    e(f"  %step = index.constant {a_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    dst8 = ", ".join(f"%d{i}: channel<{ta}>" for i in range(8))
    e(f"func.def inline @as_a_bcast8_keep(%rd: read<{ta}>, {dst8}) -> (read<{ta}>) {{")
    rs = ", ".join(f"%r{i}" for i in range(8))
    rts = ", ".join(f"read<{ta}>" for _ in range(9))
    e(f"  %keep, {rs} = channel.fanout %rd : read<{ta}> -> ({rts})")
    for i in range(8):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"  channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e(f"  func.return %keep : read<{ta}>")
    e("}")

    # Replay each super-tile's n_a_recs QEX packets across ALL n_ngrp N-groups!
    ch8_tys_a = ", ".join(f"channel<{ta}>" for _ in range(8))
    e(f"func.def inline @as_a_replay_dist8(%src: channel<{ta}>, {dst8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nsup = index.constant {n_sup} : index")
    e(f"  %nng = index.constant {n_ngrp} : index")
    e("  scf.for %sp = [%c0 to %nsup step %c1] {")
    for ri in range(n_a_recs):
        e(f"    %init_{ri}, %v_{ri} = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_a_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{ta}>" for ri in range(n_a_recs))
    ret_types = ", ".join(f"read<{ta}>" for _ in range(n_a_recs))
    e(f"    {res_names} = scf.for %ng = [%c0 to %nng step %c1]({iter_args}) -> ({ret_types}) {{")
    d_names = ", ".join(f"%d{i}" for i in range(8))
    for ri in range(n_a_recs):
        e(f"      %nx_{ri} = func.call @as_a_bcast8_keep(%h_{ri}, {d_names}) : (read<{ta}>, {ch8_tys_a}) -> (read<{ta}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_a_recs))
    e(f"      scf.yield {nx_names} : {ret_types}")
    e("    }")
    for ri in range(n_a_recs):
        e(f"    channel.release %fin_{ri} : read<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    # Streaming MXFP4 W_pair ingress: wraps around [n_ngrp * n_k * s_local] records for each super-tile!
    w_recs_per_sup = n_ngrp * n_k * s_local
    total_w_iters = n_sup * w_recs_per_sup
    e(f"func.def inline @as_w_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_w_iters} : index")
    e(f"  %cmod = index.constant {w_recs_per_sup} : index")
    e(f"  %step = index.constant {w_pair_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %pm = index.rem %p, %cmod : index")
    e("    %rel = index.scale %pm, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @as_w_dist4(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>, %d2: channel<{tb}>, %d3: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_w_iters} : index")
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

    total_c_pair = 2 * n_sup * n_ngrp
    e(f"func.def inline @as_c_pair_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_c_pair} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @as_c_pair_egress(%src: channel<{tc}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_c_pair} : index")
    e(f"  %step = index.constant {c_grp_bytes} : offset")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{c_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %w_in: buffer, %c_out: buffer) {{")
    e("  %au, %wu, %cu = buffer.assume.noalias %a_in, %w_in, %c_out : buffer, buffer, buffer")
    e("  %ag, %wg, %cg = buffer.assume.alignment %au, %wu, %cu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mta = index.constant {n_a_recs} : index")
    e(f"  %cap_mtw = index.constant {mt_w_cap} : index")
    e(f"  %cap_mtc = index.constant {mt_c_cap} : index")
    e(f"  %cap_ca = index.constant {a_core_cap} : index")
    e(f"  %cap_cb = index.constant {b_core_cap} : index")
    e(f"  %sz_mta = index.constant {mt_a_bytes} : offset")
    e(f"  %sz_mtw = index.constant {mt_w_cap * w_pair_bytes} : offset")
    e(f"  %sz_mtc = index.constant {mt_c_cap * c_grp_bytes} : offset")
    e(f"  %sz_ca = index.constant {a_core_cap * a_pkt_bytes} : offset")
    e(f"  %sz_cb = index.constant {b_core_cap * w_pair_bytes} : offset")
    e(f"  %sz_ey = index.constant {ey_strip_bytes} : offset")
    e(f"  %sz_cc = index.constant {c_grp_bytes} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if 2 <= col <= 5:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mta : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<{n_a_recs}x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap_mta : view<{n_a_recs}x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtw : buffer")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<{mt_w_cap}x{b_i32}xi32>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap_mtw : view<{mt_w_cap}x{b_i32}xi32>, index -> channel<{tb}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_cp_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtc : buffer")
            e(f"  %mt_cpv_{pid} = buffer.view %mt_cp_{pid}[%o] : buffer -> view<{mt_c_cap}x{c_i32}xi32>")
            e(f"  %mt_cpch_{pid} = channel.bind<fifo> %mt_cpv_{pid}, %cap_mtc : view<{mt_c_cap}x{c_i32}xi32>, index -> channel<{tc}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_ca : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cc : buffer")
            for si in range(s_local):
                e(f"  %eyl_{tid}_{si} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_ey : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cb : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<{a_core_cap}x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<{b_core_cap}x{b_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap_ca : view<{a_core_cap}x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap_cb : view<{b_core_cap}x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if is_ev:
                e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    a_row_stride = total_a_dram * a_pkt_bytes
    ch9_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @as_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @as_a_replay_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch9_tys}) }}")

    w_col_bytes = w_recs_per_sup * w_pair_bytes
    for col in range(8):
        e(f"  %w_off_{col} = index.constant {col * w_col_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @as_w_ing(%wg, %w_off_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tb}>) }}")
        t0, t1, t2, t3 = col * 4 + 0, col * 4 + 1, col * 4 + 2, col * 4 + 3
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @as_w_dist4(%mt_wch_{col}, %bch_{t0}, %bch_{t1}, %bch_{t2}, %bch_{t3}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")

    pair_out_bytes = total_c_pair * c_grp_bytes
    for col in range(8):
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %c_poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @as_c_pair_fwd(%cch_{ev_tid}, %mt_cpch_{pid}) : (channel<{tc}>, channel<{tc}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @as_c_pair_egress(%mt_cpch_{pid}, %cg, %c_poff_{pid}) : (channel<{tc}>, buffer, offset) }}")

    c_mhalf_off = m_blk * s_local * 512
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            ev_tid = col * 4 + (r & ~1)
            od_tid = col * 4 + (r | 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nsup = index.constant {n_sup} : index")
            e(f"    %nng = index.constant {n_ngrp} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nmsub = index.constant {n_msub} : index")
            e(f"    %i_apkt = scalar.constant {a_pkt_bytes} : i32")
            e(f"    %i_woff = scalar.constant {0 if is_ev else w_strip_bytes} : i32")
            e("    %i_zero = scalar.constant 0 : i32")
            e(f"    %i_cmh = scalar.constant {c_mhalf_off} : i32")
            e(f"    %i_cmsub = scalar.constant {c_msub_bytes} : i32")
            e("    %a_cnt_init = index.constant 0 : index")
            e("    %a_fin = scf.for %sp = [%c0 to %nsup step %c1](%ac_sp = %a_cnt_init : index) -> (index) {")
            e("      %a_ng = scf.for %ng = [%c0 to %nng step %c1](%ac_ng = %ac_sp : index) -> (index) {")
            if is_ev:
                e(f"        %cw0, %cv0 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("        %a_k = scf.for %ki = [%c0 to %nk step %c1](%ac_k = %ac_ng : index) -> (index) {")
            e("          %is_k0 = index.cmp eq, %ki, %c0 : index")
            for si in range(s_local):
                e(f"          %br_{si}, %bv_{si} = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                if not skip_unpack_for_ablation:
                    e(f"          low.invoke @unpack_mxfp4_to_ey(%bl_{tid}, %i_woff, %eyl_{tid}_{si}) : (buffer, i32, buffer)")
                e(f"          channel.release %br_{si} : read<{tb}>")
            e("          %a_m = scf.for %ms = [%c0 to %nmsub step %c1](%ac_m = %ac_k : index) -> (index) {")
            e(f"            %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            if a_core_cap == 2:
                e("            %a_sl = index.rem %ac_m, %c2 : index")
                e("            %a_sl_i = index.cast %a_sl : index to i32")
                e("            %a_slot_off = scalar.muli %a_sl_i, %i_apkt : i32")
            else:
                e("            %a_slot_off = scalar.constant 0 : i32")
            e(f"            %ws, %wsv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
            e("            channel.publish %ws : write<tile<1xi32>>")
            e(f"            %rs, %rsv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("            %ms_i = index.cast %ms : index to i32")
            e("            %c_ms_base = scalar.muli %ms_i, %i_cmsub : i32")
            e("            scf.if %is_k0 {")
            for si in range(s_local):
                e(f"              %c_s{si}_0 = scalar.addi %c_ms_base, %i_zero : i32" if si == 0 else f"              %i_off_s{si} = scalar.constant {si * 512} : i32\n              %c_s{si}_0 = scalar.addi %c_ms_base, %i_off_s{si} : i32")
                e(f"              %c_s{si}_1 = scalar.addi %c_s{si}_0, %i_cmh : i32")
                if is_ev:
                    e(f"              low.invoke @v3_uk_mmul(%eyl_{tid}_{si}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %c_s{si}_0) : (buffer, i32, buffer, i32, buffer, i32)")
                    e(f"              low.invoke @v3_uk_mmul(%eyl_{tid}_{si}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %c_s{si}_1) : (buffer, i32, buffer, i32, buffer, i32)")
                else:
                    e(f"              low.invoke @v3_uk_mmul(%eyl_{tid}_{si}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %c_s{si}_1) : (buffer, i32, buffer, i32, buffer, i32)")
                    e(f"              low.invoke @v3_uk_mmul(%eyl_{tid}_{si}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %c_s{si}_0) : (buffer, i32, buffer, i32, buffer, i32)")
            e("            } else {")
            for si in range(s_local):
                e(f"              %ca_s{si}_0 = scalar.addi %c_ms_base, %i_zero : i32" if si == 0 else f"              %ia_off_s{si} = scalar.constant {si * 512} : i32\n              %ca_s{si}_0 = scalar.addi %c_ms_base, %ia_off_s{si} : i32")
                e(f"              %ca_s{si}_1 = scalar.addi %ca_s{si}_0, %i_cmh : i32")
                if is_ev:
                    e(f"              low.invoke @v3_uk_acc(%eyl_{tid}_{si}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %ca_s{si}_0) : (buffer, i32, buffer, i32, buffer, i32)")
                    e(f"              low.invoke @v3_uk_acc(%eyl_{tid}_{si}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %ca_s{si}_1) : (buffer, i32, buffer, i32, buffer, i32)")
                else:
                    e(f"              low.invoke @v3_uk_acc(%eyl_{tid}_{si}, %i_zero, %al_{od_tid}, %a_slot_off, %cl_{tid}, %ca_s{si}_1) : (buffer, i32, buffer, i32, buffer, i32)")
                    e(f"              low.invoke @v3_uk_acc(%eyl_{tid}_{si}, %i_zero, %al_{ev_tid}, %a_slot_off, %cl_{tid}, %ca_s{si}_0) : (buffer, i32, buffer, i32, buffer, i32)")
            e("            }")
            e("            channel.release %rs : read<tile<1xi32>>")
            e(f"            %wd, %wdv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
            e("            channel.publish %wd : write<tile<1xi32>>")
            e(f"            %rd, %rdv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("            channel.release %rd : read<tile<1xi32>>")
            e(f"            channel.release %ar : read<{ta}>")
            e("            %ac_mn = index.add %ac_m, %c1 : index")
            e("            scf.yield %ac_mn : index")
            e("          }")
            e("          scf.yield %a_m : index")
            e("        }")
            if is_ev:
                e(f"        channel.publish %cw0 : write<{tc}>")
                e(f"        %cw1, %cv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e(f"        %rc_od, %rc_odv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        low.invoke @v3_copy_c(%cl_{peer_tid}, %cl_{tid}, %i_zero) : (buffer, buffer, i32)")
                e("        channel.release %rc_od : read<tile<1xi32>>")
                e(f"        %wd_c, %wd_cv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wd_c : write<tile<1xi32>>")
                e(f"        channel.publish %cw1 : write<{tc}>")
            else:
                e(f"        %ws_c, %ws_cv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %ws_c : write<tile<1xi32>>")
                e(f"        %rd_c, %rd_cv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rd_c : read<tile<1xi32>>")
            e("        scf.yield %a_k : index")
            e("      }")
            e("      scf.yield %a_ng : index")
            e("    }")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("nc16_4k_mxfp4_w2_m3840_n1536_k4096",
         generate_mxfp4_wstat_sparse_w2(3840, 1536, 4096, 3, 512, "nc16_4k_mxfp4_w2_m3840_n1536_k4096")),
        ("nc16_4k_mxfp4_w2_m30720_n1536_k4096",
         generate_mxfp4_wstat_sparse_w2(30720, 1536, 4096, 3, 512, "nc16_4k_mxfp4_w2_m30720_n1536_k4096")),
        ("nc16_4k_mxfp4_astat_m4096_n3072_k4096",
         generate_mxfp4_astat_fulln_sparse_w2(4096, 3072, 4096, 512, 2, 512, 2, "nc16_4k_mxfp4_astat_m4096_n3072_k4096")),
        ("nc16_4k_mxfp4_astat_m30720_n3072_k4096",
         generate_mxfp4_astat_fulln_sparse_w2(30720, 3072, 4096, 512, 2, 512, 2, "nc16_4k_mxfp4_astat_m30720_n3072_k4096")),
    ]
    for name, src in specs:
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
