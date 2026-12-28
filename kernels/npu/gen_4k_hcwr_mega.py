#!/usr/bin/env python3
"""Strike 6 Megakernel A: BFP16EBS8-Compact Wide-N Fused Dense wo + HC-Write + HC-Read-RMSNorm.

Upgrades Strike 5 Wide-N HCWR (`gen_4k_hcwr_pair.py`) with a BFP16EBS8-packed 3-stream
residual `S` (`1,728 B/chunk` vs `3,072 B/chunk` BF16 = -43.75% `S` DRAM!):
  - Hardware 1-cycle dequantize+scale of `S_old[s]` via `mmul.bfp16ebs8.m8n8k8 %s_mxs, %diag_ret_mxs`
  - Fused `+ ww[s] * C` via `mma.bf16bf16.m8n8k1`
  - Direct hardware `vst.push.bfp16ebs8.from.fp32` store for BOTH `S_new[0..2]` AND `mix_gamma`
    (ZERO BF16 `S_new` SRAM bounce, ZERO `mg_bf` SRAM bounce, 0 hazards!)
  - Cuts Phase A2 (40L `wo` + HCWR @ B=32768) DRAM from `59.2 GB` (`793 ms`) to `38.0 GB` (`509 ms`)!
  - Shared BFP16EBS8-S epilogue helpers also power Megakernel B (`gen_4k_w2_hcwr_mega.py`)
    in both single-read (WR, 4L MLP) and dual-read (W2R, 28L MoE) modes.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_4k_dense_sparse as gd
import gen_4k_hcwr_pair as ghcwr

MEGA_M_BLK = 4
K_BLK = 128
A_STRIP_BYTES = (K_BLK // 8) * 144              # 2,304 B
MEGA_A_PKT_BYTES = MEGA_M_BLK * A_STRIP_BYTES   # 9,216 B
MEGA_B_REC_BYTES = 2 * A_STRIP_BYTES            # 4,608 B (spr=2)
MEGA_S_REC_BYTES = 3 * 8 * 72                   # 1,728 B (3 streams x 8 blocks x 8 rows x 9 B BFP16EBS8)
MEGA_OUT_WR_BYTES = 1728 + 576 + 64             # 2,368 B (S_new[1728] + mg[576] + ss_1mblk[64])
MEGA_OUT_W2R_BYTES = 1728 + 576 + 576 + 128     # 3,008 B (S_new[1728] + mg_a[576] + mg_b[576] + ss_ab_1mblk[128])


def _pack_diag_ret_bfp8(ret_val: float) -> np.ndarray:
    """Pack `ret_val * I_8` as one [8_col, 8_k] BFP16EBS8 block (72 bytes, exact 7-bit mantissa!)."""
    mat = np.eye(8, dtype=np.float32) * np.float32(ret_val)
    # B operand of mmul.bfp16ebs8.m8n8k8 is column-major [8_c, 8_k] (symmetric for diagonal I_8).
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(mat)).ravel()


def pack_mega_sin_and_hdr(
    S_old: np.ndarray,           # [M, 3, N] f32
    write_logit: np.ndarray,     # [3] f32
    ret_logit: np.ndarray,       # [3] f32
    read_logit: np.ndarray,      # [3] f32
    norm_w: np.ndarray,          # [N] f32
    read_logit_b: np.ndarray | None = None,
    norm_w_b: np.ndarray | None = None,
    m_blk: int = MEGA_M_BLK,
) -> np.ndarray:
    """Pack BFP16EBS8 S_old + 3-pkt header -> [8_col, 6 + n_mo*ep_chunks*4, 1728] uint8.

    Supports both WR (N in {512, 768, 1024, 1536}) and dual-read W2R (N=768, norm_w_b != None).
    Each S_old chunk is [3_stream, 8_blk, 8_row, 9_B] = 1,728 B (3 x 576 B 64B-aligned streams).
    """
    M, S, N = S_old.shape
    dual = read_logit_b is not None
    assert S == 3 and N in (512, 768, 1024, 1536)
    if dual:
        assert N == 768 and norm_w_b is not None
    n_strips = N // 128
    n_blks = m_blk * n_strips * 4
    ep_chunks = n_blks // 8
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_mo = M // M_tile

    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    ww = (2.0 * sig(write_logit)).astype(np.float32)
    ret = (1.0 - 0.1 * sig(-ret_logit)).astype(np.float32)
    ra_a = sig(read_logit).astype(np.float32)
    ra_b = sig(read_logit_b).astype(np.float32) if dual else np.zeros(3, dtype=np.float32)

    # S_old [n_mo, 2_pair, 2_eo, m_blk, 2_rh, 8_r, 3_stream, 8_col, n_strips, 2_ch, 8_c]
    # -> [8_col, n_mo, 2_eo, 2_pair, ep_chunks, 3_stream, 8_blk, 8_r, 8_c]
    s_f32 = np.ascontiguousarray(S_old, dtype=np.float32).reshape(
        n_mo, 2, 2, m_blk, 2, 8, 3, 8, n_strips, 2, 8
    )
    s_ord = s_f32.transpose(7, 0, 2, 1, 3, 8, 4, 9, 6, 5, 10)
    s_chk = s_ord.reshape(8, n_mo, 2, 2, ep_chunks, 8, 3, 8, 8)
    # Put 3_stream before 8_blk so each stream is 576 B contiguous!
    s_str = np.ascontiguousarray(s_chk.transpose(0, 1, 4, 2, 3, 6, 5, 7, 8))
    s_q = gb.quant_bfp16_ebs8_vec(s_str).reshape(8, n_mo * ep_chunks * 4, MEGA_S_REC_BYTES)

    # Pack scalars into sc_u16[64] (128 B), duplicating each bf16 into a 32-bit pair [x, x] for vbcst.32!
    #   bytes  0..23: ww_hi/lo[0..2]   (stride 8 B per stream: +0=hi, +4=lo)
    #   bytes 24..47: ra_a_hi/lo[0..2] (+24=hi, +28=lo)
    #   bytes 48..71: ra_b_hi/lo[0..2] (+48=hi, +52=lo)
    sc_u16 = np.zeros(64, dtype=np.uint16)
    vals = [
        ww[0], ww[1], ww[2],
        ra_a[0], ra_a[1], ra_a[2],
        ra_b[0], ra_b[1], ra_b[2],
    ]
    for i, v in enumerate(vals):
        hi, lo = ghcwr._split_f32_bf16_pair(float(v))
        sc_u16[4 * i] = hi
        sc_u16[4 * i + 1] = hi
        sc_u16[4 * i + 2] = lo
        sc_u16[4 * i + 3] = lo

    diag_ret = [_pack_diag_ret_bfp8(float(ret[s])) for s in range(3)]
    nw_a8 = ghcwr.f32_to_bf16_u16(norm_w).reshape(8, n_strips, 2, 8)
    nw_b8 = ghcwr.f32_to_bf16_u16(norm_w_b).reshape(8, n_strips, 2, 8) if dual else None

    col_pkts = np.zeros((8, 6 + n_mo * ep_chunks * 4, MEGA_S_REC_BYTES), dtype=np.uint8)
    for col in range(8):
        g_a = np.ascontiguousarray(np.broadcast_to(nw_a8[col, :, :, None, :], (n_strips, 2, 8, 8))).view(np.uint8).ravel()
        if dual:
            g_b = np.ascontiguousarray(np.broadcast_to(nw_b8[col, :, :, None, :], (n_strips, 2, 8, 8))).view(np.uint8).ravel()
            g_full = np.concatenate([g_a, g_b])  # 3,072 B
        else:
            g_full = np.zeros(3072, dtype=np.uint8)
            g_full[: len(g_a)] = g_a

        # 3 header packets per pair (each 1,728 B, all subfields 64-byte aligned!):
        #   h0: g_full[0..1536)    + diag_ret[0] at [1536..1608)
        #   h1: g_full[1536..3072) + diag_ret[1] at [1536..1608)
        #   h2: diag_ret[2] at [0..72) + sc_u16 at [128..256)
        h0 = np.zeros(MEGA_S_REC_BYTES, dtype=np.uint8)
        h1 = np.zeros(MEGA_S_REC_BYTES, dtype=np.uint8)
        h2 = np.zeros(MEGA_S_REC_BYTES, dtype=np.uint8)
        h0[0:1536] = g_full[0:1536]
        h0[1536:1608] = diag_ret[0]
        h1[0:1536] = g_full[1536:3072]
        h1[1536:1608] = diag_ret[1]
        h2[0:72] = diag_ret[2]
        h2[128:256] = sc_u16.view(np.uint8)
        col_pkts[col, 0] = h0
        col_pkts[col, 1] = h0
        col_pkts[col, 2] = h1
        col_pkts[col, 3] = h1
        col_pkts[col, 4] = h2
        col_pkts[col, 5] = h2
        col_pkts[col, 6:] = s_q[col]
    return np.ascontiguousarray(col_pkts).ravel()


def _dequant_bfp8(raw_u8: np.ndarray) -> np.ndarray:
    b = raw_u8.reshape(*raw_u8.shape[:-1], -1, 9)
    exp = b[..., 0].astype(np.int32)
    mant = b[..., 1:].view(np.int8).astype(np.float32)
    return np.where(exp[..., None] == 0, 0.0, mant * np.ldexp(np.ones_like(mant), exp[..., None] - 133))


def unpack_mega_hcwr_out(
    raw_u8: np.ndarray, M: int, N: int, dual: bool = False, m_blk: int = MEGA_M_BLK
) -> tuple[np.ndarray, ...]:
    """Unpack 16-S2MM BFP16EBS8-S pair output.

    If dual=False: returns (S_new [M, 3, N], mix_gamma [M, N], partial_ss [M]).
    If dual=True:  returns (S_new [M, 3, N], mg_a [M, N], mg_b [M, N], pss_a [M], pss_b [M]).
    """
    n_strips = N // 128
    ep_chunks = (m_blk * n_strips * 4) // 8
    M_tile = 4 * m_blk * 16
    n_mo = M // M_tile
    pkt_b = MEGA_OUT_W2R_BYTES if dual else MEGA_OUT_WR_BYTES

    arr = raw_u8.reshape(8, 2, n_mo, ep_chunks, 2, pkt_b)
    # S_new: [8, 2, n_mo, ep_chunks, 2, 3_stream, 8_blk, 8_r, 9_B]
    s_raw = arr[..., :1728].reshape(8, 2, n_mo, ep_chunks, 2, 3, 8, 8, 9)
    s_dq = _dequant_bfp8(s_raw).reshape(8, 2, n_mo, ep_chunks, 2, 3, 8, 8, 8)
    s_blks = s_dq.transpose(0, 1, 2, 4, 3, 6, 5, 7, 8).reshape(
        8, 2, n_mo, 2, m_blk, n_strips, 2, 2, 3, 8, 8
    )
    S_new = np.ascontiguousarray(s_blks.transpose(2, 1, 3, 4, 6, 9, 8, 0, 5, 7, 10).reshape(M, 3, N))

    def _unp_mg(off: int) -> np.ndarray:
        b8 = arr[..., off : off + 576].reshape(8, 2, n_mo, ep_chunks, 2, 8, 8, 9)
        dq = _dequant_bfp8(b8).reshape(8, 2, n_mo, ep_chunks, 2, 8, 8, 8)
        dq_b = dq.transpose(0, 1, 2, 4, 3, 5, 6, 7).reshape(
            8, 2, n_mo, 2, m_blk, n_strips, 2, 2, 8, 8
        )
        return np.ascontiguousarray(dq_b.transpose(2, 1, 3, 4, 6, 8, 0, 5, 7, 9).reshape(M, N))

    mg_a = _unp_mg(1728)
    cpm = n_strips // 2  # chunks per m_blk (each m_blk emits 16 FP32 ss on its last chunk!)
    mblk_last_chks = [m * cpm + (cpm - 1) for m in range(m_blk)]
    if not dual:
        # [8, 2, n_mo, m_blk, 2, 16] -> sum over 8 cols -> [n_mo, 2_pair, 2_eo, m_blk, 16] -> [M]
        ss_m = arr[:, :, :, mblk_last_chks, :, 2304:2368].copy().view(np.float32).reshape(8, 2, n_mo, m_blk, 2, 16)
        pss = np.ascontiguousarray(ss_m.sum(axis=0).transpose(1, 0, 3, 2, 4).reshape(M))
        return S_new, mg_a, pss

    mg_b = _unp_mg(2304)
    ssa = arr[:, :, :, mblk_last_chks, :, 2880:2944].copy().view(np.float32).reshape(8, 2, n_mo, m_blk, 2, 16)
    ssb = arr[:, :, :, mblk_last_chks, :, 2944:3008].copy().view(np.float32).reshape(8, 2, n_mo, m_blk, 2, 16)
    pss_a = np.ascontiguousarray(ssa.sum(axis=0).transpose(1, 0, 3, 2, 4).reshape(M))
    pss_b = np.ascontiguousarray(ssb.sum(axis=0).transpose(1, 0, 3, 2, 4).reshape(M))
    return S_new, mg_a, mg_b, pss_a, pss_b


def emit_mega_bfp8s_epilogue_ops(
    L: list[str],
    core_sym: str,
    n_strips: int,
    dual_read: bool = False,
    transpose_c: bool = False,
) -> None:
    """Zero-spill, zero-hazard BFP16EBS8-S HCWR / HCW2R epilogue microkernels (M_BLK=4!).

    hdr_buf layout (3,584 B, allocated ONLY on od and shared read-only with ev!):
      [   0..3072): gamma_a[0..23] (WR) or gamma_a[0..11] + gamma_b[0..11] (W2R)
      [3072..3200): sc_pair (128 B: ww_hi/lo[0..2], ra_a_hi/lo[0..2], ra_b_hi/lo[0..2])
      [3200..3584): diag_ret_bfp8[0..2] (3 x 128 B slots, 64B aligned: 3200, 3328, 3456)

    aux_buf layout (per-core, 1,536 B WR / 3,072 B W2R — 1 m_blk rolling sq_acc!):
      [   0.. 512): sq_acc_a[2, 64] FP32 (512 B)
      [ 512..1536): mix_a[8, 64] BF16 (1,024 B)
      (if dual_read):
      [1536..2048): sq_acc_b[2, 64] FP32 (512 B)
      [2048..3072): mix_b[8, 64] BF16 (1,024 B)
    """
    e = L.append
    cpm = n_strips // 2  # chunks per m_blk (2 for N=512, 3 for N=768, 4 for N=1024, 6 for N=1536)
    out_pkt_bytes = MEGA_OUT_W2R_BYTES if dual_read else MEGA_OUT_WR_BYTES

    # 1. Fast 64 B/cycle pair egress copy (split vlda+vldb)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcw_copy_out("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    n_quad = out_pkt_bytes // 256
    tail_64 = (out_pkt_bytes % 256) // 64
    e("  %m256 = mova.modifier 256")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mova.i32 {n_quad}")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(4):
        ld_op = "vlda.512.bf16x32" if (i & 1) == 0 else "vldb.512.bf16x32"
        e(f"  %v{i} = {ld_op} %sp, {i * 64}")
    for i in range(4):
        e(f"  vst.512.bf16x32 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    for i in range(tail_64):
        ld_op = "vlda.512.bf16x32" if (i & 1) == 0 else "vldb.512.bf16x32"
        e(f"  %tv{i} = {ld_op} %spn, {i * 64}")
    for i in range(tail_64):
        e(f"  vst.512.bf16x32 %tv{i}, %dpn, {i * 64}")
    e("  return")
    e("}")
    e("")

    # 2. One-stream BFP16EBS8 S_old[s] -> S_new[s] (8 blocks, 576 B) + accumulate into mix_a (and mix_b)!
    #    Uses mmul.bfp16ebs8.m8n8k8 (1-cycle BFP8 dequant+scale!) + mma.bf16bf16 + vst.push.bfp16ebs8!
    for is_first in (True, False):
        fn_nm = "hcwr_mega_stream_first" if is_first else "hcwr_mega_stream_acc"
        e(
            f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_nm}("
            "%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>, "
            "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
            "%out_base: reg<aie2p.ep>, %so_off: reg<aie2p.er>, "
            "%hdr_base: reg<aie2p.ep>, %aux_base: reg<aie2p.ep>, "
            "%ret_off: reg<aie2p.er>, %sc_s_off: reg<aie2p.er>) asm {"
        )
        e("  set.rounding 12")
        e("  %cm = mov.modifier %c_off")
        e("  %sm = mov.modifier %s_off")
        e("  %som = mov.modifier %so_off")
        e("  %retm = mov.modifier %ret_off")
        e("  %scm = mov.modifier %sc_s_off")
        e("  %cp0 = padda.modifier %c_base, %cm")
        e("  %sp0 = padda.modifier %s_base, %sm")
        e("  %sop0 = padda.modifier %out_base, %som")
        e("  %hb0 = copy %hdr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %retp = padda.modifier %hb0, %retm")
        e("  %scp = padda.modifier %hdr_base, %scm")
        e("  %rmxa = mov.i32 512")
        e("  %mmxa = mov.modifier %rmxa")
        e("  %mxap0 = padda.modifier %aux_base, %mmxa")
        if dual_read:
            e("  %rmxb = mov.i32 1536")
            e("  %mmxb = mov.modifier %rmxb")
            e("  %mxap_c = copy %mxap0 : reg<aie2p.ep> -> reg<aie2p.ep>")
            e("  %mxbp0 = padda.modifier %mxap_c, %mmxb")
        e("  %ctrl780 = mova.i32 780")
        e("  %ctrl60 = mova.i32 60")
        if transpose_c:
            e("  %m52 = mova.i32 52")
            e("  %m53 = mova.i32 53")
        # Load diag_ret[s] (72 B BFP16EBS8) into %dret_mxs
        e("  %rp_i = mov.load-fifo.pointer %retp")
        e("  %rpos_i = mova.fifo.position 0")
        e("  %rp0, %rf0, %rpos0 = vldb.fill.512.empty %rp_i, %rpos_i")
        e("  %dret_mxs, %rp1, %rf1, %rpos1 = vldb.pop.bfp16ebs8.buffered64 %rp0, %rf0, %rpos0")
        # Load scalar bf16 pairs (only 4-6 scalar regs live, ZERO vec512 pressure!)
        e("  %wwh_r = lda %scp, 0")
        e("  %wwl_r = lda %scp, 4")
        e("  %rah_r = lda %scp, 24")
        e("  %ral_r = lda %scp, 28")
        if dual_read:
            e("  %m48 = mova.modifier 48")
            e("  %scp_b = padda.modifier %scp, %m48")
            e("  %rbh_r = lda %scp_b, 0")
            e("  %rbl_r = lda %scp_b, 4")

        # Open S_old load FIFO (576 B = 8 x 72 B) and S_new store FIFO (576 B)
        e("  %sp_i = mov.load-fifo.pointer %sp0")
        e("  %spos_i = mova.fifo.position 0")
        e("  %sp_f0, %sf_f0, %spos_f0 = vlda.fill.512.empty %sp_i, %spos_i")
        e("  %pst0 = mov.store-fifo.pointer %sop0")
        e("  %ppos0 = mova.fifo.store.position 0")

        # 2-iteration loop x 4 blocks = 8 blocks (prevents scheduler hoisting -> minimal spills & small code!)
        e("  %m512 = mova.modifier 512")
        e("  %one = mova.i32 1")
        e("  %cnt2 = mova.i32 2")
        if dual_read:
            e("  low.br ^hloop(%cp0: reg<aie2p.ep>, %mxap0: reg<aie2p.ep>, %mxbp0: reg<aie2p.ep>, %sp_f0: reg<aie2p.ep>, %sf_f0: reg<aie2p.ef>, %spos_f0: reg<aie2p.es>, %pst0: reg<aie2p.ep>, %ppos0: reg<aie2p.es>, %cnt2: reg<aie2p.er>)")
            e("^hloop(%cp: reg<aie2p.ep>, %mxap: reg<aie2p.ep>, %mxbp: reg<aie2p.ep>, %sp_c: reg<aie2p.ep>, %sf_c: reg<aie2p.ef>, %spos_c: reg<aie2p.es>, %pp_c: reg<aie2p.ep>, %ppos_c: reg<aie2p.es>, %rem: reg<aie2p.er>):")
        else:
            e("  low.br ^hloop(%cp0: reg<aie2p.ep>, %mxap0: reg<aie2p.ep>, %sp_f0: reg<aie2p.ep>, %sf_f0: reg<aie2p.ef>, %spos_f0: reg<aie2p.es>, %pst0: reg<aie2p.ep>, %ppos0: reg<aie2p.es>, %cnt2: reg<aie2p.er>)")
            e("^hloop(%cp: reg<aie2p.ep>, %mxap: reg<aie2p.ep>, %sp_c: reg<aie2p.ep>, %sf_c: reg<aie2p.ef>, %spos_c: reg<aie2p.es>, %pp_c: reg<aie2p.ep>, %ppos_c: reg<aie2p.es>, %rem: reg<aie2p.er>):")
        # Wait: store FIFO register %pf cannot be uninitialized at loop entry; instead keep straight-line
        # with an explicit 2-half block barrier via low.br ^half2 (0 reg-class issues, 0 hoisting across halves)!
        L[-2:] = []
        cap, caf, capos = "%sp_f0", "%sf_f0", "%spos_f0"
        s_pos = 64
        fp, pp, posp = None, "%pst0", "%ppos0"

        for b in range(8):
            if b > 0:
                e(f"  low.br ^blk_{b}")
                e(f"^blk_{b}:")
            if b == 4:
                e("  %cp1 = padda.modifier %cp0, %m512")
                e("  %mxap1 = padda.modifier %mxap0, %m512")
                if dual_read:
                    e("  %mxbp1 = padda.modifier %mxbp0, %m512")
            cp_use = "%cp0" if b < 4 else "%cp1"
            mxa_use = "%mxap0" if b < 4 else "%mxap1"
            mxb_use = "%mxbp0" if b < 4 else "%mxbp1"
            boff = (b % 4) * 128

            # Pop S_old[s, b] (72 B) from vlda FIFO
            if s_pos < 8:
                e(f"  %sfp_{b}, %sff_{b}, %sfpos_{b} = vlda.fill.512 {cap}, {caf}, {capos}")
                cap, caf, capos = f"%sfp_{b}", f"%sff_{b}", f"%sfpos_{b}"
                s_pos += 64
            pop_op = "vlda.pop.bfp16ebs8.buffered64" if b == 0 else "vlda.pop.bfp16ebs8"
            e(f"  %smx_{b}, %sp_{b}, %sf_{b}, %spos_{b} = {pop_op} {cap}, {caf}, {capos}")
            cap, caf, capos = f"%sp_{b}", f"%sf_{b}", f"%spos_{b}"
            s_pos = s_pos + 64 - 72

            # Load C[b] (BF16x64), optionally 8x8 transpose via vshuffle 52/53.
            # Note: sparse W2 stores each 16x16 tile in [nh, mh] order (blocks 0, 2, 1, 3 vs [mh, nh]),
            # so swap b%4 == 1 <-> 2 ONLY for C load when transpose_c=True (keep mix_a/b in linear boff!).
            boff = (b % 4) * 128
            c_boff = ((0, 2, 1, 3)[b % 4] if transpose_c else (b % 4)) * 128
            e(f"  %cvl_{b} = vlda.512.bf16x32 {cp_use}, {c_boff}")
            e(f"  %cvh_{b} = vldb.512.bf16x32 {cp_use}, {c_boff + 64}")
            if transpose_c:
                e(f"  %ctl_{b} = vshuffle %cvl_{b}, %cvh_{b}, %m52")
                e(f"  %cth_{b} = vshuffle %cvl_{b}, %cvh_{b}, %m53")
                e(f"  %cv_{b} = concat(%ctl_{b}, %cth_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            else:
                e(f"  %cv_{b} = concat(%cvl_{b}, %cvh_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")

            # S_new = ret[s] * S_old[s] + ww[s] * C (FP32)
            e(f"  %ac0_{b} = mmul.bfp16ebs8.m8n8k8 %smx_{b}, %dret_mxs, %ctrl780")
            e(f"  %wwh2_{b} = vbcst.32 %wwh_r")
            e(f"  %wwh4_{b} = concat(%wwh2_{b}, %wwh2_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %ac1_{b} = mma.bf16bf16.m8n8k1 %ac0_{b}, %cv_{b}, %wwh4_{b}, %ctrl60")
            e(f"  %wwl2_{b} = vbcst.32 %wwl_r")
            e(f"  %wwl4_{b} = concat(%wwl2_{b}, %wwl2_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %ac2_{b} = mma.bf16bf16.m8n8k1 %ac1_{b}, %cv_{b}, %wwl4_{b}, %ctrl60")

            # Direct hardware BFP16EBS8 store of S_new[s, b] straight to out_buf!
            if b == 0:
                e(f"  %pf_{b}, %pp_{b}, %ppos_{b} = vst.push.bfp16ebs8.from.fp32.empty %ac2_{b}, {pp}, {posp}")
            else:
                e(f"  %pf_{b}, %pp_{b}, %ppos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac2_{b}, {pp}, {posp}")
            fp, pp, posp = f"%pf_{b}", f"%pp_{b}", f"%ppos_{b}"

            # Convert S_new -> BF16 and accumulate into mix_a (and mix_b)
            e(f"  %nlo_{b} = slice %ac2_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %nhi_{b} = slice %ac2_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %nbl_{b} = vconv.bf16.fp32 %nlo_{b}")
            e(f"  %nbh_{b} = vconv.bf16.fp32 %nhi_{b}")
            e(f"  %nsv_{b} = concat(%nbl_{b}, %nbh_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")

            e(f"  %rah2_{b} = vbcst.32 %rah_r")
            e(f"  %rah4_{b} = concat(%rah2_{b}, %rah2_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            if is_first:
                e(f"  %ma0_{b} = mmul.bf16bf16.m8n8k1 %nsv_{b}, %rah4_{b}, %ctrl60")
            else:
                e(f"  %mal_{b} = vlda.512.bf16x32 {mxa_use}, {boff}")
                e(f"  %mah_{b} = vldb.512.bf16x32 {mxa_use}, {boff + 64}")
                e(f"  %mafl_{b} = vconv.fp32.bf16 %mal_{b}")
                e(f"  %mafh_{b} = vconv.fp32.bf16 %mah_{b}")
                e(f"  %mai_{b} = concat(%mafl_{b}, %mafh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
                e(f"  %ma0_{b} = mma.bf16bf16.m8n8k1 %mai_{b}, %nsv_{b}, %rah4_{b}, %ctrl60")
            e(f"  %ral2_{b} = vbcst.32 %ral_r")
            e(f"  %ral4_{b} = concat(%ral2_{b}, %ral2_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %ma1_{b} = mma.bf16bf16.m8n8k1 %ma0_{b}, %nsv_{b}, %ral4_{b}, %ctrl60")
            e(f"  %malo_{b} = slice %ma1_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %mahi_{b} = slice %ma1_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %mabl_{b} = vconv.bf16.fp32 %malo_{b}")
            e(f"  %mabh_{b} = vconv.bf16.fp32 %mahi_{b}")
            e(f"  vst.512.bf16x32 %mabl_{b}, {mxa_use}, {boff}")
            e(f"  vst.512.bf16x32 %mabh_{b}, {mxa_use}, {boff + 64}")

            if dual_read:
                e(f"  %rbh2_{b} = vbcst.32 %rbh_r")
                e(f"  %rbh4_{b} = concat(%rbh2_{b}, %rbh2_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
                if is_first:
                    e(f"  %mb0_{b} = mmul.bf16bf16.m8n8k1 %nsv_{b}, %rbh4_{b}, %ctrl60")
                else:
                    e(f"  %mbl_{b} = vlda.512.bf16x32 {mxb_use}, {boff}")
                    e(f"  %mbh_{b} = vldb.512.bf16x32 {mxb_use}, {boff + 64}")
                    e(f"  %mbfl_{b} = vconv.fp32.bf16 %mbl_{b}")
                    e(f"  %mbfh_{b} = vconv.fp32.bf16 %mbh_{b}")
                    e(f"  %mbi_{b} = concat(%mbfl_{b}, %mbfh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
                    e(f"  %mb0_{b} = mma.bf16bf16.m8n8k1 %mbi_{b}, %nsv_{b}, %rbh4_{b}, %ctrl60")
                e(f"  %rbl2_{b} = vbcst.32 %rbl_r")
                e(f"  %rbl4_{b} = concat(%rbl2_{b}, %rbl2_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
                e(f"  %mb1_{b} = mma.bf16bf16.m8n8k1 %mb0_{b}, %nsv_{b}, %rbl4_{b}, %ctrl60")
                e(f"  %mblo_{b} = slice %mb1_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
                e(f"  %mbhi_{b} = slice %mb1_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
                e(f"  %mbbl_{b} = vconv.bf16.fp32 %mblo_{b}")
                e(f"  %mbbh_{b} = vconv.bf16.fp32 %mbhi_{b}")
                e(f"  vst.512.bf16x32 %mbbl_{b}, {mxb_use}, {boff}")
                e(f"  vst.512.bf16x32 %mbbh_{b}, {mxb_use}, {boff + 64}")

        e(f"  %ff, %ppf, %pposf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

    # 3. Direct mix[8] -> sq_acc += mix^2 & mix * gamma -> vst.push.bfp16ebs8.from.fp32 (576 B)!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcwr_mega_mix_gam_pack8("
        "%hdr_base: reg<aie2p.ep>, %gam0_off: reg<aie2p.er>, %gam1_off: reg<aie2p.er>, "
        "%aux_base: reg<aie2p.ep>, %mix_off: reg<aie2p.er>, %sq_off: reg<aie2p.er>, "
        "%out_base: reg<aie2p.ep>, %mg_dst_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %g0m = mov.modifier %gam0_off")
    e("  %g1m = mov.modifier %gam1_off")
    e("  %mxm = mov.modifier %mix_off")
    e("  %sqm = mov.modifier %sq_off")
    e("  %dm = mov.modifier %mg_dst_off")
    e("  %h0 = copy %hdr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %gp0 = padda.modifier %h0, %g0m")
    e("  %gp1 = padda.modifier %hdr_base, %g1m")
    e("  %a0 = copy %aux_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mxp0 = padda.modifier %a0, %mxm")
    e("  %sqp0 = padda.modifier %aux_base, %sqm")
    e("  %dst = padda.modifier %out_base, %dm")
    e("  %m512 = mova.modifier 512")
    e("  %ctrl60 = mova.i32 60")
    e("  %pst0 = mov.store-fifo.pointer %dst")
    e("  %ppos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%ppos0"

    for q in range(2):
        if q == 1:
            e("  low.br ^mg_q1")
            e("^mg_q1:")
            e("  %mxp1 = padda.modifier %mxp0, %m512")
        mxp = "%mxp0" if q == 0 else "%mxp1"
        gp = "%gp0" if q == 0 else "%gp1"
        sqp = "%sqp0"
        for rh in range(2):
            rt = f"q{q}_r{rh}"
            for k in range(4):
                e(f"  %sqi_{rt}_{k} = vlda.acc {sqp}, {rh * 256 + k * 64}")
            e(f"  %sqa_{rt}_0 = concat(%sqi_{rt}_0, %sqi_{rt}_1, %sqi_{rt}_2, %sqi_{rt}_3) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
            sq_cur = f"%sqa_{rt}_0"
            for ch in range(2):
                b = q * 4 + rh * 2 + ch
                boff = (rh * 2 + ch) * 128
                e(f"  %ml_{b} = vlda.512.bf16x32 {mxp}, {boff}")
                e(f"  %mh_{b} = vldb.512.bf16x32 {mxp}, {boff + 64}")
                e(f"  %mv_{b} = concat(%ml_{b}, %mh_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
                e(f"  %sqn_{b} = mma.bf16bf16.m8n8k1 {sq_cur}, %mv_{b}, %mv_{b}, %ctrl60")
                sq_cur = f"%sqn_{b}"
                e(f"  %gl_{b} = vlda.512.bf16x32 {gp}, {ch * 128}")
                e(f"  %gh_{b} = vldb.512.bf16x32 {gp}, {ch * 128 + 64}")
                e(f"  %gv_{b} = concat(%gl_{b}, %gh_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
                e(f"  %mgf_{b} = mmul.bf16bf16.m8n8k1 %mv_{b}, %gv_{b}, %ctrl60")
                if b == 0:
                    e(f"  %pf_{b}, %pp_{b}, %ppos_{b} = vst.push.bfp16ebs8.from.fp32.empty %mgf_{b}, {pp}, {posp}")
                else:
                    e(f"  %pf_{b}, %pp_{b}, %ppos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %mgf_{b}, {pp}, {posp}")
                fp, pp, posp = f"%pf_{b}", f"%pp_{b}", f"%ppos_{b}"
            for k in range(4):
                e(f"  %sqo_{rt}_{k} = slice {sq_cur}[{k}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  vst.acc %sqo_{rt}_{k}, {sqp}, {rh * 256 + k * 64}")
    e(f"  %ff, %ppf, %pposf = vst.flush.512 {fp}, {pp}, {posp}")
    e("  return")
    e("}")
    e("")

    # 4. Batched 2-tg FP32 rowsum -> 64 B vst.512 (exact reuse of Strike 5 zero-spill rowsum!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcwr_rowsum_sq_low("
        "%aux_base: reg<aie2p.ep>, %sq_off: reg<aie2p.er>, "
        "%out_base: reg<aie2p.ep>, %ss_off: reg<aie2p.er>) asm {"
    )
    e("  %sqm = mov.modifier %sq_off")
    e("  %ssm = mov.modifier %ss_off")
    e("  %sqp0 = padda.modifier %aux_base, %sqm")
    e("  %ssp0 = padda.modifier %out_base, %ssm")
    e("  %m60 = mova.i32 60")
    e("  %m8 = mova.i32 8")
    e("  %m9 = mova.i32 9")
    e("  %m10 = mova.i32 10")
    e("  %m12 = mova.i32 12")
    e("  %m32 = mova.i32 32")
    e("  %m33 = mova.i32 33")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %one = mova.i32 1")
    e("  %cnt = mova.i32 1")
    e("  low.br ^rloop(%sqp0: reg<aie2p.ep>, %ssp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^rloop(%sqp: reg<aie2p.ep>, %ssp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for ti in range(2):
        for q in range(4):
            e(f"  %aq_{ti}_{q} = vlda.acc %sqp, {ti * 256 + q * 64}")
            e(f"  %pv_{ti}_{q} = vmov.accumulator512.to.vector512 %aq_{ti}_{q}")
    lo_a, hi_a = [], []
    for ti in range(2):
        for pair, (q0, q1) in enumerate([(0, 1), (2, 3)]):
            tag = f"{ti}_{pair}"
            e(f"  %rlo_{tag} = vshuffle %pv_{ti}_{q0}, %pv_{ti}_{q1}, %m32")
            e(f"  %rhi_{tag} = vshuffle %pv_{ti}_{q0}, %pv_{ti}_{q1}, %m33")
            e(f"  %alo_{tag} = vmov.vector512.to.accumulator512 %rlo_{tag}")
            e(f"  %ahi_{tag} = vmov.vector512.to.accumulator512 %rhi_{tag}")
            lo_a.append(f"%alo_{tag}"); hi_a.append(f"%ahi_{tag}")
    e(f"  %alo_all = concat({', '.join(lo_a)}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
    e(f"  %ahi_all = concat({', '.join(hi_a)}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
    e("  %rs0_all = vadd.f32x64 %alo_all, %ahi_all, %m60")
    cur_acc = "%rs0_all"
    for st in range(1, 3):
        ev_a, od_a = [], []
        for q in range(4):
            e(f"  %sq_{st}_{q} = slice {cur_acc}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  %sv_{st}_{q} = vmov.accumulator512.to.vector512 %sq_{st}_{q}")
            e(f"  %ev_{st}_{q} = vshuffle %sv_{st}_{q}, %sv_{st}_{q}, %m8")
            e(f"  %od_{st}_{q} = vshuffle %sv_{st}_{q}, %sv_{st}_{q}, %m9")
            e(f"  %ae_{st}_{q} = vmov.vector512.to.accumulator512 %ev_{st}_{q}")
            e(f"  %ao_{st}_{q} = vmov.vector512.to.accumulator512 %od_{st}_{q}")
            ev_a.append(f"%ae_{st}_{q}"); od_a.append(f"%ao_{st}_{q}")
        e(f"  %ae_all_{st} = concat({', '.join(ev_a)}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
        e(f"  %ao_all_{st} = concat({', '.join(od_a)}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
        e(f"  %rs{st}_all = vadd.f32x64 %ae_all_{st}, %ao_all_{st}, %m60")
        cur_acc = f"%rs{st}_all"
    for q in range(4):
        e(f"  %fq_{q} = slice {cur_acc}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        e(f"  %fv_{q} = vmov.accumulator512.to.vector512 %fq_{q}")
    e("  %rs_t0 = vshuffle %fv_0, %fv_1, %m12")
    e("  %rs_t1 = vshuffle %fv_2, %fv_3, %m12")
    e("  %rs_16 = vshuffle %rs_t0, %rs_t1, %m10")
    e("  vst.512.bf16x32 %rs_16, %ssp, 0")
    e("  %sqpn = padda.modifier %sqp, %m512")
    e("  %sspn = padda.modifier %ssp, %m64")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^rcont, ^rdone : reg<aie2p.er>")
    e("^rcont:")
    e("  low.br ^rloop(%sqpn: reg<aie2p.ep>, %sspn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^rdone:")
    e("  return")
    e("}")
    e("")

    # 5. Inline chunk wrapper (1 m_blk rolling sq_acc -> emits 64B ss on every sub-chunk == cpm - 1!)
    e(
        "func.def inline @hcwr_mega_epilogue_chunk("
        "%c_buf: buffer, %c_base_off: i32, %s_buf: buffer, %s_slot_off_i: i32, %out_buf: buffer, %o_slot_off_i: i32, "
        "%hdr_buf: buffer, %aux_buf: buffer, %mb_idx: index, %sc_idx: index) {"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c128 = index.constant 128 : index")
    e(f"  %c_last_sc = index.constant {cpm - 1} : index")
    e("  %o0 = index.constant 0 : offset")
    if dual_read:
        e("  %o1536 = index.constant 1536 : offset")
    e("  %z_f16 = vector.splatf 0.0 : vector<16xf32>")
    e("  %is_first_sc = index.cmp eq, %sc_idx, %c0 : index")
    e("  scf.if %is_first_sc {")
    e("    %sqa_clr = buffer.view %aux_buf[%o0] : buffer -> view<128xf32>")
    if dual_read:
        e("    %sqb_clr = buffer.view %aux_buf[%o1536] : buffer -> view<128xf32>")
    e("    scf.for %zi = [%c0 to %c128 step %c16] {")
    e("      vector.store %z_f16, %sqa_clr[%zi] : vector<16xf32>, view<128xf32>")
    if dual_read:
        e("      vector.store %z_f16, %sqb_clr[%zi] : vector<16xf32>, view<128xf32>")
    e("    }")
    e("  }")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e(f"  %i_cpm = scalar.constant {cpm} : i32")
    e("  %i256 = scalar.constant 256 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i1152 = scalar.constant 1152 : i32")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i1728 = scalar.constant 1728 : i32")
    e("  %i_sc0 = scalar.constant 3072 : i32")
    e("  %i_sc1 = scalar.constant 3080 : i32")
    e("  %i_sc2 = scalar.constant 3088 : i32")
    e("  %i_ret0 = scalar.constant 3200 : i32")
    e("  %i_ret1 = scalar.constant 3328 : i32")
    e("  %i_ret2 = scalar.constant 3456 : i32")
    e("  %i_sqa = scalar.constant 0 : i32")
    e("  %i_mxa = scalar.constant 512 : i32")
    if dual_read:
        e("  %i_gb = scalar.constant 1536 : i32")
        e("  %i_sqb = scalar.constant 1536 : i32")
        e("  %i_mxb = scalar.constant 2048 : i32")
        e("  %i2304 = scalar.constant 2304 : i32")
        e("  %i2880 = scalar.constant 2880 : i32")
        e("  %i2944 = scalar.constant 2944 : i32")
    else:
        e("  %i2304 = scalar.constant 2304 : i32")

    e("  %mb_i = index.cast %mb_idx : index to i32")
    e("  %sc_i = index.cast %sc_idx : index to i32")
    e("  %chk_base = scalar.muli %mb_i, %i_cpm : i32")
    e("  %chk_i = scalar.addi %chk_base, %sc_i : i32")
    e("  %c_rel = scalar.muli %chk_i, %i1024 : i32")
    e("  %c_off = scalar.addi %c_base_off, %c_rel : i32")
    # Stream 0, 1, 2
    e("  low.invoke @hcwr_mega_stream_first(%c_buf, %c_off, %s_buf, %s_slot_off_i, %out_buf, %o_slot_off_i, %hdr_buf, %aux_buf, %i_ret0, %i_sc0) : (buffer, i32, buffer, i32, buffer, i32, buffer, buffer, i32, i32)")
    e("  %s_off1 = scalar.addi %s_slot_off_i, %i576 : i32")
    e("  %o_off1 = scalar.addi %o_slot_off_i, %i576 : i32")
    e("  low.invoke @hcwr_mega_stream_acc(%c_buf, %c_off, %s_buf, %s_off1, %out_buf, %o_off1, %hdr_buf, %aux_buf, %i_ret1, %i_sc1) : (buffer, i32, buffer, i32, buffer, i32, buffer, buffer, i32, i32)")
    e("  %s_off2 = scalar.addi %s_slot_off_i, %i1152 : i32")
    e("  %o_off2 = scalar.addi %o_slot_off_i, %i1152 : i32")
    e("  low.invoke @hcwr_mega_stream_acc(%c_buf, %c_off, %s_buf, %s_off2, %out_buf, %o_off2, %hdr_buf, %aux_buf, %i_ret2, %i_sc2) : (buffer, i32, buffer, i32, buffer, i32, buffer, buffer, i32, i32)")

    e("  %st_0 = scalar.muli %sc_i, %i2 : i32")
    e("  %st_1 = scalar.addi %st_0, %i1 : i32")
    e("  %ga_0 = scalar.muli %st_0, %i256 : i32")
    e("  %ga_1 = scalar.muli %st_1, %i256 : i32")
    e("  %mga_dst = scalar.addi %o_slot_off_i, %i1728 : i32")
    e("  low.invoke @hcwr_mega_mix_gam_pack8(%hdr_buf, %ga_0, %ga_1, %aux_buf, %i_mxa, %i_sqa, %out_buf, %mga_dst) : (buffer, i32, i32, buffer, i32, i32, buffer, i32)")

    if dual_read:
        e("  %gb_0 = scalar.addi %ga_0, %i_gb : i32")
        e("  %gb_1 = scalar.addi %ga_1, %i_gb : i32")
        e("  %mgb_dst = scalar.addi %o_slot_off_i, %i2304 : i32")
        e("  low.invoke @hcwr_mega_mix_gam_pack8(%hdr_buf, %gb_0, %gb_1, %aux_buf, %i_mxb, %i_sqb, %out_buf, %mgb_dst) : (buffer, i32, i32, buffer, i32, i32, buffer, i32)")

    e("  %is_last_sc = index.cmp eq, %sc_idx, %c_last_sc : index")
    e("  scf.if %is_last_sc {")
    if dual_read:
        e("    %ssa_dst = scalar.addi %o_slot_off_i, %i2880 : i32")
        e("    low.invoke @hcwr_rowsum_sq_low(%aux_buf, %i_sqa, %out_buf, %ssa_dst) : (buffer, i32, buffer, i32)")
        e("    %ssb_dst = scalar.addi %o_slot_off_i, %i2944 : i32")
        e("    low.invoke @hcwr_rowsum_sq_low(%aux_buf, %i_sqb, %out_buf, %ssb_dst) : (buffer, i32, buffer, i32)")
    else:
        e("    %ss_dst = scalar.addi %o_slot_off_i, %i2304 : i32")
        e("    low.invoke @hcwr_rowsum_sq_low(%aux_buf, %i_sqa, %out_buf, %ss_dst) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def pack_mega_dense_b_spr(W_nxk: np.ndarray, k_blk: int = 256, spr: int = 1) -> np.ndarray:
    """Pack W [N, K] for spr in {1, 2} BFP16EBS8-S HCWR Mega: [8_col, n_k, n_strips//spr, spr, ks, 2_nh, 8_n, 9]."""
    N, K = W_nxk.shape
    assert N in (512, 1024, 1536) and K % k_blk == 0
    n_strips, n_k, ks = N // 128, K // k_blk, k_blk // 8
    assert n_strips % spr == 0
    blks = W_nxk.reshape(8, n_strips // spr, spr, 2, 8, n_k, ks, 8).transpose(0, 5, 1, 2, 6, 3, 4, 7)
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(blks)).ravel()


def pack_mega_dense_b_spr1(W_nxk: np.ndarray, k_blk: int = 256) -> np.ndarray:
    return pack_mega_dense_b_spr(W_nxk, k_blk=k_blk, spr=1)


def generate_pair_dense_hcwr_mega(
    M: int = 5760,
    N: int = 1024,
    K: int = 1536,
    kernel_name: str = "nc16_4k_dense_hcwr_mega_m5760_n1024_k1536",
    m_blk: int = 3,
    k_blk: int = 256,
    spr: int = 1,
) -> str:
    """Strike 7 Megakernel A: Wide-N (spr=1 or spr=2) BFP16EBS8-S Fused HCWR (0 spills, 0 hazards!)."""
    assert N in (512, 1024, 1536) and K % k_blk == 0 and k_blk % 8 == 0 and spr in (1, 2)
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // k_blk
    k_steps = k_blk // 8
    n_strips = N // 128
    assert n_strips % spr == 0
    n_b_groups = n_strips // spr
    n_b_recs = n_k * n_b_groups
    assert n_b_recs <= 48, f"n_b_recs={n_b_recs} > 48"
    a_strip_b = k_steps * 144
    a_pkt_b = m_blk * a_strip_b
    b_rec_b = spr * a_strip_b
    c_bf16_bytes = m_blk * n_strips * 512
    cpm = n_strips // 2           # chunks per m_blk (2 for N=512, 4 for N=1024, 6 for N=1536)
    ep_chunks = m_blk * cpm

    a_i32 = a_pkt_b // 4
    b_i32 = b_rec_b // 4
    s_i32 = MEGA_S_REC_BYTES // 4
    o_i32 = MEGA_OUT_WR_BYTES // 4
    ta, tb, ts, to = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{s_i32}xi32>", f"tile<{o_i32}xi32>"
    total_a_iters = n_mo * n_k
    total_s_col = 6 + n_mo * ep_chunks * 4
    total_o_pair = n_mo * ep_chunks * 2
    aux_bytes = 1536
    hdr_bytes = 3584

    mt_b_bytes = n_b_recs * b_rec_b
    mt_s_cap = 4 if total_s_col <= 1024 else (6 if total_s_col <= 1536 else 8)
    assert total_s_col <= mt_s_cap * 256, f"total_s_col={total_s_col} > {mt_s_cap * 256}"
    mt_o_cap = 4 if total_o_pair <= 1024 else 6
    assert total_o_pair <= mt_o_cap * 256
    mt_tot = mt_b_bytes + 2 * a_pkt_b + mt_s_cap * MEGA_S_REC_BYTES + 2 * mt_o_cap * MEGA_OUT_WR_BYTES
    assert mt_tot <= 524288, f"Mega HCWR MemTile overflow: {mt_tot}"

    L: list[str] = []
    e = L.append
    e(f"// Strike 6 Megakernel A v3 (m_blk={m_blk}, k_blk={k_blk}, spr=1): BFP16EBS8-S Fused HCWR (M={M}, N={N}, K={K}, MT={mt_tot}B)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    c_row_stride = n_strips * 512
    gd._emit_unrolled_dense_uk(L, "tile", "v3_uk_mmul", k_steps, m_blk, a_strip_b, c_row_stride, is_mmul=True)
    gd._emit_unrolled_dense_uk(L, "tile", "v3_uk_acc", k_steps, m_blk, a_strip_b, c_row_stride, is_mmul=False)
    emit_mega_bfp8s_epilogue_ops(L, "tile", n_strips, dual_read=False, transpose_c=False)

    e(f"func.def inline @p_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {a_pkt_b} : offset")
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
    e(f"func.def inline @p_a_dist8(%src: channel<{ta}>, {dst8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    fo = ", ".join(f"%r{i}" for i in range(8))
    ft = ", ".join([f"read<{ta}>"] * 8)
    e(f"    {fo} = channel.fanout %r : read<{ta}> -> ({ft})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_b_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_recs} : index")
    e(f"  %step = index.constant {b_rec_b} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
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

    e(f"func.def inline @p_s_ing(%src: buffer, %base: offset, %dst: channel<{ts}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col} : index")
    e(f"  %step = index.constant {MEGA_S_REC_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{s_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{ts}> -> (write<{ts}>, view<{s_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{s_i32}xi32> to view<{s_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ts}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_bs_ing_seq(%bsrc: buffer, %bbase: offset, %bdst: channel<{tb}>, %ssrc: buffer, %sbase: offset, %sdst: channel<{ts}>) {{")
    e(f"  func.call @p_b_ing(%bsrc, %bbase, %bdst) : (buffer, offset, channel<{tb}>)")
    e(f"  func.call @p_s_ing(%ssrc, %sbase, %sdst) : (buffer, offset, channel<{ts}>)")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_b_bcast2_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @p_b_replay_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_mo} : index")
    for ri in range(n_b_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_b_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(n_b_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(n_b_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_b_recs):
        e(f"    %nx_{ri} = func.call @p_b_bcast2_keep(%h_{ri}, %d0, %d1) : (read<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    e(f"    scf.yield {', '.join(f'%nx_{ri}' for ri in range(n_b_recs))} : {ret_types}")
    e("  }")
    for ri in range(n_b_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_s_dist2(%src: channel<{ts}>, %d0: channel<{ts}>, %d1: channel<{ts}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col // 2} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    for p in range(2):
        e(f"    %r{p}, %sv{p} = channel.acquire %src : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
        e(f"    %w{p}, %dv{p} = channel.reserve %d{p} : channel<{ts}> -> (write<{ts}>, view<{s_i32}xi32>)")
        e(f"    channel.copy %r{p} -> %w{p} : read<{ts}>, write<{ts}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_egr(%src: channel<{to}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e(f"  %step = index.constant {MEGA_OUT_WR_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{o_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{o_i32}xi32> to view<{o_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%a_in: buffer, %b_in: buffer, %s_in: buffer, %out_g: buffer) {"
    )
    e("  %au, %bu, %su, %ou = buffer.assume.noalias %a_in, %b_in, %s_in, %out_g : buffer, buffer, buffer, buffer")
    e("  %ag, %bg, %sg, %og = buffer.assume.alignment %au, %bu, %su, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtb = index.constant {n_b_recs} : index")
    e(f"  %cap_mts = index.constant {mt_s_cap} : index")
    e(f"  %cap_mto = index.constant {mt_o_cap} : index")
    e(f"  %sz_a2 = index.constant {2 * a_pkt_b} : offset")
    e(f"  %sz_mtb = index.constant {mt_b_bytes} : offset")
    e(f"  %sz_b2 = index.constant {2 * b_rec_b} : offset")
    e(f"  %sz_mts = index.constant {mt_s_cap * MEGA_S_REC_BYTES} : offset")
    e(f"  %sz_s2 = index.constant {2 * MEGA_S_REC_BYTES} : offset")
    e(f"  %sz_c = index.constant {c_bf16_bytes} : offset")
    e(f"  %sz_o1 = index.constant {MEGA_OUT_WR_BYTES} : offset")
    e(f"  %sz_o2 = index.constant {2 * MEGA_OUT_WR_BYTES} : offset")
    e(f"  %sz_mto = index.constant {mt_o_cap * MEGA_OUT_WR_BYTES} : offset")
    e(f"  %sz_aux = index.constant {aux_bytes} : offset")
    e(f"  %sz_hdr = index.constant {hdr_bytes} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if 2 <= col <= 5:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_a2 : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtb : buffer")
        e(f"  %mt_bv_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<{n_b_recs}x{b_i32}xi32>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bv_{col}, %cap_mtb : view<{n_b_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        e(f"  %mt_s_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mts : buffer")
        e(f"  %mt_sv_{col} = buffer.view %mt_s_{col}[%o] : buffer -> view<{mt_s_cap}x{s_i32}xi32>")
        e(f"  %mt_sch_{col} = channel.bind<fifo> %mt_sv_{col}, %cap_mts : view<{mt_s_cap}x{s_i32}xi32>, index -> channel<{ts}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mto : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<{mt_o_cap}x{o_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap_mto : view<{mt_o_cap}x{o_i32}xi32>, index -> channel<{to}>")

        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_a2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_c : buffer")
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {'%sz_o2' if is_ev else '%sz_o1'} : buffer")
            e(f"  %auxl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_aux : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            if is_ev:
                e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
                e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
                e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
                e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<2x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{o_i32}xi32>, index -> channel<{to}>")
            else:
                e(f"  %sl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_s2 : buffer")
                e(f"  %sv_{tid} = buffer.view %sl_{tid}[%o] : buffer -> view<2x{s_i32}xi32>")
                e(f"  %sch_{tid} = channel.bind<fifo> %sv_{tid}, %cap2 : view<2x{s_i32}xi32>, index -> channel<{ts}>")
                e(f"  %hdrl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_hdr : buffer")
            for sn in ("br", "bd", "sr", "sd", "or", "od"):
                e(f"  %{sn}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
                e(f"  %{sn}v_{tid} = buffer.view %{sn}_{tid}[%o] : buffer -> view<2x1xi32>")
                e(f"  %{sn}ch_{tid} = channel.bind<fifo> %{sn}v_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    a_row_stride = total_a_iters * a_pkt_b
    for r in range(4):
        ing_c = 2 + r
        e(f"  %aoff_{r} = index.constant {r * a_row_stride} : offset")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_ing(%ag, %aoff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        dsts = ", ".join(f"%ach_{c * 4 + r}" for c in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_dist8(%mt_ach_{ing_c}, {dsts}) : (channel<{ta}>, {', '.join([f'channel<{ta}>']*8)}) }}")

    b_col_bytes = n_b_recs * b_rec_b
    s_col_bytes = total_s_col * MEGA_S_REC_BYTES
    pair_out_bytes = total_o_pair * MEGA_OUT_WR_BYTES
    for col in range(8):
        e(f"  %boff_{col} = index.constant {col * b_col_bytes} : offset")
        e(f"  %soff_{col} = index.constant {col * s_col_bytes} : offset")
        if col in (0, 1, 6, 7):
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_ing(%bg, %boff_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_ing(%sg, %soff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{ts}>) }}")
        else:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_bs_ing_seq(%bg, %boff_{col}, %mt_bch_{col}, %sg, %soff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{tb}>, buffer, offset, channel<{ts}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_replay_dist2(%mt_bch_{col}, %bch_{col*4+0}, %bch_{col*4+2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_dist2(%mt_sch_{col}, %sch_{col*4+1}, %sch_{col*4+3}) : (channel<{ts}>, channel<{ts}>, channel<{ts}>) }}")
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_fwd(%och_{ev_tid}, %mt_och_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_egr(%mt_och_{pid}, %og, %poff_{pid}) : (channel<{to}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            b_buf = f"%bl_{tid}" if is_ev else f"%bl_{peer}"
            s_buf = f"%sl_{peer}" if is_ev else f"%sl_{tid}"
            hdr_buf = f"%hdrl_{peer}" if is_ev else f"%hdrl_{tid}"
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c18 = index.constant 18 : index")
            e("    %c32 = index.constant 32 : index")
            e("    %c384 = index.constant 384 : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nst = index.constant {n_b_groups} : index")
            e(f"    %nmblk = index.constant {m_blk} : index")
            e(f"    %ncpm = index.constant {cpm} : index")
            e(f"    %i_apkt = scalar.constant {a_pkt_b} : i32")
            e(f"    %i_bpkt = scalar.constant {b_rec_b} : i32")
            e(f"    %i_bstrip = scalar.constant {a_strip_b} : i32")
            e(f"    %i_spkt = scalar.constant {MEGA_S_REC_BYTES} : i32")
            e(f"    %i_opkt = scalar.constant {MEGA_OUT_WR_BYTES} : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %i_1024 = scalar.constant 1024 : i32")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_1 = scalar.constant 1 : i32")
            e("    %o0 = index.constant 0 : offset")
            e("    %o1536 = index.constant 1536 : offset")
            e("    %o3072 = index.constant 3072 : offset")
            e("    %o3200 = index.constant 3200 : offset")
            e("    %o3328 = index.constant 3328 : offset")
            e("    %o3456 = index.constant 3456 : offset")
            e(f"    %o_h1 = index.constant {MEGA_S_REC_BYTES} : offset")
            e(f"    %o_h0_r0 = index.constant {1536} : offset")
            e(f"    %o_h1_r1 = index.constant {MEGA_S_REC_BYTES + 1536} : offset")
            e(f"    %o_h2_sc = index.constant {128} : offset")

            # Load 3-pkt header ONLY on od into %hdrl_{od} (shared read-only with ev!)
            if not is_ev:
                e(f"    %hr0, %hv0 = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %hr1, %hv1 = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %g0_src = buffer.view {s_buf}[%o0] : buffer -> view<384xi32>")
                e(f"    %g0_dst = buffer.view {hdr_buf}[%o0] : buffer -> view<384xi32>")
                e("    scf.for %gi = [%c0 to %c384 step %c1] {")
                e("      %v = view.load %g0_src[%gi] : view<384xi32> -> i32")
                e("      view.store %v, %g0_dst[%gi] : i32, view<384xi32>")
                e("    }")
                e(f"    %g1_src = buffer.view {s_buf}[%o_h1] : buffer -> view<384xi32>")
                e(f"    %g1_dst = buffer.view {hdr_buf}[%o1536] : buffer -> view<384xi32>")
                e("    scf.for %gi = [%c0 to %c384 step %c1] {")
                e("      %v = view.load %g1_src[%gi] : view<384xi32> -> i32")
                e("      view.store %v, %g1_dst[%gi] : i32, view<384xi32>")
                e("    }")
                e(f"    %r0_src = buffer.view {s_buf}[%o_h0_r0] : buffer -> view<18xi32>")
                e(f"    %r0_dst = buffer.view {hdr_buf}[%o3200] : buffer -> view<18xi32>")
                e("    scf.for %ri = [%c0 to %c18 step %c1] {")
                e("      %v = view.load %r0_src[%ri] : view<18xi32> -> i32")
                e("      view.store %v, %r0_dst[%ri] : i32, view<18xi32>")
                e("    }")
                e(f"    %r1_src = buffer.view {s_buf}[%o_h1_r1] : buffer -> view<18xi32>")
                e(f"    %r1_dst = buffer.view {hdr_buf}[%o3328] : buffer -> view<18xi32>")
                e("    scf.for %ri = [%c0 to %c18 step %c1] {")
                e("      %v = view.load %r1_src[%ri] : view<18xi32> -> i32")
                e("      view.store %v, %r1_dst[%ri] : i32, view<18xi32>")
                e("    }")
                e(f"    channel.release %hr0 : read<{ts}>")
                e(f"    channel.release %hr1 : read<{ts}>")
                e(f"    %hr2, %hv2 = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %r2_src = buffer.view {s_buf}[%o0] : buffer -> view<18xi32>")
                e(f"    %r2_dst = buffer.view {hdr_buf}[%o3456] : buffer -> view<18xi32>")
                e("    scf.for %ri = [%c0 to %c18 step %c1] {")
                e("      %v = view.load %r2_src[%ri] : view<18xi32> -> i32")
                e("      view.store %v, %r2_dst[%ri] : i32, view<18xi32>")
                e("    }")
                e(f"    %sc_src = buffer.view {s_buf}[%o_h2_sc] : buffer -> view<32xi32>")
                e(f"    %sc_dst = buffer.view {hdr_buf}[%o3072] : buffer -> view<32xi32>")
                e("    scf.for %si = [%c0 to %c32 step %c1] {")
                e("      %v = view.load %sc_src[%si] : view<32xi32> -> i32")
                e("      view.store %v, %sc_dst[%si] : i32, view<32xi32>")
                e("    }")
                e(f"    channel.release %hr2 : read<{ts}>")
                e(f"    %ws_h, %wsv_h = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %ws_h : write<tile<1xi32>>")
            else:
                e(f"    %rs_h, %rsv_h = channel.acquire %srch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rs_h : read<tile<1xi32>>")

            def _emit_ep_one(c_ep_off: str, mb_v: str, sc_v: str, tag_s: str, ind: str = "        "):
                if is_ev:
                    e(f"{ind}%rs_ev_{tag_s}, %rsv_ev_{tag_s} = channel.acquire %srch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}%ow0_{tag_s}, %ov0_{tag_s} = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                    e(f"{ind}func.call @hcwr_mega_epilogue_chunk(%cl_{tid}, {c_ep_off}, {s_buf}, %i_spkt, %ol_{tid}, %i_0, {hdr_buf}, %auxl_{tid}, {mb_v}, {sc_v}) : (buffer, i32, buffer, i32, buffer, i32, buffer, buffer, index, index)")
                    e(f"{ind}channel.release %rs_ev_{tag_s} : read<tile<1xi32>>")
                    e(f"{ind}%wd_ev_{tag_s}, %wdv_ev_{tag_s} = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}channel.publish %wd_ev_{tag_s} : write<tile<1xi32>>")
                    e(f"{ind}channel.publish %ow0_{tag_s} : write<{to}>")
                    e(f"{ind}%ow1_{tag_s}, %ov1_{tag_s} = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                    e(f"{ind}%ro_{tag_s}, %rov_{tag_s} = channel.acquire %orch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}low.invoke @hcw_copy_out(%ol_{peer}, %ol_{tid}, %i_opkt) : (buffer, buffer, i32)")
                    e(f"{ind}channel.release %ro_{tag_s} : read<tile<1xi32>>")
                    e(f"{ind}%wod_{tag_s}, %wodv_{tag_s} = channel.reserve %odch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}channel.publish %wod_{tag_s} : write<tile<1xi32>>")
                    e(f"{ind}channel.publish %ow1_{tag_s} : write<{to}>")
                else:
                    e(f"{ind}%sr_ev_{tag_s}, %sv_ev_{tag_s} = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                    e(f"{ind}%ws_ev_{tag_s}, %wsv_ev_{tag_s} = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}channel.publish %ws_ev_{tag_s} : write<tile<1xi32>>")
                    e(f"{ind}%sr_od_{tag_s}, %sv_od_{tag_s} = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                    e(f"{ind}func.call @hcwr_mega_epilogue_chunk(%cl_{tid}, {c_ep_off}, {s_buf}, %i_0, %ol_{tid}, %i_0, {hdr_buf}, %auxl_{tid}, {mb_v}, {sc_v}) : (buffer, i32, buffer, i32, buffer, i32, buffer, buffer, index, index)")
                    e(f"{ind}%woc_{tag_s}, %wocv_{tag_s} = channel.reserve %orch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}channel.publish %woc_{tag_s} : write<tile<1xi32>>")
                    e(f"{ind}%rd_ev_{tag_s}, %rdv_ev_{tag_s} = channel.acquire %sdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}channel.release %rd_ev_{tag_s} : read<tile<1xi32>>")
                    e(f"{ind}channel.release %sr_ev_{tag_s} : read<{ts}>")
                    e(f"{ind}channel.release %sr_od_{tag_s} : read<{ts}>")
                    e(f"{ind}%rod_{tag_s}, %rodv_{tag_s} = channel.acquire %odch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}channel.release %rod_{tag_s} : read<tile<1xi32>>")

            # Main M-tile loop (spr=1 or spr=2 + BFP16EBS8-S epilogue!)
            e("    %a_fin, %b_fin = scf.for %mo = [%c0 to %nmo step %c1](%ac_mo = %i_0 : i32, %bc_mo = %i_0 : i32) -> (i32, i32) {")
            # Peeled ki == 0 (mmul, ZERO scf.if in st loop!)
            e(f"      %ar0, %av0 = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("      %aoff0 = scalar.muli %ac_mo, %i_apkt : i32")
            e("      %ac_k1 = scalar.xori %ac_mo, %i_1 : i32")
            e("      %bc_k1 = scf.for %st = [%c0 to %nst step %c1](%bc_g = %bc_mo : i32) -> (i32) {")
            e("        %boff = scalar.muli %bc_g, %i_bpkt : i32")
            e("        %st_i = index.cast %st : index to i32")
            if spr == 2:
                e("        %coff = scalar.muli %st_i, %i_1024 : i32")
                e("        %coff1 = scalar.addi %coff, %i_512 : i32")
                e("        %boff1 = scalar.addi %boff, %i_bstrip : i32")
            else:
                e("        %coff = scalar.muli %st_i, %i_512 : i32")
            if is_ev:
                e(f"        %br0, %bv0 = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        %wbr0, %wbrv0 = channel.reserve %brch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbr0 : write<tile<1xi32>>")
            else:
                e(f"        %rbr0, %rbrv0 = channel.acquire %brch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"        low.invoke @v3_uk_mmul(%al_{tid}, %aoff0, {b_buf}, %boff, %cl_{tid}, %coff) : (buffer, i32, buffer, i32, buffer, i32)")
            if spr == 2:
                e(f"        low.invoke @v3_uk_mmul(%al_{tid}, %aoff0, {b_buf}, %boff1, %cl_{tid}, %coff1) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"        %rbd0, %rbdv0 = channel.acquire %bdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rbd0 : read<tile<1xi32>>")
                e(f"        channel.release %br0 : read<{tb}>")
            else:
                e("        channel.release %rbr0 : read<tile<1xi32>>")
                e(f"        %wbd0, %wbdv0 = channel.reserve %bdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbd0 : write<tile<1xi32>>")
            e("        %bc_gn = scalar.xori %bc_g, %i_1 : i32")
            e("        scf.yield %bc_gn : i32")
            e("      }")
            e(f"      channel.release %ar0 : read<{ta}>")
            e("      %ac_end, %bc_end = scf.for %ki = [%c1 to %nk step %c1](%ac_k = %ac_k1 : i32, %bc_k = %bc_k1 : i32) -> (i32, i32) {")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %aoff = scalar.muli %ac_k, %i_apkt : i32")
            e("        %ac_kn = scalar.xori %ac_k, %i_1 : i32")
            e("        %bc_kn = scf.for %st = [%c0 to %nst step %c1](%bc_g = %bc_k : i32) -> (i32) {")
            e("          %boff = scalar.muli %bc_g, %i_bpkt : i32")
            e("          %st_i = index.cast %st : index to i32")
            if spr == 2:
                e("          %coff = scalar.muli %st_i, %i_1024 : i32")
                e("          %coff1 = scalar.addi %coff, %i_512 : i32")
                e("          %boff1 = scalar.addi %boff, %i_bstrip : i32")
            else:
                e("          %coff = scalar.muli %st_i, %i_512 : i32")
            if is_ev:
                e(f"          %br, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"          %wbr, %wbrv = channel.reserve %brch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbr : write<tile<1xi32>>")
            else:
                e(f"          %rbr, %rbrv = channel.acquire %brch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"          low.invoke @v3_uk_acc(%al_{tid}, %aoff, {b_buf}, %boff, %cl_{tid}, %coff) : (buffer, i32, buffer, i32, buffer, i32)")
            if spr == 2:
                e(f"          low.invoke @v3_uk_acc(%al_{tid}, %aoff, {b_buf}, %boff1, %cl_{tid}, %coff1) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"          %rbd, %rbdv = channel.acquire %bdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("          channel.release %rbd : read<tile<1xi32>>")
                e(f"          channel.release %br : read<{tb}>")
            else:
                e("          channel.release %rbr : read<tile<1xi32>>")
                e(f"          %wbd, %wbdv = channel.reserve %bdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbd : write<tile<1xi32>>")
            e("          %bc_gn = scalar.xori %bc_g, %i_1 : i32")
            e("          scf.yield %bc_gn : i32")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("        scf.yield %ac_kn, %bc_kn : i32, i32")
            e("      }")
            e("      scf.for %mb = [%c0 to %nmblk step %c1] {")
            e("        scf.for %sc = [%c0 to %ncpm step %c1] {")
            _emit_ep_one("%i_0", "%mb", "%sc", "ep", "          ")
            e("        }")
            e("      }")
            e("      scf.yield %ac_end, %bc_end : i32, i32")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (5760, 1024, 1536, 3, 256),
        (11520, 512, 3072, 3, 256),
    ]
    for M, N, K, mb, kb in specs:
        name = f"nc16_4k_dense_hcwr_mega_m{M}_n{N}_k{K}"
        src = generate_pair_dense_hcwr_mega(M, N, K, name, m_blk=mb, k_blk=kb)
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
