#!/usr/bin/env python3
"""Stage-2 TRUE Epilogue-Fused Dense GEMM + 3-Stream HC-Write + HC-Read-RMSNorm -> BFP16EBS8.

Pair-Split (ev=B, od=S) Architecture (0 ERT, 0 retained/streaming channel mixing, 2/2 Core S2MM):
  - Vertical neighbor pair (ev=rows 2,4; od=rows 3,5):
      * ev S2MM_0 = ach_ev (streaming A),   ev S2MM_1 = bch_ev (100% pure retained-replay W!)
      * od S2MM_0 = ach_od (streaming A),   od S2MM_1 = sch_od (100% pure streaming S_old!)
      * ev MM2S_0 = och_ev (16 flat non-ERT Shim S2MM coalesced pair egress!)
  - During GEMM: ev & od compute their own m_blk=3 (48 tokens) x all N/8 cols in cl_{ev}/cl_{od},
    reading W from ev's local/neighbor SRAM bl_{ev} (64 B/cyc, 1 lock pair per W strip).
  - During Epilogue (8 chunks of 12 blocks for N=1024, or 4 chunks for N=512):
    od receives S_old for ev (slot 0) and od (slot 1) on sch_od (cap=2), and BOTH ev & od
    execute @hcwr_epilogue_chunk IN PARALLEL, computing:
      S_new[s] = bf16(ret[s] * S_old[s] + ww[s] * C)       (s = 0..2)
      mix      = bf16(sum_{s=0..2} ra[s] * S_new[s])
      ss_part += sum(mix^2)                                (FP32 per token)
      mix_gam  = bfp16ebs8(mix * norm_w_slice)             (hardware vst.push.bfp16ebs8.from.fp32!)

Eliminates 100% of `upd` DRAM traffic, 100% of redundant `S` reads for HC-Read, and 100% of
standalone HC-Write / HC-Read / RMSNorm / BFP16EBS8-pack kernel dispatches!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_4k_dense_sparse as gd

M_BLK = 3
K_BLK = 256
A_STRIP_BYTES = (K_BLK // 8) * 144  # 4,608 B
A_PKT_BYTES = M_BLK * A_STRIP_BYTES  # 13,824 B
B_REC_BYTES = (K_BLK // 8) * 144    # 4,608 B
OUT_PKT_BYTES = 4608 + 576 + 576    # 5,760 B (S_new[3x12x128] + bfp8[8] + bfp8[4]+ss)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    u[(u & 0x7F800000) == 0] = 0
    lsb = (u >> 16) & 1
    u = (u + np.uint32(0x7FFF) + lsb) >> 16
    return u.astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _split_f32_bf16_pair(val: float) -> tuple[np.uint16, np.uint16]:
    hi = f32_to_bf16_u16(np.array([val], dtype=np.float32))[0]
    hi_f = float(bf16_u16_to_f32(np.array([hi], dtype=np.uint16))[0])
    lo = f32_to_bf16_u16(np.array([val - hi_f], dtype=np.float32))[0]
    return hi, lo


def pack_pair_dense_b(W_nxk: np.ndarray, k_blk: int = K_BLK) -> np.ndarray:
    """Pack W [N, K] (N in {512, 1024}) -> [8_col, n_k, n_strips, k_blk/8, 2_nh, 8_n, 9] bfp16ebs8."""
    N, K = W_nxk.shape
    assert N % 128 == 0 and K % k_blk == 0
    n_strips = N // 128
    n_k, ks = K // k_blk, k_blk // 8
    blks = W_nxk.reshape(8, n_strips, 2, 8, n_k, ks, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(blks)).ravel()


def pack_pair_sin_and_hdr(
    S_old: np.ndarray,           # [M, 3, N] f32
    write_logit: np.ndarray,     # [3] f32
    ret_logit: np.ndarray,       # [3] f32
    read_logit: np.ndarray,      # [3] f32
    norm_w: np.ndarray,          # [N] f32
) -> np.ndarray:
    """Pack S_old + 1-shot header into ONE flat buffer [8_col, 2 + n_mo*ep_chunks*4, 4608] uint8.

    Per column packet stream on mt_sch_{col} (distributed to od rows r=1 and r=3):
      - First 2 packets: 1 header for pair 0 (r=1), 1 header for pair 1 (r=3).
      - Then for mo in 0..n_mo-1, for p in 0..ep_chunks-1:
          [pair0_ev, pair1_ev, pair0_od, pair1_od] -> pair 0 gets (ev, od), pair 1 gets (ev, od)!
    """
    M, S, N = S_old.shape
    assert S == 3 and N in (512, 1024)
    n_strips = N // 128          # 4 (N=512) or 8 (N=1024)
    n_blks = M_BLK * n_strips * 4  # 48 (N=512) or 96 (N=1024)
    ep_chunks = n_blks // 12     # 4 (N=512) or 8 (N=1024)
    M_tile = 4 * M_BLK * 16      # 192
    assert M % M_tile == 0
    n_mo = M // M_tile

    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    ww = (2.0 * sig(write_logit)).astype(np.float32)
    ret = (1.0 - 0.1 * sig(-ret_logit)).astype(np.float32)
    ra = sig(read_logit).astype(np.float32)

    # S_old [n_mo, 2_pair, 2_eo, 3_mblk, 2_rh, 8_r, 3_stream, 8_col, n_strips, 2_ch, 8_c]
    # Core cl order per tile: [3_mblk, n_strips, 2_rh, 2_ch, 8_r, 8_c] (n_blks blocks of 8x8 BF16!)
    s_bf = f32_to_bf16_u16(S_old).reshape(n_mo, 2, 2, M_BLK, 2, 8, 3, 8, n_strips, 2, 8)
    # -> [8_col, n_mo, 2_eo, 2_pair, 3_mblk, n_strips, 2_rh, 2_ch, 3_stream, 8_r, 8_c]
    s_ord = s_bf.transpose(7, 0, 2, 1, 3, 8, 4, 9, 6, 5, 10)
    # Collapse n_blks -> (ep_chunks, 12_blk)
    s_chk = s_ord.reshape(8, n_mo, 2, 2, ep_chunks, 12, 3, 64)
    # Order inside each col: [n_mo, ep_chunks, 2_eo(ev then od), 2_pair(p0 then p1), 12*3*64]
    s_inter = np.ascontiguousarray(s_chk.transpose(0, 1, 4, 2, 3, 5, 6, 7)).view(np.uint8)
    s_inter = s_inter.reshape(8, n_mo * ep_chunks * 4, B_REC_BYTES)

    # Header packet per col (4,608 B):
    #   [0..n_strips*2*128): gamma_8x8[n_strips*2, 8, 8] BF16 (2,048 B for N=1024, 1,024 B for N=512)
    #   [2048..2112):        sc_u16[32] BF16 (rt0h..ra2l)
    nw_8 = f32_to_bf16_u16(norm_w).reshape(8, n_strips, 2, 8)
    sc_u16 = np.zeros(32, dtype=np.uint16)
    for i, v in enumerate([ret[0], ret[1], ret[2], ww[0], ww[1], ww[2], ra[0], ra[1], ra[2]]):
        hi, lo = _split_f32_bf16_pair(float(v))
        sc_u16[2 * i] = hi
        sc_u16[2 * i + 1] = lo

    col_pkts = np.zeros((8, 2 + n_mo * ep_chunks * 4, B_REC_BYTES), dtype=np.uint8)
    for col in range(8):
        hdr = np.zeros(B_REC_BYTES, dtype=np.uint8)
        g_blks = np.broadcast_to(nw_8[col, :, :, None, :], (n_strips, 2, 8, 8))
        g_u8 = np.ascontiguousarray(g_blks).view(np.uint8).ravel()
        hdr[0 : len(g_u8)] = g_u8
        hdr[2048:2112] = sc_u16.view(np.uint8)
        col_pkts[col, 0] = hdr
        col_pkts[col, 1] = hdr
        col_pkts[col, 2:] = s_inter[col]
    return np.ascontiguousarray(col_pkts).ravel()


def unpack_pair_hcwr_out(raw_u8: np.ndarray, M: int, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack 16-S2MM flat pair output -> (S_new [M, 3, N], mix_gamma [M, N], partial_ss [M])."""
    n_strips = N // 128
    n_blks = M_BLK * n_strips * 4
    ep_chunks = n_blks // 12
    M_tile = 4 * M_BLK * 16
    n_mo = M // M_tile

    # Pair pid = col*2 + pair emits [n_mo, ep_chunks, 2_eo, 5760 B]
    arr = raw_u8.reshape(8, 2, n_mo, ep_chunks, 2, OUT_PKT_BYTES)
    s_u16 = arr[..., :4608].copy().view(np.uint16).reshape(8, 2, n_mo, ep_chunks, 2, 12, 3, 8, 8)
    s_blks = s_u16.transpose(0, 1, 2, 4, 3, 5, 6, 7, 8).reshape(8, 2, n_mo, 2, M_BLK, n_strips, 2, 2, 3, 8, 8)
    # M = (n_mo[2], pair[1], eo[3], mblk[4], rh[6], r8[9])
    # S = [8]
    # N = (col[0], st[5], ch[7], c8[10])
    S_new = bf16_u16_to_f32(s_blks.transpose(2, 1, 3, 4, 6, 9, 8, 0, 5, 7, 10).reshape(M, 3, N))

    b8 = arr[..., 4608:5184].reshape(8, 2, n_mo, ep_chunks, 2, 8, 8, 9)
    b4 = arr[..., 5184:5472].reshape(8, 2, n_mo, ep_chunks, 2, 4, 8, 9)
    b12 = np.concatenate([b8, b4], axis=5)
    exp = b12[..., 0].astype(np.int32)
    mant = b12[..., 1:].view(np.int8).astype(np.float32)
    dq = np.where(exp[..., None] == 0, 0.0, mant * np.ldexp(np.ones_like(exp, dtype=np.float32), exp - 133)[..., None])
    dq_blks = dq.transpose(0, 1, 2, 4, 3, 5, 6, 7).reshape(8, 2, n_mo, 2, M_BLK, n_strips, 2, 2, 8, 8)
    mix_gamma = np.ascontiguousarray(dq_blks.transpose(2, 1, 3, 4, 6, 8, 0, 5, 7, 9).reshape(M, N))

    # Each tile has 48 tokens (M_BLK=3 * 16 = 48 FP32 = 192 B), emitted on last chunk (ep_chunks-1) at [5472..5664)!
    ss_last = arr[:, :, :, ep_chunks - 1, :, 5472:5664].copy().view(np.float32).reshape(8, 2, n_mo, 2, 48)
    # Sum across 8 columns -> [2_pair, n_mo, 2_eo, 48] -> [n_mo, 2_pair, 2_eo, 48] -> [M]
    partial_ss = np.ascontiguousarray(ss_last.sum(axis=0).transpose(1, 0, 2, 3).reshape(M))
    return S_new, mix_gamma, partial_ss


def _emit_epilogue_ops(
    L: list[str],
    core_sym: str,
    m_blk: int,
    n_strips: int,
    out_pkt_bytes: int = OUT_PKT_BYTES,
    blk_per_chk: int = 12,
    sc_aux_off: int = 2048,
    sq_aux_off: int = 2176,
    mg_aux_off: int = -1,
) -> None:
    """Zero-spill, zero-scalarization low-IR HCWR epilogue microkernels.

    Eliminates 160 scalarized vector.load ops, 20/88 B spills, tmp_f SRAM bounce,
    and (when mg_aux_off < 0) the 1,024 B mg_v SRAM bounce via proven dataflow-safe
    in-place BFP16EBS8 packing inside out_buf!
    """
    e = L.append
    n_tg = m_blk * 2                   # 6 (m_blk=3) or 4 (m_blk=2)
    n_tg_pairs = n_tg // 2             # 3 or 2
    n_blks = m_blk * n_strips * 4
    ep_chunks = n_blks // blk_per_chk
    quads_per_chk = blk_per_chk // 4   # 3 (12-blk) or 2 (8-blk)
    use_inplace = (mg_aux_off < 0)

    # 1. Split vlda+vldb 64 B/cycle pair egress copy (2x load port issue rate!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcw_copy_out("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    if out_pkt_bytes % 384 == 0:
        n_iters = out_pkt_bytes // 384
        e("  %m384 = mova.modifier 384")
        e("  %one = mova.i32 1")
        e(f"  %cnt = mova.i32 {n_iters}")
        e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
        e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
        for i in range(6):
            ld_op = "vlda.512.bf16x32" if (i & 1) == 0 else "vldb.512.bf16x32"
            e(f"  %v{i} = {ld_op} %sp, {i * 64}")
        for i in range(6):
            e(f"  vst.512.bf16x32 %v{i}, %dp, {i * 64}")
        e("  %spn = padda.modifier %sp, %m384")
        e("  %dpn = padda.modifier %dp, %m384")
        e("  %remn = sub %rem, %one")
        e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
        e("^ccont:")
        e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
        e("^cdone:")
        e("  return")
    else:
        assert out_pkt_bytes % 64 == 0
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

    # 2. Zero-spill split vlda+vldb 8-block BF16 -> BFP16EBS8 packer (safe in-place when src >= dst + 128!)
    #    Single biased %src avoids padda/mpfs register-class conflict across the 8 vst.push ops!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @pack_8blks_bf16_to_bfp8("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %src0 = padda.modifier %src_base, %sm")
    e("  %dst = padda.modifier %dst_base, %dm")
    e("  %m512 = mova.modifier 512")
    e("  %src = padda.modifier %src0, %m512")
    e("  %pst0 = mov.store-fifo.pointer %dst")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    for b in range(8):
        off = -512 + b * 128
        e(f"  %bl_{b} = vlda.512.bf16x32 %src, {off}")
        e(f"  %bh_{b} = vldb.512.bf16x32 %src, {off + 64}")
        e(f"  %fl_{b} = vconv.fp32.bf16 %bl_{b}")
        e(f"  %fh_{b} = vconv.fp32.bf16 %bh_{b}")
        e(f"  %acc_{b} = concat(%fl_{b}, %fh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        if b == 0:
            e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %acc_{b}, {pp}, {posp}")
        else:
            e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %acc_{b}, {pp}, {posp}")
        fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
    e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
    e("  return")
    e("}")
    e("")

    if blk_per_chk == 12:
        # 3. Zero-spill 4-block + 4-zero BF16 -> BFP16EBS8 packer (safe in-place when src >= dst + 64!)
        e(
            f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @pack_4blks_z4_bf16_to_bfp8("
            "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
        )
        e("  set.rounding 12")
        e("  %sm = mov.modifier %src_off")
        e("  %dm = mov.modifier %dst_off")
        e("  %src = padda.modifier %src_base, %sm")
        e("  %dst = padda.modifier %dst_base, %dm")
        e("  %pst0 = mov.store-fifo.pointer %dst")
        e("  %pos0 = mova.fifo.store.position 0")
        fp, pp, posp = None, "%pst0", "%pos0"
        for b in range(4):
            off = b * 128
            e(f"  %bl_{b} = vlda.512.bf16x32 %src, {off}")
            e(f"  %bh_{b} = vldb.512.bf16x32 %src, {off + 64}")
            e(f"  %fl_{b} = vconv.fp32.bf16 %bl_{b}")
            e(f"  %fh_{b} = vconv.fp32.bf16 %bh_{b}")
            e(f"  %acc_{b} = concat(%fl_{b}, %fh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if b == 0:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %acc_{b}, {pp}, {posp}")
            else:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %acc_{b}, {pp}, {posp}")
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
        e("  %rz0 = mova.i32 0")
        e("  %vz0 = vbcst.32 %rz0")
        e("  %az1 = vmov.vector512.to.accumulator512 %vz0")
        e("  %az2 = concat(%az1, %az1) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
        e("  %az4 = concat(%az2, %az2) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        for b in range(4, 8):
            e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %az4, {pp}, {posp}")
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
        e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

    # 4. Zero-spill pure low-IR quad epilogue (4 blocks: rh in {0,1} x ch in {0,1})!
    #    Eliminates 160 scalarized vector.load ops, 2x fewer sq_acc loads/stores, 0 spills!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcwr_epilogue_quad_low("
        "%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>, "
        "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
        "%out_base: reg<aie2p.ep>, %so_off: reg<aie2p.er>, "
        "%mg_base: reg<aie2p.ep>, %mg_off: reg<aie2p.er>, "
        "%aux_base: reg<aie2p.ep>, %gam_off: reg<aie2p.er>, %sq_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %cm = mov.modifier %c_off")
    e("  %sm = mov.modifier %s_off")
    e("  %som = mov.modifier %so_off")
    e("  %mgm = mov.modifier %mg_off")
    e("  %gamm = mov.modifier %gam_off")
    e("  %sqm = mov.modifier %sq_off")
    e(f"  %rsc = mov.i32 {sc_aux_off + 32}")
    e("  %scm = mov.modifier %rsc")
    e("  %cp0 = padda.modifier %c_base, %cm")
    e("  %sp0 = padda.modifier %s_base, %sm")
    e("  %sop0 = padda.modifier %out_base, %som")
    e("  %mgp0 = padda.modifier %mg_base, %mgm")
    e("  %ab0 = copy %aux_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %ab1 = copy %aux_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %gamp = padda.modifier %ab0, %gamm")
    e("  %sqp0 = padda.modifier %ab1, %sqm")
    e("  %scp = padda.modifier %aux_base, %scm")
    e("  %m60 = mova.i32 60")
    e("  %m16 = mova.modifier 16")
    e("  %m256 = mova.modifier 256")
    e("  %m384 = mova.modifier 384")
    e("  %one = mova.i32 1")
    e("  %cnt2 = mova.i32 2")
    e("  low.br ^rhloop(%cp0: reg<aie2p.ep>, %sp0: reg<aie2p.ep>, %sop0: reg<aie2p.ep>, %mgp0: reg<aie2p.ep>, %sqp0: reg<aie2p.ep>, %cnt2: reg<aie2p.er>)")
    e("^rhloop(%cp: reg<aie2p.ep>, %sp: reg<aie2p.ep>, %sop: reg<aie2p.ep>, %mgp: reg<aie2p.ep>, %sqp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    # Load sq_acc[mb*2 + rh] ONCE for both ch=0 and ch=1!
    for q in range(4):
        e(f"  %sqi_{q} = vlda.acc %sqp, {q * 64}")
    e("  %sq_acc0 = concat(%sqi_0, %sqi_1, %sqi_2, %sqi_3) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
    sq_cur = "%sq_acc0"
    sp_cur, sop_cur = "%sp", "%sop"
    for ch in range(2):
        ct = f"c{ch}"
        if ch == 1:
            e("  %sp_c1 = padda.modifier %sp, %m384")
            e("  %sop_c1 = padda.modifier %sop, %m384")
            sp_cur, sop_cur = "%sp_c1", "%sop_c1"
        e(f"  %cvl_{ct} = vlda.512.bf16x32 %cp, {ch * 128}")
        e(f"  %cvh_{ct} = vldb.512.bf16x32 %cp, {ch * 128 + 64}")
        e(f"  %cv_{ct} = concat(%cvl_{ct}, %cvh_{ct}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        mx_cur = ""
        for s in range(3):
            st_off = s * 128
            if s == 2:
                e(f"  %scp_c_{ct} = copy %scp : reg<aie2p.ep> -> reg<aie2p.ep>")
                e(f"  %scp2_{ct} = padda.modifier %scp_c_{ct}, %m16")
                scp_use, sc_bias = f"%scp2_{ct}", 48
            else:
                scp_use, sc_bias = "%scp", 32
            e(f"  %sl_{ct}_{s} = vlda.512.bf16x32 {sp_cur}, {st_off}")
            e(f"  %sh_{ct}_{s} = vldb.512.bf16x32 {sp_cur}, {st_off + 64}")
            e(f"  %sv_{ct}_{s} = concat(%sl_{ct}_{s}, %sh_{ct}_{s}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            # ret_hi * s + ret_lo * s + ww_hi * c + ww_lo * c
            for ki_idx, (sc_idx, inp_v) in enumerate([
                (2 * s, f"%sv_{ct}_{s}"),
                (2 * s + 1, f"%sv_{ct}_{s}"),
                (6 + 2 * s, f"%cv_{ct}"),
                (6 + 2 * s + 1, f"%cv_{ct}"),
            ]):
                e(f"  %kr_{ct}_{s}_{ki_idx} = lda {scp_use}, {sc_idx * 4 - sc_bias}")
                e(f"  %kv2_{ct}_{s}_{ki_idx} = vbcst.32 %kr_{ct}_{s}_{ki_idx}")
                e(f"  %kv4_{ct}_{s}_{ki_idx} = concat(%kv2_{ct}_{s}_{ki_idx}, %kv2_{ct}_{s}_{ki_idx}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
                if ki_idx == 0:
                    e(f"  %ac_{ct}_{s}_0 = mmul.bf16bf16.m8n8k1 {inp_v}, %kv4_{ct}_{s}_0, %m60")
                else:
                    e(f"  %ac_{ct}_{s}_{ki_idx} = mma.bf16bf16.m8n8k1 %ac_{ct}_{s}_{ki_idx-1}, {inp_v}, %kv4_{ct}_{s}_{ki_idx}, %m60")
            e(f"  %nlo_{ct}_{s} = slice %ac_{ct}_{s}_3[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %nhi_{ct}_{s} = slice %ac_{ct}_{s}_3[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %nbl_{ct}_{s} = vconv.bf16.fp32 %nlo_{ct}_{s}")
            e(f"  %nbh_{ct}_{s} = vconv.bf16.fp32 %nhi_{ct}_{s}")
            e(f"  vst.512.bf16x32 %nbl_{ct}_{s}, {sop_cur}, {st_off}")
            e(f"  vst.512.bf16x32 %nbh_{ct}_{s}, {sop_cur}, {st_off + 64}")
            e(f"  %nsv_{ct}_{s} = concat(%nbl_{ct}_{s}, %nbh_{ct}_{s}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            for ri_idx in range(2):
                sc_idx = 12 + 2 * s + ri_idx
                e(f"  %mr_{ct}_{s}_{ri_idx} = lda {scp_use}, {sc_idx * 4 - sc_bias}")
                e(f"  %mv2_{ct}_{s}_{ri_idx} = vbcst.32 %mr_{ct}_{s}_{ri_idx}")
                e(f"  %mv4_{ct}_{s}_{ri_idx} = concat(%mv2_{ct}_{s}_{ri_idx}, %mv2_{ct}_{s}_{ri_idx}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
                if s == 0 and ri_idx == 0:
                    e(f"  %mx_{ct}_0 = mmul.bf16bf16.m8n8k1 %nsv_{ct}_{s}, %mv4_{ct}_{s}_0, %m60")
                    mx_cur = f"%mx_{ct}_0"
                else:
                    nxt = f"%mx_{ct}_{2*s+ri_idx}"
                    e(f"  {nxt} = mma.bf16bf16.m8n8k1 {mx_cur}, %nsv_{ct}_{s}, %mv4_{ct}_{s}_{ri_idx}, %m60")
                    mx_cur = nxt
        e(f"  %mlo_{ct} = slice {mx_cur}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %mhi_{ct} = slice {mx_cur}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %mbl_{ct} = vconv.bf16.fp32 %mlo_{ct}")
        e(f"  %mbh_{ct} = vconv.bf16.fp32 %mhi_{ct}")
        e(f"  %mix_{ct} = concat(%mbl_{ct}, %mbh_{ct}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %sq_n_{ct} = mma.bf16bf16.m8n8k1 {sq_cur}, %mix_{ct}, %mix_{ct}, %m60")
        sq_cur = f"%sq_n_{ct}"
        e(f"  %gl_{ct} = vlda.512.bf16x32 %gamp, {ch * 128}")
        e(f"  %gh_{ct} = vldb.512.bf16x32 %gamp, {ch * 128 + 64}")
        e(f"  %gv_{ct} = concat(%gl_{ct}, %gh_{ct}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %mgf_{ct} = mmul.bf16bf16.m8n8k1 %mix_{ct}, %gv_{ct}, %m60")
        e(f"  %mglo_{ct} = slice %mgf_{ct}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %mghi_{ct} = slice %mgf_{ct}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %mgbl_{ct} = vconv.bf16.fp32 %mglo_{ct}")
        e(f"  %mgbh_{ct} = vconv.bf16.fp32 %mghi_{ct}")
        e(f"  vst.512.bf16x32 %mgbl_{ct}, %mgp, {ch * 128}")
        e(f"  vst.512.bf16x32 %mgbh_{ct}, %mgp, {ch * 128 + 64}")
    for q in range(4):
        e(f"  %sqo_{q} = slice {sq_cur}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        e(f"  vst.acc %sqo_{q}, %sqp, {q * 64}")
    e("  %cpn = padda.modifier %cp, %m256")
    e("  %spn = padda.modifier %sp_c1, %m384")
    e("  %sopn = padda.modifier %sop_c1, %m384")
    e("  %mgpn = padda.modifier %mgp, %m256")
    e("  %sqpn = padda.modifier %sqp, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^rhcont, ^rhdone : reg<aie2p.er>")
    e("^rhcont:")
    e("  low.br ^rhloop(%cpn: reg<aie2p.ep>, %spn: reg<aie2p.ep>, %sopn: reg<aie2p.ep>, %mgpn: reg<aie2p.ep>, %sqpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^rhdone:")
    e("  return")
    e("}")
    e("")

    # 5. Zero-spill pure low-IR batched 2-tg FP32 rowsum -> 64 B vst.512 (ZERO tmp_f, ZERO scalar loop!)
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
    e(f"  %cnt = mova.i32 {n_tg_pairs}")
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

    # 6. Thin inline epilogue chunk wrapper (0 scalarization, 0 index.rem, 0 spills!)
    e(
        "func.def inline @hcwr_epilogue_chunk("
        "%c_buf: buffer, %s_buf: buffer, %s_slot_off_i: i32, %out_buf: buffer, %o_slot_off_i: i32, %aux_buf: buffer, %chk_idx: index) {"
    )
    e(f"  %c_last = index.constant {ep_chunks - 1} : index")
    e("  %i256 = scalar.constant 256 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i1536 = scalar.constant 1536 : i32")
    e(f"  %i_qpc = scalar.constant {quads_per_chk} : i32")
    e(f"  %i_sqbase = scalar.constant {sq_aux_off} : i32")
    e("  %chk_i = index.cast %chk_idx : index to i32")
    e("  %q_base = scalar.muli %chk_i, %i_qpc : i32")
    if n_strips in (4, 8):
        st_shift = 3 if n_strips == 8 else 2
        st_mask = n_strips - 1
        e(f"  %i_stsh = scalar.constant {st_shift} : i32")
        e(f"  %i_stmk = scalar.constant {st_mask} : i32")
    else:
        assert n_strips == 12
        e("  %i_ns = scalar.constant 12 : i32")
        e("  %i0_q = scalar.constant 0 : i32")
        e("  %i1_q = scalar.constant 1 : i32")

    def _emit_quad_call(q: int, mg_buf_sym: str, mg_off_expr: str) -> None:
        if q == 0:
            e(f"  %qi_{q} = scalar.addi %q_base, %i_z0 : i32")
        else:
            e(f"  %iq_{q} = scalar.constant {q} : i32")
            e(f"  %qi_{q} = scalar.addi %q_base, %iq_{q} : i32")
        if n_strips in (4, 8):
            e(f"  %mb_{q} = scalar.shrui %qi_{q}, %i_stsh : i32")
            e(f"  %st_{q} = scalar.andi %qi_{q}, %i_stmk : i32")
        else:
            e(f"  %ge12_{q} = scalar.cmpi uge, %qi_{q}, %i_ns : i32")
            e(f"  %mb_{q} = scf.select %ge12_{q}, %i1_q, %i0_q : i32")
            e(f"  %sub12_{q} = scalar.subi %qi_{q}, %i_ns : i32")
            e(f"  %st_{q} = scf.select %ge12_{q}, %sub12_{q}, %qi_{q} : i32")
        e(f"  %coff_{q} = scalar.muli %qi_{q}, %i512 : i32")
        if q == 0:
            e("  %soff_0 = scalar.addi %s_slot_off_i, %i_z0 : i32")
            e("  %sooff_0 = scalar.addi %o_slot_off_i, %i_z0 : i32")
        else:
            e(f"  %q1536_{q} = scalar.constant {q * 1536} : i32")
            e(f"  %soff_{q} = scalar.addi %s_slot_off_i, %q1536_{q} : i32")
            e(f"  %sooff_{q} = scalar.addi %o_slot_off_i, %q1536_{q} : i32")
        e(f"  %gamoff_{q} = scalar.muli %st_{q}, %i256 : i32")
        e(f"  %sqrel_{q} = scalar.muli %mb_{q}, %i512 : i32")
        e(f"  %sqoff_{q} = scalar.addi %i_sqbase, %sqrel_{q} : i32")
        e(
            f"  low.invoke @hcwr_epilogue_quad_low(%c_buf, %coff_{q}, %s_buf, %soff_{q}, "
            f"%out_buf, %sooff_{q}, {mg_buf_sym}, {mg_off_expr}, %aux_buf, %gamoff_{q}, %sqoff_{q}) "
            ": (buffer, i32, buffer, i32, buffer, i32, buffer, i32, buffer, i32, i32)"
        )

    e("  %i_z0 = scalar.constant 0 : i32")
    if use_inplace:
        assert blk_per_chk == 12
        e("  %i4608 = scalar.constant 4608 : i32")
        e("  %i4736 = scalar.constant 4736 : i32")
        e("  %i5184 = scalar.constant 5184 : i32")
        e("  %i5248 = scalar.constant 5248 : i32")
        e("  %i5472 = scalar.constant 5472 : i32")
        e("  %o_4608 = scalar.addi %o_slot_off_i, %i4608 : i32")
        e("  %o_4736 = scalar.addi %o_slot_off_i, %i4736 : i32")
        e("  %o_5184 = scalar.addi %o_slot_off_i, %i5184 : i32")
        e("  %o_5248 = scalar.addi %o_slot_off_i, %i5248 : i32")
        e("  %o_5472 = scalar.addi %o_slot_off_i, %i5472 : i32")
        _emit_quad_call(0, "%out_buf", "%o_4736")
        _emit_quad_call(1, "%out_buf", "%o_5248")
        e("  low.invoke @pack_8blks_bf16_to_bfp8(%out_buf, %o_4736, %out_buf, %o_4608) : (buffer, i32, buffer, i32)")
        _emit_quad_call(2, "%out_buf", "%o_5248")
        e("  low.invoke @pack_4blks_z4_bf16_to_bfp8(%out_buf, %o_5248, %out_buf, %o_5184) : (buffer, i32, buffer, i32)")
        ss_off_sym = "%o_5472"
    else:
        assert blk_per_chk == 8
        e(f"  %i_mg0 = scalar.constant {mg_aux_off} : i32")
        e(f"  %i_mg1 = scalar.constant {mg_aux_off + 512} : i32")
        e("  %i3072 = scalar.constant 3072 : i32")
        e("  %i3648 = scalar.constant 3648 : i32")
        e("  %o_3072 = scalar.addi %o_slot_off_i, %i3072 : i32")
        e("  %o_3648 = scalar.addi %o_slot_off_i, %i3648 : i32")
        _emit_quad_call(0, "%aux_buf", "%i_mg0")
        _emit_quad_call(1, "%aux_buf", "%i_mg1")
        e("  low.invoke @pack_8blks_bf16_to_bfp8(%aux_buf, %i_mg0, %out_buf, %o_3072) : (buffer, i32, buffer, i32)")
        ss_off_sym = "%o_3648"

    e("  %is_last = index.cmp eq, %chk_idx, %c_last : index")
    e("  scf.if %is_last {")
    e(f"    low.invoke @hcwr_rowsum_sq_low(%aux_buf, %i_sqbase, %out_buf, {ss_off_sym}) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def generate_pair_dense_hcwr(M: int = 3840, N: int = 1024, K: int = 1536, kernel_name: str = "nc16_4k_dense_hcwr_m3840_n1024_k1536") -> str:
    assert N in (512, 1024) and K % K_BLK == 0
    M_tile = 4 * M_BLK * 16  # 192
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // K_BLK
    k_steps = K_BLK // 8  # 32
    n_strips = N // 128   # 4 or 8
    n_b_recs = n_k * n_strips
    assert n_b_recs <= 48, f"n_b_recs={n_b_recs} > 48"
    c_bf16_bytes = M_BLK * n_strips * 512  # 6,144 B (N=512) or 12,288 B (N=1024)
    ep_chunks = (M_BLK * n_strips * 4) // 12  # 4 or 8

    a_i32, b_i32, o_i32 = A_PKT_BYTES // 4, B_REC_BYTES // 4, OUT_PKT_BYTES // 4
    ta, tb, to = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{o_i32}xi32>"
    total_a_iters = n_mo * n_k
    total_s_col = 2 + n_mo * ep_chunks * 4
    total_o_pair = n_mo * ep_chunks * 2

    L: list[str] = []
    e = L.append
    e(f"// 32-core 4K-Fuse Pair-Split (ev=B, od=S) Dense GEMM + HC-Write + HC-Read-BFP8 (M={M}, N={N}, K={K}, 0-ERT!)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    c_row_stride = n_strips * 512
    gd._emit_unrolled_dense_uk(L, "tile", "v3_uk_mmul", k_steps, M_BLK, A_STRIP_BYTES, c_row_stride, is_mmul=True)
    gd._emit_unrolled_dense_uk(L, "tile", "v3_uk_acc", k_steps, M_BLK, A_STRIP_BYTES, c_row_stride, is_mmul=False)
    _emit_epilogue_ops(L, "tile", M_BLK, n_strips, OUT_PKT_BYTES, blk_per_chk=12, sc_aux_off=2048, sq_aux_off=2176, mg_aux_off=-1)

    # Pure Shim MM2S ingress helpers (100% flat scf.for -> 0 ERT!)
    e(f"func.def inline @p_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {A_PKT_BYTES} : offset")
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

    e(f"func.def inline @p_b_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_recs} : index")
    e(f"  %step = index.constant {B_REC_BYTES} : offset")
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

    e(f"func.def inline @p_s_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col} : index")
    e(f"  %step = index.constant {B_REC_BYTES} : offset")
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

    # Combined B-then-S ingress on MM2S_1 for cols 2..5 (two clean sequential single-channel loops!)
    e(f"func.def inline @p_bs_ing_seq(%bsrc: buffer, %bbase: offset, %bdst: channel<{tb}>, %ssrc: buffer, %sbase: offset, %sdst: channel<{tb}>) {{")
    e(f"  func.call @p_b_ing(%bsrc, %bbase, %bdst) : (buffer, offset, channel<{tb}>)")
    e(f"  func.call @p_s_ing(%ssrc, %sbase, %sdst) : (buffer, offset, channel<{tb}>)")
    e("  func.return")
    e("}")

    # 100% pure retained-replay B distributor (IDENTICAL to proven v3_b_replay_dist2!)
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
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_b_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_b_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    # 100% pure streaming S_old distributor (od_0 = r=1, od_1 = r=3)
    e(f"func.def inline @p_s_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {total_s_col // 2} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    e(f"    %r0, %v0 = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    e(f"    %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"    %r1, %v1 = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    e(f"    %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_pair_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_pair_egress(%src: channel<{to}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e(f"  %step = index.constant {OUT_PKT_BYTES} : offset")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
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

    # Clean 4-buffer signature: (%a_in, %b_in, %s_in, %fused_out)!
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %b_in: buffer, %s_in: buffer, %fused_out: buffer) {{")
    e("  %au, %bu, %su, %fu = buffer.assume.noalias %a_in, %b_in, %s_in, %fused_out : buffer, buffer, buffer, buffer")
    e("  %ag, %bg, %sg, %fg = buffer.assume.alignment %au, %bu, %su, %fu {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtb = index.constant {n_b_recs} : index")
    mt_s_cap = 8
    mt_o_cap = 4
    e(f"  %cap_mts = index.constant {mt_s_cap} : index")
    e(f"  %cap_mto = index.constant {mt_o_cap} : index")
    e(f"  %sz_a2 = index.constant {2 * A_PKT_BYTES} : offset")
    e(f"  %sz_mtb = index.constant {n_b_recs * B_REC_BYTES} : offset")
    e(f"  %sz_mts = index.constant {mt_s_cap * B_REC_BYTES} : offset")
    e(f"  %sz_b2 = index.constant {2 * B_REC_BYTES} : offset")
    e(f"  %sz_c = index.constant {c_bf16_bytes} : offset")
    e(f"  %sz_o1 = index.constant {OUT_PKT_BYTES} : offset")
    e(f"  %sz_o2 = index.constant {2 * OUT_PKT_BYTES} : offset")
    e(f"  %sz_mto = index.constant {mt_o_cap * OUT_PKT_BYTES} : offset")
    e("  %sz_aux = index.constant 3712 : offset")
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
        e(f"  %mt_sv_{col} = buffer.view %mt_s_{col}[%o] : buffer -> view<{mt_s_cap}x{b_i32}xi32>")
        e(f"  %mt_sch_{col} = channel.bind<fifo> %mt_sv_{col}, %cap_mts : view<{mt_s_cap}x{b_i32}xi32>, index -> channel<{tb}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_op_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mto : buffer")
            e(f"  %mt_opv_{pid} = buffer.view %mt_op_{pid}[%o] : buffer -> view<{mt_o_cap}x{o_i32}xi32>")
            e(f"  %mt_opch_{pid} = channel.bind<fifo> %mt_opv_{pid}, %cap_mto : view<{mt_o_cap}x{o_i32}xi32>, index -> channel<{to}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_a2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_c : buffer")
            if is_ev:
                e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
                e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
                e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
            else:
                e(f"  %sl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
                e(f"  %sv_{tid} = buffer.view %sl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
                e(f"  %sch_{tid} = channel.bind<fifo> %sv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {'%sz_o2' if is_ev else '%sz_o1'} : buffer")
            e(f"  %auxl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_aux : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if is_ev:
                e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<2x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{o_i32}xi32>, index -> channel<{to}>")

    # A ingress & 8-way broadcast (cols 2..5 MM2S_0)
    a_row_stride = total_a_iters * A_PKT_BYTES
    ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch8_tys}) }}")

    # B + S ingress (100% 0-ERT flat scf.for on all 8 cols!) & pure MemTile distributors
    mt_b_bytes = n_b_recs * B_REC_BYTES
    s_col_bytes = total_s_col * B_REC_BYTES
    for col in range(8):
        t0, t1, t2, t3 = col * 4 + 0, col * 4 + 1, col * 4 + 2, col * 4 + 3
        e(f"  %b_coff_{col} = index.constant {col * mt_b_bytes} : offset")
        e(f"  %s_coff_{col} = index.constant {col * s_col_bytes} : offset")
        if col in (0, 1, 6, 7):
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_ing(%bg, %b_coff_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_ing(%sg, %s_coff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{tb}>) }}")
        else:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_bs_ing_seq(%bg, %b_coff_{col}, %mt_bch_{col}, %sg, %s_coff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{tb}>, buffer, offset, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_replay_dist2(%mt_bch_{col}, %bch_{t0}, %bch_{t2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_dist2(%mt_sch_{col}, %sch_{t1}, %sch_{t3}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")

    pair_out_bytes = total_o_pair * OUT_PKT_BYTES
    for col in range(8):
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %o_poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_pair_fwd(%och_{ev_tid}, %mt_opch_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_pair_egress(%mt_opch_{pid}, %fg, %o_poff_{pid}) : (channel<{to}>, buffer, offset) }}")

    # 32 compute workers: Pair-Split (ev owns bl, od owns sl; BOTH share bl for GEMM & sl for Epilogue!)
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
            e("    %c6 = index.constant 6 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c18 = index.constant 18 : index")
            e("    %c512 = index.constant 512 : index")  # 2,048 B / 4 = 512 i32 (gamma!)
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %ns = index.constant {n_strips} : index")
            e(f"    %nchk = index.constant {ep_chunks} : index")
            e(f"    %i_apkt = scalar.constant {A_PKT_BYTES} : i32")
            e(f"    %i_bpkt = scalar.constant {B_REC_BYTES} : i32")
            e(f"    %i_opkt = scalar.constant {OUT_PKT_BYTES} : i32")
            e("    %o2048 = index.constant 2048 : offset")
            e("    %o2176 = index.constant 2176 : offset")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_1 = scalar.constant 1 : i32")
            e("    %i_16 = scalar.constant 16 : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")

            # 1-shot header load: od acquires hdr on sch_{od} (slot 0), BOTH copy gamma + double sc_u16 -> sc_i32!
            e(f"    %aux_gam_i32 = buffer.view %auxl_{tid}[%o] : buffer -> view<512xi32>")
            e(f"    %aux_sc_bf = buffer.view %auxl_{tid}[%o2048] : buffer -> view<64xbf16>")
            e(f"    %sq_v = buffer.view %auxl_{tid}[%o2176] : buffer -> view<6x64xf32>")
            e(f"    %hdr_gam_src = buffer.view %sl_{od_tid}[%o] : buffer -> view<512xi32>")
            e(f"    %hdr_sc_src = buffer.view %sl_{od_tid}[%o2048] : buffer -> view<32xbf16>")
            if not is_ev:
                e(f"    %hr, %hv = channel.acquire %sch_{od_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"    %whs, %whsv = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whs : write<tile<1xi32>>")
            else:
                e(f"    %rhs, %rhsv = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("    scf.for %hi = [%c0 to %c512 step %c16] {")
            e("      %v16 = vector.load %hdr_gam_src[%hi] : view<512xi32> -> vector<16xi32>")
            e("      vector.store %v16, %aux_gam_i32[%hi] : vector<16xi32>, view<512xi32>")
            e("    }")
            e("    scf.for %si_h = [%c0 to %c18 step %c1] {")
            e("      %sv_h = view.load %hdr_sc_src[%si_h] : view<32xbf16> -> bf16")
            e("      %si_2 = index.mul %si_h, %c2 : index")
            e("      %si_2p1 = index.add %si_2, %c1 : index")
            e("      view.store %sv_h, %aux_sc_bf[%si_2] : bf16, view<64xbf16>")
            e("      view.store %sv_h, %aux_sc_bf[%si_2p1] : bf16, view<64xbf16>")
            e("    }")
            if is_ev:
                e("    channel.release %rhs : read<tile<1xi32>>")
                e(f"    %whd, %whdv = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whd : write<tile<1xi32>>")
            else:
                e(f"    %rhd, %rhdv = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rhd : read<tile<1xi32>>")
                e(f"    channel.release %hr : read<{tb}>")

            # Main mo loop (branchless xori ring slot counters -> 0 index.rem! Peeled ki=0 -> 0 scf.if in gi!)
            e("    %a_fin, %b_fin = scf.for %mo = [%c0 to %nmo step %c1](%ac_mo = %i_0 : i32, %bc_mo = %i_0 : i32) -> (i32, i32) {")
            e("      scf.for %si = [%c0 to %c6 step %c1] {")
            e("        vector.store %z64f, %sq_v[%si, %c0] : vector<64xf32>, view<6x64xf32>")
            e("      }")
            # Phase 1a: Peeled ki == 0 (mmul, ZERO scf.if inside gi loop!)
            e(f"      %ar0, %av0 = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("      %a_off0 = scalar.muli %ac_mo, %i_apkt : i32")
            e("      %ac_k1 = scalar.xori %ac_mo, %i_1 : i32")
            e("      %bc_k1 = scf.for %gi0 = [%c0 to %ns step %c1](%bc_g0 = %bc_mo : i32) -> (i32) {")
            e("        %b_off0 = scalar.muli %bc_g0, %i_bpkt : i32")
            e("        %gi0_i = index.cast %gi0 : index to i32")
            e("        %c_off0 = scalar.muli %gi0_i, %i_512 : i32")
            if is_ev:
                e(f"        %br0, %bv0 = channel.acquire %bch_{ev_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        %wbs0, %wbsv0 = channel.reserve %srch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbs0 : write<tile<1xi32>>")
            else:
                e(f"        %rbs0, %rbsv0 = channel.acquire %srch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"        low.invoke @v3_uk_mmul(%al_{tid}, %a_off0, %bl_{ev_tid}, %b_off0, %cl_{tid}, %c_off0) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"        %rbd0, %rbdv0 = channel.acquire %sdch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rbd0 : read<tile<1xi32>>")
                e(f"        channel.release %br0 : read<{tb}>")
            else:
                e("        channel.release %rbs0 : read<tile<1xi32>>")
                e(f"        %wbd0, %wbdv0 = channel.reserve %sdch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbd0 : write<tile<1xi32>>")
            e("        %bc_g0n = scalar.xori %bc_g0, %i_1 : i32")
            e("        scf.yield %bc_g0n : i32")
            e("      }")
            e(f"      channel.release %ar0 : read<{ta}>")

            # Phase 1b: ki = 1 .. n_k - 1 (acc, ZERO scf.if inside gi loop!)
            e("      %ac_nxt, %bc_nxt = scf.for %ki = [%c1 to %nk step %c1](%ac_k = %ac_k1 : i32, %bc_k = %bc_k1 : i32) -> (i32, i32) {")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %a_slot_off = scalar.muli %ac_k, %i_apkt : i32")
            e("        %bc_kn = scf.for %gi = [%c0 to %ns step %c1](%bc_g = %bc_k : i32) -> (i32) {")
            e("          %b_slot_off = scalar.muli %bc_g, %i_bpkt : i32")
            e("          %gi_i = index.cast %gi : index to i32")
            e("          %c_off = scalar.muli %gi_i, %i_512 : i32")
            if is_ev:
                e(f"          %br, %bv = channel.acquire %bch_{ev_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"          %wbs, %wbsv = channel.reserve %srch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbs : write<tile<1xi32>>")
            else:
                e(f"          %rbs, %rbsv = channel.acquire %srch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"          low.invoke @v3_uk_acc(%al_{tid}, %a_slot_off, %bl_{ev_tid}, %b_slot_off, %cl_{tid}, %c_off) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"          %rbd, %rbdv = channel.acquire %sdch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("          channel.release %rbd : read<tile<1xi32>>")
                e(f"          channel.release %br : read<{tb}>")
            else:
                e("          channel.release %rbs : read<tile<1xi32>>")
                e(f"          %wbd, %wbdv = channel.reserve %sdch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbd : write<tile<1xi32>>")
            e("          %bc_gn = scalar.xori %bc_g, %i_1 : i32")
            e("          scf.yield %bc_gn : i32")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("        %ac_kn = scalar.xori %ac_k, %i_1 : i32")
            e("        scf.yield %ac_kn, %bc_kn : i32, i32")
            e("      }")

            # Phase 2: Parallel Shared-S Epilogue with o_cap=2 double-buffered egress on ev!
            # Since ev emits 2 packets per chunk (ev -> slot 0, od -> slot 1), slot parity is FIXED:
            #   ow0 ALWAYS lands in ol_ev slot 0 (offset 0), ow1 ALWAYS lands in ol_ev slot 1 (offset OUT_PKT_BYTES)!
            e("      scf.for %p = [%c0 to %nchk step %c1] {")
            if is_ev:
                e(f"        %ow0, %ov0 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rse, %rsev = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{ev_tid}, %sl_{od_tid}, %i_bpkt, %ol_{ev_tid}, %i_0, %auxl_{ev_tid}, %p) : (buffer, buffer, i32, buffer, i32, buffer, index)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        %wse, %wsev = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wse : write<tile<1xi32>>")
                e(f"        channel.publish %ow0 : write<{to}>")
                # Immediately reserve slot 1 (o_cap=2 -> 0 stall while slot 0 drains over DMA!) and copy od's packet!
                e(f"        %ow1, %ov1 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rc_od, %rc_odv = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        low.invoke @hcw_copy_out(%ol_{od_tid}, %ol_{ev_tid}, %i_opkt) : (buffer, buffer, i32)")
                e("        channel.release %rc_od : read<tile<1xi32>>")
                e(f"        %wd_o, %wd_ov = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wd_o : write<tile<1xi32>>")
                e(f"        channel.publish %ow1 : write<{to}>")
            else:
                e(f"        %sre, %sve = channel.acquire %sch_{od_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        %wse, %wsev = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wse : write<tile<1xi32>>")
                e(f"        %sro, %svo = channel.acquire %sch_{od_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{od_tid}, %sl_{od_tid}, %i_0, %ol_{od_tid}, %i_0, %auxl_{od_tid}, %p) : (buffer, buffer, i32, buffer, i32, buffer, index)")
                e(f"        %rse, %rsev = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        channel.release %sre : read<{tb}>")
                e(f"        channel.release %sro : read<{tb}>")
                e(f"        %ws_o, %ws_ov = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %ws_o : write<tile<1xi32>>")
                e(f"        %rd_o, %rd_ov = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rd_o : read<tile<1xi32>>")
            e("      }")
            e("      scf.yield %ac_nxt, %bc_nxt : i32, i32")
            e("    }")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Strike 5 Wide-N spr=2 Fused HCWR (M_BLK=2, 8-block zero-pad chunks!)
#   - GDP wo (32L): N=1536, K=1536 (2 slices vs 3 -> -33.3% A DRAM = -1.81 GB!)
#   - DSA wo (8L) : N=1024, K=3072 (3 slices vs 6 -> -50.0% A DRAM = -2.71 GB!)
#   - Zero BFP8 padding waste (OUT_PKT = 3,776 B = 3,072 S + 576 bfp8 + 128 ss)
#   - Total DRAM saved across 40 wo layers @ B=32768: 5.6+ GB!
# ---------------------------------------------------------------------------
WIDE_M_BLK = 2
WIDE_A_PKT_BYTES = WIDE_M_BLK * A_STRIP_BYTES   # 9,216 B
WIDE_B_REC_BYTES = 2 * B_REC_BYTES              # 9,216 B (spr=2 contiguous N-strips!)
WIDE_S_REC_BYTES = 8 * 3 * 128                  # 3,072 B (8 blocks x 3 streams x 128 B)
WIDE_OUT_PKT_BYTES = 3072 + 576 + 128           # 3,776 B (0 padding!)


def pack_pair_dense_b_wide(W_nxk: np.ndarray, k_blk: int = K_BLK) -> np.ndarray:
    """Pack W [N, K] (N in {1024, 1536}) -> [8_col, n_k, n_strips/2, 2_spr, k_blk/8, 2_nh, 8_n, 9]."""
    N, K = W_nxk.shape
    assert N in (1024, 1536) and K % k_blk == 0
    return pack_pair_dense_b(W_nxk, k_blk)  # Identical contiguous memory order!


def pack_pair_sin_and_hdr_wide(
    S_old: np.ndarray,           # [M, 3, N] f32
    write_logit: np.ndarray,     # [3] f32
    ret_logit: np.ndarray,       # [3] f32
    read_logit: np.ndarray,      # [3] f32
    norm_w: np.ndarray,          # [N] f32
) -> np.ndarray:
    """Pack S_old + 2-packet header (gamma + sc) into [8_col, 4 + n_mo*ep_chunks*4, 3072] uint8."""
    M, S, N = S_old.shape
    assert S == 3 and N in (1024, 1536)
    n_strips = N // 128                  # 8 or 12
    n_blks = WIDE_M_BLK * n_strips * 4   # 64 or 96
    ep_chunks = n_blks // 8              # 8 or 12
    M_tile = 4 * WIDE_M_BLK * 16         # 128
    assert M % M_tile == 0
    n_mo = M // M_tile

    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    ww = (2.0 * sig(write_logit)).astype(np.float32)
    ret = (1.0 - 0.1 * sig(-ret_logit)).astype(np.float32)
    ra = sig(read_logit).astype(np.float32)

    s_bf = f32_to_bf16_u16(S_old).reshape(n_mo, 2, 2, WIDE_M_BLK, 2, 8, 3, 8, n_strips, 2, 8)
    s_ord = s_bf.transpose(7, 0, 2, 1, 3, 8, 4, 9, 6, 5, 10)
    s_chk = s_ord.reshape(8, n_mo, 2, 2, ep_chunks, 8, 3, 64)
    s_inter = np.ascontiguousarray(s_chk.transpose(0, 1, 4, 2, 3, 5, 6, 7)).view(np.uint8)
    s_inter = s_inter.reshape(8, n_mo * ep_chunks * 4, WIDE_S_REC_BYTES)

    nw_8 = f32_to_bf16_u16(norm_w).reshape(8, n_strips, 2, 8)
    sc_u16 = np.zeros(32, dtype=np.uint16)
    for i, v in enumerate([ret[0], ret[1], ret[2], ww[0], ww[1], ww[2], ra[0], ra[1], ra[2]]):
        hi, lo = _split_f32_bf16_pair(float(v))
        sc_u16[2 * i] = hi
        sc_u16[2 * i + 1] = lo

    col_pkts = np.zeros((8, 4 + n_mo * ep_chunks * 4, WIDE_S_REC_BYTES), dtype=np.uint8)
    for col in range(8):
        h0 = np.zeros(WIDE_S_REC_BYTES, dtype=np.uint8)
        g_blks = np.broadcast_to(nw_8[col, :, :, None, :], (n_strips, 2, 8, 8))
        g_u8 = np.ascontiguousarray(g_blks).view(np.uint8).ravel()
        h0[: len(g_u8)] = g_u8
        h1 = np.zeros(WIDE_S_REC_BYTES, dtype=np.uint8)
        h1[:64] = sc_u16.view(np.uint8)
        # 2 header packets per pair: p_s_dist2 delivers (h0, h1) to pair0 and (h0, h1) to pair1!
        col_pkts[col, 0] = h0
        col_pkts[col, 1] = h0
        col_pkts[col, 2] = h1
        col_pkts[col, 3] = h1
        col_pkts[col, 4:] = s_inter[col]
    return np.ascontiguousarray(col_pkts).ravel()


def unpack_pair_hcwr_out_wide(raw_u8: np.ndarray, M: int, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack Wide-N 8-block zero-pad HCWR output -> (S_new [M, 3, N], mix_gamma [M, N], partial_ss [M])."""
    n_strips = N // 128
    n_blks = WIDE_M_BLK * n_strips * 4
    ep_chunks = n_blks // 8
    M_tile = 4 * WIDE_M_BLK * 16
    n_mo = M // M_tile

    arr = raw_u8.reshape(8, 2, n_mo, ep_chunks, 2, WIDE_OUT_PKT_BYTES)
    s_u16 = arr[..., :3072].copy().view(np.uint16).reshape(8, 2, n_mo, ep_chunks, 2, 8, 3, 8, 8)
    s_blks = s_u16.transpose(0, 1, 2, 4, 3, 5, 6, 7, 8).reshape(8, 2, n_mo, 2, WIDE_M_BLK, n_strips, 2, 2, 3, 8, 8)
    S_new = bf16_u16_to_f32(s_blks.transpose(2, 1, 3, 4, 6, 9, 8, 0, 5, 7, 10).reshape(M, 3, N))

    b8 = arr[..., 3072:3648].reshape(8, 2, n_mo, ep_chunks, 2, 8, 8, 9)
    exp = b8[..., 0].astype(np.int32)
    mant = b8[..., 1:].view(np.int8).astype(np.float32)
    dq = np.where(exp[..., None] == 0, 0.0, mant * np.ldexp(np.ones_like(exp, dtype=np.float32), exp - 133)[..., None])
    dq_blks = dq.transpose(0, 1, 2, 4, 3, 5, 6, 7).reshape(8, 2, n_mo, 2, WIDE_M_BLK, n_strips, 2, 2, 8, 8)
    mix_gamma = np.ascontiguousarray(dq_blks.transpose(2, 1, 3, 4, 6, 8, 0, 5, 7, 9).reshape(M, N))

    ss_last = arr[:, :, :, ep_chunks - 1, :, 3648:3776].copy().view(np.float32).reshape(8, 2, n_mo, 2, 32)
    partial_ss = np.ascontiguousarray(ss_last.sum(axis=0).transpose(1, 0, 2, 3).reshape(M))
    return S_new, mix_gamma, partial_ss


def generate_pair_dense_hcwr_wide(
    M: int = 8192,
    N: int = 1536,
    K: int = 1536,
    kernel_name: str = "nc16_4k_dense_hcwr_wide_m8192_n1536_k1536",
) -> str:
    """Strike 5 Wide-N spr=2 Fused HCWR (M_BLK=2, 8-block zero-pad chunks, o_cap=2, 0 spills)."""
    assert N in (1024, 1536) and K % K_BLK == 0
    M_tile = 4 * WIDE_M_BLK * 16  # 128
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // K_BLK
    k_steps = K_BLK // 8          # 32
    n_strips = N // 128           # 8 or 12
    n_b_groups = n_strips // 2    # 4 or 6 (spr=2)
    n_b_recs = n_k * n_b_groups   # 36 (GDP N=1536,K=1536) or 48 (DSA N=1024,K=3072)
    assert n_b_recs <= 48
    c_bf16_bytes = WIDE_M_BLK * n_strips * 512  # 8,192 B (N=1024) or 12,288 B (N=1536)
    ep_chunks = (WIDE_M_BLK * n_strips * 4) // 8  # 8 or 12

    a_i32 = WIDE_A_PKT_BYTES // 4
    b_i32 = WIDE_B_REC_BYTES // 4
    s_i32 = WIDE_S_REC_BYTES // 4
    o_i32 = WIDE_OUT_PKT_BYTES // 4
    ta, tb, ts, to = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{s_i32}xi32>", f"tile<{o_i32}xi32>"
    total_a_iters = n_mo * n_k
    total_s_col = 4 + n_mo * ep_chunks * 4
    total_o_pair = n_mo * ep_chunks * 2

    # aux_buf layout (5,248 B):
    #   [   0..3072): gamma_8x8[24, 64] BF16
    #   [3072..3200): sc_pair[32] i32
    #   [3200..4224): sq_acc[4, 64] FP32
    #   [4224..5248): mg_bf[8, 64] BF16
    aux_bytes = 5248
    gam_i32_cnt = (n_strips * 2 * 128) // 4  # 512 (N=1024) or 768 (N=1536)

    # MemTile capacities tuned to fit <= 524,288 B AND <= 256 Shim BD repeats/slot!
    mt_b_bytes = n_b_recs * WIDE_B_REC_BYTES
    mt_s_cap = 4
    mt_o_cap = 4
    assert total_o_pair <= mt_o_cap * 256, f"total_o_pair={total_o_pair} exceeds Shim S2MM limit {mt_o_cap * 256}"
    mt_tot = mt_b_bytes + 2 * WIDE_A_PKT_BYTES + mt_s_cap * WIDE_S_REC_BYTES + 2 * mt_o_cap * WIDE_OUT_PKT_BYTES
    assert mt_tot <= 524288, f"Wide HCWR MemTile overflow: {mt_tot}"

    L: list[str] = []
    e = L.append
    e(f"// Strike 5 Wide-N spr=2 Fused HCWR (M={M}, N={N}, K={K}, M_BLK=2, MT={mt_tot}B, o_cap=2, 0-ERT!)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    c_row_stride = n_strips * 512
    gd._emit_unrolled_dense_uk(L, "tile", "v3_uk_mmul", k_steps, WIDE_M_BLK, A_STRIP_BYTES, c_row_stride, is_mmul=True)
    gd._emit_unrolled_dense_uk(L, "tile", "v3_uk_acc", k_steps, WIDE_M_BLK, A_STRIP_BYTES, c_row_stride, is_mmul=False)
    _emit_epilogue_ops(
        L, "tile", WIDE_M_BLK, n_strips, WIDE_OUT_PKT_BYTES,
        blk_per_chk=8, sc_aux_off=3072, sq_aux_off=3200, mg_aux_off=4224,
    )

    e(f"func.def inline @p_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {WIDE_A_PKT_BYTES} : offset")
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

    e(f"func.def inline @p_b_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_recs} : index")
    e(f"  %step = index.constant {WIDE_B_REC_BYTES} : offset")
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

    e(f"func.def inline @p_s_ing(%src: buffer, %base: offset, %dst: channel<{ts}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col} : index")
    e(f"  %step = index.constant {WIDE_S_REC_BYTES} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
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
    e(f"  %ng = index.constant {total_s_col // 2} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    e(f"    %r0, %v0 = channel.acquire %src : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
    e(f"    %w0, %dv0 = channel.reserve %d0 : channel<{ts}> -> (write<{ts}>, view<{s_i32}xi32>)")
    e(f"    channel.copy %r0 -> %w0 : read<{ts}>, write<{ts}>")
    e(f"    %r1, %v1 = channel.acquire %src : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
    e(f"    %w1, %dv1 = channel.reserve %d1 : channel<{ts}> -> (write<{ts}>, view<{s_i32}xi32>)")
    e(f"    channel.copy %r1 -> %w1 : read<{ts}>, write<{ts}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_pair_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_pair_egress(%src: channel<{to}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e(f"  %step = index.constant {WIDE_OUT_PKT_BYTES} : offset")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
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

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %b_in: buffer, %s_in: buffer, %fused_out: buffer) {{")
    e("  %au, %bu, %su, %fu = buffer.assume.noalias %a_in, %b_in, %s_in, %fused_out : buffer, buffer, buffer, buffer")
    e("  %ag, %bg, %sg, %fg = buffer.assume.alignment %au, %bu, %su, %fu {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtb = index.constant {n_b_recs} : index")
    e(f"  %cap_mts = index.constant {mt_s_cap} : index")
    e(f"  %cap_mto = index.constant {mt_o_cap} : index")
    e(f"  %sz_a2 = index.constant {2 * WIDE_A_PKT_BYTES} : offset")
    e(f"  %sz_mtb = index.constant {mt_b_bytes} : offset")
    e(f"  %sz_mts = index.constant {mt_s_cap * WIDE_S_REC_BYTES} : offset")
    e(f"  %sz_b2 = index.constant {2 * WIDE_B_REC_BYTES} : offset")
    e(f"  %sz_s2 = index.constant {2 * WIDE_S_REC_BYTES} : offset")
    e(f"  %sz_c = index.constant {c_bf16_bytes} : offset")
    e(f"  %sz_o1 = index.constant {WIDE_OUT_PKT_BYTES} : offset")
    e(f"  %sz_o2 = index.constant {2 * WIDE_OUT_PKT_BYTES} : offset")
    e(f"  %sz_mto = index.constant {mt_o_cap * WIDE_OUT_PKT_BYTES} : offset")
    e(f"  %sz_aux = index.constant {aux_bytes} : offset")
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
            e(f"  %mt_op_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mto : buffer")
            e(f"  %mt_opv_{pid} = buffer.view %mt_op_{pid}[%o] : buffer -> view<{mt_o_cap}x{o_i32}xi32>")
            e(f"  %mt_opch_{pid} = channel.bind<fifo> %mt_opv_{pid}, %cap_mto : view<{mt_o_cap}x{o_i32}xi32>, index -> channel<{to}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_a2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_c : buffer")
            if is_ev:
                e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
                e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
                e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
            else:
                e(f"  %sl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_s2 : buffer")
                e(f"  %sv_{tid} = buffer.view %sl_{tid}[%o] : buffer -> view<2x{s_i32}xi32>")
                e(f"  %sch_{tid} = channel.bind<fifo> %sv_{tid}, %cap2 : view<2x{s_i32}xi32>, index -> channel<{ts}>")
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {'%sz_o2' if is_ev else '%sz_o1'} : buffer")
            e(f"  %auxl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_aux : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if is_ev:
                e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<2x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{o_i32}xi32>, index -> channel<{to}>")

    a_row_stride = total_a_iters * WIDE_A_PKT_BYTES
    ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch8_tys}) }}")

    s_col_bytes = total_s_col * WIDE_S_REC_BYTES
    for col in range(8):
        t0, t1, t2, t3 = col * 4 + 0, col * 4 + 1, col * 4 + 2, col * 4 + 3
        e(f"  %b_coff_{col} = index.constant {col * mt_b_bytes} : offset")
        e(f"  %s_coff_{col} = index.constant {col * s_col_bytes} : offset")
        if col in (0, 1, 6, 7):
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_ing(%bg, %b_coff_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_ing(%sg, %s_coff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{ts}>) }}")
        else:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_bs_ing_seq(%bg, %b_coff_{col}, %mt_bch_{col}, %sg, %s_coff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{tb}>, buffer, offset, channel<{ts}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_replay_dist2(%mt_bch_{col}, %bch_{t0}, %bch_{t2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_dist2(%mt_sch_{col}, %sch_{t1}, %sch_{t3}) : (channel<{ts}>, channel<{ts}>, channel<{ts}>) }}")

    pair_out_bytes = total_o_pair * WIDE_OUT_PKT_BYTES
    for col in range(8):
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %o_poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_pair_fwd(%och_{ev_tid}, %mt_opch_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_pair_egress(%mt_opch_{pid}, %fg, %o_poff_{pid}) : (channel<{to}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            ev_tid = col * 4 + (r & ~1)
            od_tid = col * 4 + (r | 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c18 = index.constant 18 : index")
            e(f"    %cgam = index.constant {gam_i32_cnt} : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nbg = index.constant {n_b_groups} : index")
            e(f"    %nchk = index.constant {ep_chunks} : index")
            e(f"    %i_apkt = scalar.constant {WIDE_A_PKT_BYTES} : i32")
            e(f"    %i_bpkt = scalar.constant {WIDE_B_REC_BYTES} : i32")
            e(f"    %i_bsub = scalar.constant {B_REC_BYTES} : i32")
            e(f"    %i_spkt = scalar.constant {WIDE_S_REC_BYTES} : i32")
            e(f"    %i_opkt = scalar.constant {WIDE_OUT_PKT_BYTES} : i32")
            e("    %o3072 = index.constant 3072 : offset")
            e("    %o3200 = index.constant 3200 : offset")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_1 = scalar.constant 1 : i32")
            e("    %i_16 = scalar.constant 16 : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %i_1024 = scalar.constant 1024 : i32")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")

            # 2-packet header load: hdr0 (slot 0) = gamma, hdr1 (slot 1) = sc_u16!
            # After 2 headers, ring slot parity resets cleanly -> ev_pkt = slot 0 (0), od_pkt = slot 1 (3072)!
            e(f"    %aux_gam_i32 = buffer.view %auxl_{tid}[%o] : buffer -> view<{gam_i32_cnt}xi32>")
            e(f"    %aux_sc_bf = buffer.view %auxl_{tid}[%o3072] : buffer -> view<64xbf16>")
            e(f"    %sq_v = buffer.view %auxl_{tid}[%o3200] : buffer -> view<4x64xf32>")
            e(f"    %hdr_gam_src = buffer.view %sl_{od_tid}[%o] : buffer -> view<{gam_i32_cnt}xi32>")
            e(f"    %hdr_sc_src = buffer.view %sl_{od_tid}[%o3072] : buffer -> view<32xbf16>")
            if not is_ev:
                e(f"    %hr0, %hv0 = channel.acquire %sch_{od_tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %whs0, %whsv0 = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whs0 : write<tile<1xi32>>")
            else:
                e(f"    %rhs0, %rhsv0 = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("    scf.for %hi = [%c0 to %cgam step %c16] {")
            e(f"      %v16 = vector.load %hdr_gam_src[%hi] : view<{gam_i32_cnt}xi32> -> vector<16xi32>")
            e(f"      vector.store %v16, %aux_gam_i32[%hi] : vector<16xi32>, view<{gam_i32_cnt}xi32>")
            e("    }")
            if is_ev:
                e("    channel.release %rhs0 : read<tile<1xi32>>")
                e(f"    %whd0, %whdv0 = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whd0 : write<tile<1xi32>>")
                e(f"    %rhs1, %rhsv1 = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            else:
                e(f"    %rhd0, %rhdv0 = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rhd0 : read<tile<1xi32>>")
                e(f"    channel.release %hr0 : read<{ts}>")
                e(f"    %hr1, %hv1 = channel.acquire %sch_{od_tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %whs1, %whsv1 = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whs1 : write<tile<1xi32>>")
            e("    scf.for %si_h = [%c0 to %c18 step %c1] {")
            e("      %sv_h = view.load %hdr_sc_src[%si_h] : view<32xbf16> -> bf16")
            e("      %si_2 = index.mul %si_h, %c2 : index")
            e("      %si_2p1 = index.add %si_2, %c1 : index")
            e("      view.store %sv_h, %aux_sc_bf[%si_2] : bf16, view<64xbf16>")
            e("      view.store %sv_h, %aux_sc_bf[%si_2p1] : bf16, view<64xbf16>")
            e("    }")
            if is_ev:
                e("    channel.release %rhs1 : read<tile<1xi32>>")
                e(f"    %whd1, %whdv1 = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whd1 : write<tile<1xi32>>")
            else:
                e(f"    %rhd1, %rhdv1 = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rhd1 : read<tile<1xi32>>")
                e(f"    channel.release %hr1 : read<{ts}>")

            e("    %a_fin, %b_fin = scf.for %mo = [%c0 to %nmo step %c1](%ac_mo = %i_0 : i32, %bc_mo = %i_0 : i32) -> (i32, i32) {")
            e("      scf.for %si = [%c0 to %c4 step %c1] {")
            e("        vector.store %z64f, %sq_v[%si, %c0] : vector<64xf32>, view<4x64xf32>")
            e("      }")
            # Phase 1a: Peeled ki == 0 (spr=2 -> 2 strips per b_rec!)
            e(f"      %ar0, %av0 = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("      %a_off0 = scalar.muli %ac_mo, %i_apkt : i32")
            e("      %ac_k1 = scalar.xori %ac_mo, %i_1 : i32")
            e("      %bc_k1 = scf.for %gi0 = [%c0 to %nbg step %c1](%bc_g0 = %bc_mo : i32) -> (i32) {")
            e("        %b_off0a = scalar.muli %bc_g0, %i_bpkt : i32")
            e("        %b_off0b = scalar.addi %b_off0a, %i_bsub : i32")
            e("        %gi0_i = index.cast %gi0 : index to i32")
            e("        %c_off0a = scalar.muli %gi0_i, %i_1024 : i32")
            e("        %c_off0b = scalar.addi %c_off0a, %i_512 : i32")
            if is_ev:
                e(f"        %br0, %bv0 = channel.acquire %bch_{ev_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        %wbs0, %wbsv0 = channel.reserve %srch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbs0 : write<tile<1xi32>>")
            else:
                e(f"        %rbs0, %rbsv0 = channel.acquire %srch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"        low.invoke @v3_uk_mmul(%al_{tid}, %a_off0, %bl_{ev_tid}, %b_off0a, %cl_{tid}, %c_off0a) : (buffer, i32, buffer, i32, buffer, i32)")
            e(f"        low.invoke @v3_uk_mmul(%al_{tid}, %a_off0, %bl_{ev_tid}, %b_off0b, %cl_{tid}, %c_off0b) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"        %rbd0, %rbdv0 = channel.acquire %sdch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rbd0 : read<tile<1xi32>>")
                e(f"        channel.release %br0 : read<{tb}>")
            else:
                e("        channel.release %rbs0 : read<tile<1xi32>>")
                e(f"        %wbd0, %wbdv0 = channel.reserve %sdch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbd0 : write<tile<1xi32>>")
            e("        %bc_g0n = scalar.xori %bc_g0, %i_1 : i32")
            e("        scf.yield %bc_g0n : i32")
            e("      }")
            e(f"      channel.release %ar0 : read<{ta}>")

            # Phase 1b: ki = 1 .. n_k - 1
            e("      %ac_nxt, %bc_nxt = scf.for %ki = [%c1 to %nk step %c1](%ac_k = %ac_k1 : i32, %bc_k = %bc_k1 : i32) -> (i32, i32) {")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %a_slot_off = scalar.muli %ac_k, %i_apkt : i32")
            e("        %bc_kn = scf.for %gi = [%c0 to %nbg step %c1](%bc_g = %bc_k : i32) -> (i32) {")
            e("          %b_offa = scalar.muli %bc_g, %i_bpkt : i32")
            e("          %b_offb = scalar.addi %b_offa, %i_bsub : i32")
            e("          %gi_i = index.cast %gi : index to i32")
            e("          %c_offa = scalar.muli %gi_i, %i_1024 : i32")
            e("          %c_offb = scalar.addi %c_offa, %i_512 : i32")
            if is_ev:
                e(f"          %br, %bv = channel.acquire %bch_{ev_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"          %wbs, %wbsv = channel.reserve %srch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbs : write<tile<1xi32>>")
            else:
                e(f"          %rbs, %rbsv = channel.acquire %srch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"          low.invoke @v3_uk_acc(%al_{tid}, %a_slot_off, %bl_{ev_tid}, %b_offa, %cl_{tid}, %c_offa) : (buffer, i32, buffer, i32, buffer, i32)")
            e(f"          low.invoke @v3_uk_acc(%al_{tid}, %a_slot_off, %bl_{ev_tid}, %b_offb, %cl_{tid}, %c_offb) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"          %rbd, %rbdv = channel.acquire %sdch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("          channel.release %rbd : read<tile<1xi32>>")
                e(f"          channel.release %br : read<{tb}>")
            else:
                e("          channel.release %rbs : read<tile<1xi32>>")
                e(f"          %wbd, %wbdv = channel.reserve %sdch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbd : write<tile<1xi32>>")
            e("          %bc_gn = scalar.xori %bc_g, %i_1 : i32")
            e("          scf.yield %bc_gn : i32")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("        %ac_kn = scalar.xori %ac_k, %i_1 : i32")
            e("        scf.yield %ac_kn, %bc_kn : i32, i32")
            e("      }")

            # Phase 2: Parallel Shared-S Epilogue (ev_pkt = slot 0 [0 B], od_pkt = slot 1 [3072 B]!)
            e("      scf.for %p = [%c0 to %nchk step %c1] {")
            if is_ev:
                e(f"        %ow0, %ov0 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rse, %rsev = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{ev_tid}, %sl_{od_tid}, %i_0, %ol_{ev_tid}, %i_0, %auxl_{ev_tid}, %p) : (buffer, buffer, i32, buffer, i32, buffer, index)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        %wse, %wsev = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wse : write<tile<1xi32>>")
                e(f"        channel.publish %ow0 : write<{to}>")
                e(f"        %ow1, %ov1 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rc_od, %rc_odv = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        low.invoke @hcw_copy_out(%ol_{od_tid}, %ol_{ev_tid}, %i_opkt) : (buffer, buffer, i32)")
                e("        channel.release %rc_od : read<tile<1xi32>>")
                e(f"        %wd_o, %wd_ov = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wd_o : write<tile<1xi32>>")
                e(f"        channel.publish %ow1 : write<{to}>")
            else:
                e(f"        %sre, %sve = channel.acquire %sch_{od_tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"        %wse, %wsev = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wse : write<tile<1xi32>>")
                e(f"        %sro, %svo = channel.acquire %sch_{od_tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{od_tid}, %sl_{od_tid}, %i_spkt, %ol_{od_tid}, %i_0, %auxl_{od_tid}, %p) : (buffer, buffer, i32, buffer, i32, buffer, index)")
                e(f"        %rse, %rsev = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        channel.release %sre : read<{ts}>")
                e(f"        channel.release %sro : read<{ts}>")
                e(f"        %ws_o, %ws_ov = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %ws_o : write<tile<1xi32>>")
                e(f"        %rd_o, %rd_ov = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rd_o : read<tile<1xi32>>")
            e("      }")
            e("      scf.yield %ac_nxt, %bc_nxt : i32, i32")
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
    for M, N, K in [(3840, 1024, 1536), (11520, 1024, 1536), (15360, 512, 3072)]:
        name = f"nc16_4k_dense_hcwr_m{M}_n{N}_k{K}"
        src = generate_pair_dense_hcwr(M, N, K, name)
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")
    for M, N, K in [(4096, 1536, 1536), (5120, 1536, 1536), (4096, 1024, 3072), (8192, 1024, 3072)]:
        name = f"nc16_4k_dense_hcwr_wide_m{M}_n{N}_k{K}"
        src = generate_pair_dense_hcwr_wide(M, N, K, name)
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
