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


def _emit_epilogue_ops(L: list[str], core_sym: str, n_strips: int) -> None:
    e = L.append
    n_blks = M_BLK * n_strips * 4      # 48 (N=512) or 96 (N=1024)
    ep_chunks = n_blks // 12           # 4 or 8
    blks_per_m = n_strips * 4          # 16 (N=512) or 32 (N=1024)
    n_gam = n_strips * 2               # 8 (N=512) or 16 (N=1024)

    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcw_copy_5760("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m384 = mova.modifier 384")
    e("  %one = mova.i32 1")
    e("  %cnt = mova.i32 15")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(6):
        e(f"  %v{i} = vlda.512.bf16x32 %sp, {i * 64}")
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
    e("}")
    e("")

    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmul_bf16x64_f32(%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {{")
    e("  %ctrl = mova.i32 60")
    e("  %r = mmul.bf16bf16.m8n8k1 %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")
    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmac_bf16x64_f32(%acc: reg<aie2p.mbms x4>, %a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {{")
    e("  %ctrl = mova.i32 60")
    e("  %r = mma.bf16bf16.m8n8k1 %acc, %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")
    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vtrunc_f32x64_bf16(%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {{")
    e("  %lo = slice %x[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %hi = slice %x[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %blo = vconv.bf16.fp32 %lo")
    e("  %bhi = vconv.bf16.fp32 %hi")
    e("  %r = concat(%blo, %bhi) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")
    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @shfl_f32x16(%a: reg<aie2p.vec256 x2>, %b: reg<aie2p.vec256 x2>, %mod: reg<aie2p.er>) -> (reg<aie2p.vec256 x2>) asm {{")
    e("  %r = vshuffle %a, %b, %mod")
    e("  return %r")
    e("}")
    e("")
    e(f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @pack_8blks_bf16_to_bfp8(%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {{")
    e("  set.rounding 12")
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %src0 = padda.modifier %src_base, %sm")
    e("  %dst = padda.modifier %dst_base, %dm")
    e("  %c512 = mova.i32 512")
    e("  %m512 = mov.modifier %c512")
    e("  %src = padda.modifier %src0, %m512")
    e("  %pst0 = mov.store-fifo.pointer %dst")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    for b in range(8):
        off = -512 + b * 128
        e(f"  %bl_{b} = vlda.512.bf16x32 %src, {off}")
        e(f"  %bh_{b} = vlda.512.bf16x32 %src, {off + 64}")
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

    e("func.def inline @rowsum_8x8_f32(%v: view<64xf32>) -> (vector<16xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c48 = index.constant 48 : index")
    e("  %i8 = scalar.constant 8 : i32")
    e("  %i9 = scalar.constant 9 : i32")
    e("  %i12 = scalar.constant 12 : i32")
    e("  %i32 = scalar.constant 32 : i32")
    e("  %i33 = scalar.constant 33 : i32")
    e("  %x0 = vector.load %v[%c0] : view<64xf32> -> vector<16xf32>")
    e("  %x1 = vector.load %v[%c16] : view<64xf32> -> vector<16xf32>")
    e("  %x2 = vector.load %v[%c32] : view<64xf32> -> vector<16xf32>")
    e("  %x3 = vector.load %v[%c48] : view<64xf32> -> vector<16xf32>")
    for tag, a, b in [("a", "%x0", "%x1"), ("b", "%x2", "%x3")]:
        e(f"  %lo_{tag} = low.invoke @shfl_f32x16({a}, {b}, %i32) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e(f"  %hi_{tag} = low.invoke @shfl_f32x16({a}, {b}, %i33) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e(f"  %s0_{tag} = vector.addf %lo_{tag}, %hi_{tag} : vector<16xf32>")
        e(f"  %e0_{tag} = low.invoke @shfl_f32x16(%s0_{tag}, %s0_{tag}, %i8) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e(f"  %o0_{tag} = low.invoke @shfl_f32x16(%s0_{tag}, %s0_{tag}, %i9) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e(f"  %s1_{tag} = vector.addf %e0_{tag}, %o0_{tag} : vector<16xf32>")
        e(f"  %e1_{tag} = low.invoke @shfl_f32x16(%s1_{tag}, %s1_{tag}, %i8) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e(f"  %o1_{tag} = low.invoke @shfl_f32x16(%s1_{tag}, %s1_{tag}, %i9) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e(f"  %s2_{tag} = vector.addf %e1_{tag}, %o1_{tag} : vector<16xf32>")
    e("  %r = low.invoke @shfl_f32x16(%s2_a, %s2_b, %i12) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  func.return %r : vector<16xf32>")
    e("}")
    e("")

    # aux_buf (4,928 B):
    #   [   0..2048): gamma_8x8[16, 64] BF16 (first n_gam blocks active)
    #   [2048..2112): sc_u16[32] BF16
    #   [2112..3648): sq_acc[6, 64] FP32 (vector<64xf32> per 8-tok group -> 16x fewer rowsums, 0 scalar loops!)
    #   [3648..3904): tmp_f[64] FP32
    #   [3904..4928): mg_bf[8, 64] BF16 (reused for blks 0..7 then blks 8..11 + 4 zeros!)
    mb_shift = 5 if n_strips == 8 else 4
    inm_mask = 31 if n_strips == 8 else 15
    e(
        "func.def noinline @hcwr_epilogue_chunk("
        "%c_buf: buffer, %s_buf: buffer, %s_slot_off: offset, %out_buf: buffer, %aux_buf: buffer, %chk_idx: index) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e("  %o2048 = index.constant 2048 : offset")
    e("  %o2112 = index.constant 2112 : offset")
    e("  %o3648 = index.constant 3648 : offset")
    e("  %o3904 = index.constant 3904 : offset")
    e("  %o5472 = index.constant 5472 : offset")
    e(f"  %c_v = buffer.view %c_buf[%o0] : buffer -> view<{n_blks}x64xbf16>")
    e("  %s_in = buffer.view %s_buf[%s_slot_off] : buffer -> view<12x3x64xbf16>")
    e("  %s_out = buffer.view %out_buf[%o0] : buffer -> view<12x3x64xbf16>")
    e("  %ss_out = buffer.view %out_buf[%o5472] : buffer -> view<6x8xf32>")
    e("  %gam_v = buffer.view %aux_buf[%o0] : buffer -> view<16x64xbf16>")
    e("  %sc_v = buffer.view %aux_buf[%o2048] : buffer -> view<32xbf16>")
    e("  %sq_v = buffer.view %aux_buf[%o2112] : buffer -> view<6x64xf32>")
    e("  %tmp_f = buffer.view %aux_buf[%o3648] : buffer -> view<64xf32>")
    e("  %mg_v = buffer.view %aux_buf[%o3904] : buffer -> view<8x64xbf16>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c12 = index.constant 12 : index")
    e(f"  %c_last = index.constant {ep_chunks - 1} : index")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e(f"  %i_mbs = scalar.constant {mb_shift} : i32")
    e(f"  %i_inm = scalar.constant {inm_mask} : i32")
    e("  %i3904 = scalar.constant 3904 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i5184 = scalar.constant 5184 : i32")
    e("  %z64b = vector.splatf 0.0 : vector<64xbf16>")
    for k in range(18):
        e(f"  %ck_{k} = index.constant {k} : index")
        e(f"  %sk_{k} = view.load %sc_v[%ck_{k}] : view<32xbf16> -> bf16")

    e("  %blk_base = index.mul %chk_idx, %c12 : index")
    # Pass A: blocks 0..7 -> pack_8blks_bf16_to_bfp8 -> out_buf[4608..5184)
    # Pass B: blocks 8..11 + 4 zeros -> pack_8blks_bf16_to_bfp8 -> out_buf[5184..5760)
    for ptag, j_lo, j_hi, out_off in [("a", "%c0", "%c8", "%i4608"), ("b", "%c8", "%c12", "%i5184")]:
        e(f"  scf.for %j_{ptag} = [{j_lo} to {j_hi} step %c1] {{")
        e(f"    %gblk = index.add %blk_base, %j_{ptag} : index")
        e("    %gi32 = index.cast %gblk : index to i32")
        e("    %mb_i = scalar.shrui %gi32, %i_mbs : i32")
        e("    %inm_i = scalar.andi %gi32, %i_inm : i32")
        e("    %st_i = scalar.shrui %inm_i, %i2 : i32")
        e("    %rh_i0 = scalar.shrui %inm_i, %i1 : i32")
        e("    %rh_i = scalar.andi %rh_i0, %i1 : i32")
        e("    %ch_i = scalar.andi %inm_i, %i1 : i32")
        e("    %mb2 = scalar.shli %mb_i, %i1 : i32")
        e("    %tg_i = scalar.ori %mb2, %rh_i : i32")
        e("    %tg_raw = index.cast %tg_i : i32 to index")
        e("    %tg = index.assume %tg_raw [range(%tg_raw, 0, 5)] : index")
        e("    %st2 = scalar.shli %st_i, %i1 : i32")
        e("    %gam_i = scalar.ori %st2, %ch_i : i32")
        e("    %gam_raw = index.cast %gam_i : i32 to index")
        e(f"    %gi = index.assume %gam_raw [range(%gam_raw, 0, {n_gam - 1})] : index")
        e(f"    %cv = vector.load %c_v[%gblk, %c0] : view<{n_blks}x64xbf16> -> vector<64xbf16>")
        for s in range(3):
            e(f"    %s{s} = vector.load %s_in[%j_{ptag}, %ck_{s}, %c0] : view<12x3x64xbf16> -> vector<64xbf16>")
            e(f"    %vk_{2*s} = vector.splat %sk_{2*s} : vector<64xbf16>")
            e(f"    %a{s}_0 = low.invoke @vmul_bf16x64_f32(%s{s}, %vk_{2*s}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e(f"    %vk_{2*s+1} = vector.splat %sk_{2*s+1} : vector<64xbf16>")
            e(f"    %a{s}_1 = low.invoke @vmac_bf16x64_f32(%a{s}_0, %s{s}, %vk_{2*s+1}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e(f"    %vk_{6+2*s} = vector.splat %sk_{6+2*s} : vector<64xbf16>")
            e(f"    %a{s}_2 = low.invoke @vmac_bf16x64_f32(%a{s}_1, %cv, %vk_{6+2*s}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e(f"    %vk_{6+2*s+1} = vector.splat %sk_{6+2*s+1} : vector<64xbf16>")
            e(f"    %a{s}_3 = low.invoke @vmac_bf16x64_f32(%a{s}_2, %cv, %vk_{6+2*s+1}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e(f"    %ns{s} = low.invoke @vtrunc_f32x64_bf16(%a{s}_3) : (vector<64xf32>) -> (vector<64xbf16>)")
            e(f"    vector.store %ns{s}, %s_out[%j_{ptag}, %ck_{s}, %c0] : vector<64xbf16>, view<12x3x64xbf16>")
            if s == 0:
                e("    %vk_12 = vector.splat %sk_12 : vector<64xbf16>")
                e("    %mx0 = low.invoke @vmul_bf16x64_f32(%ns0, %vk_12) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                e("    %vk_13 = vector.splat %sk_13 : vector<64xbf16>")
                e("    %mx1 = low.invoke @vmac_bf16x64_f32(%mx0, %ns0, %vk_13) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            elif s == 1:
                e("    %vk_14 = vector.splat %sk_14 : vector<64xbf16>")
                e("    %mx2 = low.invoke @vmac_bf16x64_f32(%mx1, %ns1, %vk_14) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                e("    %vk_15 = vector.splat %sk_15 : vector<64xbf16>")
                e("    %mx3 = low.invoke @vmac_bf16x64_f32(%mx2, %ns1, %vk_15) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            else:
                e("    %vk_16 = vector.splat %sk_16 : vector<64xbf16>")
                e("    %mx4 = low.invoke @vmac_bf16x64_f32(%mx3, %ns2, %vk_16) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                e("    %vk_17 = vector.splat %sk_17 : vector<64xbf16>")
                e("    %mx5 = low.invoke @vmac_bf16x64_f32(%mx4, %ns2, %vk_17) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mix = low.invoke @vtrunc_f32x64_bf16(%mx5) : (vector<64xf32>) -> (vector<64xbf16>)")
        e("    %old_sq = vector.load %sq_v[%tg, %c0] : view<6x64xf32> -> vector<64xf32>")
        e("    %new_sq = low.invoke @vmac_bf16x64_f32(%old_sq, %mix, %mix) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    vector.store %new_sq, %sq_v[%tg, %c0] : vector<64xf32>, view<6x64xf32>")
        e("    %gv = vector.load %gam_v[%gi, %c0] : view<16x64xbf16> -> vector<64xbf16>")
        e("    %mg_f = low.invoke @vmul_bf16x64_f32(%mix, %gv) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mg_b = low.invoke @vtrunc_f32x64_bf16(%mg_f) : (vector<64xf32>) -> (vector<64xbf16>)")
        if ptag == "a":
            e("    vector.store %mg_b, %mg_v[%j_a, %c0] : vector<64xbf16>, view<8x64xbf16>")
        else:
            e("    %jb_raw = index.sub %j_b, %c8 : index")
            e("    %jb = index.assume %jb_raw [range(%jb_raw, 0, 3)] : index")
            e("    vector.store %mg_b, %mg_v[%jb, %c0] : vector<64xbf16>, view<8x64xbf16>")
        e("  }")
        if ptag == "b":
            e("  scf.for %pz = [%c4 to %c8 step %c1] {")
            e("    vector.store %z64b, %mg_v[%pz, %c0] : vector<64xbf16>, view<8x64xbf16>")
            e("  }")
        e(f"  low.invoke @pack_8blks_bf16_to_bfp8(%aux_buf, %i3904, %out_buf, {out_off}) : (buffer, i32, buffer, i32)")

    # Reduce sq_acc[0..5] ONCE at the last chunk (only 6 rowsums/mo instead of 96!)
    e("  %is_last = index.cmp eq, %chk_idx, %c_last : index")
    e("  scf.if %is_last {")
    e("    scf.for %tg = [%c0 to %c6 step %c1] {")
    e("      %sq64 = vector.load %sq_v[%tg, %c0] : view<6x64xf32> -> vector<64xf32>")
    e("      vector.store %sq64, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("      %rs16 = func.call @rowsum_8x8_f32(%tmp_f) : (view<64xf32>) -> (vector<16xf32>)")
    e("      vector.store %rs16, %tmp_f[%c0] : vector<16xf32>, view<64xf32>")
    e("      scf.for %r8 = [%c0 to %c8 step %c1] {")
    e("        %sv = view.load %tmp_f[%r8] : view<64xf32> -> f32")
    e("        view.store %sv, %ss_out[%tg, %r8] : f32, view<6x8xf32>")
    e("      }")
    e("    }")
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
    _emit_epilogue_ops(L, "tile", n_strips)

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
    e(f"  %sz_mto = index.constant {mt_o_cap * OUT_PKT_BYTES} : offset")
    e("  %sz_aux = index.constant 4928 : offset")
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
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o1 : buffer")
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
                e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<1x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{o_i32}xi32>, index -> channel<{to}>")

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
            e("    %c528 = index.constant 528 : index")  # 2,112 B / 4 = 528 i32 (gamma + sc_u16!)
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %ns = index.constant {n_strips} : index")
            e(f"    %nchk = index.constant {ep_chunks} : index")
            e(f"    %i_apkt = scalar.constant {A_PKT_BYTES} : i32")
            e(f"    %i_bpkt = scalar.constant {B_REC_BYTES} : i32")
            e(f"    %o_bpkt = index.constant {B_REC_BYTES} : offset")
            e("    %o2112 = index.constant 2112 : offset")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")

            # 1-shot header load: od acquires hdr on sch_{od} (slot 0), BOTH od & ev copy gamma+sc into auxl!
            e(f"    %aux_i32 = buffer.view %auxl_{tid}[%o] : buffer -> view<528xi32>")
            e(f"    %sq_v = buffer.view %auxl_{tid}[%o2112] : buffer -> view<6x64xf32>")
            e(f"    %hdr_src = buffer.view %sl_{od_tid}[%o] : buffer -> view<528xi32>")
            if not is_ev:
                e(f"    %hr, %hv = channel.acquire %sch_{od_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"    %whs, %whsv = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whs : write<tile<1xi32>>")
            else:
                e(f"    %rhs, %rhsv = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("    scf.for %hi = [%c0 to %c528 step %c16] {")
            e("      %v16 = vector.load %hdr_src[%hi] : view<528xi32> -> vector<16xi32>")
            e("      vector.store %v16, %aux_i32[%hi] : vector<16xi32>, view<528xi32>")
            e("    }")
            if is_ev:
                e("    channel.release %rhs : read<tile<1xi32>>")
                e(f"    %whd, %whdv = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whd : write<tile<1xi32>>")
            else:
                e(f"    %rhd, %rhdv = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rhd : read<tile<1xi32>>")
                e(f"    channel.release %hr : read<{tb}>")

            # Main mo loop
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            e("      %a_base_idx = index.mul %mo, %nk : index")
            e("      scf.for %si = [%c0 to %c6 step %c1] {")
            e("        vector.store %z64f, %sq_v[%si, %c0] : vector<64xf32>, view<6x64xf32>")
            e("      }")
            # Phase 1: Shared-B GEMM (ev acquires bch_{ev}, BOTH ev & od run v3_uk on bl_{ev}!)
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %a_tot = index.add %a_base_idx, %ki : index")
            e("        %a_sl = index.rem %a_tot, %c2 : index")
            e("        %a_sl_i = index.cast %a_sl : index to i32")
            e("        %a_slot_off = scalar.muli %a_sl_i, %i_apkt : i32")
            e("        %b_k_base = index.mul %a_tot, %ns : index")
            e("        scf.for %gi = [%c0 to %ns step %c1] {")
            e("          %b_tot = index.add %b_k_base, %gi : index")
            e("          %b_sl = index.rem %b_tot, %c2 : index")
            e("          %b_sl_i = index.cast %b_sl : index to i32")
            e("          %b_slot_off = scalar.muli %b_sl_i, %i_bpkt : i32")
            e("          %gi_i = index.cast %gi : index to i32")
            e("          %c_off = scalar.muli %gi_i, %i_512 : i32")
            if is_ev:
                e(f"          %br, %bv = channel.acquire %bch_{ev_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"          %wbs, %wbsv = channel.reserve %srch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbs : write<tile<1xi32>>")
            else:
                e(f"          %rbs, %rbsv = channel.acquire %srch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("          scf.if %is_k0 {")
            e(f"            low.invoke @v3_uk_mmul(%al_{tid}, %a_slot_off, %bl_{ev_tid}, %b_slot_off, %cl_{tid}, %c_off) : (buffer, i32, buffer, i32, buffer, i32)")
            e("          } else {")
            e(f"            low.invoke @v3_uk_acc(%al_{tid}, %a_slot_off, %bl_{ev_tid}, %b_slot_off, %cl_{tid}, %c_off) : (buffer, i32, buffer, i32, buffer, i32)")
            e("          }")
            if is_ev:
                e(f"          %rbd, %rbdv = channel.acquire %sdch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("          channel.release %rbd : read<tile<1xi32>>")
                e(f"          channel.release %br : read<{tb}>")
            else:
                e("          channel.release %rbs : read<tile<1xi32>>")
                e(f"          %wbd, %wbdv = channel.reserve %sdch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbd : write<tile<1xi32>>")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")

            # Phase 2: Parallel Shared-S Epilogue!
            # Remember: sch_{od} consumed 1 header at startup, then 2 pkts (ev, od) per chunk ->
            #   ev pkt is ALWAYS at odd ring index (slot 1 = 4608 B)!
            #   od pkt is ALWAYS at even ring index (slot 0 = 0 B)!
            # So od acquires ev_pkt (slot 1), signals ev -> ev computes while od acquires od_pkt (slot 0) and computes IN PARALLEL!
            e("      scf.for %p = [%c0 to %nchk step %c1] {")
            if is_ev:
                e(f"        %ow0, %ov0 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rse, %rsev = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{ev_tid}, %sl_{od_tid}, %o_bpkt, %ol_{ev_tid}, %auxl_{ev_tid}, %p) : (buffer, buffer, offset, buffer, buffer, index)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        %wse, %wsev = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wse : write<tile<1xi32>>")
                e(f"        channel.publish %ow0 : write<{to}>")
                # Copy od's finished output packet and publish!
                e(f"        %ow1, %ov1 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rc_od, %rc_odv = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        low.invoke @hcw_copy_5760(%ol_{od_tid}, %ol_{ev_tid}, %i_0) : (buffer, buffer, i32)")
                e("        channel.release %rc_od : read<tile<1xi32>>")
                e(f"        %wd_o, %wd_ov = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wd_o : write<tile<1xi32>>")
                e(f"        channel.publish %ow1 : write<{to}>")
            else:
                e(f"        %sre, %sve = channel.acquire %sch_{od_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        %wse, %wsev = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wse : write<tile<1xi32>>")
                # Acquire od's own packet in slot 0 (cap=2!) and compute IN PARALLEL with ev!
                e(f"        %sro, %svo = channel.acquire %sch_{od_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{od_tid}, %sl_{od_tid}, %o, %ol_{od_tid}, %auxl_{od_tid}, %p) : (buffer, buffer, offset, buffer, buffer, index)")
                # Wait for ev to finish reading slot 1, release ev's slot 1 + od's slot 0, then signal od_out ready!
                e(f"        %rse, %rsev = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        channel.release %sre : read<{tb}>")
                e(f"        channel.release %sro : read<{tb}>")
                e(f"        %ws_o, %ws_ov = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %ws_o : write<tile<1xi32>>")
                e(f"        %rd_o, %rd_ov = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rd_o : read<tile<1xi32>>")
            e("      }")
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


if __name__ == "__main__":
    main()
