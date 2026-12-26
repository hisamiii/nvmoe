#!/usr/bin/env python3
"""32-Core AIE2P Fused 2:4 Sparse W2 + 3-Stream HC-Write + HC-Read-RMSNorm -> BFP16EBS8.

Supports BOTH:
  - `dual=False` (4L Dense MLP w2 + HC-WR):
      S_new[s] = bf16(ret[s] * S_old[s] + ww[s] * C)       (s = 0..2)
      mix_a    = bf16(sum_s ra[s] * S_new[s])
      ss_a    += sum(mix_a^2)
      mix_a_g  = bfp16ebs8(mix_a * nw_a)
  - `dual=True` (28L MoE w2_shared + Y_routed + HC-W2R):
      u        = bf16(C + Y_routed)                         (Y_routed carried as 4th plane in S_in!)
      S_new[s] = bf16(ret[s] * S_old[s] + ww[s] * u)        (s = 0..2)
      mix_a    = bf16(sum_s ra[s] * S_new[s]), ss_a, mix_a_g = bfp16ebs8(mix_a * nw_a)
      mix_b    = bf16(sum_s rb[s] * S_new[s]), ss_b, mix_b_g = bfp16ebs8(mix_b * nw_b)
  - PLUS optional in-place fused Pass-2 (`k_p2 = 0` or `256` or `512`) reusing `B[ki=0]` in Core SRAM!

Pair-Split (ev=B, od=S) Architecture (0 ERT, 100% pure retained-replay B + streaming S):
  - N=768 (n_strips=6), K=4096 (k_blk=512, n_k=8 -> 48 retained EY records = 417,792 B/MemTile!)
  - m_blk=2 (M_tile=128 -> 32 tokens/core = 4x 8-tok groups, 48x 8x8 blocks = 6 exact 8-block epilogue chunks!)
  - ev Core SRAM: A(22,528) + B(17,408) + C(6,144) + Out(4,480) + Aux(6,464) = 57,040 B <= 64,000 B (a=2, b=2!)
  - od Core SRAM: A(22,528) + S(8,192)  + C(6,144) + Out(4,480) + Aux(6,464) = 47,824 B <= 64,000 B (a=2, s=2!)
  - MemTile SRAM: B(417,792) + A(22,528) + S(32,768) + Out(35,840) = 508,928 B <= 524,288 B!

Eliminates ALL 32 remaining standalone HC Aux layers (4x MLP HC-WR + 28x MoE HC-W2R = -24.4 us/tok)!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_4k_dense_sparse as gds
import gen_4k_hcwr_pair as ghc

M_BLK = 2
K_BLK = 512
N_DIM = 768
N_STRIPS = 6               # 768 / 128
K_STEPS = K_BLK // 16      # 32
A_STRIP_BYTES = K_STEPS * 176   # 5,632 B
A_PKT_BYTES = M_BLK * A_STRIP_BYTES  # 11,264 B
B_REC_BYTES = K_STEPS * 272     # 8,704 B
C_BF16_BYTES = M_BLK * N_STRIPS * 512  # 6,144 B (48 x 8x8 BF16 blocks)
EP_CHUNKS = 6              # 48 / 8 = 6 exact 8-block chunks (0 wasted padding!)


def sin_pkt_bytes(dual: bool) -> int:
    # 8 blocks x (4 planes if dual else 3 planes) x 128 B
    return 4096 if dual else 3072


def out_pkt_bytes(dual: bool) -> int:
    # S_new (3*8*128 = 3072 B) + mix_a_bfp8 (576 B) + [mix_b_bfp8 (576 B)] + ss (256 B if dual else 128 B)
    return 4480 if dual else 3776


def pack_w2_hcwr_qex(
    A_mxk: np.ndarray,
    k_p1: int = 4096,
    k_p2: int = 256,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pack A [M, K] into fused 2-pass QEX for Pair-Split Sparse W2+HCWR (m_blk=2, k_blk=512)."""
    import gen_4k_w2_2pass_fast as g2p
    return g2p.pack_qex_fused_2pass(A_mxk, m_blk=M_BLK, k_blk=K_BLK, k_p1=k_p1, k_p2=k_p2)


def pack_w2_hcwr_b(W_nxk: np.ndarray, k_p1: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Pack W [768, k_p1] -> single flat EY buffer [8_col, n_k, 6_strip, 32_ks, 4_q4, 4_r, 17] + FP32 dq."""
    N, K = W_nxk.shape
    assert N == N_DIM and K == k_p1 and K % K_BLK == 0
    n_k = K // K_BLK
    x = W_nxk.astype(np.float32).reshape(N, K // 16, 16)
    x_clean = np.where(np.abs(x) < np.float32(2.0**-126), np.float32(0.0), x)
    amax = np.max(np.abs(x_clean), axis=-1, keepdims=True)
    nz = amax > 0.0
    e = np.where(nz, np.floor(np.log2(np.where(nz, amax, 1.0))), 0.0).astype(np.int32)
    step = np.ldexp(np.ones_like(amax, dtype=np.float32), e - 6)
    q = np.rint(x_clean / np.where(nz, step, 1.0))
    ov = np.any(q >= 128.0, axis=-1, keepdims=True)
    e = np.where(ov, e + 1, e)
    step = np.where(ov, step * 2.0, step)
    q = np.rint(x_clean / np.where(nz, step, 1.0))
    E_u8 = np.where(nz, e + 127, 0).astype(np.uint8)
    m_i8 = np.where(nz, np.clip(q, -128.0, 127.0), 0.0).astype(np.int8)
    dq = np.where(
        nz,
        m_i8.astype(np.float32) * np.ldexp(np.ones_like(amax, dtype=np.float32), E_u8.astype(np.int32) - 133),
        0.0,
    ).reshape(N, K)
    blk17 = np.empty((N, K // 16, 17), dtype=np.uint8)
    blk17[:, :, 0] = E_u8[:, :, 0]
    blk17[:, :, 1:] = m_i8.view(np.uint8)
    # [8_col, 6_strip, 4_q4, 4_r, n_k, 32_ks, 17] -> [8_col, n_k, 6_strip, 32_ks, 4_q4, 4_r, 17]
    b = blk17.reshape(8, N_STRIPS, 4, 4, n_k, K_STEPS, 17).transpose(0, 4, 1, 5, 2, 3, 6)
    return np.ascontiguousarray(b).ravel(), dq


def pack_w2_hcwr_sin_and_hdr(
    S_old: np.ndarray,           # [M, 3, 768] f32
    write_logit: np.ndarray,     # [3] f32
    ret_logit: np.ndarray,       # [3] f32
    read_a_logit: np.ndarray,    # [3] f32
    norm_w_a: np.ndarray,        # [768] f32
    dual: bool = False,
    Y_routed: np.ndarray | None = None,      # [M, 768] f32 (required if dual)
    read_b_logit: np.ndarray | None = None,  # [3] f32 (required if dual)
    norm_w_b: np.ndarray | None = None,      # [768] f32 (required if dual)
) -> np.ndarray:
    """Pack S_old (+ optional Y_routed) + 1-shot header into ONE flat buffer per col.

    Sparse C layout inside each core: [m_blk=2, n_strips=6, 2_nh, 2_mh, 8_n, 8_m].
    After 8x8 transpose, block gblk in 0..47 holds [8_m, 8_n] for:
      (mb, st, nh, mh) = (gblk//24, (gblk%24)//4, ((gblk%24)>>1)&1, (gblk%24)&1).
    We pack S_old (and Y_routed) in this EXACT (mb, st, nh, mh, 8_m, 8_n) block order!
    """
    M, S, N = S_old.shape
    assert S == 3 and N == N_DIM
    M_tile = 4 * M_BLK * 16  # 128
    assert M % M_tile == 0
    n_mo = M // M_tile
    pkt_b = sin_pkt_bytes(dual)
    n_planes = 4 if dual else 3

    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    ww = (2.0 * sig(write_logit)).astype(np.float32)
    ret = (1.0 - 0.1 * sig(-ret_logit)).astype(np.float32)
    ra = sig(read_a_logit).astype(np.float32)
    rb = sig(read_b_logit).astype(np.float32) if dual else np.zeros(3, dtype=np.float32)

    if dual:
        assert Y_routed is not None and norm_w_b is not None
        planes = np.concatenate([S_old, Y_routed[:, None, :]], axis=1)  # [M, 4, 768]
    else:
        planes = S_old  # [M, 3, 768]

    # planes [n_mo, 2_pair, 2_eo, 2_mblk, 2_mh, 8_m, n_planes, 8_col, 6_st, 2_nh, 8_n]
    p_bf = ghc.f32_to_bf16_u16(planes).reshape(n_mo, 2, 2, M_BLK, 2, 8, n_planes, 8, N_STRIPS, 2, 8)
    # Reorder to [8_col, n_mo, 2_eo, 2_pair, 2_mblk, 6_st, 2_nh, 2_mh, n_planes, 8_m, 8_n]
    p_ord = p_bf.transpose(7, 0, 2, 1, 3, 8, 9, 4, 6, 5, 10)
    # Collapse 48 blocks -> (6_chunks, 8_blk)
    p_chk = p_ord.reshape(8, n_mo, 2, 2, EP_CHUNKS, 8, n_planes, 64)
    # Per col stream: [n_mo, 6_chunks, 2_eo(ev then od), 2_pair(p0 then p1), pkt_b]
    p_inter = np.ascontiguousarray(p_chk.transpose(0, 1, 4, 2, 3, 5, 6, 7)).view(np.uint8)
    p_inter = p_inter.reshape(8, n_mo * EP_CHUNKS * 4, pkt_b)

    # Header packet layout (fits inside 1 pkt_b = 3072 B or 4096 B!):
    #   dual=False (3072 B): [0..1536) gamma_a[12, 8, 8], [1536..1600) sc_u16[32]
    #   dual=True  (4096 B): [0..1536) gamma_a[12, 8, 8], [1536..3072) gamma_b[12, 8, 8], [3072..3136) sc_u16[32]
    nwa_8 = ghc.f32_to_bf16_u16(norm_w_a).reshape(8, N_STRIPS, 2, 8)
    nwb_8 = ghc.f32_to_bf16_u16(norm_w_b).reshape(8, N_STRIPS, 2, 8) if dual else None
    sc_u16 = np.zeros(32, dtype=np.uint16)
    vals = [ret[0], ret[1], ret[2], ww[0], ww[1], ww[2], ra[0], ra[1], ra[2]]
    if dual:
        vals += [rb[0], rb[1], rb[2]]
    for i, v in enumerate(vals):
        hi, lo = ghc._split_f32_bf16_pair(float(v))
        sc_u16[2 * i] = hi
        sc_u16[2 * i + 1] = lo

    col_pkts = np.zeros((8, 2 + n_mo * EP_CHUNKS * 4, pkt_b), dtype=np.uint8)
    sc_off = 3072 if dual else 1536
    for col in range(8):
        hdr = np.zeros(pkt_b, dtype=np.uint8)
        ga_u8 = np.ascontiguousarray(np.broadcast_to(nwa_8[col, :, :, None, :], (N_STRIPS, 2, 8, 8))).view(np.uint8).ravel()
        hdr[0:1536] = ga_u8
        if dual:
            gb_u8 = np.ascontiguousarray(np.broadcast_to(nwb_8[col, :, :, None, :], (N_STRIPS, 2, 8, 8))).view(np.uint8).ravel()
            hdr[1536:3072] = gb_u8
        hdr[sc_off:sc_off + 64] = sc_u16.view(np.uint8)
        col_pkts[col, 0] = hdr
        col_pkts[col, 1] = hdr
        col_pkts[col, 2:] = p_inter[col]
    return np.ascontiguousarray(col_pkts).ravel()


def unpack_w2_hcwr_out(
    raw_u8: np.ndarray,
    M: int,
    dual: bool = False,
) -> dict[str, np.ndarray]:
    """Unpack 16-S2MM flat output -> S_new [M,3,768], mix_a_gam [M,768], ss_a [M] (+ mix_b_gam, ss_b if dual)."""
    M_tile = 4 * M_BLK * 16
    n_mo = M // M_tile
    op_b = out_pkt_bytes(dual)
    arr = raw_u8.reshape(8, 2, n_mo, EP_CHUNKS, 2, op_b)

    # S_new: [0..3072) = 8 blocks x 3 streams x 8x8 BF16
    s_u16 = arr[..., :3072].copy().view(np.uint16).reshape(8, 2, n_mo, EP_CHUNKS, 2, 8, 3, 8, 8)
    s_blks = s_u16.transpose(0, 1, 2, 4, 3, 5, 6, 7, 8).reshape(8, 2, n_mo, 2, M_BLK, N_STRIPS, 2, 2, 3, 8, 8)
    # M = (n_mo[2], pair[1], eo[3], mblk[4], mh[7], m8[9]); S = [8]; N = (col[0], st[5], nh[6], n8[10])
    S_new = ghc.bf16_u16_to_f32(s_blks.transpose(2, 1, 3, 4, 7, 9, 8, 0, 5, 6, 10).reshape(M, 3, N_DIM))

    def _dec_bfp8(sl: np.ndarray) -> np.ndarray:
        b8 = sl.reshape(8, 2, n_mo, EP_CHUNKS, 2, 8, 8, 9)
        exp = b8[..., 0].astype(np.int32)
        mant = b8[..., 1:].view(np.int8).astype(np.float32)
        dq = np.where(exp[..., None] == 0, 0.0, mant * np.ldexp(np.ones_like(exp, dtype=np.float32), exp - 133)[..., None])
        dq_blks = dq.transpose(0, 1, 2, 4, 3, 5, 6, 7).reshape(8, 2, n_mo, 2, M_BLK, N_STRIPS, 2, 2, 8, 8)
        return np.ascontiguousarray(dq_blks.transpose(2, 1, 3, 4, 7, 8, 0, 5, 6, 9).reshape(M, N_DIM))

    mix_a = _dec_bfp8(arr[..., 3072:3648])
    res = {"S_new": S_new, "mix_a_gam": mix_a}
    if not dual:
        ss_a_last = arr[:, :, :, EP_CHUNKS - 1, :, 3648:3776].copy().view(np.float32).reshape(8, 2, n_mo, 2, 32)
        res["ss_a"] = np.ascontiguousarray(ss_a_last.sum(axis=0).transpose(1, 0, 2, 3).reshape(M))
    else:
        res["mix_b_gam"] = _dec_bfp8(arr[..., 3648:4224])
        ss_a_last = arr[:, :, :, EP_CHUNKS - 1, :, 4224:4352].copy().view(np.float32).reshape(8, 2, n_mo, 2, 32)
        ss_b_last = arr[:, :, :, EP_CHUNKS - 1, :, 4352:4480].copy().view(np.float32).reshape(8, 2, n_mo, 2, 32)
        res["ss_a"] = np.ascontiguousarray(ss_a_last.sum(axis=0).transpose(1, 0, 2, 3).reshape(M))
        res["ss_b"] = np.ascontiguousarray(ss_b_last.sum(axis=0).transpose(1, 0, 2, 3).reshape(M))
    return res


def _emit_epilogue_ops(L: list[str], core_sym: str, dual: bool) -> None:
    e = L.append
    op_b = out_pkt_bytes(dual)
    # Fast 4x-unrolled (256 B/iter) + tail 64 B copy loop (~12x fewer cycles than 1x64B!)
    n_256 = op_b // 256
    rem_64 = (op_b % 256) // 64
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @hcw_copy_out("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m256 = mova.modifier 256")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mov.i32 {n_256}")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(4):
        e(f"  %v{i} = vlda.512.bf16x32 %sp, {i * 64}")
    for i in range(4):
        e(f"  vst.512.bf16x32 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    for i in range(rem_64):
        e(f"  %vt{i} = vlda.512.bf16x32 %spn, {i * 64}")
    for i in range(rem_64):
        e(f"  vst.512.bf16x32 %vt{i}, %dpn, {i * 64}")
    e("  return")
    e("}")
    e("")

    # 2-cycle 8x8 BF16 transpose (mode 52 / mode 53 — converts sparse C [8_n, 8_m] -> [8_m, 8_n]!)
    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @transpose_bf16_8x8(%src: reg<aie2p.vec256 x4>) -> (reg<aie2p.vec256 x4>) asm {{")
    e("  %lo = slice %src[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %hi = slice %src[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %m52 = mova.i32 52")
    e("  %t0 = vshuffle %lo, %hi, %m52")
    e("  %m53 = mova.i32 53")
    e("  %t1 = vshuffle %lo, %hi, %m53")
    e("  %r = concat(%t0, %t1) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vadd_bf16x64(%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>, %one: reg<aie2p.vec256 x4>) -> (reg<aie2p.vec256 x4>) asm {{")
    e("  %ctrl = mova.i32 60")
    e("  %acc0 = mmul.bf16bf16.m8n8k1 %a, %one, %ctrl")
    e("  %acc1 = mma.bf16bf16.m8n8k1 %acc0, %b, %one, %ctrl")
    e("  %lo = slice %acc1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %hi = slice %acc1[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %r0 = vconv.bf16.fp32 %lo")
    e("  %r1 = vconv.bf16.fp32 %hi")
    e("  %r = concat(%r0, %r1) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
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

    # aux_buf layout:
    #   dual=False (3,904 B):
    #     [   0..1536): gamma_a[12, 64] BF16
    #     [1536..1600): sc_u16[32] BF16
    #     [1600..2624): sq_a[4, 64] FP32
    #     [2624..2880): tmp_f[64] FP32
    #     [2880..3904): mg_a[8, 64] BF16
    #   dual=True (6,464 B):
    #     [   0..1536): gamma_a[12, 64] BF16
    #     [1536..3072): gamma_b[12, 64] BF16
    #     [3072..3136): sc_u16[32] BF16 (24 scalars: ret0..2, ww0..2, ra0..2, rb0..2)
    #     [3136..4160): sq_a[4, 64] FP32
    #     [4160..5184): sq_b[4, 64] FP32
    #     [5184..5440): tmp_f[64] FP32
    #     [5440..6464): mg_buf[8, 64] BF16 (reused: pack mix_a -> out[3072], then store/pack mix_b -> out[3648]!)
    #     Wait: if we also want 1 pass over j=0..7, add mg_b[8,64] = +1024 B -> 7488 B (Core ev = 58,064 B <= 64,000 B!).
    #     That avoids a second loop! Let's include mg_b[8, 64] at [6464..7488) -> super clean!
    sc_off = 3072 if dual else 1536
    sqa_off = 3136 if dual else 1600
    sqb_off = 4160
    tmp_off = 5184 if dual else 2624
    mga_off = 5440 if dual else 2880
    mgb_off = 6464
    ssa_out_off = 4224 if dual else 3648
    ssb_out_off = 4352
    n_planes = 4 if dual else 3
    n_sc = 24 if dual else 18

    e(
        "func.def noinline @hcwr_epilogue_chunk("
        "%c_buf: buffer, %s_buf: buffer, %s_slot_off: offset, %out_buf: buffer, %aux_buf: buffer, %chk_idx: index) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e(f"  %osc = index.constant {sc_off} : offset")
    e(f"  %osqa = index.constant {sqa_off} : offset")
    if dual:
        e("  %ogb = index.constant 1536 : offset")
        e(f"  %osqb = index.constant {sqb_off} : offset")
        e(f"  %omgb = index.constant {mgb_off} : offset")
        e(f"  %ossb = index.constant {ssb_out_off} : offset")
    e(f"  %otmp = index.constant {tmp_off} : offset")
    e(f"  %omga = index.constant {mga_off} : offset")
    e(f"  %ossa = index.constant {ssa_out_off} : offset")

    e("  %c_v = buffer.view %c_buf[%o0] : buffer -> view<48x64xbf16>")
    e(f"  %s_in = buffer.view %s_buf[%s_slot_off] : buffer -> view<8x{n_planes}x64xbf16>")
    e("  %s_out = buffer.view %out_buf[%o0] : buffer -> view<8x3x64xbf16>")
    e("  %ssa_out = buffer.view %out_buf[%ossa] : buffer -> view<4x8xf32>")
    e("  %gama_v = buffer.view %aux_buf[%o0] : buffer -> view<12x64xbf16>")
    e("  %sc_v = buffer.view %aux_buf[%osc] : buffer -> view<32xbf16>")
    e("  %sqa_v = buffer.view %aux_buf[%osqa] : buffer -> view<4x64xf32>")
    e("  %tmp_f = buffer.view %aux_buf[%otmp] : buffer -> view<64xf32>")
    e("  %mga_v = buffer.view %aux_buf[%omga] : buffer -> view<8x64xbf16>")
    if dual:
        e("  %gamb_v = buffer.view %aux_buf[%ogb] : buffer -> view<12x64xbf16>")
        e("  %sqb_v = buffer.view %aux_buf[%osqb] : buffer -> view<4x64xf32>")
        e("  %mgb_v = buffer.view %aux_buf[%omgb] : buffer -> view<8x64xbf16>")
        e("  %ssb_out = buffer.view %out_buf[%ossb] : buffer -> view<4x8xf32>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e(f"  %c_last = index.constant {EP_CHUNKS - 1} : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e("  %i24 = scalar.constant 24 : i32")
    e(f"  %i_mga = scalar.constant {mga_off} : i32")
    e("  %i3072 = scalar.constant 3072 : i32")
    if dual:
        e("  %one64b = vector.splatf 1.0 : vector<64xbf16>")
        e(f"  %i_mgb = scalar.constant {mgb_off} : i32")
        e("  %i3648 = scalar.constant 3648 : i32")
    for k in range(n_sc):
        e(f"  %ck_{k} = index.constant {k} : index")

    e("  %blk_base = index.mul %chk_idx, %c8 : index")
    e("  %is_mb1 = index.cmp uge, %chk_idx, %c3 : index")
    e("  %mb_i = scf.if %is_mb1 -> (i32) { scf.yield %i1 : i32 } else { scf.yield %i0 : i32 }")
    e("  %sub_off = scf.if %is_mb1 -> (i32) { scf.yield %i24 : i32 } else { scf.yield %i0 : i32 }")
    e("  %mb2 = scalar.shli %mb_i, %i1 : i32")

    e("  scf.for %j = [%c0 to %c8 step %c1] {")
    e("    %gblk = index.add %blk_base, %j : index")
    e("    %gi32 = index.cast %gblk : index to i32")
    e("    %inm = scalar.subi %gi32, %sub_off : i32")
    # Block order inside each mb=0..1: (st in 0..5, nh in 0..1, mh in 0..1) ->
    #   gam_i = inm >> 1 (0..11), mh = inm & 1 (0..1)!
    e("    %gam_i = scalar.shrui %inm, %i1 : i32")
    e("    %mh_i = scalar.andi %inm, %i1 : i32")
    e("    %tg_i = scalar.ori %mb2, %mh_i : i32")
    e("    %tg_raw = index.cast %tg_i : i32 to index")
    e("    %tg = index.assume %tg_raw [range(%tg_raw, 0, 3)] : index")
    e("    %gam_raw = index.cast %gam_i : i32 to index")
    e("    %gi = index.assume %gam_raw [range(%gam_raw, 0, 11)] : index")

    e("    %cv_t = vector.load %c_v[%gblk, %c0] : view<48x64xbf16> -> vector<64xbf16>")
    e("    %cv0 = low.invoke @transpose_bf16_8x8(%cv_t) : (vector<64xbf16>) -> (vector<64xbf16>)")
    if dual:
        e("    %yr = vector.load %s_in[%j, %c3, %c0] : view<8x4x64xbf16> -> vector<64xbf16>")
        e("    %u_vec = low.invoke @vadd_bf16x64(%cv0, %yr, %one64b) : (vector<64xbf16>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xbf16>)")
        u_sym = "%u_vec"
    else:
        u_sym = "%cv0"

    # Load+splat scalar weights JUST-IN-TIME (0 vector register spills across the loop!)
    for s in range(3):
        e(f"    %s{s} = vector.load %s_in[%j, %ck_{s}, %c0] : view<8x{n_planes}x64xbf16> -> vector<64xbf16>")
        e(f"    %sk_{2*s} = view.load %sc_v[%ck_{2*s}] : view<32xbf16> -> bf16")
        e(f"    %vk_{2*s} = vector.splat %sk_{2*s} : vector<64xbf16>")
        e(f"    %a{s}_0 = low.invoke @vmul_bf16x64_f32(%s{s}, %vk_{2*s}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %sk_{2*s+1} = view.load %sc_v[%ck_{2*s+1}] : view<32xbf16> -> bf16")
        e(f"    %vk_{2*s+1} = vector.splat %sk_{2*s+1} : vector<64xbf16>")
        e(f"    %a{s}_1 = low.invoke @vmac_bf16x64_f32(%a{s}_0, %s{s}, %vk_{2*s+1}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %sk_{6+2*s} = view.load %sc_v[%ck_{6+2*s}] : view<32xbf16> -> bf16")
        e(f"    %vk_{6+2*s} = vector.splat %sk_{6+2*s} : vector<64xbf16>")
        e(f"    %a{s}_2 = low.invoke @vmac_bf16x64_f32(%a{s}_1, {u_sym}, %vk_{6+2*s}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %sk_{6+2*s+1} = view.load %sc_v[%ck_{6+2*s+1}] : view<32xbf16> -> bf16")
        e(f"    %vk_{6+2*s+1} = vector.splat %sk_{6+2*s+1} : vector<64xbf16>")
        e(f"    %a{s}_3 = low.invoke @vmac_bf16x64_f32(%a{s}_2, {u_sym}, %vk_{6+2*s+1}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s} = low.invoke @vtrunc_f32x64_bf16(%a{s}_3) : (vector<64xf32>) -> (vector<64xbf16>)")
        e(f"    vector.store %ns{s}, %s_out[%j, %ck_{s}, %c0] : vector<64xbf16>, view<8x3x64xbf16>")

    # Read A
    for k in range(12, 18):
        e(f"    %sk_{k} = view.load %sc_v[%ck_{k}] : view<32xbf16> -> bf16")
        e(f"    %vk_{k} = vector.splat %sk_{k} : vector<64xbf16>")
    e("    %mxa0 = low.invoke @vmul_bf16x64_f32(%ns0, %vk_12) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mxa1 = low.invoke @vmac_bf16x64_f32(%mxa0, %ns0, %vk_13) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mxa2 = low.invoke @vmac_bf16x64_f32(%mxa1, %ns1, %vk_14) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mxa3 = low.invoke @vmac_bf16x64_f32(%mxa2, %ns1, %vk_15) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mxa4 = low.invoke @vmac_bf16x64_f32(%mxa3, %ns2, %vk_16) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mxa5 = low.invoke @vmac_bf16x64_f32(%mxa4, %ns2, %vk_17) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mixa = low.invoke @vtrunc_f32x64_bf16(%mxa5) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %old_sqa = vector.load %sqa_v[%tg, %c0] : view<4x64xf32> -> vector<64xf32>")
    e("    %new_sqa = low.invoke @vmac_bf16x64_f32(%old_sqa, %mixa, %mixa) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    vector.store %new_sqa, %sqa_v[%tg, %c0] : vector<64xf32>, view<4x64xf32>")
    e("    %gva = vector.load %gama_v[%gi, %c0] : view<12x64xbf16> -> vector<64xbf16>")
    e("    %mga_f = low.invoke @vmul_bf16x64_f32(%mixa, %gva) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mga_b = low.invoke @vtrunc_f32x64_bf16(%mga_f) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %mga_b, %mga_v[%j, %c0] : vector<64xbf16>, view<8x64xbf16>")

    if dual:
        for k in range(18, 24):
            e(f"    %sk_{k} = view.load %sc_v[%ck_{k}] : view<32xbf16> -> bf16")
            e(f"    %vk_{k} = vector.splat %sk_{k} : vector<64xbf16>")
        e("    %mxb0 = low.invoke @vmul_bf16x64_f32(%ns0, %vk_18) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mxb1 = low.invoke @vmac_bf16x64_f32(%mxb0, %ns0, %vk_19) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mxb2 = low.invoke @vmac_bf16x64_f32(%mxb1, %ns1, %vk_20) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mxb3 = low.invoke @vmac_bf16x64_f32(%mxb2, %ns1, %vk_21) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mxb4 = low.invoke @vmac_bf16x64_f32(%mxb3, %ns2, %vk_22) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mxb5 = low.invoke @vmac_bf16x64_f32(%mxb4, %ns2, %vk_23) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mixb = low.invoke @vtrunc_f32x64_bf16(%mxb5) : (vector<64xf32>) -> (vector<64xbf16>)")
        e("    %old_sqb = vector.load %sqb_v[%tg, %c0] : view<4x64xf32> -> vector<64xf32>")
        e("    %new_sqb = low.invoke @vmac_bf16x64_f32(%old_sqb, %mixb, %mixb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    vector.store %new_sqb, %sqb_v[%tg, %c0] : vector<64xf32>, view<4x64xf32>")
        e("    %gvb = vector.load %gamb_v[%gi, %c0] : view<12x64xbf16> -> vector<64xbf16>")
        e("    %mgb_f = low.invoke @vmul_bf16x64_f32(%mixb, %gvb) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %mgb_b = low.invoke @vtrunc_f32x64_bf16(%mgb_f) : (vector<64xf32>) -> (vector<64xbf16>)")
        e("    vector.store %mgb_b, %mgb_v[%j, %c0] : vector<64xbf16>, view<8x64xbf16>")
    e("  }")

    e("  low.invoke @pack_8blks_bf16_to_bfp8(%aux_buf, %i_mga, %out_buf, %i3072) : (buffer, i32, buffer, i32)")
    if dual:
        e("  low.invoke @pack_8blks_bf16_to_bfp8(%aux_buf, %i_mgb, %out_buf, %i3648) : (buffer, i32, buffer, i32)")

    e("  %is_last = index.cmp eq, %chk_idx, %c_last : index")
    e("  scf.if %is_last {")
    e("    scf.for %tg = [%c0 to %c4 step %c1] {")
    e("      %sq64a = vector.load %sqa_v[%tg, %c0] : view<4x64xf32> -> vector<64xf32>")
    e("      vector.store %sq64a, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("      %rsa16 = func.call @rowsum_8x8_f32(%tmp_f) : (view<64xf32>) -> (vector<16xf32>)")
    e("      vector.store %rsa16, %tmp_f[%c0] : vector<16xf32>, view<64xf32>")
    e("      scf.for %r8 = [%c0 to %c8 step %c1] {")
    e("        %sva = view.load %tmp_f[%r8] : view<64xf32> -> f32")
    e("        view.store %sva, %ssa_out[%tg, %r8] : f32, view<4x8xf32>")
    e("      }")
    if dual:
        e("      %sq64b = vector.load %sqb_v[%tg, %c0] : view<4x64xf32> -> vector<64xf32>")
        e("      vector.store %sq64b, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
        e("      %rsb16 = func.call @rowsum_8x8_f32(%tmp_f) : (view<64xf32>) -> (vector<16xf32>)")
        e("      vector.store %rsb16, %tmp_f[%c0] : vector<16xf32>, view<64xf32>")
        e("      scf.for %r8b = [%c0 to %c8 step %c1] {")
        e("        %svb = view.load %tmp_f[%r8b] : view<64xf32> -> f32")
        e("        view.store %svb, %ssb_out[%tg, %r8b] : f32, view<4x8xf32>")
        e("      }")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def generate_4k_w2_hcwr_fuse(
    M: int = 15360,
    k_p1: int = 4096,
    k_p2: int = 256,
    dual: bool = False,
    kernel_name: str = "nc16_4k_w2_hcwr_m15360_n768_k4096",
) -> str:
    """32-Core Pair-Split Fused 2:4 Sparse W2 (+ optional Pass-2) + HC-WR / HC-W2R (0 ERT!)."""
    assert k_p1 % K_BLK == 0 and 0 < k_p1 <= 4096
    assert k_p2 in (0, 256, 512) and k_p2 <= k_p1
    M_tile = 4 * M_BLK * 16  # 128
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k1 = k_p1 // K_BLK
    use_sub_p2 = (k_p2 == 256)
    use_full_p2 = (k_p2 == 512)
    n_b_recs = n_k1 * N_STRIPS  # 48 for k_p1=4096!
    assert n_b_recs <= 48

    s_pkt_b = sin_pkt_bytes(dual)
    o_pkt_b = out_pkt_bytes(dual)
    aux_bytes = 7488 if dual else 3904
    hdr_i32 = (3136 if dual else 1600) // 4
    sqa_off = 3136 if dual else 1600
    sqb_off = 4160

    a_i32 = A_PKT_BYTES // 4
    b_i32 = B_REC_BYTES // 4
    s_i32 = s_pkt_b // 4
    o_i32 = o_pkt_b // 4
    ta = f"tile<{a_i32}xi32>"
    tb = f"tile<{b_i32}xi32>"
    ts = f"tile<{s_i32}xi32>"
    to = f"tile<{o_i32}xi32>"

    total_a_iters = n_mo * (n_k1 + (1 if (use_sub_p2 or use_full_p2) else 0))
    total_s_col = 2 + n_mo * EP_CHUNKS * 4
    total_o_pair = n_mo * EP_CHUNKS * 2

    # Memory accounting (o_core_cap=2 on ev for 100% double-buffered output egress!)
    a_core_cap = 2
    ev_o_cap = 2
    ev_core = a_core_cap * A_PKT_BYTES + 2 * B_REC_BYTES + C_BF16_BYTES + ev_o_cap * o_pkt_b + aux_bytes + 16
    od_core = a_core_cap * A_PKT_BYTES + 2 * s_pkt_b + C_BF16_BYTES + o_pkt_b + aux_bytes + 16
    assert ev_core <= 64000 and od_core <= 64000, f"Core overflow: ev={ev_core}, od={od_core}"

    mt_s_cap = 8
    mt_o_cap = 4
    mt_tot = n_b_recs * B_REC_BYTES + 2 * A_PKT_BYTES + mt_s_cap * s_pkt_b + 2 * mt_o_cap * o_pkt_b
    assert mt_tot <= 524288, f"MT overflow: {mt_tot}"

    L: list[str] = []
    e = L.append
    e(
        f"// 32-core Fused Sparse W2+{'HC-W2R' if dual else 'HC-WR'}: M={M} (m_blk=2x{n_mo}) N=768 "
        f"k_p1={k_p1} k_p2={k_p2} evCore={ev_core}B odCore={od_core}B MT={mt_tot}B"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    c_row_stride = N_STRIPS * 512  # 3,072 B
    gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_mmul", K_STEPS, M_BLK, A_STRIP_BYTES, c_row_stride, is_mmul=True)
    gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_acc", K_STEPS, M_BLK, A_STRIP_BYTES, c_row_stride, is_mmul=False)
    if use_sub_p2:
        gds._emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_acc_p256", 16, M_BLK, 16 * 176, c_row_stride, is_mmul=False)
    _emit_epilogue_ops(L, "tile", dual)

    # DMA helpers (0 ERT flat scf.for!)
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

    e(f"func.def inline @p_s_ing(%src: buffer, %base: offset, %dst: channel<{ts}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col} : index")
    e(f"  %step = index.constant {s_pkt_b} : offset")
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
    e(f"  %step = index.constant {o_pkt_b} : offset")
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
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtb = index.constant {n_b_recs} : index")
    e(f"  %cap_mts = index.constant {mt_s_cap} : index")
    e(f"  %cap_mto = index.constant {mt_o_cap} : index")
    e(f"  %sz_a2 = index.constant {2 * A_PKT_BYTES} : offset")
    e(f"  %sz_mtb = index.constant {n_b_recs * B_REC_BYTES} : offset")
    e(f"  %sz_mts = index.constant {mt_s_cap * s_pkt_b} : offset")
    e(f"  %sz_b2 = index.constant {2 * B_REC_BYTES} : offset")
    e(f"  %sz_s2 = index.constant {2 * s_pkt_b} : offset")
    e(f"  %sz_c = index.constant {C_BF16_BYTES} : offset")
    e(f"  %sz_o1 = index.constant {o_pkt_b} : offset")
    e(f"  %sz_o2 = index.constant {2 * o_pkt_b} : offset")
    e(f"  %sz_mto = index.constant {mt_o_cap * o_pkt_b} : offset")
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
            if is_ev:
                e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            else:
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
                e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<2x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{o_i32}xi32>, index -> channel<{to}>")

    a_row_stride = total_a_iters * A_PKT_BYTES
    ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @p_a_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch8_tys}) }}")

    mt_b_bytes = n_b_recs * B_REC_BYTES
    s_col_bytes = total_s_col * s_pkt_b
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

    pair_out_bytes = total_o_pair * o_pkt_b
    for col in range(8):
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %o_poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_pair_fwd(%och_{ev_tid}, %mt_opch_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_pair_egress(%mt_opch_{pid}, %fg, %o_poff_{pid}) : (channel<{to}>, buffer, offset) }}")

    # 32 compute workers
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
            e(f"    %chdr = index.constant {hdr_i32} : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk1 = index.constant {n_k1} : index")
            e(f"    %ns = index.constant {N_STRIPS} : index")
            e(f"    %nchk = index.constant {EP_CHUNKS} : index")
            e(f"    %i_apkt = scalar.constant {A_PKT_BYTES} : i32")
            e(f"    %i_bpkt = scalar.constant {B_REC_BYTES} : i32")
            e(f"    %o_spkt = index.constant {s_pkt_b} : offset")
            e(f"    %osqa = index.constant {sqa_off} : offset")
            if dual:
                e(f"    %osqb = index.constant {sqb_off} : offset")
            e("    %i_0 = scalar.constant 0 : i32")
            e(f"    %i_opkt = scalar.constant {o_pkt_b} : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")

            # 1-shot header load
            e(f"    %aux_i32 = buffer.view %auxl_{tid}[%o] : buffer -> view<{hdr_i32}xi32>")
            e(f"    %sqa_v = buffer.view %auxl_{tid}[%osqa] : buffer -> view<4x64xf32>")
            if dual:
                e(f"    %sqb_v = buffer.view %auxl_{tid}[%osqb] : buffer -> view<4x64xf32>")
            e(f"    %hdr_src = buffer.view %sl_{od_tid}[%o] : buffer -> view<{hdr_i32}xi32>")
            if not is_ev:
                e(f"    %hr, %hv = channel.acquire %sch_{od_tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %whs, %whsv = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whs : write<tile<1xi32>>")
            else:
                e(f"    %rhs, %rhsv = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("    scf.for %hi = [%c0 to %chdr step %c16] {")
            e(f"      %v16 = vector.load %hdr_src[%hi] : view<{hdr_i32}xi32> -> vector<16xi32>")
            e(f"      vector.store %v16, %aux_i32[%hi] : vector<16xi32>, view<{hdr_i32}xi32>")
            e("    }")
            if is_ev:
                e("    channel.release %rhs : read<tile<1xi32>>")
                e(f"    %whd, %whdv = channel.reserve %sdch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %whd : write<tile<1xi32>>")
            else:
                e(f"    %rhd, %rhdv = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rhd : read<tile<1xi32>>")
                e(f"    channel.release %hr : read<{ts}>")

            def emit_ki(ind: str, tag: str, ac_in: str, bc_in: str, is_first_k: bool, p2_mode: str) -> tuple[str, str]:
                e(f"{ind}%ar_{tag}, %av_{tag} = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
                e(f"{ind}%asl_{tag} = index.rem {ac_in}, %c2 : index")
                e(f"{ind}%asli_{tag} = index.cast %asl_{tag} : index to i32")
                e(f"{ind}%aoff_{tag} = scalar.muli %asli_{tag}, %i_apkt : i32")
                e(f"{ind}%ac1_{tag} = index.add {ac_in}, %c1 : index")
                if p2_mode in ("p_sub", "p_full"):
                    e(f"{ind}%arp_{tag}, %avp_{tag} = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
                    e(f"{ind}%apsl_{tag} = index.rem %ac1_{tag}, %c2 : index")
                    e(f"{ind}%apsli_{tag} = index.cast %apsl_{tag} : index to i32")
                    e(f"{ind}%apoff_{tag} = scalar.muli %apsli_{tag}, %i_apkt : i32")
                e(f"{ind}%bcg_{tag} = scf.for %gi_{tag} = [%c0 to %ns step %c1](%bci_{tag} = {bc_in} : index) -> (index) {{")
                e(f"{ind}  %bsl_{tag} = index.rem %bci_{tag}, %c2 : index")
                e(f"{ind}  %bsli_{tag} = index.cast %bsl_{tag} : index to i32")
                e(f"{ind}  %boff_{tag} = scalar.muli %bsli_{tag}, %i_bpkt : i32")
                e(f"{ind}  %gii_{tag} = index.cast %gi_{tag} : index to i32")
                e(f"{ind}  %coff_{tag} = scalar.muli %gii_{tag}, %i_512 : i32")
                if is_ev:
                    e(f"{ind}  %br_{tag}, %bv_{tag} = channel.acquire %bch_{ev_tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                    e(f"{ind}  %wbs_{tag}, %wbsv_{tag} = channel.reserve %srch_{ev_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}  channel.publish %wbs_{tag} : write<tile<1xi32>>")
                else:
                    e(f"{ind}  %rbs_{tag}, %rbsv_{tag} = channel.acquire %srch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                uk1 = "@v3_uk_mmul" if is_first_k else "@v3_uk_acc"
                e(f"{ind}  low.invoke {uk1}(%bl_{ev_tid}, %boff_{tag}, %al_{tid}, %aoff_{tag}, %cl_{tid}, %coff_{tag}) : (buffer, i32, buffer, i32, buffer, i32)")
                if p2_mode in ("p_sub", "p_full"):
                    uk2 = "@v3_uk_acc_p256" if p2_mode == "p_sub" else "@v3_uk_acc"
                    e(f"{ind}  low.invoke {uk2}(%bl_{ev_tid}, %boff_{tag}, %al_{tid}, %apoff_{tag}, %cl_{tid}, %coff_{tag}) : (buffer, i32, buffer, i32, buffer, i32)")
                if is_ev:
                    e(f"{ind}  %rbd_{tag}, %rbdv_{tag} = channel.acquire %sdch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}  channel.release %rbd_{tag} : read<tile<1xi32>>")
                    e(f"{ind}  channel.release %br_{tag} : read<{tb}>")
                else:
                    e(f"{ind}  channel.release %rbs_{tag} : read<tile<1xi32>>")
                    e(f"{ind}  %wbd_{tag}, %wbdv_{tag} = channel.reserve %sdch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"{ind}  channel.publish %wbd_{tag} : write<tile<1xi32>>")
                e(f"{ind}  %bcin_{tag} = index.add %bci_{tag}, %c1 : index")
                e(f"{ind}  scf.yield %bcin_{tag} : index")
                e(f"{ind}}}")
                if p2_mode in ("p_sub", "p_full"):
                    e(f"{ind}channel.release %arp_{tag} : read<{ta}>")
                e(f"{ind}channel.release %ar_{tag} : read<{ta}>")
                if p2_mode in ("p_sub", "p_full"):
                    e(f"{ind}%ac2_{tag} = index.add %ac1_{tag}, %c1 : index")
                    return f"%ac2_{tag}", f"%bcg_{tag}"
                return f"%ac1_{tag}", f"%bcg_{tag}"

            e("    %af, %bf = scf.for %mo = [%c0 to %nmo step %c1](%ac_mo = %c0 : index, %bc_mo = %c0 : index) -> (index, index) {")
            e("      scf.for %si = [%c0 to %c4 step %c1] {")
            e("        vector.store %z64f, %sqa_v[%si, %c0] : vector<64xf32>, view<4x64xf32>")
            if dual:
                e("        vector.store %z64f, %sqb_v[%si, %c0] : vector<64xf32>, view<4x64xf32>")
            e("      }")
            k0_p2 = "p_sub" if use_sub_p2 else ("p_full" if use_full_p2 else "none")
            ac_0, bc_0 = emit_ki("      ", "k0", "%ac_mo", "%bc_mo", is_first_k=True, p2_mode=k0_p2)
            e(f"      %ac_1, %bc_1 = scf.for %ki = [%c1 to %nk1 step %c1](%ack = {ac_0} : index, %bck = {bc_0} : index) -> (index, index) {{")
            ac_i, bc_i = emit_ki("        ", "ki", "%ack", "%bck", is_first_k=False, p2_mode="none")
            e(f"        scf.yield {ac_i}, {bc_i} : index, index")
            e("      }")

            # Phase 2: Parallel Shared-S Epilogue (6 chunks x 8 blocks!)
            e("      scf.for %p = [%c0 to %nchk step %c1] {")
            if is_ev:
                e(f"        %ow0, %ov0 = channel.reserve %och_{ev_tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %rse, %rsev = channel.acquire %srch_{od_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{ev_tid}, %sl_{od_tid}, %o_spkt, %ol_{ev_tid}, %auxl_{ev_tid}, %p) : (buffer, buffer, offset, buffer, buffer, index)")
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
                e(f"        func.call @hcwr_epilogue_chunk(%cl_{od_tid}, %sl_{od_tid}, %o, %ol_{od_tid}, %auxl_{od_tid}, %p) : (buffer, buffer, offset, buffer, buffer, index)")
                e(f"        %rse, %rsev = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rse : read<tile<1xi32>>")
                e(f"        channel.release %sre : read<{ts}>")
                e(f"        channel.release %sro : read<{ts}>")
                e(f"        %ws_o, %ws_ov = channel.reserve %srch_{od_tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %ws_o : write<tile<1xi32>>")
                e(f"        %rd_o, %rd_ov = channel.acquire %sdch_{ev_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rd_o : read<tile<1xi32>>")
            e("      }")
            e("      scf.yield %ac_1, %bc_1 : index, index")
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
    for M, dual, kp2 in [
        (4096, False, 256), (16384, False, 256), (32768, False, 256),
        (4096, True, 256), (16384, True, 256), (32768, True, 256),
    ]:
        tag = "hcw2r" if dual else "hcwr"
        name = f"nc16_4k_w2_{tag}_m{M}_n768_k4096_p{kp2}"
        src = generate_4k_w2_hcwr_fuse(M=M, k_p1=4096, k_p2=kp2, dual=dual, kernel_name=name)
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
