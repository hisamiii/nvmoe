#!/usr/bin/env python3
"""
Generate fast 32-core (8-col x 4-row) AIE2P NPU prefill kernels for NemoChonk-Nano-95B-A7B
DSA (DeepSeek Sparse Attention, 8 layers: GQA 16:1, head_dim=256, NoPE, topk=2048)
plus FP8/BFP16 Indexer (4 heads x 128 dim, ReLU-weighted scoring).

Two standalone 32-core kernels in `kernels/npu/nc16_npu_dsa_prefill.loom`:
  1. @nc16_dsa_attn_32core(%q_in, %kv_in, %o_out)
       32 query tokens in parallel (1 token x all 16 Q heads x 256 dim per tile -> 16x KV reuse
       inside tile SRAM x 4-way vertical MemTile multicast = 64x KV reuse per MemTile read!).
       Flash-style tiled online softmax over KB=32 KV blocks using 4-chain 2x2 512-MAC/cyc
       mma.bfp16ebs8.m8n8k8 (zero padding waste: 576B = 9*64B exact alignment for both P and V!),
       hardware vst.push.bfp16ebs8.from.fp32 (pack_8blks), 64-lane minimax Horner vexp_64,
       and dynamic O_acc rescale skip when row-max is unchanged!
  2. @nc16_dsa_indexer_32core(%iq_in, %ik_in, %scores_out)
       32 tiles x 8 queries = 256 query tokens in parallel across 4 indexer heads x 128 dim:
       score(t, s) = sum_{h=0..3} iw[t, h] * ReLU(dot(iq[t, h], ik[s]) / sqrt(128)).
"""
from __future__ import annotations

import argparse
import math
import pathlib
import numpy as np

# Exact NemoChonk-Nano DSA dimensions (params.json)
DSA_LAYERS = 8
DSA_N_HEADS = 16
DSA_N_KV_HEADS = 1
DSA_HEAD_DIM = 256
DSA_SCALE = 1.0 / math.sqrt(DSA_HEAD_DIM)  # 0.0625
DSA_TOPK = 2048
DSA_KB = 32  # 32 KV tokens per tile block (0 padding waste: 576B = 9*64B exact!)

DSA_IDX_HEADS = 4
DSA_IDX_DIM = 128
DSA_IDX_SCALE = 1.0 / math.sqrt(DSA_IDX_DIM)  # 0.0883883476

# Attention packet sizes (all exact 64-byte multiples, ZERO padding waste!)
Q_TILE_BYTES = 32 * 2 * 72                   # 4,608 B ([32_s, 2_hb, 8_h, 8_d] bfp16ebs8)
K_PAIR_BYTES = 32 * 2 * 72                   # 4,608 B (16 keys: [32_s, 2_kb, 8_k, 8_d])
K_BLK_BYTES = 2 * K_PAIR_BYTES               # 9,216 B (32 keys = 2 pairs of 16 keys)
V_PAIR_BYTES = 4 * 2 * 72                    # 576 B = 9*64B ([4_kb, 2_db, 8_d, 8_k], exact 64B!)
V_BLK_BYTES = 16 * V_PAIR_BYTES              # 9,216 B (16 dim-pairs x 16 dims x 32 keys)
KV_PKT_BYTES = K_BLK_BYTES + V_BLK_BYTES     # 18,432 B (4,608 i32)
O_TILE_BYTES = DSA_N_HEADS * DSA_HEAD_DIM * 2  # 8,192 B ([16_dp, 2_hb, 2_db, 8_h, 8_d] BF16)

# Indexer packet sizes (all 64-byte aligned!)
IDX_Q_BYTES = DSA_IDX_HEADS * 16 * 72        # 4,608 B (4 heads x 8 q x 128 dim bfp16ebs8)
IDX_W_BYTES = 64                             # 4 heads x 8 q BF16 = 64 B
IDX_Q_PKT_BYTES = IDX_Q_BYTES + IDX_W_BYTES  # 4,672 B (1,168 i32)
IDX_KB = 32                                  # 32 keys per multicast packet (4 strips of 8x128)
IDX_K_PKT_BYTES = 4 * 16 * 72                # 4,608 B (1,152 i32)
IDX_OUT_KEYS = 64                            # Emit 8 queries x 64 keys FP32 = 2,048 B per egress pkt
IDX_OUT_PKT_BYTES = 8 * IDX_OUT_KEYS * 4     # 2,048 B (512 i32)


# ---------------------------------------------------------------------------
# Bit-exact BFP16EBS8 & BF16 host packing / unpacking helpers
# ---------------------------------------------------------------------------

def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    u[(u & 0x7F800000) == 0] = 0
    lsb = (u >> 16) & 1
    u = (u + np.uint32(0x7FFF) + lsb) >> 16
    return u.astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quant_bfp16_ebs8_blocks(blocks_8x8: np.ndarray) -> np.ndarray:
    """Vectorized bit-exact BFP16EBS8 quantization for (..., 8, 8) FP32 blocks -> (..., 72) uint8.
    Matches hardware `vst.push.bfp16ebs8.from.fp32` (set.rounding 12) and `gen_npu_kernels.quant_bfp16_block`
    to 0/72 byte mismatches (8 interleaved [E_r, m_r[0..7]] groups)."""
    shape = blocks_8x8.shape[:-2]
    x = np.ascontiguousarray(blocks_8x8, dtype=np.float32).reshape(-1, 8, 8)
    n = x.shape[0]
    u = x.view(np.uint32)
    exp = ((u >> 23) & 0xFF).astype(np.int32)
    max_exp = np.max(np.where(exp == 0, 0, exp), axis=-1)
    sh = np.where(max_exp > 0, max_exp - 133, 0)
    scale = np.ldexp(np.ones_like(sh, dtype=np.float32), -sh)
    q = np.rint(x * scale[:, :, None]).astype(np.int32)
    overflow = np.any(q >= 128, axis=-1) | np.any(q < -128, axis=-1)
    if np.any(overflow):
        max_exp = np.where(overflow, np.minimum(max_exp + 1, 255), max_exp)
        sh2 = np.where(max_exp > 0, max_exp - 133, 0)
        scale2 = np.ldexp(np.ones_like(sh2, dtype=np.float32), -sh2)
        q = np.rint(x * scale2[:, :, None]).astype(np.int32)
    q = np.clip(q, -128, 127).astype(np.int8)
    q = np.where(max_exp[:, :, None] == 0, np.int8(0), q)
    out = np.empty((n, 8, 9), dtype=np.uint8)
    out[:, :, 0] = max_exp.astype(np.uint8)
    out[:, :, 1:] = q.view(np.uint8)
    return out.reshape(*shape, 72)


def pack_dsa_q(Q: np.ndarray) -> np.ndarray:
    """Pack Q [N_Q, 16, 256] FP32 (pre-scaled by 1/16) -> [8 cols, n_qb, 4 rows, 4608] uint8.
    Inner layout is [32_s, 2_hb, 8_h, 8_d] for 2x2 mma.bfp16ebs8.m8n8k8."""
    N_Q, H, D = Q.shape
    assert N_Q % 32 == 0 and H == DSA_N_HEADS and D == DSA_HEAD_DIM
    n_qb = N_Q // 32
    Qs = np.ascontiguousarray(Q * DSA_SCALE, dtype=np.float32)
    # [n_qb, 8_col, 4_row, 2_hb, 8_h, 32_s, 8_d] -> [8_col, n_qb, 4_row, 32_s, 2_hb, 8_h, 8_d]
    blks = Qs.reshape(n_qb, 8, 4, 2, 8, 32, 8).transpose(1, 0, 2, 5, 3, 4, 6)
    return np.ascontiguousarray(quant_bfp16_ebs8_blocks(blks).reshape(8, n_qb, 4, Q_TILE_BYTES)).ravel()


def pack_dsa_kv_blocks(K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Pack K [L_KV, 256] & V [L_KV, 256] FP32 -> [L_KV/32, 18432] uint8 KV blocks (ZERO padding!)."""
    L_KV, D = K.shape
    assert L_KV % DSA_KB == 0 and D == DSA_HEAD_DIM and V.shape == (L_KV, D)
    n_kv = L_KV // DSA_KB
    # K: [n_kv, 2_pair, 2_kb, 8_k, 32_s, 8_d] -> [n_kv, 2_pair, 32_s, 2_kb, 8_k, 8_d]
    k_blks = K.reshape(n_kv, 2, 2, 8, 32, 8).transpose(0, 1, 4, 2, 3, 5)
    k_u8 = quant_bfp16_ebs8_blocks(k_blks).reshape(n_kv, K_BLK_BYTES)
    # V: [n_kv, 4_kb, 8_k, 16_dp, 2_db, 8_d] -> [n_kv, 16_dp, 4_kb, 2_db, 8_d, 8_k]
    v_blks = V.reshape(n_kv, 4, 8, 16, 2, 8).transpose(0, 3, 1, 4, 5, 2)
    v_u8 = quant_bfp16_ebs8_blocks(v_blks).reshape(n_kv, V_BLK_BYTES)
    return np.ascontiguousarray(np.concatenate([k_u8, v_u8], axis=-1))


def pack_dsa_kv_stream(K: np.ndarray, V: np.ndarray, n_q_batches: int, causal: bool) -> np.ndarray:
    """Build exact KV stream buffer for dense causal (lower-triangle) or sparse (full topk) mode."""
    kv_blks = pack_dsa_kv_blocks(K, V)
    if causal:
        # Each Q batch qb = 32 queries = 1 KB=32 block -> stream only kv_b = 0..qb!
        seq = [kv_blks[: qb + 1] for qb in range(n_q_batches)]
        return np.ascontiguousarray(np.concatenate(seq, axis=0)).ravel()
    return np.ascontiguousarray(np.tile(kv_blks, (n_q_batches, 1))).ravel()


def pack_dsa_kv_sparse_per_batch(K_g: np.ndarray, V_g: np.ndarray) -> np.ndarray:
    """Pack per-Q-batch gathered sparse KV: K_g/V_g [n_qb, topk, 256] -> [n_qb * topk/32, 18432] uint8."""
    n_qb, topk, D = K_g.shape
    assert topk % DSA_KB == 0 and D == DSA_HEAD_DIM
    chunks = [pack_dsa_kv_blocks(K_g[b], V_g[b]) for b in range(n_qb)]
    return np.ascontiguousarray(np.concatenate(chunks, axis=0)).ravel()


def unpack_dsa_o(raw_u8: np.ndarray, N_Q: int) -> np.ndarray:
    """Unpack [N_Q, 8192] uint8 (layout [n_qb, 32, 16_dp, 2_hb, 2_db, 8_h, 8_d] BF16) -> [N_Q, 16, 256] f32."""
    n_qb = N_Q // 32
    arr = raw_u8.view(np.uint16).reshape(n_qb, 32, 16, 2, 2, 8, 8)
    f32 = bf16_u16_to_f32(arr)
    return f32.transpose(0, 1, 3, 5, 2, 4, 6).reshape(N_Q, DSA_N_HEADS, DSA_HEAD_DIM)


def pack_idx_q(IQ: np.ndarray, IW: np.ndarray) -> np.ndarray:
    """Pack indexer Q [N_Q, 4, 128] & weights IW [N_Q, 4] -> [8 cols, n_qb, 4 rows, 4672] uint8."""
    N_Q, H, D = IQ.shape
    assert N_Q % 256 == 0 and H == DSA_IDX_HEADS and D == DSA_IDX_DIM and IW.shape == (N_Q, H)
    n_qb = N_Q // 256
    IQs = np.ascontiguousarray(IQ * DSA_IDX_SCALE, dtype=np.float32)
    blks = IQs.reshape(n_qb, 8, 4, 8, 4, 16, 8).transpose(1, 0, 2, 4, 5, 3, 6)
    q_u8 = quant_bfp16_ebs8_blocks(blks).reshape(8, n_qb, 4, IDX_Q_BYTES)
    w_bf16 = f32_to_bf16_u16(IW.reshape(n_qb, 8, 4, 8, 4).transpose(1, 0, 2, 4, 3)).view(np.uint8)
    w_u8 = w_bf16.reshape(8, n_qb, 4, IDX_W_BYTES)
    return np.ascontiguousarray(np.concatenate([q_u8, w_u8], axis=-1)).ravel()


def pack_idx_k(IK: np.ndarray, n_q_batches: int = 1) -> np.ndarray:
    """Pack indexer K [L_KV, 128] FP32 -> [n_q_batches, L_KV/32, 4608] uint8."""
    L_KV, D = IK.shape
    assert L_KV % IDX_KB == 0 and D == DSA_IDX_DIM
    n_pkts = L_KV // IDX_KB
    blks = IK.reshape(n_pkts, 4, 8, 16, 8).transpose(0, 1, 3, 2, 4)
    one = quant_bfp16_ebs8_blocks(blks).reshape(n_pkts, IDX_K_PKT_BYTES)
    if n_q_batches > 1:
        one = np.tile(one, (n_q_batches, 1))
    return np.ascontiguousarray(one).ravel()


def unpack_idx_scores(raw_u8: np.ndarray, N_Q: int, L_KV: int) -> np.ndarray:
    """Unpack indexer scores [n_qb, L_KV/64, 32, 8_blk, 8_q, 8_k] FP32 -> [N_Q, L_KV] FP32."""
    n_qb = N_Q // 256
    n_op = L_KV // IDX_OUT_KEYS
    arr = raw_u8.view(np.float32).reshape(n_qb, n_op, 32, 8, 8, 8)
    return arr.transpose(0, 2, 4, 1, 3, 5).reshape(N_Q, L_KV)


# ---------------------------------------------------------------------------
# Shared Low-IR AIE2P microkernels (4-chain 2x2 512-MAC/cyc BFP16 MMA!)
# ---------------------------------------------------------------------------

def _emit_dsa_low_ops(L: list[str], core_sym: str) -> None:
    e = L.append

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmul_bf16x64_f32("
        "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %r = mmul.bf16bf16.m8n8k1 %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmac_bf16x64_f32("
        "%acc: reg<aie2p.mbms x4>, %a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %r = mma.bf16bf16.m8n8k1 %acc, %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")

    # Pack 8 consecutive 8x8 FP32 blocks (2,048 B) -> 576 B = 9*64B exact aligned bfp16ebs8 (ZERO padding!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @pack_8blks_f32_to_bfp8("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %src0 = padda.modifier %src_base, %sm")
    e("  %dst = padda.modifier %dst_base, %dm")
    e("  %c256 = mova.i32 256")
    e("  %m256 = mov.modifier %c256")
    e("  %pst0 = mov.store-fifo.pointer %dst")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp, sp = None, "%pst0", "%pos0", "%src0"
    for b in range(8):
        e(f"  %q0_{b} = vlda.acc {sp}, 0")
        e(f"  %q1_{b} = vlda.acc {sp}, 64")
        e(f"  %q2_{b} = vlda.acc {sp}, 128")
        e(f"  %q3_{b} = vlda.acc {sp}, 192")
        e(f"  %acc_{b} = concat(%q0_{b}, %q1_{b}, %q2_{b}, %q3_{b}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
        if b == 0:
            e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %acc_{b}, {pp}, {posp}")
        else:
            e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %acc_{b}, {pp}, {posp}")
        if b < 7:
            e(f"  %src_{b+1} = padda.modifier {sp}, %m256")
            sp = f"%src_{b+1}"
        fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
    e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
    e("  return")
    e("}")
    e("")

    # 4-chain 2x2 512-MAC/cyc BFP16 MMA: C[16, 16] += A[16, K] @ B[16, K]^T
    # C block layout:
    #   qk_col_major=True:  [c00(hb0,kb0), c10(hb1,kb0), c01(hb0,kb1), c11(hb1,kb1)] -> [2_kb, 2_hb] for pack_8blks!
    #   qk_col_major=False: [c00(hb0,db0), c01(hb0,db1), c10(hb1,db0), c11(hb1,db1)] -> [2_hb, 2_db] for O_acc!
    def _emit_mma_2x2(name: str, k_steps: int, dyn_zflag: bool, qk_col_major: bool) -> None:
        zarg = ", %zflag: reg<aie2p.er>" if dyn_zflag else ""
        e(
            f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{name}("
            "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
            "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
            f"%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>{zarg}) asm {{"
        )
        e("  %am = mov.modifier %a_off")
        e("  %bm = mov.modifier %b_off")
        e("  %cm = mov.modifier %c_off")
        e("  %aptr = padda.modifier %a_base, %am")
        e("  %bptr = padda.modifier %b_base, %bm")
        e("  %cptr0 = padda.modifier %c_base, %cm")
        e("  %c512 = mova.i32 512")
        e("  %m512 = mov.modifier %c512")
        e("  %cptr = padda.modifier %cptr0, %m512")
        e("  %ctrl = mova.i32 780")
        e("  %ctrl0 = add.rr %ctrl, %zflag" if dyn_zflag else "  %ctrl0 = mova.i32 780")

        # Load all 4 8x8 FP32 blocks from ONE pointer %cptr (offsets -512..448 cover all 1024 B!)
        order = [("00", -512), ("10", -256), ("01", 0), ("11", 256)] if qk_col_major else \
                [("00", -512), ("01", -256), ("10", 0), ("11", 256)]
        for nm, boff in order:
            for q in range(4):
                e(f"  %c{nm}_q{q} = vlda.acc %cptr, {boff + q * 64}")
            e(f"  %c{nm}_init = concat(%c{nm}_q0, %c{nm}_q1, %c{nm}_q2, %c{nm}_q3) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")

        e("  %api = mov.load-fifo.pointer %aptr")
        e("  %aposi = mova.fifo.position 0")
        e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
        e("  %bpi = mov.load-fifo.pointer %bptr")
        e("  %bposi = mova.fifo.position 0")
        e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
        cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
        cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"
        c00, c01, c10, c11 = "%c00_init", "%c01_init", "%c10_init", "%c11_init"

        for s in range(k_steps):
            if s > 0 and (s % 4 == 0):
                e(f"  %apf_{s}, %aff_{s}, %aposf_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
                e(f"  %bpf_{s}, %bff_{s}, %bposf_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
                cap, caf, capos = f"%apf_{s}", f"%aff_{s}", f"%aposf_{s}"
                cbp, cbf, cbpos = f"%bpf_{s}", f"%bff_{s}", f"%bposf_{s}"
            aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
            bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
            e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
            e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
            e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
            e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
            cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
            cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
            cf = "%ctrl0" if s == 0 else "%ctrl"
            e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, %a0_{s}, %b0_{s}, {cf}")
            e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, %a0_{s}, %b1_{s}, {cf}")
            e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, %a1_{s}, %b0_{s}, {cf}")
            e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, %a1_{s}, %b1_{s}, {cf}")
            c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

        vals = {"00": c00, "01": c01, "10": c10, "11": c11}
        for nm, boff in order:
            for q in range(4):
                e(f"  %s{nm}_q{q} = slice {vals[nm]}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  vst.acc %s{nm}_q{q}, %cptr, {boff + q * 64}")
        e("  return")
        e("}")
        e("")

    _emit_mma_2x2("mma_2x2_k128_qk", 16, True, qk_col_major=True)
    _emit_mma_2x2("mma_2x2_k32_pv", 4, False, qk_col_major=False)

    # 1x1 k=128 MMA for Indexer (with exact vlda.fill.512 at s=8!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @mma_1x1_k128("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>, %zflag: reg<aie2p.er>) asm {"
    )
    e("  %am = mov.modifier %a_off")
    e("  %bm = mov.modifier %b_off")
    e("  %cm = mov.modifier %c_off")
    e("  %aptr = padda.modifier %a_base, %am")
    e("  %bptr = padda.modifier %b_base, %bm")
    e("  %cptr = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %cq0 = vlda.acc %cptr, 0")
    e("  %cq1 = vlda.acc %cptr, 64")
    e("  %cq2 = vlda.acc %cptr, 128")
    e("  %cq3 = vlda.acc %cptr, 192")
    e("  %c_init = concat(%cq0, %cq1, %cq2, %cq3) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
    e("  %api = mov.load-fifo.pointer %aptr")
    e("  %aposi = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
    e("  %bpi = mov.load-fifo.pointer %bptr")
    e("  %bposi = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"
    cval = "%c_init"
    for s in range(16):
        if s > 0 and (s % 8 == 0):
            e(f"  %apf_{s}, %aff_{s}, %aposf_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bpf_{s}, %bff_{s}, %bposf_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%apf_{s}", f"%aff_{s}", f"%aposf_{s}"
            cbp, cbf, cbpos = f"%bpf_{s}", f"%bff_{s}", f"%bposf_{s}"
        aop = "vlda.pop.bfp16ebs8.buffered64" if (s % 8 == 0) else "vlda.pop.bfp16ebs8"
        bop = "vldb.pop.bfp16ebs8.buffered64" if (s % 8 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a_{s}, %ap_{s+1}, %af_{s+1}, %apos_{s+1} = {aop} {cap}, {caf}, {capos}")
        e(f"  %b_{s}, %bp_{s+1}, %bf_{s+1}, %bpos_{s+1} = {bop} {cbp}, {cbf}, {cbpos}")
        cap, caf, capos = f"%ap_{s+1}", f"%af_{s+1}", f"%apos_{s+1}"
        cbp, cbf, cbpos = f"%bp_{s+1}", f"%bf_{s+1}", f"%bpos_{s+1}"
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c_{s} = mma.bfp16ebs8.m8n8k8 {cval}, %a_{s}, %b_{s}, {cf}")
        cval = f"%c_{s}"
    for q in range(4):
        e(f"  %cs_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        e(f"  vst.acc %cs_q{q}, %cptr, {q * 64}")
    e("  return")
    e("}")
    e("")

    # Zero-scalarization 64-lane minimax Horner exp(x)
    e("func.def inline @vexp_64(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %cmin = vector.splatf -80.0 : vector<64xf32>")
    e("  %xc = vector.maxnumf<nnan|ninf|nsz> %x, %cmin : vector<64xf32>")
    e("  %xcb = vector.fptrunc<daz> %xc : vector<64xf32> to vector<64xbf16>")
    e("  %l2e = vector.splatf 1.44269504 : vector<64xbf16>")
    e("  %z = low.invoke @vmul_bf16x64_f32(%xcb, %l2e) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %magic = vector.splatf 12582912.0 : vector<64xf32>")
    e("  %zm = vector.addf %z, %magic : vector<64xf32>")
    e("  %m = vector.subf %zm, %magic : vector<64xf32>")
    e("  %f = vector.subf %z, %m : vector<64xf32>")
    e("  %fb = vector.fptrunc<daz> %f : vector<64xf32> to vector<64xbf16>")
    e("  %a3 = vector.splatf 0.055504 : vector<64xbf16>")
    e("  %a2 = vector.splatf 0.240226 : vector<64xf32>")
    e("  %a1 = vector.splatf 0.693147 : vector<64xf32>")
    e("  %a0 = vector.splatf 1.0 : vector<64xf32>")
    e("  %p2 = low.invoke @vmac_bf16x64_f32(%a2, %a3, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p2b = vector.fptrunc<daz> %p2 : vector<64xf32> to vector<64xbf16>")
    e("  %p1 = low.invoke @vmac_bf16x64_f32(%a1, %p2b, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1b = vector.fptrunc<daz> %p1 : vector<64xf32> to vector<64xbf16>")
    e("  %poly = low.invoke @vmac_bf16x64_f32(%a0, %p1b, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %polyb = vector.fptrunc<daz> %poly : vector<64xf32> to vector<64xbf16>")
    e("  %pow2 = vector.exp2f<afn> %m : vector<64xf32>")
    e("  %pow2b = vector.fptrunc<daz> %pow2 : vector<64xf32> to vector<64xbf16>")
    e("  %res = low.invoke @vmul_bf16x64_f32(%polyb, %pow2b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %res : vector<64xf32>")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 1: @nc16_dsa_attn_32core (32 tiles, KB=32 2x2 MMA Flash Online Softmax)
# ---------------------------------------------------------------------------

def _emit_dsa_attn_kernel(
    L: list[str],
    n_q_batches: int,
    n_kv_blks: int,
    causal: bool,
    kernel_name: str,
) -> None:
    e = L.append
    q_i32 = Q_TILE_BYTES // 4      # 1,152
    kv_i32 = KV_PKT_BYTES // 4     # 4,608
    o_i32 = O_TILE_BYTES // 4      # 2,048
    tq = f"tile<{q_i32}xi32>"
    tkv = f"tile<{kv_i32}xi32>"
    to = f"tile<{o_i32}xi32>"

    total_q_pkts_col = n_q_batches * 4
    total_kv_pkts = (n_q_batches * (n_q_batches + 1)) // 2 if causal else n_q_batches * n_kv_blks

    # Flash step over KB=32 keys using 2x2 512-MAC/cyc MMA + dynamic O_acc rescale skip!
    # work_buf (4,608 B) layout:
    #   [0..2048):    S_blk[4_kb, 2_hb, 64] FP32 (exact [s, hb] order for 1-call @pack_8blks_f32_to_bfp8!)
    #   [2048..2624): P_bfp (576 B = 9*64B exact!)
    #   [2624..2880): m_old[64] FP32 (lanes 0..15 live)
    #   [2880..3136): m_new[64] FP32 (lanes 0..15 live)
    #   [3136..3392): l_acc[64] FP32 (lanes 0..15 live)
    #   [3392..3648): alpha[64] FP32 (lanes 0..15 live)
    #   [3648..3904): tmp_f[64] FP32 (row-max / row-sum / broadcast)
    #   [3904..4160): msk_f[64] FP32 (boundary causal mask)
    #   [4160..4416): l_blk[64] FP32 (lanes 0..15 live)
    #   [4416..4544): tmp_b0[64] BF16 (alpha_8x8 hb=0)
    #   [4544..4672): tmp_b1[64] BF16 (alpha_8x8 hb=1) -> make sz_w = 4672 B (73*64B)!
    e(
        "func.def inline @dsa_flash_step_kb32("
        "%q_buf: buffer, %kv_buf: buffer, %o_buf: buffer, %w_buf: buffer, "
        "%is_bdy: i1, %max_k_in_blk: index) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e("  %o2624 = index.constant 2624 : offset")
    e("  %o2880 = index.constant 2880 : offset")
    e("  %o3136 = index.constant 3136 : offset")
    e("  %o3392 = index.constant 3392 : offset")
    e("  %o3648 = index.constant 3648 : offset")
    e("  %o3904 = index.constant 3904 : offset")
    e("  %o4160 = index.constant 4160 : offset")
    e("  %o4416 = index.constant 4416 : offset")
    e("  %o4544 = index.constant 4544 : offset")
    e("  %s_f32 = buffer.view %w_buf[%o0] : buffer -> view<512xf32>")
    e("  %m_old = buffer.view %w_buf[%o2624] : buffer -> view<64xf32>")
    e("  %m_new = buffer.view %w_buf[%o2880] : buffer -> view<64xf32>")
    e("  %l_acc = buffer.view %w_buf[%o3136] : buffer -> view<64xf32>")
    e("  %alpha = buffer.view %w_buf[%o3392] : buffer -> view<64xf32>")
    e("  %tmp_f = buffer.view %w_buf[%o3648] : buffer -> view<64xf32>")
    e("  %msk_f = buffer.view %w_buf[%o3904] : buffer -> view<64xf32>")
    e("  %l_blk = buffer.view %w_buf[%o4160] : buffer -> view<64xf32>")
    e("  %tmp_b0 = buffer.view %w_buf[%o4416] : buffer -> view<64xbf16>")
    e("  %tmp_b1 = buffer.view %w_buf[%o4544] : buffer -> view<64xbf16>")
    e("  %o_f32 = buffer.view %o_buf[%o0] : buffer -> view<4096xf32>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %c192 = index.constant 192 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c320 = index.constant 320 : index")
    e("  %c384 = index.constant 384 : index")
    e("  %c448 = index.constant 448 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i2048 = scalar.constant 2048 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i6912 = scalar.constant 6912 : i32")
    e("  %i9216 = scalar.constant 9216 : i32")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %z64f_step = vector.splatf 0.0 : vector<64xf32>")
    e("  %neg_inf = scalar.constant -1.0e9 : f32")
    e("  %thresh = scalar.constant 0.9999 : f32")
    e("  %one_f = scalar.constant 1.0 : f32")

    # 1) Q @ K^T: 2 pairs of 16 keys -> 4 calls to 4-chain 2x2 @mma_2x2_k128_qk!
    #    Fills S_blk[0..7] in [kb=0..3, hb=0..1] order!
    e("  low.invoke @mma_2x2_k128_qk(%q_buf, %i0, %kv_buf, %i0, %w_buf, %i0, %i1) : (buffer, i32, buffer, i32, buffer, i32, i32)")
    e("  low.invoke @mma_2x2_k128_qk(%q_buf, %i2304, %kv_buf, %i2304, %w_buf, %i0, %i0) : (buffer, i32, buffer, i32, buffer, i32, i32)")
    e("  low.invoke @mma_2x2_k128_qk(%q_buf, %i0, %kv_buf, %i4608, %w_buf, %i1024, %i1) : (buffer, i32, buffer, i32, buffer, i32, i32)")
    e("  low.invoke @mma_2x2_k128_qk(%q_buf, %i2304, %kv_buf, %i6912, %w_buf, %i1024, %i0) : (buffer, i32, buffer, i32, buffer, i32, i32)")

    # 2) Causal boundary mask (ONLY executed on 1 diagonal block per query!)
    if causal:
        e("  scf.if %is_bdy {")
        e("    scf.for %kb = [%c0 to %c4 step %c1] {")
        e("      %kbase = index.mul %kb, %c8 : index")
        e("      scf.for %j = [%c0 to %c8 step %c1] {")
        e("        %gk = index.add %kbase, %j : index")
        e("        %bad = index.cmp ugt, %gk, %max_k_in_blk : index")
        e("        %mv = scf.select %bad, %neg_inf, %z0f : f32")
        e("        scf.for %r = [%c0 to %c8 step %c1] {")
        e("          %ci = index.madd %r, %c8, %j : index")
        e("          view.store %mv, %msk_f[%ci] : f32, view<64xf32>")
        e("        }")
        e("      }")
        e("      %vm = vector.load %msk_f[%c0] : view<64xf32> -> vector<64xf32>")
        e("      %so0 = index.mul %kb, %c128 : index")
        e("      %so1 = index.add %so0, %c64 : index")
        e("      %vs0 = vector.load %s_f32[%so0] : view<512xf32> -> vector<64xf32>")
        e("      %vs1 = vector.load %s_f32[%so1] : view<512xf32> -> vector<64xf32>")
        e("      %ms0 = vector.addf %vs0, %vm : vector<64xf32>")
        e("      %ms1 = vector.addf %vs1, %vm : vector<64xf32>")
        e("      vector.store %ms0, %s_f32[%so0] : vector<64xf32>, view<512xf32>")
        e("      vector.store %ms1, %s_f32[%so1] : vector<64xf32>, view<512xf32>")
        e("    }")
        e("  }")

    # 3) Row-max across 32 keys for all 16 heads -> m_new[0..15]
    #    For hb=0: S blocks at 0, 128, 256, 384; for hb=1: 64, 192, 320, 448!
    e("  scf.for %hb = [%c0 to %c2 step %c1] {")
    e("    %ho = index.mul %hb, %c64 : index")
    e("    %i_k1 = index.add %ho, %c128 : index")
    e("    %i_k2 = index.add %ho, %c256 : index")
    e("    %i_k3 = index.add %ho, %c384 : index")
    e("    %s0 = vector.load %s_f32[%ho] : view<512xf32> -> vector<64xf32>")
    e("    %s1 = vector.load %s_f32[%i_k1] : view<512xf32> -> vector<64xf32>")
    e("    %s2 = vector.load %s_f32[%i_k2] : view<512xf32> -> vector<64xf32>")
    e("    %s3 = vector.load %s_f32[%i_k3] : view<512xf32> -> vector<64xf32>")
    e("    %m01 = vector.maxnumf<nnan|ninf|nsz> %s0, %s1 : vector<64xf32>")
    e("    %m23 = vector.maxnumf<nnan|ninf|nsz> %s2, %s3 : vector<64xf32>")
    e("    %smax = vector.maxnumf<nnan|ninf|nsz> %m01, %m23 : vector<64xf32>")
    e("    vector.store %smax, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("    %h0 = index.mul %hb, %c8 : index")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %ro = index.mul %r, %c8 : index")
    e("      %v8 = vector.load %tmp_f[%ro] : view<64xf32> -> vector<8xf32>")
    e("      %rm = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %v8, %neg_inf : vector<8xf32>, f32")
    e("      %hi = index.add %h0, %r : index")
    e("      view.store %rm, %m_new[%hi] : f32, view<64xf32>")
    e("    }")
    e("  }")
    e("  %vm_old = vector.load %m_old[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vm_blk = vector.load %m_new[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vm_new = vector.maxnumf<nnan|ninf|nsz> %vm_old, %vm_blk : vector<64xf32>")
    e("  vector.store %vm_new, %m_new[%c0] : vector<64xf32>, view<64xf32>")
    e("  %vdm = vector.subf %vm_old, %vm_new : vector<64xf32>")
    e("  %valpha = func.call @vexp_64(%vdm) : (vector<64xf32>) -> (vector<64xf32>)")
    e("  vector.store %valpha, %alpha[%c0] : vector<64xf32>, view<64xf32>")
    e("  vector.store %vm_new, %m_old[%c0] : vector<64xf32>, view<64xf32>")

    # 4) P = exp(S - m_new) across all 8 blocks -> 1 call to @pack_8blks_f32_to_bfp8 + rowsum l_blk!
    e("  scf.for %hb = [%c0 to %c2 step %c1] {")
    e("    %h0 = index.mul %hb, %c8 : index")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %hi = index.add %h0, %r : index")
    e("      %mv = view.load %m_new[%hi] : view<64xf32> -> f32")
    e("      %ro = index.mul %r, %c8 : index")
    e("      %vm8 = vector.splat %mv : vector<8xf32>")
    e("      vector.store %vm8, %tmp_f[%ro] : vector<8xf32>, view<64xf32>")
    e("    }")
    e("    %vm_8x8 = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
    e("    %ho = index.mul %hb, %c64 : index")
    e("    %psum = scf.for %kb = [%c0 to %c4 step %c1](%acc = %z64f_step : vector<64xf32>) -> (vector<64xf32>) {")
    e("      %si = index.madd %kb, %c128, %ho : index")
    e("      %sk = vector.load %s_f32[%si] : view<512xf32> -> vector<64xf32>")
    e("      %dk = vector.subf %sk, %vm_8x8 : vector<64xf32>")
    e("      %pk = func.call @vexp_64(%dk) : (vector<64xf32>) -> (vector<64xf32>)")
    e("      vector.store %pk, %s_f32[%si] : vector<64xf32>, view<512xf32>")
    e("      %nacc = vector.addf %acc, %pk : vector<64xf32>")
    e("      scf.yield %nacc : vector<64xf32>")
    e("    }")
    e("    vector.store %psum, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %ro = index.mul %r, %c8 : index")
    e("      %v8 = vector.load %tmp_f[%ro] : view<64xf32> -> vector<8xf32>")
    e("      %rs = vector.reduce<addf> %v8, %z0f : vector<8xf32>, f32")
    e("      %hi = index.add %h0, %r : index")
    e("      view.store %rs, %l_blk[%hi] : f32, view<64xf32>")
    e("    }")
    e("  }")
    # ONE single call packs ALL 8 blocks of P directly into 576B exact 2x2 MMA order!
    e("  low.invoke @pack_8blks_f32_to_bfp8(%w_buf, %i0, %w_buf, %i2048) : (buffer, i32, buffer, i32)")

    # Update l_acc = alpha * l_acc + l_blk (FP32-grade double-BF16!)
    e("  %vl_old = vector.load %l_acc[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vl_blk = vector.load %l_blk[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %val_b = vector.fptrunc<daz> %valpha : vector<64xf32> to vector<64xbf16>")
    e("  %vlo_h = vector.fptrunc<daz> %vl_old : vector<64xf32> to vector<64xbf16>")
    e("  %vlo_hf = vector.extf %vlo_h : vector<64xbf16> to vector<64xf32>")
    e("  %vlo_rem = vector.subf %vl_old, %vlo_hf : vector<64xf32>")
    e("  %vlo_lb = vector.fptrunc<daz> %vlo_rem : vector<64xf32> to vector<64xbf16>")
    e("  %vl_sc0 = low.invoke @vmac_bf16x64_f32(%vl_blk, %val_b, %vlo_h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vl_new = low.invoke @vmac_bf16x64_f32(%vl_sc0, %val_b, %vlo_lb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %vl_new, %l_acc[%c0] : vector<64xf32>, view<64xf32>")

    # 5) Dynamic O_acc rescale (ONLY when any of the 16 heads has alpha < 0.9999 -> skipped on ~85% of blocks!)
    e("  %va16 = vector.load %alpha[%c0] : view<64xf32> -> vector<16xf32>")
    e("  %amin = vector.reduce<minnumf, reassoc|nnan|ninf|nsz> %va16, %one_f : vector<16xf32>, f32")
    e("  %need_sc = scalar.cmpf olt, %amin, %thresh : f32")
    e("  scf.if %need_sc {")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %af0 = view.load %alpha[%r] : view<64xf32> -> f32")
    e("      %ab0 = scalar.fptrunc %af0 : f32 to bf16")
    e("      %r8 = index.add %r, %c8 : index")
    e("      %af1 = view.load %alpha[%r8] : view<64xf32> -> f32")
    e("      %ab1 = scalar.fptrunc %af1 : f32 to bf16")
    e("      %ro = index.mul %r, %c8 : index")
    e("      %va8_0 = vector.splat %ab0 : vector<8xbf16>")
    e("      %va8_1 = vector.splat %ab1 : vector<8xbf16>")
    e("      vector.store %va8_0, %tmp_b0[%ro] : vector<8xbf16>, view<64xbf16>")
    e("      vector.store %va8_1, %tmp_b1[%ro] : vector<8xbf16>, view<64xbf16>")
    e("    }")
    e("    %va_h0 = vector.load %tmp_b0[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("    %va_h1 = vector.load %tmp_b1[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("    scf.for %dp = [%c0 to %c16 step %c1] {")
    e("      %base = index.mul %dp, %c256 : index")
    e("      scf.for %db = [%c0 to %c2 step %c1] {")
    e("        %db64 = index.mul %db, %c64 : index")
    e("        %oi0 = index.add %base, %db64 : index")
    e("        %oi1 = index.add %oi0, %c128 : index")
    for tag, ois, vas in [("0", "%oi0", "%va_h0"), ("1", "%oi1", "%va_h1")]:
        e(f"        %vo_{tag} = vector.load %o_f32[{ois}] : view<4096xf32> -> vector<64xf32>")
        e(f"        %vh_{tag} = vector.fptrunc<daz> %vo_{tag} : vector<64xf32> to vector<64xbf16>")
        e(f"        %vhf_{tag} = vector.extf %vh_{tag} : vector<64xbf16> to vector<64xf32>")
        e(f"        %vr_{tag} = vector.subf %vo_{tag}, %vhf_{tag} : vector<64xf32>")
        e(f"        %vl_{tag} = vector.fptrunc<daz> %vr_{tag} : vector<64xf32> to vector<64xbf16>")
        e(f"        %s0_{tag} = low.invoke @vmul_bf16x64_f32(%vh_{tag}, {vas}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"        %sf_{tag} = low.invoke @vmac_bf16x64_f32(%s0_{tag}, %vl_{tag}, {vas}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"        vector.store %sf_{tag}, %o_f32[{ois}] : vector<64xf32>, view<4096xf32>")
    e("      }")
    e("    }")
    e("  }")

    # 6) O_acc += P @ V via ONLY 16 calls to 4-chain 2x2 @mma_2x2_k32_pv!
    e("  scf.for %dp = [%c0 to %c16 step %c1] {")
    e("    %dp_i = index.cast %dp : index to i32")
    e("    %v_off0 = scalar.muli %dp_i, %i576 : i32")
    e("    %v_off = scalar.addi %i9216, %v_off0 : i32")
    e("    %o_off = scalar.muli %dp_i, %i1024 : i32")
    e("    low.invoke @mma_2x2_k32_pv(%w_buf, %i2048, %kv_buf, %v_off, %o_buf, %o_off) : (buffer, i32, buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Pure-DMA helpers for DSA Attention
    e(f"func.def inline @dsa_q_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_q_pkts_col} : index")
    e(f"  %step = index.constant {Q_TILE_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{q_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{q_i32}xi32> to view<{q_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @dsa_kv_ingress(%src: buffer, %dst_ch: channel<{tkv}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_kv_pkts} : index")
    e(f"  %step = index.constant {KV_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %off = index.scale %p, %step : index, offset -> offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{kv_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tkv}> -> (write<{tkv}>, view<{kv_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{kv_i32}xi32> to view<{kv_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tkv}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @dsa_q_dist4(%src: channel<{tq}>, %d0: channel<{tq}>, %d1: channel<{tq}>, %d2: channel<{tq}>, %d3: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_q_batches} : index")
    e("  scf.for %qb = [%c0 to %n step %c1] {")
    for r in range(4):
        e(f"    %r{r}, %v{r} = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tq}>, write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @dsa_kv_bcast4(%src: channel<{tkv}>, %d0: channel<{tkv}>, %d1: channel<{tkv}>, %d2: channel<{tkv}>, %d3: channel<{tkv}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_kv_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tkv}> -> (read<{tkv}>, read<{tkv}>, read<{tkv}>, read<{tkv}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tkv}> -> (write<{tkv}>, view<{kv_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tkv}>, write<{tkv}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @dsa_out_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_q_batches} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%q_in: buffer, %kv_in: buffer, %o_out: buffer) {"
    )
    e("  %qu, %kvu, %ou = buffer.assume.noalias %q_in, %kv_in, %o_out : buffer, buffer, buffer")
    e("  %qg, %kvg, %og = buffer.assume.alignment %qu, %kvu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_q = index.constant {Q_TILE_BYTES} : offset")
    e(f"  %sz_q2 = index.constant {2 * Q_TILE_BYTES} : offset")
    e(f"  %sz_kv = index.constant {KV_PKT_BYTES} : offset")
    e(f"  %sz_kv2 = index.constant {2 * KV_PKT_BYTES} : offset")
    e(f"  %sz_o = index.constant {O_TILE_BYTES} : offset")
    e("  %sz_oacc = index.constant 16384 : offset")
    e("  %sz_w = index.constant 4672 : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_q_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_q2 : buffer")
        e(f"  %mt_qv_{col} = buffer.view %mt_q_{col}[%o] : buffer -> view<2x{q_i32}xi32>")
        e(f"  %mt_qch_{col} = channel.bind<fifo> %mt_qv_{col}, %cap2 : view<2x{q_i32}xi32>, index -> channel<{tq}>")
        e(f"  %mt_kv_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_kv2 : buffer")
        e(f"  %mt_kvv_{col} = buffer.view %mt_kv_{col}[%o] : buffer -> view<2x{kv_i32}xi32>")
        e(f"  %mt_kvch_{col} = channel.bind<fifo> %mt_kvv_{col}, %cap2 : view<2x{kv_i32}xi32>, index -> channel<{tkv}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_o : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{o_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{o_i32}xi32>, index -> channel<{to}>")

            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %qb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_q : buffer")
            e(f"  %kvb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_kv : buffer")
            e(f"  %oacc_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_oacc : buffer")
            e(f"  %wb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_w : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %qv_{tid} = buffer.view %qb_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %kvv_{tid} = buffer.view %kvb_{tid}[%o] : buffer -> view<1x{kv_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{o_i32}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %kvch_{tid} = channel.bind<fifo> %kvv_{tid}, %cap1 : view<1x{kv_i32}xi32>, index -> channel<{tkv}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{o_i32}xi32>, index -> channel<{to}>")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %qoff_{col} = index.constant {col * total_q_pkts_col * Q_TILE_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_q_ingress(%qg, %qoff_{col}, %mt_qch_{col}) : (buffer, offset, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_kv_ingress(%kvg, %mt_kvch_{col}) : (buffer, channel<{tkv}>) }}")
        qdsts = ", ".join(f"%qch_{t}" for t in tids)
        kvdsts = ", ".join(f"%kvch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_q_dist4(%mt_qch_{col}, {qdsts}) : (channel<{tq}>, channel<{tq}>, channel<{tq}>, channel<{tq}>, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_kv_bcast4(%mt_kvch_{col}, {kvdsts}) : (channel<{tkv}>, channel<{tkv}>, channel<{tkv}>, channel<{tkv}>, channel<{tkv}>) }}")
        for t in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{to}>, channel<{to}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for qb in range(n_q_batches):
        for r in range(4):
            toks = []
            for col in range(8):
                tid = col * 4 + r
                off = (qb * 32 + tid) * O_TILE_BYTES
                e(f"    %off_{qb}_{tid} = index.constant {off} : offset")
                e(f"    %ext_{qb}_{tid} = buffer.view %og[%off_{qb}_{tid}] : buffer -> view<{o_i32}xi32>")
                e(f"    %r_{qb}_{tid}, %v_{qb}_{tid} = channel.acquire %mt_och_{tid} : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
                e(f"    %t_{qb}_{tid} = kernel.async.copy %v_{qb}_{tid} to %ext_{qb}_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{o_i32}xi32> to view<{o_i32}xi32> -> kernel.async.token")
                toks.append(f"%t_{qb}_{tid}")
            e(f"    %g_{qb}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %g_{qb}_{r} {{newer_groups = 0}} : kernel.async.group")
            for col in range(8):
                tid = col * 4 + r
                e(f"    channel.release %r_{qb}_{tid} : read<{to}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c31 = index.constant 31 : index")
            e("    %c32 = index.constant 32 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c128 = index.constant 128 : index")
            e("    %c192 = index.constant 192 : index")
            e("    %c256 = index.constant 256 : index")
            e("    %c4096 = index.constant 4096 : index")
            e(f"    %tid_c = index.constant {tid} : index")
            e(f"    %n_qb = index.constant {n_q_batches} : index")
            e(f"    %n_kv_fixed = index.constant {n_kv_blks} : index")
            e("    %o2624 = index.constant 2624 : offset")
            e("    %o3136 = index.constant 3136 : offset")
            e("    %o4416 = index.constant 4416 : offset")
            e("    %o4544 = index.constant 4544 : offset")
            e(f"    %o_f32 = buffer.view %oacc_{tid}[%o] : buffer -> view<4096xf32>")
            e(f"    %out_bf = buffer.view %ob_{tid}[%o] : buffer -> view<4096xbf16>")
            e(f"    %m_old = buffer.view %wb_{tid}[%o2624] : buffer -> view<64xf32>")
            e(f"    %l_acc = buffer.view %wb_{tid}[%o3136] : buffer -> view<64xf32>")
            e(f"    %tmp_b0 = buffer.view %wb_{tid}[%o4416] : buffer -> view<64xbf16>")
            e(f"    %tmp_b1 = buffer.view %wb_{tid}[%o4544] : buffer -> view<64xbf16>")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")
            e("    %ninf64 = vector.splatf -1.0e9 : vector<64xf32>")
            e("    %one_f = scalar.constant 1.0 : f32")
            e("    %false_c = scalar.constant 0 : i1")

            e("    scf.for %qb = [%c0 to %n_qb step %c1] {")
            e(f"      %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e("      scf.for %oi = [%c0 to %c4096 step %c64] {")
            e("        vector.store %z64f, %o_f32[%oi] : vector<64xf32>, view<4096xf32>")
            e("      }")
            e("      vector.store %ninf64, %m_old[%c0] : vector<64xf32>, view<64xf32>")
            e("      vector.store %z64f, %l_acc[%c0] : vector<64xf32>, view<64xf32>")

            if causal:
                e("      %n_kv_cur = index.add %qb, %c1 : index")
                e("      scf.for %kvb = [%c0 to %n_kv_cur step %c1] {")
                e(f"        %kvr, %kvv = channel.acquire %kvch_{tid} : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
                e("        %is_bdy = index.cmp eq, %kvb, %qb : index")
                e(f"        func.call @dsa_flash_step_kb32(%qb_{tid}, %kvb_{tid}, %oacc_{tid}, %wb_{tid}, %is_bdy, %tid_c) : (buffer, buffer, buffer, buffer, i1, index)")
                e(f"        channel.release %kvr : read<{tkv}>")
                e("      }")
            else:
                e("      scf.for %kvb = [%c0 to %n_kv_fixed step %c1] {")
                e(f"        %kvr, %kvv = channel.acquire %kvch_{tid} : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
                e(f"        func.call @dsa_flash_step_kb32(%qb_{tid}, %kvb_{tid}, %oacc_{tid}, %wb_{tid}, %false_c, %c31) : (buffer, buffer, buffer, buffer, i1, index)")
                e(f"        channel.release %kvr : read<{tkv}>")
                e("      }")

            e(f"      channel.release %qr : read<{tq}>")
            # Normalize O_out = O_acc / l_acc -> BF16 [16_dp, 2_hb, 2_db, 8_h, 8_d] (8,192 B)
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
            e("      scf.for %r = [%c0 to %c8 step %c1] {")
            e("        %lv0 = view.load %l_acc[%r] : view<64xf32> -> f32")
            e("        %il0 = scalar.divf<arcp> %one_f, %lv0 : f32")
            e("        %ib0 = scalar.fptrunc %il0 : f32 to bf16")
            e("        %r8 = index.add %r, %c8 : index")
            e("        %lv1 = view.load %l_acc[%r8] : view<64xf32> -> f32")
            e("        %il1 = scalar.divf<arcp> %one_f, %lv1 : f32")
            e("        %ib1 = scalar.fptrunc %il1 : f32 to bf16")
            e("        %ro = index.mul %r, %c8 : index")
            e("        %vi0 = vector.splat %ib0 : vector<8xbf16>")
            e("        %vi1 = vector.splat %ib1 : vector<8xbf16>")
            e("        vector.store %vi0, %tmp_b0[%ro] : vector<8xbf16>, view<64xbf16>")
            e("        vector.store %vi1, %tmp_b1[%ro] : vector<8xbf16>, view<64xbf16>")
            e("      }")
            e("      %vi_h0 = vector.load %tmp_b0[%c0] : view<64xbf16> -> vector<64xbf16>")
            e("      %vi_h1 = vector.load %tmp_b1[%c0] : view<64xbf16> -> vector<64xbf16>")
            e("      scf.for %dp = [%c0 to %c16 step %c1] {")
            e("        %base = index.mul %dp, %c256 : index")
            for idx_off, vi_sym in [(0, "%vi_h0"), (64, "%vi_h0"), (128, "%vi_h1"), (192, "%vi_h1")]:
                c_sym = {0: "%c0", 64: "%c64", 128: "%c128", 192: "%c192"}[idx_off]
                e(f"        %oi_{idx_off} = index.add %base, {c_sym} : index")
                e(f"        %vo_{idx_off} = vector.load %o_f32[%oi_{idx_off}] : view<4096xf32> -> vector<64xf32>")
                e(f"        %vob_{idx_off} = vector.fptrunc<daz> %vo_{idx_off} : vector<64xf32> to vector<64xbf16>")
                e(f"        %vn_{idx_off} = low.invoke @vmul_bf16x64_f32(%vob_{idx_off}, {vi_sym}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                e(f"        %vnb_{idx_off} = vector.fptrunc<daz> %vn_{idx_off} : vector<64xf32> to vector<64xbf16>")
                e(f"        vector.store %vnb_{idx_off}, %out_bf[%oi_{idx_off}] : vector<64xbf16>, view<4096xbf16>")
            e("      }")
            e(f"      channel.publish %ow : write<{to}>")
            e("    }")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 2: @nc16_dsa_indexer_32core (32 tiles x 8 queries = 256 queries!)
# ---------------------------------------------------------------------------

def _emit_dsa_indexer_kernel(
    L: list[str],
    n_q_batches: int,
    l_kv: int,
    kernel_name: str,
) -> None:
    e = L.append
    assert l_kv % IDX_OUT_KEYS == 0
    n_ik_pkts = l_kv // IDX_KB
    n_out_pkts = l_kv // IDX_OUT_KEYS
    total_q_col = n_q_batches * 4
    total_ik_pkts = n_q_batches * n_ik_pkts
    total_out_pkts = n_q_batches * n_out_pkts

    qi = IDX_Q_PKT_BYTES // 4    # 1,168
    ki = IDX_K_PKT_BYTES // 4    # 1,152
    oi = IDX_OUT_PKT_BYTES // 4  # 512
    tq = f"tile<{qi}xi32>"
    tk = f"tile<{ki}xi32>"
    to = f"tile<{oi}xi32>"

    e(f"func.def inline @idx_q_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_q_col} : index")
    e(f"  %step = index.constant {IDX_Q_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{qi}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tq}> -> (write<{tq}>, view<{qi}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{qi}xi32> to view<{qi}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @idx_k_ingress(%src: buffer, %dst_ch: channel<{tk}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_ik_pkts} : index")
    e(f"  %step = index.constant {IDX_K_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %off = index.scale %p, %step : index, offset -> offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{ki}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tk}> -> (write<{tk}>, view<{ki}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{ki}xi32> to view<{ki}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tk}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @idx_q_dist4(%src: channel<{tq}>, %d0: channel<{tq}>, %d1: channel<{tq}>, %d2: channel<{tq}>, %d3: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_q_batches} : index")
    e("  scf.for %qb = [%c0 to %n step %c1] {")
    for r in range(4):
        e(f"    %r{r}, %v{r} = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{qi}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tq}> -> (write<{tq}>, view<{qi}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tq}>, write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @idx_k_bcast4(%src: channel<{tk}>, %d0: channel<{tk}>, %d1: channel<{tk}>, %d2: channel<{tk}>, %d3: channel<{tk}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_ik_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tk}> -> (read<{tk}>, view<{ki}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tk}> -> (read<{tk}>, read<{tk}>, read<{tk}>, read<{tk}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tk}> -> (write<{tk}>, view<{ki}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tk}>, write<{tk}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @idx_out_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_out_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{oi}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{oi}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%iq_in: buffer, %ik_in: buffer, %scores_out: buffer) {"
    )
    e("  %qu, %ku, %ou = buffer.assume.noalias %iq_in, %ik_in, %scores_out : buffer, buffer, buffer")
    e("  %qg, %kg, %og = buffer.assume.alignment %qu, %ku, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_q = index.constant {IDX_Q_PKT_BYTES} : offset")
    e(f"  %sz_q2 = index.constant {2 * IDX_Q_PKT_BYTES} : offset")
    e(f"  %sz_k = index.constant {IDX_K_PKT_BYTES} : offset")
    e(f"  %sz_k2 = index.constant {2 * IDX_K_PKT_BYTES} : offset")
    e(f"  %sz_o = index.constant {IDX_OUT_PKT_BYTES} : offset")
    e("  %sz_w = index.constant 1024 : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_q_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_q2 : buffer")
        e(f"  %mt_qv_{col} = buffer.view %mt_q_{col}[%o] : buffer -> view<2x{qi}xi32>")
        e(f"  %mt_qch_{col} = channel.bind<fifo> %mt_qv_{col}, %cap2 : view<2x{qi}xi32>, index -> channel<{tq}>")
        e(f"  %mt_k_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_k2 : buffer")
        e(f"  %mt_kv_{col} = buffer.view %mt_k_{col}[%o] : buffer -> view<2x{ki}xi32>")
        e(f"  %mt_kch_{col} = channel.bind<fifo> %mt_kv_{col}, %cap2 : view<2x{ki}xi32>, index -> channel<{tk}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_o : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{oi}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{oi}xi32>, index -> channel<{to}>")

            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %qb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_q : buffer")
            e(f"  %kb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_k : buffer")
            e(f"  %wb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_w : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %qv_{tid} = buffer.view %qb_{tid}[%o] : buffer -> view<1x{qi}xi32>")
            e(f"  %kv_{tid} = buffer.view %kb_{tid}[%o] : buffer -> view<1x{ki}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{oi}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{qi}xi32>, index -> channel<{tq}>")
            e(f"  %kch_{tid} = channel.bind<fifo> %kv_{tid}, %cap1 : view<1x{ki}xi32>, index -> channel<{tk}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{oi}xi32>, index -> channel<{to}>")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %qoff_{col} = index.constant {col * total_q_col * IDX_Q_PKT_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @idx_q_ingress(%qg, %qoff_{col}, %mt_qch_{col}) : (buffer, offset, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @idx_k_ingress(%kg, %mt_kch_{col}) : (buffer, channel<{tk}>) }}")
        qdsts = ", ".join(f"%qch_{t}" for t in tids)
        kdsts = ", ".join(f"%kch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @idx_q_dist4(%mt_qch_{col}, {qdsts}) : (channel<{tq}>, channel<{tq}>, channel<{tq}>, channel<{tq}>, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @idx_k_bcast4(%mt_kch_{col}, {kdsts}) : (channel<{tk}>, channel<{tk}>, channel<{tk}>, channel<{tk}>, channel<{tk}>) }}")
        for t in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @idx_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{to}>, channel<{to}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for p in range(total_out_pkts):
        for r in range(4):
            toks = []
            for col in range(8):
                tid = col * 4 + r
                off = (p * 32 + tid) * IDX_OUT_PKT_BYTES
                e(f"    %off_{p}_{tid} = index.constant {off} : offset")
                e(f"    %ext_{p}_{tid} = buffer.view %og[%off_{p}_{tid}] : buffer -> view<{oi}xi32>")
                e(f"    %r_{p}_{tid}, %v_{p}_{tid} = channel.acquire %mt_och_{tid} : channel<{to}> -> (read<{to}>, view<{oi}xi32>)")
                e(f"    %t_{p}_{tid} = kernel.async.copy %v_{p}_{tid} to %ext_{p}_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{oi}xi32> to view<{oi}xi32> -> kernel.async.token")
                toks.append(f"%t_{p}_{tid}")
            e(f"    %g_{p}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %g_{p}_{r} {{newer_groups = 0}} : kernel.async.group")
            for col in range(8):
                tid = col * 4 + r
                e(f"    channel.release %r_{p}_{tid} : read<{to}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c256 = index.constant 256 : index")
            e(f"    %n_qb = index.constant {n_q_batches} : index")
            e(f"    %n_op = index.constant {n_out_pkts} : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e("    %i1152 = scalar.constant 1152 : i32")
            e("    %o256 = index.constant 256 : offset")
            e("    %o4608 = index.constant 4608 : offset")
            e(f"    %c_tmp = buffer.view %wb_{tid}[%o] : buffer -> view<64xf32>")
            e(f"    %iw_8x8 = buffer.view %wb_{tid}[%o256] : buffer -> view<256xbf16>")
            e(f"    %iw_in = buffer.view %qb_{tid}[%o4608] : buffer -> view<32xbf16>")
            e(f"    %out_f = buffer.view %ob_{tid}[%o] : buffer -> view<512xf32>")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")
            e("    %z64b = vector.splatf 0.0 : vector<64xbf16>")

            e("    scf.for %qb = [%c0 to %n_qb step %c1] {")
            e(f"      %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{qi}xi32>)")
            e("      scf.for %h = [%c0 to %c4 step %c1] {")
            e("        %h8 = index.mul %h, %c8 : index")
            e("        %h64 = index.mul %h, %c64 : index")
            e("        scf.for %q = [%c0 to %c8 step %c1] {")
            e("          %wi = index.add %h8, %q : index")
            e("          %wv = view.load %iw_in[%wi] : view<32xbf16> -> bf16")
            e("          %vw8 = vector.splat %wv : vector<8xbf16>")
            e("          %do = index.madd %q, %c8, %h64 : index")
            e("          vector.store %vw8, %iw_8x8[%do] : vector<8xbf16>, view<256xbf16>")
            e("        }")
            e("      }")
            e("      scf.for %op = [%c0 to %n_op step %c1] {")
            e(f"        %ow, %ov = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{oi}xi32>)")
            e("        scf.for %sub = [%c0 to %c2 step %c1] {")
            e(f"          %kr, %kv = channel.acquire %kch_{tid} : channel<{tk}> -> (read<{tk}>, view<{ki}xi32>)")
            e("          %sub_off = index.mul %sub, %c256 : index")
            e("          scf.for %kb = [%c0 to %c4 step %c1] {")
            e("            %kb_i = index.cast %kb : index to i32")
            e("            %k_off = scalar.muli %kb_i, %i1152 : i32")
            e("            %acc_f = scf.for %h = [%c0 to %c4 step %c1](%acc = %z64f : vector<64xf32>) -> (vector<64xf32>) {")
            e("              %h_i = index.cast %h : index to i32")
            e("              %q_off = scalar.muli %h_i, %i1152 : i32")
            e(f"              low.invoke @mma_1x1_k128(%qb_{tid}, %q_off, %kb_{tid}, %k_off, %wb_{tid}, %i0, %i1) : (buffer, i32, buffer, i32, buffer, i32, i32)")
            e("              %vd = vector.load %c_tmp[%c0] : view<64xf32> -> vector<64xf32>")
            e("              %vdb = vector.fptrunc<daz> %vd : vector<64xf32> to vector<64xbf16>")
            e("              %vrelu = vector.maxnumf<nnan|nsz> %vdb, %z64b : vector<64xbf16>")
            e("              %h64 = index.mul %h, %c64 : index")
            e("              %viw = vector.load %iw_8x8[%h64] : view<256xbf16> -> vector<64xbf16>")
            e("              %nacc = low.invoke @vmac_bf16x64_f32(%acc, %vrelu, %viw) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("              scf.yield %nacc : vector<64xf32>")
            e("            }")
            e("            %oo = index.madd %kb, %c64, %sub_off : index")
            e("            vector.store %acc_f, %out_f[%oo] : vector<64xf32>, view<512xf32>")
            e("          }")
            e(f"          channel.release %kr : read<{tk}>")
            e("        }")
            e(f"        channel.publish %ow : write<{to}>")
            e("      }")
            e(f"      channel.release %qr : read<{tq}>")
            e("    }")
            e("  }")
    e("}")
    e("")


def generate_dsa_prefill_module(
    attn_seq_len: int = 512,
    attn_causal: bool = True,
    attn_n_q: int | None = None,
    idx_n_q: int = 512,
    idx_l_kv: int = 512,
) -> str:
    """Generate complete 32-core AIE2P DSA Attention + Indexer Loom module."""
    n_q = attn_n_q if attn_n_q is not None else attn_seq_len
    assert n_q % 32 == 0 and attn_seq_len % DSA_KB == 0
    assert idx_n_q % 256 == 0 and idx_l_kv % IDX_OUT_KEYS == 0
    L: list[str] = []
    e = L.append
    e(
        f"// Auto-generated 32-core (8-col x 4-row) AIE2P DSA Prefill "
        f"(Attn KB=32 2x2 MMA N_Q={n_q}, L_KV={attn_seq_len}, causal={attn_causal}; Indexer N_Q={idx_n_q}, L_KV={idx_l_kv})"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_dsa_low_ops(L, "tile")
    _emit_dsa_attn_kernel(L, n_q // 32, attn_seq_len // DSA_KB, attn_causal, "nc16_dsa_attn_32core")
    _emit_dsa_indexer_kernel(L, idx_n_q // 256, idx_l_kv, "nc16_dsa_indexer_32core")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = generate_dsa_prefill_module(attn_seq_len=args.seq_len, attn_causal=True, idx_n_q=args.seq_len, idx_l_kv=args.seq_len)
    out_path = args.out_dir / "nc16_npu_dsa_prefill.loom"
    out_path.write_text(src)
    print(f"Wrote {out_path} ({len(src)} B, L={args.seq_len})")


if __name__ == "__main__":
    main()
