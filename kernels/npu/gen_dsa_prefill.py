#!/usr/bin/env python3
"""
Generate ultra-fast 32-core (8-col x 4-row) AIE2P NPU prefill kernels for NemoChonk-Nano-95B-A7B
DSA (DeepSeek Sparse Attention, 8 layers: GQA 16:1, head_dim=256, NoPE, topk=2048)
plus 2x2-MMA FP8/BFP16 Indexer (4 heads x 128 dim, ReLU-weighted scoring).

Two standalone 32-core kernels in `kernels/npu/nc16_npu_dsa_prefill.loom`:
  1. @nc16_dsa_attn_32core(%q_in, %kv_in, %o_out)
       32 query tokens in parallel (1 token x all 16 Q heads x 256 dim per tile -> 16x KV reuse
       inside tile SRAM x 4-way vertical MemTile multicast = 64x KV reuse per MemTile read!).
       Flash-style tiled online softmax over KB=32 KV blocks using 4-chain 2x2 512-MAC/cyc
       mma.bfp16ebs8.m8n8k8, hardware vst.push.bfp16ebs8.from.fp32, fast low-IR vconv.bf16.fp32,
       IEEE-754 bit-hack pow2 in vexp_64 (ZERO exp2f scalarization!), hardware vshuffle row-broadcast
       (ZERO vector<8xbf16>!), and dynamic O_acc rescale skip!
  2. @nc16_dsa_indexer_32core(%iq_in, %ik_in, %scores_out)
       32 tiles x 16 queries = 512 query tokens in parallel across 4 indexer heads x 128 dim!
       Uses 4-chain 2x2 512-MAC/cyc @mma_2x2_k128_idx (4x MMA throughput vs v1!), cap=2 double-buffered
       tile K FIFO, fast low-IR vconv.bf16.fp32, and coalesced 512-key BF16 egress packets (16 KB/pkt
       -> 16x fewer ERT barriers per query & 2x less egress DRAM vs v1!).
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

# Attention v3 packet sizes (2 tokens/tile = 64 tok/batch, split K/V ping-pong, ZERO padding!)
DSA_Q_PER_TILE = 2
DSA_Q_BATCH = 32 * DSA_Q_PER_TILE            # 64 query tokens per batch across 32 tiles (2x less KV DRAM!)
Q_TILE_BYTES = 32 * 2 * 72                   # 4,608 B per token ([32_s, 2_hb, 8_h, 8_d] bfp16ebs8)
Q_TILE2_BYTES = DSA_Q_PER_TILE * Q_TILE_BYTES  # 9,216 B per tile (2 tokens)
K_PAIR_BYTES = 32 * 2 * 72                   # 4,608 B (16 keys: [32_s, 2_kb, 8_k, 8_d])
K_BLK_BYTES = 2 * K_PAIR_BYTES               # 9,216 B (32 keys = 2 pairs of 16 keys)
V_PAIR_BYTES = 4 * 2 * 72                    # 576 B = 9*64B ([4_kb, 2_db, 8_d, 8_k], exact 64B!)
V_BLK_BYTES = 16 * V_PAIR_BYTES              # 9,216 B (16 dim-pairs x 16 dims x 32 keys)
KV_HALF_BYTES = K_BLK_BYTES                  # 9,216 B (K_BLK_BYTES == V_BLK_BYTES for alternating K/V ping-pong!)
KV_PKT_BYTES = K_BLK_BYTES + V_BLK_BYTES     # 18,432 B (2 x 9,216 B)
O_TILE_BYTES = DSA_N_HEADS * DSA_HEAD_DIM * 2  # 8,192 B ([16_dp, 2_hb, 2_db, 8_h, 8_d] BF16)

# Indexer v2 packet sizes: 16 queries/tile (512 Q/batch!), 2x2 MMA, 512-key BF16 egress!
IDX_Q_PER_TILE = 16
IDX_Q_BATCH = 32 * IDX_Q_PER_TILE            # 512 queries per batch across 32 tiles!
IDX_Q_BYTES = DSA_IDX_HEADS * 16 * 2 * 72    # 9,216 B (4 heads x 16_s x 2_qb x 72B bfp16ebs8)
IDX_W_BYTES = 128                            # 4 heads x 16 q BF16 = 128 B
IDX_Q_PKT_BYTES = IDX_Q_BYTES + IDX_W_BYTES  # 9,344 B (2,336 i32)
IDX_KB = 32                                  # 32 keys = 2 pairs of 16 keys ([2_pair, 16_s, 2_kb, 8_k, 8_d])
IDX_K_PKT_BYTES = 2 * 16 * 2 * 72            # 4,608 B (1,152 i32)
IDX_OUT_KEYS = 512                           # 16 queries x 512 keys BF16 = 16,384 B/pkt (16x fewer ERT barriers!)
IDX_OUT_PKT_BYTES = IDX_Q_PER_TILE * IDX_OUT_KEYS * 2  # 16,384 B (4,096 i32)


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
    """Vectorized bit-exact BFP16EBS8 quantization for (..., 8, 8) FP32 blocks -> (..., 72) uint8."""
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
    """Pack Q [N_Q, 16, 256] FP32 (pre-scaled by 1/16) -> [8 cols, n_qb, 4 rows, 2_sub, 4608] uint8.
    Tile tid=(col*4+r) owns tok0=qb*64+tid (sub=0) and tok1=qb*64+32+tid (sub=1)."""
    N_Q, H, D = Q.shape
    assert N_Q % DSA_Q_BATCH == 0 and H == DSA_N_HEADS and D == DSA_HEAD_DIM
    n_qb = N_Q // DSA_Q_BATCH
    Qs = np.ascontiguousarray(Q * DSA_SCALE, dtype=np.float32)
    blks = Qs.reshape(n_qb, 2, 8, 4, 2, 8, 32, 8).transpose(2, 0, 3, 1, 6, 4, 5, 7)
    return np.ascontiguousarray(quant_bfp16_ebs8_blocks(blks).reshape(8, n_qb, 4, Q_TILE2_BYTES)).ravel()


def pack_dsa_kv_blocks(K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Pack K [L_KV, 256] & V [L_KV, 256] FP32 -> [L_KV/32, 18432] uint8 KV blocks (ZERO padding!)."""
    L_KV, D = K.shape
    assert L_KV % DSA_KB == 0 and D == DSA_HEAD_DIM and V.shape == (L_KV, D)
    n_kv = L_KV // DSA_KB
    k_blks = K.reshape(n_kv, 2, 2, 8, 32, 8).transpose(0, 1, 4, 2, 3, 5)
    k_u8 = quant_bfp16_ebs8_blocks(k_blks).reshape(n_kv, K_BLK_BYTES)
    v_blks = V.reshape(n_kv, 4, 8, 16, 2, 8).transpose(0, 3, 1, 4, 5, 2)
    v_u8 = quant_bfp16_ebs8_blocks(v_blks).reshape(n_kv, V_BLK_BYTES)
    return np.ascontiguousarray(np.concatenate([k_u8, v_u8], axis=-1))


def pack_dsa_kv_stream(K: np.ndarray, V: np.ndarray, n_q_batches: int, causal: bool) -> np.ndarray:
    """Build exact KV stream buffer for 64-tok Q-batches (causal: 2*qb+2 blocks/batch; sparse: full)."""
    kv_blks = pack_dsa_kv_blocks(K, V)
    if causal:
        seq = [kv_blks[: 2 * qb + 2] for qb in range(n_q_batches)]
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
    """Pack indexer Q [N_Q, 4, 128] & weights IW [N_Q, 4] -> [8 cols, n_qb, 4 rows, 9344] uint8.
    Inner layout for 2x2 MMA: [4_h, 16_s, 2_qb, 8_q, 8_d] bfp16ebs8 + [4_h, 16_q] BF16."""
    N_Q, H, D = IQ.shape
    assert N_Q % IDX_Q_BATCH == 0 and H == DSA_IDX_HEADS and D == DSA_IDX_DIM and IW.shape == (N_Q, H)
    n_qb = N_Q // IDX_Q_BATCH
    IQs = np.ascontiguousarray(IQ * DSA_IDX_SCALE, dtype=np.float32)
    # [n_qb, 8_col, 4_row, 2_qb, 8_q, 4_h, 16_s, 8_d] -> [8_col, n_qb, 4_row, 4_h, 16_s, 2_qb, 8_q, 8_d]
    blks = IQs.reshape(n_qb, 8, 4, 2, 8, 4, 16, 8).transpose(1, 0, 2, 5, 6, 3, 4, 7)
    q_u8 = quant_bfp16_ebs8_blocks(blks).reshape(8, n_qb, 4, IDX_Q_BYTES)
    w_bf16 = f32_to_bf16_u16(IW.reshape(n_qb, 8, 4, 16, 4).transpose(1, 0, 2, 4, 3)).view(np.uint8)
    w_u8 = w_bf16.reshape(8, n_qb, 4, IDX_W_BYTES)
    return np.ascontiguousarray(np.concatenate([q_u8, w_u8], axis=-1)).ravel()


def pack_idx_k(IK: np.ndarray, n_q_batches: int = 1) -> np.ndarray:
    """Pack indexer K [L_KV, 128] FP32 -> [n_q_batches, L_KV/32, 4608] uint8 in 2x2 MMA order:
    [n_pkts, 2_pair, 16_s, 2_kb, 8_k, 8_d] bfp16ebs8."""
    L_KV, D = IK.shape
    assert L_KV % IDX_KB == 0 and D == DSA_IDX_DIM
    n_pkts = L_KV // IDX_KB
    blks = IK.reshape(n_pkts, 2, 2, 8, 16, 8).transpose(0, 1, 4, 2, 3, 5)
    one = quant_bfp16_ebs8_blocks(blks).reshape(n_pkts, IDX_K_PKT_BYTES)
    if n_q_batches > 1:
        one = np.tile(one, (n_q_batches, 1))
    return np.ascontiguousarray(one).ravel()


def unpack_idx_scores(raw_u8: np.ndarray, N_Q: int, L_KV: int) -> np.ndarray:
    """Unpack BF16 indexer scores [n_qb, L_KV/512, 32_tile, 32_kpair, 2_qb, 2_kb, 8_q, 8_k] -> [N_Q, L_KV] FP32."""
    n_qb = N_Q // IDX_Q_BATCH
    n_op = L_KV // IDX_OUT_KEYS
    n_kp = IDX_OUT_KEYS // 16  # 32 pairs of 16 keys per egress packet
    arr = bf16_u16_to_f32(raw_u8.view(np.uint16).reshape(n_qb, n_op, 32, n_kp, 2, 2, 8, 8))
    return arr.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(N_Q, L_KV)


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

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vtrunc_f32x64_bf16("
        "%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {"
    )
    e("  %lo = slice %x[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %hi = slice %x[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %blo = vconv.bf16.fp32 %lo")
    e("  %bhi = vconv.bf16.fp32 %hi")
    e("  %r = concat(%blo, %bhi) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vext_bf16x64_f32("
        "%x: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %lo = slice %x[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %hi = slice %x[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %flo = vconv.fp32.bf16 %lo")
    e("  %fhi = vconv.fp32.bf16 %hi")
    e("  %r = concat(%flo, %fhi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  return %r")
    e("}")
    e("")

    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @set_rne() asm {{")
    e("  set.rounding 12")
    e("  return")
    e("}")
    e("")

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @shfl_f32x16("
        "%a: reg<aie2p.vec256 x2>, %b: reg<aie2p.vec256 x2>, %mod: reg<aie2p.er>) -> (reg<aie2p.vec256 x2>) asm {"
    )
    e("  %r = vshuffle %a, %b, %mod")
    e("  return %r")
    e("}")
    e("")

    # Fused BF16 O_acc rescale + 2x2 k=32 PV MMA: O_bf[dp] = bf16(O_bf[dp] * alpha_h + P_bfp @ V_bfp^T)
    # Output order at o_ptr (512 B): [+0: (00,va_h0), +128: (01,va_h0), +256: (10,va_h1), +384: (11,va_h1)]
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @s_decay_mma_2x2_k32("
        "%p_base: reg<aie2p.ep>, %p_off: reg<aie2p.er>, "
        "%v_base: reg<aie2p.ep>, %v_off: reg<aie2p.er>, "
        "%o_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>, "
        "%va_h0: reg<aie2p.vec256 x4>, %va_h1: reg<aie2p.vec256 x4>) asm {"
    )
    e("  %pm = mov.modifier %p_off")
    e("  %vm = mov.modifier %v_off")
    e("  %om = mov.modifier %o_off")
    e("  %pptr = padda.modifier %p_base, %pm")
    e("  %vptr = padda.modifier %v_base, %vm")
    e("  %optr = padda.modifier %o_base, %om")
    e("  %ctrl_mul = mova.i32 60")
    e("  %ctrl_mma = mova.i32 780")
    for nm, boff, vas in [("00", 0, "%va_h0"), ("01", 128, "%va_h0"), ("10", 256, "%va_h1"), ("11", 384, "%va_h1")]:
        e(f"  %ol_{nm} = vlda.512.bf16x32 %optr, {boff}")
        e(f"  %oh_{nm} = vlda.512.bf16x32 %optr, {boff + 64}")
        e(f"  %ov_{nm} = concat(%ol_{nm}, %oh_{nm}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %c{nm}_init = mmul.bf16bf16.m8n8k1 %ov_{nm}, {vas}, %ctrl_mul")
    e("  %api = mov.load-fifo.pointer %pptr")
    e("  %aposi = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
    e("  %bpi = mov.load-fifo.pointer %vptr")
    e("  %bposi = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"
    c00, c01, c10, c11 = "%c00_init", "%c01_init", "%c10_init", "%c11_init"
    for s in range(4):
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, %a0_{s}, %b0_{s}, %ctrl_mma")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, %a0_{s}, %b1_{s}, %ctrl_mma")
        e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, %a1_{s}, %b0_{s}, %ctrl_mma")
        e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, %a1_{s}, %b1_{s}, %ctrl_mma")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"
    for nm, val, boff in [("00", c00, 0), ("01", c01, 128), ("10", c10, 256), ("11", c11, 384)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  vst.512.bf16x32 %blo_{nm}, %optr, {boff}")
        e(f"  vst.512.bf16x32 %bhi_{nm}, %optr, {boff + 64}")
    e("  return")
    e("}")
    e("")

    # Vectorized row-broadcast (mode=8 even 8 BF16, mode=9 odd 8 BF16) -> 8x8 BF16 block (ZERO vector<8xbf16>!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @bcast_row_8x8("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %shfl_mode: reg<aie2p.er>) asm {"
    )
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %sp = padda.modifier %src_base, %sm")
    e("  %dp = padda.modifier %dst_base, %dm")
    e("  %v = vlda.256.bf16x16 %sp, 0")
    e("  %x = concat(%v, %v) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %c = vshuffle %x, %x, %shfl_mode")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %rlo = vshuffle %c, %c, %m52")
    e("  %rhi = vshuffle %c, %c, %m53")
    e("  vst.512.bf16x32 %rlo, %dp, 0")
    e("  vst.512.bf16x32 %rhi, %dp, 64")
    e("  return")
    e("}")
    e("")

    # Pack 8 consecutive 8x8 FP32 blocks (2,048 B) -> 576 B = 9*64B exact aligned bfp16ebs8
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
    def _emit_mma_2x2(name: str, k_steps: int, dyn_zflag: bool, qk_col_major: bool, zero_init: bool = False) -> None:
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
        if zero_init:
            e("  %ctrl0 = mova.i32 781")
        else:
            e("  %ctrl0 = add.rr %ctrl, %zflag" if dyn_zflag else "  %ctrl0 = mova.i32 780")

        order = [("00", -512), ("10", -256), ("01", 0), ("11", 256)] if qk_col_major else \
                [("00", -512), ("01", -256), ("10", 0), ("11", 256)]
        if not zero_init:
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
            if zero_init and s == 0:
                e(f"  %c00_{s} = mmul.bfp16ebs8.m8n8k8 %a0_{s}, %b0_{s}, %ctrl0")
                e(f"  %c01_{s} = mmul.bfp16ebs8.m8n8k8 %a0_{s}, %b1_{s}, %ctrl0")
                e(f"  %c10_{s} = mmul.bfp16ebs8.m8n8k8 %a1_{s}, %b0_{s}, %ctrl0")
                e(f"  %c11_{s} = mmul.bfp16ebs8.m8n8k8 %a1_{s}, %b1_{s}, %ctrl0")
            else:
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

    _emit_mma_2x2("mma_2x2_k128_qk_z", 16, False, qk_col_major=True, zero_init=True)
    _emit_mma_2x2("mma_2x2_k128_qk_a", 16, False, qk_col_major=True, zero_init=False)
    _emit_mma_2x2("mma_2x2_k128_idx", 16, False, qk_col_major=False, zero_init=True)

    # Zero-scalarization 64-lane exp(x) using fast vconv + exact IEEE-754 bit-hack 2^m!
    e("func.def inline @vexp_64(%x: vector<64xf32>, %scr: view<64xf32>) -> (vector<64xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %cmin = vector.splatf -80.0 : vector<64xf32>")
    e("  %xc = vector.maxnumf<nnan|ninf|nsz> %x, %cmin : vector<64xf32>")
    e("  %xcb = low.invoke @vtrunc_f32x64_bf16(%xc) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %l2e = vector.splatf 1.44269504 : vector<64xbf16>")
    e("  %z = low.invoke @vmul_bf16x64_f32(%xcb, %l2e) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %magic = vector.splatf 12582912.0 : vector<64xf32>")
    e("  %zm = vector.addf %z, %magic : vector<64xf32>")
    e("  %m = vector.subf %zm, %magic : vector<64xf32>")
    e("  %f = vector.subf %z, %m : vector<64xf32>")
    e("  %fb = low.invoke @vtrunc_f32x64_bf16(%f) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %a3 = vector.splatf 0.055504 : vector<64xbf16>")
    e("  %a2 = vector.splatf 0.240226 : vector<64xf32>")
    e("  %a1 = vector.splatf 0.693147 : vector<64xf32>")
    e("  %a0 = vector.splatf 1.0 : vector<64xf32>")
    e("  %p2 = low.invoke @vmac_bf16x64_f32(%a2, %a3, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p2b = low.invoke @vtrunc_f32x64_bf16(%p2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %p1 = low.invoke @vmac_bf16x64_f32(%a1, %p2b, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1b = low.invoke @vtrunc_f32x64_bf16(%p1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %poly = low.invoke @vmac_bf16x64_f32(%a0, %p1b, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %polyb = low.invoke @vtrunc_f32x64_bf16(%poly) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  vector.store %zm, %scr[%c0] : vector<64xf32>, view<64xf32>")
    e("  %bias_adj = vector.splati -1262485377 : vector<16xi32>")
    e("  %sh23 = vector.splati 23 : vector<16xi32>")
    e("  scf.for %q = [%c0 to %c64 step %c16] {")
    e("    %zm16 = vector.load %scr[%q] : view<64xf32> -> vector<16xf32>")
    e("    %zmi = vector.bitcast %zm16 : vector<16xf32> to vector<16xi32>")
    e("    %ep = vector.addi %zmi, %bias_adj : vector<16xi32>")
    e("    %eb = vector.shli %ep, %sh23 : vector<16xi32>")
    e("    %p2_16 = vector.bitcast %eb : vector<16xi32> to vector<16xf32>")
    e("    vector.store %p2_16, %scr[%q] : vector<16xf32>, view<64xf32>")
    e("  }")
    e("  %pow2 = vector.load %scr[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %pow2b = low.invoke @vtrunc_f32x64_bf16(%pow2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %res = low.invoke @vmul_bf16x64_f32(%polyb, %pow2b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %res : vector<64xf32>")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 1: @nc16_dsa_attn_32core v3 (2 tok/tile = 64 tok/batch, K/V ping-pong,
#   BF16 O_acc + fused @s_decay_mma_2x2_k32, 100% vectorized vshuffle softmax!)
# ---------------------------------------------------------------------------

def _emit_dsa_attn_kernel(
    L: list[str],
    n_q_batches: int,
    n_kv_blks: int,
    causal: bool,
    kernel_name: str,
) -> None:
    e = L.append
    q_i32 = Q_TILE2_BYTES // 4     # 2,304 (2 tokens of Q)
    kv_i32 = KV_HALF_BYTES // 4    # 2,304 (9,216 B = K or V half-packet)
    o_i32 = O_TILE_BYTES // 4      # 2,048 (1 token BF16 output)
    tq, tkv, to = f"tile<{q_i32}xi32>", f"tile<{kv_i32}xi32>", f"tile<{o_i32}xi32>"

    total_q_pkts_col = n_q_batches * 4
    total_kv_blks = n_q_batches * (n_q_batches + 1) if causal else n_q_batches * n_kv_blks
    total_kv_half_pkts = 2 * total_kv_blks
    total_o_pkts_tile = 2 * n_q_batches

    # Vectorized 8x8 FP32 row-max / row-sum (ZERO vector<8xf32>!)
    # Input: 8x8 FP32 at buf[0..63] (4 x 16xf32) -> returns [r0..r7, r0..r7] in vector<16xf32>
    for fn_name, red_op in [("rowmax_8x8_f32", "vector.maxnumf<nnan|ninf|nsz>"), ("rowsum_8x8_f32", "vector.addf")]:
        e(f"func.def inline @{fn_name}(%v: view<64xf32>) -> (vector<16xf32>) {{")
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
            e(f"  %s0_{tag} = {red_op} %lo_{tag}, %hi_{tag} : vector<16xf32>")
            e(f"  %e0_{tag} = low.invoke @shfl_f32x16(%s0_{tag}, %s0_{tag}, %i8) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
            e(f"  %o0_{tag} = low.invoke @shfl_f32x16(%s0_{tag}, %s0_{tag}, %i9) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
            e(f"  %s1_{tag} = {red_op} %e0_{tag}, %o0_{tag} : vector<16xf32>")
            e(f"  %e1_{tag} = low.invoke @shfl_f32x16(%s1_{tag}, %s1_{tag}, %i8) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
            e(f"  %o1_{tag} = low.invoke @shfl_f32x16(%s1_{tag}, %s1_{tag}, %i9) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
            e(f"  %s2_{tag} = {red_op} %e1_{tag}, %o1_{tag} : vector<16xf32>")
        e("  %r = low.invoke @shfl_f32x16(%s2_a, %s2_b, %i12) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
        e("  func.return %r : vector<16xf32>")
        e("}")
        e("")

    # Vectorized FP32 row-broadcast: m16[0..7] (mode=16) or m16[8..15] (mode=17) -> 8x8 FP32 in tmp_f[0..63]
    e("func.def inline @bcast_row_8x8_f32(%m16: vector<16xf32>, %mode16: i32, %dst: view<64xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c48 = index.constant 48 : index")
    e("  %i12 = scalar.constant 12 : i32")
    e("  %i13 = scalar.constant 13 : i32")
    e("  %i14 = scalar.constant 14 : i32")
    e("  %i15 = scalar.constant 15 : i32")
    e("  %a = low.invoke @shfl_f32x16(%m16, %m16, %mode16) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  %b0 = low.invoke @shfl_f32x16(%a, %a, %i14) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  %b1 = low.invoke @shfl_f32x16(%a, %a, %i15) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  %r0 = low.invoke @shfl_f32x16(%b0, %b0, %i12) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  %r1 = low.invoke @shfl_f32x16(%b0, %b0, %i13) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  %r2 = low.invoke @shfl_f32x16(%b1, %b1, %i12) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  %r3 = low.invoke @shfl_f32x16(%b1, %b1, %i13) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  vector.store %r0, %dst[%c0] : vector<16xf32>, view<64xf32>")
    e("  vector.store %r1, %dst[%c16] : vector<16xf32>, view<64xf32>")
    e("  vector.store %r2, %dst[%c32] : vector<16xf32>, view<64xf32>")
    e("  vector.store %r3, %dst[%c48] : vector<16xf32>, view<64xf32>")
    e("  func.return")
    e("}")
    e("")

    # work_buf (6,144 B) layout:
    #   [   0..2048): S_blk[4_kb, 2_hb, 64] FP32
    #   [2048..2624): P0_bfp (576 B)
    #   [2624..3200): P1_bfp (576 B)
    #   [3200..3456): m_old0[64] FP32
    #   [3456..3712): m_old1[64] FP32
    #   [3712..3968): l_acc0[64] FP32
    #   [3968..4224): l_acc1[64] FP32
    #   [4224..4480): m_new[64] FP32
    #   [4480..4736): l_blk[64] FP32
    #   [4736..4992): escr[64] FP32 (vexp_64 scratch)
    #   [4992..5248): msk_f[64] FP32
    #   [5248..5376): a0_h0[64] BF16
    #   [5376..5504): a0_h1[64] BF16
    #   [5504..5632): a1_h0[64] BF16
    #   [5632..5760): a1_h1[64] BF16
    #   [5760..5888): sc_bf[64] BF16
    #   [5888..6144): tmp_f[64] FP32
    # Phase A (uses K only): Q_sub @ K^T -> causal mask -> vectorized online softmax -> P_sub_bfp + alpha_sub_h0/h1
    e(
        "func.def noinline @dsa_qk_softmax_tok("
        "%q_buf: buffer, %k_buf: buffer, %w_buf: buffer, "
        "%q_off: i32, %p_off: i32, %m_off: offset, %l_off: offset, %ah0_off: i32, %ah1_off: i32, "
        "%is_bdy: i1, %max_k_in_blk: index) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e("  %o4224 = index.constant 4224 : offset")
    e("  %o4480 = index.constant 4480 : offset")
    e("  %o4736 = index.constant 4736 : offset")
    e("  %o4992 = index.constant 4992 : offset")
    e("  %o5760 = index.constant 5760 : offset")
    e("  %o5888 = index.constant 5888 : offset")
    e("  %s_f32 = buffer.view %w_buf[%o0] : buffer -> view<512xf32>")
    e("  %m_old = buffer.view %w_buf[%m_off] : buffer -> view<64xf32>")
    e("  %l_acc = buffer.view %w_buf[%l_off] : buffer -> view<64xf32>")
    e("  %m_new = buffer.view %w_buf[%o4224] : buffer -> view<64xf32>")
    e("  %l_blk = buffer.view %w_buf[%o4480] : buffer -> view<64xf32>")
    e("  %escr = buffer.view %w_buf[%o4736] : buffer -> view<64xf32>")
    e("  %msk_f = buffer.view %w_buf[%o4992] : buffer -> view<64xf32>")
    e("  %sc_bf = buffer.view %w_buf[%o5760] : buffer -> view<64xbf16>")
    e("  %tmp_f = buffer.view %w_buf[%o5888] : buffer -> view<64xf32>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c384 = index.constant 384 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i8 = scalar.constant 8 : i32")
    e("  %i9 = scalar.constant 9 : i32")
    e("  %i10 = scalar.constant 10 : i32")
    e("  %i16 = scalar.constant 16 : i32")
    e("  %i17 = scalar.constant 17 : i32")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i5760 = scalar.constant 5760 : i32")
    e("  %i6912 = scalar.constant 6912 : i32")
    e("  %q_hi = scalar.addi %q_off, %i2304 : i32")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %z64f = vector.splatf 0.0 : vector<64xf32>")
    e("  %neg_inf = scalar.constant -1.0e9 : f32")

    # 1) Q @ K^T: 4 calls to 2x2 512-MAC/cyc MMA
    e("  low.invoke @mma_2x2_k128_qk_z(%q_buf, %q_off, %k_buf, %i0, %w_buf, %i0) : (buffer, i32, buffer, i32, buffer, i32)")
    e("  low.invoke @mma_2x2_k128_qk_a(%q_buf, %q_hi, %k_buf, %i2304, %w_buf, %i0) : (buffer, i32, buffer, i32, buffer, i32)")
    e("  low.invoke @mma_2x2_k128_qk_z(%q_buf, %q_off, %k_buf, %i4608, %w_buf, %i1024) : (buffer, i32, buffer, i32, buffer, i32)")
    e("  low.invoke @mma_2x2_k128_qk_a(%q_buf, %q_hi, %k_buf, %i6912, %w_buf, %i1024) : (buffer, i32, buffer, i32, buffer, i32)")

    # 2) Causal boundary mask (1 diagonal block per token)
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

    # 3) 100% Vectorized row-max across 32 keys for both hb=0 and hb=1 (ZERO vector<8xf32>!)
    for hb, ho_c in [(0, "%c0"), (1, "%c64")]:
        e(f"  %k1_{hb} = index.add {ho_c}, %c128 : index")
        e(f"  %k2_{hb} = index.add {ho_c}, %c256 : index")
        e(f"  %k3_{hb} = index.add {ho_c}, %c384 : index")
        e(f"  %s0_{hb} = vector.load %s_f32[{ho_c}] : view<512xf32> -> vector<64xf32>")
        e(f"  %s1_{hb} = vector.load %s_f32[%k1_{hb}] : view<512xf32> -> vector<64xf32>")
        e(f"  %s2_{hb} = vector.load %s_f32[%k2_{hb}] : view<512xf32> -> vector<64xf32>")
        e(f"  %s3_{hb} = vector.load %s_f32[%k3_{hb}] : view<512xf32> -> vector<64xf32>")
        e(f"  %m01_{hb} = vector.maxnumf<nnan|ninf|nsz> %s0_{hb}, %s1_{hb} : vector<64xf32>")
        e(f"  %m23_{hb} = vector.maxnumf<nnan|ninf|nsz> %s2_{hb}, %s3_{hb} : vector<64xf32>")
        e(f"  %smax_{hb} = vector.maxnumf<nnan|ninf|nsz> %m01_{hb}, %m23_{hb} : vector<64xf32>")
        e(f"  vector.store %smax_{hb}, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
        e(f"  %rm_{hb} = func.call @rowmax_8x8_f32(%tmp_f) : (view<64xf32>) -> (vector<16xf32>)")
    e("  %mblk16 = low.invoke @shfl_f32x16(%rm_0, %rm_1, %i10) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  vector.store %z64f, %m_new[%c0] : vector<64xf32>, view<64xf32>")
    e("  vector.store %mblk16, %m_new[%c0] : vector<16xf32>, view<64xf32>")

    e("  %vm_old = vector.load %m_old[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vm_blk = vector.load %m_new[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vm_new = vector.maxnumf<nnan|ninf|nsz> %vm_old, %vm_blk : vector<64xf32>")
    e("  vector.store %vm_new, %m_new[%c0] : vector<64xf32>, view<64xf32>")
    e("  vector.store %vm_new, %m_old[%c0] : vector<64xf32>, view<64xf32>")
    e("  %vdm = vector.subf %vm_old, %vm_new : vector<64xf32>")
    e("  %valpha = func.call @vexp_64(%vdm, %escr) : (vector<64xf32>, view<64xf32>) -> (vector<64xf32>)")
    e("  %val_b = low.invoke @vtrunc_f32x64_bf16(%valpha) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  vector.store %val_b, %sc_bf[%c0] : vector<64xbf16>, view<64xbf16>")
    e("  low.invoke @bcast_row_8x8(%w_buf, %i5760, %w_buf, %ah0_off, %i8) : (buffer, i32, buffer, i32, i32)")
    e("  low.invoke @bcast_row_8x8(%w_buf, %i5760, %w_buf, %ah1_off, %i9) : (buffer, i32, buffer, i32, i32)")

    # 4) 100% Vectorized P = exp(S - m_new) + rowsum -> pack P_bfp!
    e("  %mnew16 = vector.load %m_new[%c0] : view<64xf32> -> vector<16xf32>")
    for hb, ho_c, mod_s in [(0, "%c0", "%i16"), (1, "%c64", "%i17")]:
        e(f"  func.call @bcast_row_8x8_f32(%mnew16, {mod_s}, %tmp_f) : (vector<16xf32>, i32, view<64xf32>)")
        e(f"  %vm8_{hb} = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
        e(f"  %psum_{hb} = scf.for %kb = [%c0 to %c4 step %c1](%acc = %z64f : vector<64xf32>) -> (vector<64xf32>) {{")
        e(f"    %si = index.madd %kb, %c128, {ho_c} : index")
        e(f"    %sk = vector.load %s_f32[%si] : view<512xf32> -> vector<64xf32>")
        e(f"    %dk = vector.subf %sk, %vm8_{hb} : vector<64xf32>")
        e(f"    %pk = func.call @vexp_64(%dk, %escr) : (vector<64xf32>, view<64xf32>) -> (vector<64xf32>)")
        e(f"    vector.store %pk, %s_f32[%si] : vector<64xf32>, view<512xf32>")
        e(f"    %nacc = vector.addf %acc, %pk : vector<64xf32>")
        e(f"    scf.yield %nacc : vector<64xf32>")
        e("  }")
        e(f"  vector.store %psum_{hb}, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
        e(f"  %rs_{hb} = func.call @rowsum_8x8_f32(%tmp_f) : (view<64xf32>) -> (vector<16xf32>)")
    e("  %lblk16 = low.invoke @shfl_f32x16(%rs_0, %rs_1, %i10) : (vector<16xf32>, vector<16xf32>, i32) -> (vector<16xf32>)")
    e("  vector.store %z64f, %l_blk[%c0] : vector<64xf32>, view<64xf32>")
    e("  vector.store %lblk16, %l_blk[%c0] : vector<16xf32>, view<64xf32>")
    e("  low.invoke @pack_8blks_f32_to_bfp8(%w_buf, %i0, %w_buf, %p_off) : (buffer, i32, buffer, i32)")

    # Update l_acc = alpha * l_acc + l_blk
    e("  %vl_old = vector.load %l_acc[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vl_blk = vector.load %l_blk[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %vlo_h = low.invoke @vtrunc_f32x64_bf16(%vl_old) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %vlo_hf = low.invoke @vext_bf16x64_f32(%vlo_h) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vlo_rem = vector.subf %vl_old, %vlo_hf : vector<64xf32>")
    e("  %vlo_lb = low.invoke @vtrunc_f32x64_bf16(%vlo_rem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %vl_sc0 = low.invoke @vmac_bf16x64_f32(%vl_blk, %val_b, %vlo_h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vl_new = low.invoke @vmac_bf16x64_f32(%vl_sc0, %val_b, %vlo_lb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %vl_new, %l_acc[%c0] : vector<64xf32>, view<64xf32>")
    e("  func.return")
    e("}")
    e("")

    # Phase B (uses V at byte offset 9216 in cap=2 kvb, while next K transfers into slot 0!):
    e(
        "func.def inline @dsa_pv_tok("
        "%w_buf: buffer, %v_buf: buffer, %o_buf: buffer, "
        "%p_off: i32, %o_base_off: i32, %ah0_o: offset, %ah1_o: offset) {"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i9216 = scalar.constant 9216 : i32")
    e("  %v0_v = buffer.view %w_buf[%ah0_o] : buffer -> view<64xbf16>")
    e("  %v1_v = buffer.view %w_buf[%ah1_o] : buffer -> view<64xbf16>")
    e("  %va_h0 = vector.load %v0_v[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  %va_h1 = vector.load %v1_v[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  scf.for %dp = [%c0 to %c16 step %c1] {")
    e("    %dp_i = index.cast %dp : index to i32")
    e("    %v_rel = scalar.muli %dp_i, %i576 : i32")
    e("    %v_off = scalar.addi %i9216, %v_rel : i32")
    e("    %o_rel = scalar.muli %dp_i, %i512 : i32")
    e("    %o_off = scalar.addi %o_base_off, %o_rel : i32")
    e("    low.invoke @s_decay_mma_2x2_k32(%w_buf, %p_off, %v_buf, %v_off, %o_buf, %o_off, %va_h0, %va_h1) : (buffer, i32, buffer, i32, buffer, i32, vector<64xbf16>, vector<64xbf16>)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Pure-DMA helpers for DSA Attention v3
    e(f"func.def inline @dsa_q_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_q_pkts_col} : index")
    e(f"  %step = index.constant {Q_TILE2_BYTES} : offset")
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
    e(f"  %n = index.constant {total_kv_half_pkts} : index")
    e(f"  %step = index.constant {KV_HALF_BYTES} : offset")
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

    # 4-way MemTile broadcast into cap=2 kvch_{tid} (slot 0 = K, slot 1 = V -> 2/2 tile S2MM + full ping-pong!)
    e(f"func.def inline @dsa_kv_bcast4(%src: channel<{tkv}>, %d0: channel<{tkv}>, %d1: channel<{tkv}>, %d2: channel<{tkv}>, %d3: channel<{tkv}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {total_kv_half_pkts} : index")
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
    e(f"  %n = index.constant {total_o_pkts_tile} : index")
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
    e(f"  %sz_q = index.constant {Q_TILE2_BYTES} : offset")
    e(f"  %sz_q2 = index.constant {2 * Q_TILE2_BYTES} : offset")
    e(f"  %sz_kv = index.constant {KV_HALF_BYTES} : offset")
    e(f"  %sz_kv2 = index.constant {2 * KV_HALF_BYTES} : offset")
    e(f"  %sz_o = index.constant {O_TILE_BYTES} : offset")
    e("  %sz_oacc = index.constant 16384 : offset")
    e("  %sz_w = index.constant 6144 : offset")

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
            e(f"  %kvb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_kv2 : buffer")
            e(f"  %oacc_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_oacc : buffer")
            e(f"  %wb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_w : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %qv_{tid} = buffer.view %qb_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %kvv_{tid} = buffer.view %kvb_{tid}[%o] : buffer -> view<2x{kv_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{o_i32}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %kvch_{tid} = channel.bind<fifo> %kvv_{tid}, %cap2 : view<2x{kv_i32}xi32>, index -> channel<{tkv}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{o_i32}xi32>, index -> channel<{to}>")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %qoff_{col} = index.constant {col * total_q_pkts_col * Q_TILE2_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_q_ingress(%qg, %qoff_{col}, %mt_qch_{col}) : (buffer, offset, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_kv_ingress(%kvg, %mt_kvch_{col}) : (buffer, channel<{tkv}>) }}")
        qdsts = ", ".join(f"%qch_{t}" for t in tids)
        kvdsts = ", ".join(f"%kvch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_q_dist4(%mt_qch_{col}, {qdsts}) : (channel<{tq}>, channel<{tq}>, channel<{tq}>, channel<{tq}>, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_kv_bcast4(%mt_kvch_{col}, {kvdsts}) : (channel<{tkv}>, channel<{tkv}>, channel<{tkv}>, channel<{tkv}>, channel<{tkv}>) }}")
        for t in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dsa_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{to}>, channel<{to}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for op in range(total_o_pkts_tile):
        for r in range(4):
            toks = []
            for col in range(8):
                tid = col * 4 + r
                off = (op * 32 + tid) * O_TILE_BYTES
                e(f"    %off_{op}_{tid} = index.constant {off} : offset")
                e(f"    %ext_{op}_{tid} = buffer.view %og[%off_{op}_{tid}] : buffer -> view<{o_i32}xi32>")
                e(f"    %r_{op}_{tid}, %v_{op}_{tid} = channel.acquire %mt_och_{tid} : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
                e(f"    %t_{op}_{tid} = kernel.async.copy %v_{op}_{tid} to %ext_{op}_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{o_i32}xi32> to view<{o_i32}xi32> -> kernel.async.token")
                toks.append(f"%t_{op}_{tid}")
            e(f"    %g_{op}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %g_{op}_{r} {{newer_groups = 0}} : kernel.async.group")
            for col in range(8):
                tid = col * 4 + r
                e(f"    channel.release %r_{op}_{tid} : read<{to}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c31 = index.constant 31 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c128 = index.constant 128 : index")
            e("    %c192 = index.constant 192 : index")
            e("    %c256 = index.constant 256 : index")
            e("    %c4096 = index.constant 4096 : index")
            e("    %c8192 = index.constant 8192 : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i8 = scalar.constant 8 : i32")
            e("    %i9 = scalar.constant 9 : i32")
            e("    %i2048 = scalar.constant 2048 : i32")
            e("    %i2624 = scalar.constant 2624 : i32")
            e("    %i4608 = scalar.constant 4608 : i32")
            e("    %i5248 = scalar.constant 5248 : i32")
            e("    %i5376 = scalar.constant 5376 : i32")
            e("    %i5504 = scalar.constant 5504 : i32")
            e("    %i5632 = scalar.constant 5632 : i32")
            e("    %i5760 = scalar.constant 5760 : i32")
            e("    %i8192 = scalar.constant 8192 : i32")
            e(f"    %tid_c = index.constant {tid} : index")
            e(f"    %n_qb = index.constant {n_q_batches} : index")
            e(f"    %n_kv_fixed = index.constant {n_kv_blks} : index")
            e("    %o3200 = index.constant 3200 : offset")
            e("    %o3456 = index.constant 3456 : offset")
            e("    %o3712 = index.constant 3712 : offset")
            e("    %o3968 = index.constant 3968 : offset")
            e("    %o5248 = index.constant 5248 : offset")
            e("    %o5376 = index.constant 5376 : offset")
            e("    %o5504 = index.constant 5504 : offset")
            e("    %o5632 = index.constant 5632 : offset")
            e("    %o5760 = index.constant 5760 : offset")
            e(f"    %o_bf_all = buffer.view %oacc_{tid}[%o] : buffer -> view<8192xbf16>")
            e(f"    %out_bf = buffer.view %ob_{tid}[%o] : buffer -> view<4096xbf16>")
            e(f"    %m_old0 = buffer.view %wb_{tid}[%o3200] : buffer -> view<64xf32>")
            e(f"    %m_old1 = buffer.view %wb_{tid}[%o3456] : buffer -> view<64xf32>")
            e(f"    %l_acc0 = buffer.view %wb_{tid}[%o3712] : buffer -> view<64xf32>")
            e(f"    %l_acc1 = buffer.view %wb_{tid}[%o3968] : buffer -> view<64xf32>")
            e(f"    %a0_h0 = buffer.view %wb_{tid}[%o5248] : buffer -> view<64xbf16>")
            e(f"    %a0_h1 = buffer.view %wb_{tid}[%o5376] : buffer -> view<64xbf16>")
            e(f"    %sc_bf = buffer.view %wb_{tid}[%o5760] : buffer -> view<64xbf16>")
            e("    %z64b = vector.splatf 0.0 : vector<64xbf16>")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")
            e("    %ninf64 = vector.splatf -1.0e9 : vector<64xf32>")
            e("    %one_f = scalar.constant 1.0 : f32")
            e("    %false_c = scalar.constant 0 : i1")

            e("    scf.for %qb = [%c0 to %n_qb step %c1] {")
            e(f"      %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e("      scf.for %oi = [%c0 to %c8192 step %c64] {")
            e("        vector.store %z64b, %o_bf_all[%oi] : vector<64xbf16>, view<8192xbf16>")
            e("      }")
            e("      vector.store %ninf64, %m_old0[%c0] : vector<64xf32>, view<64xf32>")
            e("      vector.store %ninf64, %m_old1[%c0] : vector<64xf32>, view<64xf32>")
            e("      vector.store %z64f, %l_acc0[%c0] : vector<64xf32>, view<64xf32>")
            e("      vector.store %z64f, %l_acc1[%c0] : vector<64xf32>, view<64xf32>")

            if causal:
                e("      %qb2 = index.mul %qb, %c2 : index")
                e("      %qb2p1 = index.add %qb2, %c1 : index")
                e("      %n_kv_cur = index.add %qb2, %c2 : index")
                e("      scf.for %kvb = [%c0 to %n_kv_cur step %c1] {")
                e("        %do_t0 = index.cmp ule, %kvb, %qb2 : index")
                e("        %bdy0 = index.cmp eq, %kvb, %qb2 : index")
                e("        %bdy1 = index.cmp eq, %kvb, %qb2p1 : index")
                e(f"        %kr, %kv = channel.acquire %kvch_{tid} : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
                e("        scf.if %do_t0 {")
                e(f"          func.call @dsa_qk_softmax_tok(%qb_{tid}, %kvb_{tid}, %wb_{tid}, %i0, %i2048, %o3200, %o3712, %i5248, %i5376, %bdy0, %tid_c) : (buffer, buffer, buffer, i32, i32, offset, offset, i32, i32, i1, index)")
                e("        }")
                e(f"        func.call @dsa_qk_softmax_tok(%qb_{tid}, %kvb_{tid}, %wb_{tid}, %i4608, %i2624, %o3456, %o3968, %i5504, %i5632, %bdy1, %tid_c) : (buffer, buffer, buffer, i32, i32, offset, offset, i32, i32, i1, index)")
                e(f"        channel.release %kr : read<{tkv}>")
                e(f"        %vr, %vv = channel.acquire %kvch_{tid} : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
                e("        scf.if %do_t0 {")
                e(f"          func.call @dsa_pv_tok(%wb_{tid}, %kvb_{tid}, %oacc_{tid}, %i2048, %i0, %o5248, %o5376) : (buffer, buffer, buffer, i32, i32, offset, offset)")
                e("        }")
                e(f"        func.call @dsa_pv_tok(%wb_{tid}, %kvb_{tid}, %oacc_{tid}, %i2624, %i8192, %o5504, %o5632) : (buffer, buffer, buffer, i32, i32, offset, offset)")
                e(f"        channel.release %vr : read<{tkv}>")
                e("      }")
            else:
                e("      scf.for %kvb = [%c0 to %n_kv_fixed step %c1] {")
                e(f"        %kr, %kv = channel.acquire %kvch_{tid} : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
                e(f"        func.call @dsa_qk_softmax_tok(%qb_{tid}, %kvb_{tid}, %wb_{tid}, %i0, %i2048, %o3200, %o3712, %i5248, %i5376, %false_c, %c31) : (buffer, buffer, buffer, i32, i32, offset, offset, i32, i32, i1, index)")
                e(f"        func.call @dsa_qk_softmax_tok(%qb_{tid}, %kvb_{tid}, %wb_{tid}, %i4608, %i2624, %o3456, %o3968, %i5504, %i5632, %false_c, %c31) : (buffer, buffer, buffer, i32, i32, offset, offset, i32, i32, i1, index)")
                e(f"        channel.release %kr : read<{tkv}>")
                e(f"        %vr, %vv = channel.acquire %kvch_{tid} : channel<{tkv}> -> (read<{tkv}>, view<{kv_i32}xi32>)")
                e(f"        func.call @dsa_pv_tok(%wb_{tid}, %kvb_{tid}, %oacc_{tid}, %i2048, %i0, %o5248, %o5376) : (buffer, buffer, buffer, i32, i32, offset, offset)")
                e(f"        func.call @dsa_pv_tok(%wb_{tid}, %kvb_{tid}, %oacc_{tid}, %i2624, %i8192, %o5504, %o5632) : (buffer, buffer, buffer, i32, i32, offset, offset)")
                e(f"        channel.release %vr : read<{tkv}>")
                e("      }")

            e(f"      channel.release %qr : read<{tq}>")
            # Normalize and publish tok0 then tok1!
            e("      scf.for %sub = [%c0 to %c2 step %c1] {")
            e("        %is_s0 = index.cmp eq, %sub, %c0 : index")
            e("        %ob_base = scf.select %is_s0, %c0, %c4096 : index")
            e(f"        %ow, %ov = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
            e("        scf.for %h = [%c0 to %c16 step %c1] {")
            e("          %lv0 = view.load %l_acc0[%h] : view<64xf32> -> f32")
            e("          %lv1 = view.load %l_acc1[%h] : view<64xf32> -> f32")
            e("          %lv = scf.select %is_s0, %lv0, %lv1 : f32")
            e("          %il = scalar.divf<arcp> %one_f, %lv : f32")
            e("          %ib = scalar.fptrunc %il : f32 to bf16")
            e("          view.store %ib, %sc_bf[%h] : bf16, view<64xbf16>")
            e("        }")
            e(f"        low.invoke @bcast_row_8x8(%wb_{tid}, %i5760, %wb_{tid}, %i5248, %i8) : (buffer, i32, buffer, i32, i32)")
            e(f"        low.invoke @bcast_row_8x8(%wb_{tid}, %i5760, %wb_{tid}, %i5376, %i9) : (buffer, i32, buffer, i32, i32)")
            e("        %vi_h0 = vector.load %a0_h0[%c0] : view<64xbf16> -> vector<64xbf16>")
            e("        %vi_h1 = vector.load %a0_h1[%c0] : view<64xbf16> -> vector<64xbf16>")
            e("        scf.for %dp = [%c0 to %c16 step %c1] {")
            e("          %base = index.mul %dp, %c256 : index")
            for idx_off, vi_sym in [(0, "%vi_h0"), (64, "%vi_h0"), (128, "%vi_h1"), (192, "%vi_h1")]:
                c_sym = {0: "%c0", 64: "%c64", 128: "%c128", 192: "%c192"}[idx_off]
                e(f"          %oi_{idx_off} = index.add %base, {c_sym} : index")
                e(f"          %si_{idx_off} = index.add %ob_base, %oi_{idx_off} : index")
                e(f"          %vob_{idx_off} = vector.load %o_bf_all[%si_{idx_off}] : view<8192xbf16> -> vector<64xbf16>")
                e(f"          %vn_{idx_off} = low.invoke @vmul_bf16x64_f32(%vob_{idx_off}, {vi_sym}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                e(f"          %vnb_{idx_off} = low.invoke @vtrunc_f32x64_bf16(%vn_{idx_off}) : (vector<64xf32>) -> (vector<64xbf16>)")
                e(f"          vector.store %vnb_{idx_off}, %out_bf[%oi_{idx_off}] : vector<64xbf16>, view<4096xbf16>")
            e("        }")
            e(f"        channel.publish %ow : write<{to}>")
            e("      }")
            e("    }")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 2: @nc16_dsa_indexer_32core (2x2 512-MAC/cyc MMA, 16 Q/tile = 512 Q!)
#   - 4x MMA throughput via @mma_2x2_k128_idx
#   - cap=2 double-buffered tile K FIFO
#   - Coalesced 512-key BF16 egress (16 KB/pkt -> 16x fewer ERT barriers & 2x less DRAM!)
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
    k_pkts_per_out = IDX_OUT_KEYS // IDX_KB  # 16 K packets (512 keys) per egress packet!
    total_q_col = n_q_batches * 4
    total_ik_pkts = n_q_batches * n_ik_pkts
    total_out_pkts = n_q_batches * n_out_pkts

    qi = IDX_Q_PKT_BYTES // 4     # 2,336
    ki = IDX_K_PKT_BYTES // 4     # 1,152
    oi = IDX_OUT_PKT_BYTES // 4   # 4,096
    tq, tk, to = f"tile<{qi}xi32>", f"tile<{ki}xi32>", f"tile<{oi}xi32>"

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
    # wb: [0..1024)=c_tmp (4x 8x8 FP32), [1024..2048)=iw_8x8 (4_h x 2_qb x 64 BF16)
    e("  %sz_w = index.constant 2048 : offset")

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
            e(f"  %kb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_k2 : buffer")
            e(f"  %wb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_w : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %qv_{tid} = buffer.view %qb_{tid}[%o] : buffer -> view<1x{qi}xi32>")
            e(f"  %kv_{tid} = buffer.view %kb_{tid}[%o] : buffer -> view<2x{ki}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{oi}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{qi}xi32>, index -> channel<{tq}>")
            e(f"  %kch_{tid} = channel.bind<fifo> %kv_{tid}, %cap2 : view<2x{ki}xi32>, index -> channel<{tk}>")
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
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c128 = index.constant 128 : index")
            e("    %c192 = index.constant 192 : index")
            e("    %c256 = index.constant 256 : index")
            e("    %c512 = index.constant 512 : index")
            e(f"    %n_qb = index.constant {n_q_batches} : index")
            e(f"    %n_op = index.constant {n_out_pkts} : index")
            e(f"    %kpo = index.constant {k_pkts_per_out} : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e("    %i8 = scalar.constant 8 : i32")
            e("    %i9 = scalar.constant 9 : i32")
            e("    %i32 = scalar.constant 32 : i32")
            e("    %i128 = scalar.constant 128 : i32")
            e("    %i256 = scalar.constant 256 : i32")
            e("    %i1024 = scalar.constant 1024 : i32")
            e("    %i2304 = scalar.constant 2304 : i32")
            e("    %i4608 = scalar.constant 4608 : i32")
            e("    %i9216 = scalar.constant 9216 : i32")
            e("    %o1024 = index.constant 1024 : offset")
            e(f"    %c_tmp = buffer.view %wb_{tid}[%o] : buffer -> view<256xf32>")
            e(f"    %iw_8x8 = buffer.view %wb_{tid}[%o1024] : buffer -> view<8x64xbf16>")
            e(f"    %out_bf = buffer.view %ob_{tid}[%o] : buffer -> view<8192xbf16>")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")
            e("    %z64b = vector.splatf 0.0 : vector<64xbf16>")

            e("    scf.for %qb = [%c0 to %n_qb step %c1] {")
            e(f"      %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{qi}xi32>)")
            # Vectorized row-broadcast of IW[4_h, 16_q] -> iw_8x8[4_h, 2_qb, 64] via @bcast_row_8x8!
            e("      scf.for %h = [%c0 to %c4 step %c1] {")
            e("        %h_i = index.cast %h : index to i32")
            e("        %h32 = scalar.muli %h_i, %i32 : i32")
            e("        %s_off = scalar.addi %i9216, %h32 : i32")
            e("        %h256 = scalar.muli %h_i, %i256 : i32")
            e("        %d0 = scalar.addi %i1024, %h256 : i32")
            e("        %d1 = scalar.addi %d0, %i128 : i32")
            e(f"        low.invoke @bcast_row_8x8(%qb_{tid}, %s_off, %wb_{tid}, %d0, %i8) : (buffer, i32, buffer, i32, i32)")
            e(f"        low.invoke @bcast_row_8x8(%qb_{tid}, %s_off, %wb_{tid}, %d1, %i9) : (buffer, i32, buffer, i32, i32)")
            e("      }")
            e("      scf.for %op = [%c0 to %n_op step %c1] {")
            e(f"        %ow, %ov = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{oi}xi32>)")
            e("        scf.for %sub = [%c0 to %kpo step %c1] {")
            e(f"          %kr, %kv = channel.acquire %kch_{tid} : channel<{tk}> -> (read<{tk}>, view<{ki}xi32>)")
            # Determine active cap=2 ring slot offset (0 or 4608) from (op*kpo + sub) & 1!
            e("          %kidx = index.madd %op, %kpo, %sub : index")
            e("          %kidx_i = index.cast %kidx : index to i32")
            e("          %kslot = scalar.andi %kidx_i, %i1 : i32")
            e("          %kslot_b = scalar.muli %kslot, %i4608 : i32")
            e("          %sub_off = index.mul %sub, %c512 : index")
            e("          scf.for %kp = [%c0 to %c2 step %c1] {")
            e("            %kp_i = index.cast %kp : index to i32")
            e("            %kp_b = scalar.muli %kp_i, %i2304 : i32")
            e("            %k_off = scalar.addi %kslot_b, %kp_b : i32")
            e("            %a00, %a01, %a10, %a11 = scf.for %h = [%c0 to %c4 step %c1](%c00 = %z64f : vector<64xf32>, %c01 = %z64f : vector<64xf32>, %c10 = %z64f : vector<64xf32>, %c11 = %z64f : vector<64xf32>) -> (vector<64xf32>, vector<64xf32>, vector<64xf32>, vector<64xf32>) {")
            e("              %h_i = index.cast %h : index to i32")
            e("              %q_off = scalar.muli %h_i, %i2304 : i32")
            e(f"              low.invoke @mma_2x2_k128_idx(%qb_{tid}, %q_off, %kb_{tid}, %k_off, %wb_{tid}, %i0) : (buffer, i32, buffer, i32, buffer, i32)")
            e("              %h2 = index.mul %h, %c2 : index")
            e("              %h2p1 = index.add %h2, %c1 : index")
            e("              %iw0 = vector.load %iw_8x8[%h2, %c0] : view<8x64xbf16> -> vector<64xbf16>")
            e("              %iw1 = vector.load %iw_8x8[%h2p1, %c0] : view<8x64xbf16> -> vector<64xbf16>")
            for tag, coff, iws, accs in [("00", "%c0", "%iw0", "%c00"), ("01", "%c64", "%iw0", "%c01"), ("10", "%c128", "%iw1", "%c10"), ("11", "%c192", "%iw1", "%c11")]:
                e(f"              %d{tag} = vector.load %c_tmp[{coff}] : view<256xf32> -> vector<64xf32>")
                e(f"              %db{tag} = low.invoke @vtrunc_f32x64_bf16(%d{tag}) : (vector<64xf32>) -> (vector<64xbf16>)")
                e(f"              %rl{tag} = vector.maxnumf<nnan|nsz> %db{tag}, %z64b : vector<64xbf16>")
                e(f"              %n{tag} = low.invoke @vmac_bf16x64_f32({accs}, %rl{tag}, {iws}) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("              scf.yield %n00, %n01, %n10, %n11 : vector<64xf32>, vector<64xf32>, vector<64xf32>, vector<64xf32>")
            e("            }")
            e("            %oo0 = index.madd %kp, %c256, %sub_off : index")
            for tag, off_c, acc_s in [("00", "%c0", "%a00"), ("01", "%c64", "%a01"), ("10", "%c128", "%a10"), ("11", "%c192", "%a11")]:
                e(f"            %ob{tag} = low.invoke @vtrunc_f32x64_bf16({acc_s}) : (vector<64xf32>) -> (vector<64xbf16>)")
                e(f"            %oi{tag} = index.add %oo0, {off_c} : index")
                e(f"            vector.store %ob{tag}, %out_bf[%oi{tag}] : vector<64xbf16>, view<8192xbf16>")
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
    """Generate complete 32-core AIE2P DSA Attention v3 + 2x2-MMA Indexer Loom module."""
    n_q = attn_n_q if attn_n_q is not None else attn_seq_len
    assert n_q % DSA_Q_BATCH == 0 and attn_seq_len % DSA_KB == 0
    assert idx_n_q % IDX_Q_BATCH == 0 and idx_l_kv % IDX_OUT_KEYS == 0
    L: list[str] = []
    e = L.append
    e(
        f"// Auto-generated 32-core (8-col x 4-row) AIE2P DSA Prefill v3 "
        f"(Attn 64-tok/batch KB=32 K/V ping-pong BF16 O_acc N_Q={n_q}, L_KV={attn_seq_len}, causal={attn_causal}; "
        f"Indexer 2x2 MMA N_Q={idx_n_q}, L_KV={idx_l_kv})"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_dsa_low_ops(L, "tile")
    _emit_dsa_attn_kernel(L, n_q // DSA_Q_BATCH, attn_seq_len // DSA_KB, attn_causal, "nc16_dsa_attn_32core")
    _emit_dsa_indexer_kernel(L, idx_n_q // IDX_Q_BATCH, idx_l_kv, "nc16_dsa_indexer_32core")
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
