#!/usr/bin/env python3
"""32-Core (24 Producer + 8 Consumer) AIE2P Chunkwise WY GDP Prefill.

Splits the 24-head GDP recurrence across ALL 32 AIE2P cores (8 columns x 4 rows):
  - Rows 2, 3, 4 (24 Producer cores, 1 head/core):
      Stage 1 (Conv1D+SiLU, 2-way interleaved 2-MMA L2Norm, Gate SiLU)
      + Chunk Meta (vexp2) + WY Part 1 (A/QK, M=(I+A)^{-1}, Y, W, K_T, QK)
      -> streams 2x 7,808 B half-packets per chunk over 1-to-1 channels to Row 5.
  - Row 5 (8 Consumer cores, 3 heads/core):
      Maintains all 3 heads' S[128, 64] state in BFP16EBS8 (3 x 9,216 B = 27,648 B),
      3 dedicated 1-to-1 handoff channels (3 x 7,808 B = 23,424 B), runs WY Part 2
      (Half 0: W@S, Q@S, U=Y-W@S; Half 1: O+=QK@U, in-place BFP16EBS8 S update,
      2-way interleaved GroupRMSNorm), and emits H0 + (H1, H2) with 100% identical ABI!

Single drop-in kernel in nc16_4k_gdp_{L}.loom:
  @nc16_gdp_fused_24core(%raw_in, %y_s_out)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_gdp_prefill as gbase
import gen_gdp_fast24 as g24
import gen_npu_prefill_bridge as gb
import numpy as np

GDP_HEADS = gbase.GDP_HEADS
GDP_CHUNK = gbase.GDP_CHUNK
HEADS_PER_COL = gbase.HEADS_PER_COL
IN_TOKS_PER_PKT = gbase.IN_TOKS_PER_PKT
IN_PKT_BYTES = gbase.IN_PKT_BYTES
HDR_PKTS_PER_HEAD = gbase.HDR_PKTS_PER_HEAD
OUT_CHUNKS_PER_PKT = gbase.OUT_CHUNKS_PER_PKT
OUT_PKT_BYTES = gbase.OUT_PKT_BYTES
S_OUT_PKTS = gbase.S_OUT_PKTS

# Strike 7 BFP16EBS8 GDP Input Compression (-44.0% input DRAM: 3,584 B vs 6,400 B / 4-tok pkt!):
# Per token (896 B, exact 64B multiple):
#   [  0..864): 12 x 72 B BFP16EBS8 blocks = 768 channels (v_raw[192] + k_raw[384] + q_raw[128] + gate[64])
#   [864..880): beta_in[3] (f32) + decay_in[1] (f32) = 16 B exact FP32
#   [880..896): 16 B zero pad
TOK_BYTES_BFP8 = 896
IN_PKT_BYTES_BFP8 = IN_TOKS_PER_PKT * TOK_BYTES_BFP8  # 3,584 B (896 i32)
HDR_PKTS_PER_HEAD_BFP8 = 2                            # 2 x 3,584 = 7,168 B (6,400 B hdr + 72 B eye8_bfp8)
SCR_EYE8_OFF = 36992                                  # 64B-aligned slot after hist [32768..36992), never clobbered!
SCR_UNP_OFF = 7808                                    # HO_HALF_BYTES: reserved %hob slot 1 [7808..14208), 0 overlap!

pack_gdp_fused_inputs = gbase.pack_gdp_fused_inputs
unpack_gdp_fused_outputs = gbase.unpack_gdp_fused_outputs


def pack_gdp_fused_inputs_bfp8(
    v_raw: np.ndarray,      # [L, 24, 192] f32
    k_raw: np.ndarray,      # [L, 24, 384] f32
    q_raw: np.ndarray,      # [L, 24, 128] f32
    gate: np.ndarray,       # [L, 24, 64]  f32
    beta_in: np.ndarray,    # [L, 24, 3]   f32
    decay_in: np.ndarray,   # [L, 24]      f32
    conv_w_v: np.ndarray,   # [24, 192, 4] f32
    conv_w_k: np.ndarray,   # [24, 384, 4] f32
    conv_w_q: np.ndarray,   # [24, 128, 4] f32
    A_log: np.ndarray,      # [24]         f32
    dt_bias: np.ndarray,    # [24]         f32
    o_norm: np.ndarray,     # [24, 64]     f32
) -> np.ndarray:
    """Pack Strike 7 BFP16EBS8 GDP inputs: [8 cols, 3*(2 + L/4), 3584] uint8 (-43.9% DRAM!)."""
    L_seq = v_raw.shape[0]
    assert L_seq % IN_TOKS_PER_PKT == 0
    # Build reference BF16 header (6,400 B/head) using base packer on a 16-token slice
    ref_bf16 = gbase.pack_gdp_fused_inputs(
        v_raw[:16], k_raw[:16], q_raw[:16], gate[:16], beta_in[:16], decay_in[:16],
        conv_w_v, conv_w_k, conv_w_q, A_log, dt_bias, o_norm,
    ).reshape(8, (1 + 16 // IN_TOKS_PER_PKT) * HEADS_PER_COL, IN_PKT_BYTES)
    eye8_bfp8 = np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(np.eye(8, dtype=np.float32))).ravel()  # 72 B

    n_tok_grps = L_seq // IN_TOKS_PER_PKT
    pkts_per_col = HEADS_PER_COL * (HDR_PKTS_PER_HEAD_BFP8 + n_tok_grps)
    buf = np.zeros((8, pkts_per_col, IN_PKT_BYTES_BFP8), dtype=np.uint8)

    # Concatenate all 768 channels per token: [L, 24, 768] -> quantize in blocks of 8 -> [L, 24, 96, 9] = [L, 24, 864]
    x768 = np.concatenate([v_raw, k_raw, q_raw, gate], axis=-1).astype(np.float32)
    x_bfp8 = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(x768).reshape(-1, 8)).reshape(L_seq, GDP_HEADS, 864)
    meta = np.concatenate([beta_in.astype(np.float32), decay_in.astype(np.float32)[:, :, None]], axis=-1)  # [L, 24, 4] f32

    toks_u8 = np.zeros((L_seq, GDP_HEADS, TOK_BYTES_BFP8), dtype=np.uint8)
    toks_u8[:, :, :864] = x_bfp8
    toks_u8[:, :, 864:880] = np.ascontiguousarray(meta).view(np.uint8).reshape(L_seq, GDP_HEADS, 16)

    for col in range(8):
        for r in range(HEADS_PER_COL):
            hdr6400 = ref_bf16[col, r]  # 6,400 B original header for head col*3 + r
            h_pair = np.zeros(2 * IN_PKT_BYTES_BFP8, dtype=np.uint8)
            h_pair[:IN_PKT_BYTES] = hdr6400
            h_pair[IN_PKT_BYTES : IN_PKT_BYTES + 72] = eye8_bfp8
            buf[col, r] = h_pair[:IN_PKT_BYTES_BFP8]
            buf[col, HEADS_PER_COL + r] = h_pair[IN_PKT_BYTES_BFP8:]
        col_toks = toks_u8[:, col * 3 : (col + 1) * 3, :].reshape(n_tok_grps, IN_TOKS_PER_PKT, HEADS_PER_COL, TOK_BYTES_BFP8)
        col_pkts = np.ascontiguousarray(col_toks.transpose(0, 2, 1, 3)).reshape(n_tok_grps * HEADS_PER_COL, IN_PKT_BYTES_BFP8)
        buf[col, HEADS_PER_COL * HDR_PKTS_PER_HEAD_BFP8 :] = col_pkts
    return np.ascontiguousarray(buf).ravel()

# 2-half handoff packet layout (each half = 7,808 B = 1,952 x i32, 64B-aligned):
#   Half 0:
#     [   0..4608): W_Q_bfp8 (4,608 B)
#     [4608..7680): Y_bf16   (3,072 B)
#     [7680..7808): meta_128B (128 B: vdk_b[0..24]+eg8[24..32] @+0..64, exp_end f32 @+64)
#   Half 1:
#     [   0..4608): K_T_bfp8  (4,608 B)
#     [4608..5184): QK_bfp8   (  576 B)
#     [5184..6208): gate_bf16 (1,024 B)
#     [6208..7808): padding
HO_HALF_BYTES = 7808
HO_HALF_I32 = HO_HALF_BYTES // 4  # 1,952

# Row 5 consumer scratch layout (3,648 B):
#   [   0..2048): m_buf / O_bf16 (16 x 64 bf16)
#   [2048..2624): work_buf (512 B MMA out / 576 B u_bfp8) / aliased with pblk[0..576)
#   [2624..3136): dec_m_blks (512 B) / aliased with pblk[576..1024)
#   [3136..3264): id_blk (128 B)
#   [3264..3648): von_b[3] (384 B)
# Plus u_buf (3,072 B) holding U = Y - W@S across Half 0 -> Half 1!
# Total Row 5 SRAM: 27,648 (3x S) + 23,424 (3x 7,808 ho) + 3,072 (u_buf) + 3,648 (scr) + 2,048 (o0) + 4,096 (och) = 63,936 B / 65,536 B!
C5_SCRATCH_BYTES = 3648
C5_U_BYTES = 3072


def _emit_extra_low_ops(L: list[str], core_sym: str) -> None:
    e = L.append

    # Strike 7 hardware BFP16EBS8 -> BF16 4-token input dequantizer (0 spills, 0 hazards!):
    # Unpacks 4 x 896 B (3,584 B) BFP16EBS8 tokens at in_base+in_off -> 4 x 1,600 B (6,400 B) BF16 at ho_base+7808.
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @gdp_unpack_4tok_bfp8_low("
        "%in_base: reg<aie2p.ep>, %in_off: reg<aie2p.er>, %scr_base: reg<aie2p.ep>, %ho_base: reg<aie2p.ep>) asm {"
    )
    e("  set.rounding 12")
    e("  %im = mov.modifier %in_off")
    e("  %ip0 = padda.modifier %in_base, %im")
    e(f"  %reye = mov.i32 {SCR_EYE8_OFF}")
    e("  %meye = mov.modifier %reye")
    e("  %ep_eye = padda.modifier %scr_base, %meye")
    e(f"  %runp = mov.i32 {SCR_UNP_OFF}")
    e("  %munp = mov.modifier %runp")
    e("  %op0 = padda.modifier %ho_base, %munp")
    e("  %ctrl780 = mova.i32 780")
    e("  %m256 = mova.modifier 256")
    # Load eye8_bfp8 (72 B) once into %eye_mxs
    e("  %eyp_i = mov.load-fifo.pointer %ep_eye")
    e("  %eypos_i = mova.fifo.position 0")
    e("  %eyp0, %eyf0, %eypos0 = vldb.fill.512.empty %eyp_i, %eypos_i")
    e("  %eye_mxs, %eyp1, %eyf1, %eypos1 = vldb.pop.bfp16ebs8.buffered64 %eyp0, %eyf0, %eypos0")
    e("  %one = mova.i32 1")
    e("  %cnt4 = mova.i32 4")
    e("  low.br ^tloop(%ip0: reg<aie2p.ep>, %op0: reg<aie2p.ep>, %cnt4: reg<aie2p.er>)")
    e("^tloop(%ip: reg<aie2p.ep>, %op: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %ip_c = copy %ip : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %ip_m = copy %ip : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %op_c = copy %op : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %op_m = copy %op : reg<aie2p.ep> -> reg<aie2p.ep>")
    # Pop 12 BFP16EBS8 blocks (864 B) -> 12 x 128 B = 1,536 B BF16 (6 pairs of 256 B)
    e("  %ap_i = mov.load-fifo.pointer %ip_c")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap0, %af0, %apos0 = vlda.fill.512.empty %ap_i, %apos_i")
    cap, caf, capos = "%ap0", "%af0", "%apos0"
    cur_op = "%op_c"
    for blk in range(12):
        # 8 blocks = 576 B = 9 x 64 B; extra fill after blk 7 (after 8 pops, FIFO dropped 64 B!)
        aop = "vlda.pop.bfp16ebs8.buffered64" if (blk in (0, 8)) else "vlda.pop.bfp16ebs8"
        e(f"  %b_{blk}, %ap_{blk}, %af_{blk}, %apos_{blk} = {aop} {cap}, {caf}, {capos}")
        cap, caf, capos = f"%ap_{blk}", f"%af_{blk}", f"%apos_{blk}"
        if blk == 7:
            e(f"  %afp_{blk}, %aff_{blk}, %afpos_{blk} = vlda.fill.512 {cap}, {caf}, {capos}")
            cap, caf, capos = f"%afp_{blk}", f"%aff_{blk}", f"%afpos_{blk}"
        e(f"  %ac_{blk} = mmul.bfp16ebs8.m8n8k8 %b_{blk}, %eye_mxs, %ctrl780")
        e(f"  %lo_{blk} = slice %ac_{blk}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %hi_{blk} = slice %ac_{blk}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{blk} = vconv.bf16.fp32 %lo_{blk}")
        e(f"  %bhi_{blk} = vconv.bf16.fp32 %hi_{blk}")
        sub_off = (blk % 2) * 128
        e(f"  vst.512.bf16x32 %blo_{blk}, {cur_op}, {sub_off}")
        e(f"  vst.512.bf16x32 %bhi_{blk}, {cur_op}, {sub_off + 64}")
        if blk % 2 == 1 and blk < 11:
            nx_op = f"%op_s{blk}"
            e(f"  {nx_op} = padda.modifier {cur_op}, %m256")
            cur_op = nx_op
    # Copy 16 B FP32 meta (beta[0..2], decay) from ip+864 -> op+1536
    e("  %r864 = mov.i32 864")
    e("  %m864 = mov.modifier %r864")
    e("  %r1536 = mov.i32 1536")
    e("  %m1536 = mov.modifier %r1536")
    e("  %mp_src = padda.modifier %ip_m, %m864")
    e("  %mp_dst = padda.modifier %op_m, %m1536")
    for wi in range(4):
        e(f"  %mw_{wi} = lda %mp_src, {wi * 4}")
    for wi in range(4):
        e(f"  st %mw_{wi}, %mp_dst, {wi * 4}")
    e("  %r896 = mov.i32 896")
    e("  %m896 = mov.modifier %r896")
    e("  %r1600 = mov.i32 1600")
    e("  %m1600 = mov.modifier %r1600")
    e("  %ip_n = padda.modifier %ip, %m896")
    e("  %op_n = padda.modifier %op, %m1600")
    e("  %rem_n = sub %rem, %one")
    e("  low.cond_br %rem_n, ^tcont, ^tdone : reg<aie2p.er>")
    e("^tcont:")
    e("  low.br ^tloop(%ip_n: reg<aie2p.ep>, %op_n: reg<aie2p.ep>, %rem_n: reg<aie2p.er>)")
    e("^tdone:")
    e("  return")
    e("}")
    e("")

    # Fast 512-byte-unrolled memcpy in low-IR (cnt = number of 512-byte blocks!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @copy_512b_n("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %cnt: reg<aie2p.er>) asm {"
    )
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %sp0 = padda.modifier %src_base, %sm")
    e("  %dp0 = padda.modifier %dst_base, %dm")
    e("  %r512 = mov.i32 512")
    e("  %m512 = mov.modifier %r512")
    e("  %one = mova.i32 1")
    e("  low.br ^cloop4(%sp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop4(%sp4: reg<aie2p.ep>, %dp4: reg<aie2p.ep>, %r4: reg<aie2p.er>):")
    for k in range(0, 8, 2):
        e(f"  %u{k} = vlda.512.bf16x32 %sp4, {k * 64}")
        e(f"  %u{k+1} = vldb.512.bf16x32 %sp4, {(k + 1) * 64}")
    for k in range(8):
        e(f"  vst.512.bf16x32 %u{k}, %dp4, {k * 64}")
    e("  %sp4n = padda.modifier %sp4, %m512")
    e("  %dp4n = padda.modifier %dp4, %m512")
    e("  %r4n = sub %r4, %one")
    e("  low.cond_br %r4n, ^c4cont, ^cdone : reg<aie2p.er>")
    e("^c4cont:")
    e("  low.br ^cloop4(%sp4n: reg<aie2p.ep>, %dp4n: reg<aie2p.ep>, %r4n: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")
    e("")

    # Fused Row-5 K=128 Pipelined MMA + Epilogue (U = Y - W@S via native vsub.f32x64 or Q@S * veg) in registers!
    # 16-step continuous-FIFO s+2-pipelined K=128 with mmul on s=0, native FP32 vsub.f32x64 (zero BF16 round-trip!),
    # and on-demand %veg load inside ^wp1 (eliminates 128 B caller/callee spills across all 8 calls!).
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_mma128_fused_low("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
        "%y_off: reg<aie2p.er>, %u_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%scr_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>, "
        "%is_wp1: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_off")
    e("  %bm = mov.modifier %b_off")
    e("  %ba = copy %a_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %aptr0 = padda.modifier %ba, %am")
    e("  %bptr0 = padda.modifier %b_base, %bm")
    e("  %ctrl = mova.i32 780")
    e("  %m60 = mova.i32 60")
    e("  %lapi = mov.load-fifo.pointer %aptr0")
    e("  %laposi = mova.fifo.position 0")
    e("  %apf, %aff, %aposf = vlda.fill.512.empty %lapi, %laposi")
    e("  %lbpi = mov.load-fifo.pointer %bptr0")
    e("  %lbposi = mova.fifo.position 0")
    e("  %bpf, %bff, %bposf = vldb.fill.512.empty %lbpi, %lbposi")
    cap, caf, capos = "%apf", "%aff", "%aposf"
    cbp, cbf, cbpos = "%bpf", "%bff", "%bposf"

    def _pop_k128(s: int):
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %la0_{s}, %lap0_{s}, %laf0_{s}, %lapos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %lb0_{s}, %lbp0_{s}, %lbf0_{s}, %lbpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %la1_{s}, %lap1_{s}, %laf1_{s}, %lapos1_{s} = vlda.pop.bfp16ebs8 %lap0_{s}, %laf0_{s}, %lapos0_{s}")
        e(f"  %lb1_{s}, %lbp1_{s}, %lbf1_{s}, %lbpos1_{s} = vldb.pop.bfp16ebs8 %lbp0_{s}, %lbf0_{s}, %lbpos0_{s}")
        cap, caf, capos = f"%lap1_{s}", f"%laf1_{s}", f"%lapos1_{s}"
        cbp, cbf, cbpos = f"%lbp1_{s}", f"%lbf1_{s}", f"%lbpos1_{s}"
        if s % 4 == 3 and s + 1 < 16:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%la0_{s}", f"%la1_{s}", f"%lb0_{s}", f"%lb1_{s}"

    kbuf = {0: _pop_k128(0), 1: _pop_k128(1)}
    c00 = c01 = c10 = c11 = ""
    for s in range(16):
        if s + 2 < 16:
            kbuf[s + 2] = _pop_k128(s + 2)
        la0, la1, lb0, lb1 = kbuf.pop(s)
        if s == 0:
            e(f"  %nc00_{s} = mmul.bfp16ebs8.m8n8k8 {la0}, {lb0}, %ctrl")
            e(f"  %nc01_{s} = mmul.bfp16ebs8.m8n8k8 {la0}, {lb1}, %ctrl")
            e(f"  %nc10_{s} = mmul.bfp16ebs8.m8n8k8 {la1}, {lb0}, %ctrl")
            e(f"  %nc11_{s} = mmul.bfp16ebs8.m8n8k8 {la1}, {lb1}, %ctrl")
        else:
            e(f"  %nc00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {la0}, {lb0}, %ctrl")
            e(f"  %nc01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {la0}, {lb1}, %ctrl")
            e(f"  %nc10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {la1}, {lb0}, %ctrl")
            e(f"  %nc11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {la1}, {lb1}, %ctrl")
        c00, c01, c10, c11 = f"%nc00_{s}", f"%nc01_{s}", f"%nc10_{s}", f"%nc11_{s}"
    e("  %my = mov.modifier %y_off")
    e("  %mu = mov.modifier %u_off")
    e("  %by = copy %a_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %yp0 = padda.modifier %by, %my")
    e("  %up0 = padda.modifier %u_base, %mu")
    e("  %m512 = mova.modifier 512")
    e("  low.cond_br %is_wp1, ^wp1, ^wp0 : reg<aie2p.er>")
    e("^wp0:")
    # Native 1-cycle FP32 vsub.f32x64 (Y - W@S) directly on accumulators — ZERO BF16 round-trip!
    for b in range(4):
        off = b * 128
        e(f"  %yl_{b} = vlda.512.bf16x32 %yp0, {off}")
        e(f"  %yh_{b} = vldb.512.bf16x32 %yp0, {off + 64}")
    for b, cval in enumerate([c00, c01, c10, c11]):
        e(f"  %yfl_{b} = vconv.fp32.bf16 %yl_{b}")
        e(f"  %yfh_{b} = vconv.fp32.bf16 %yh_{b}")
        e(f"  %yf_{b} = concat(%yfl_{b}, %yfh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %uf_{b} = vsub.f32x64 %yf_{b}, {cval}, %m60")
        e(f"  %ulo_{b} = slice %uf_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %uhi_{b} = slice %uf_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ubl_{b} = vconv.bf16.fp32 %ulo_{b}")
        e(f"  %ubh_{b} = vconv.bf16.fp32 %uhi_{b}")
        e(f"  vst.512.bf16x32 %ubl_{b}, %up0, {b * 128}")
        e(f"  vst.512.bf16x32 %ubh_{b}, %up0, {b * 128 + 64}")
    e("  return")
    e("^wp1:")
    e("  %yp1 = padda.modifier %yp0, %m512")
    e("  %up1 = padda.modifier %up0, %m512")
    e("  %mo = mov.modifier %o_off")
    e("  %sb_o = copy %scr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %op = padda.modifier %sb_o, %mo")
    e("  %r3008 = mov.i32 3008")
    e("  %mvg = mov.modifier %r3008")
    e("  %vgp = padda.modifier %scr_base, %mvg")
    e("  %vgl = vlda.512.bf16x32 %vgp, 0")
    e("  %vgh = vldb.512.bf16x32 %vgp, 64")
    e("  %veg = concat(%vgl, %vgh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    for b in range(2):
        off = b * 128
        e(f"  %yl1_{b} = vlda.512.bf16x32 %yp1, {off}")
        e(f"  %yh1_{b} = vldb.512.bf16x32 %yp1, {off + 64}")
    for b, cval in enumerate([c00, c01]):
        e(f"  %yfl1_{b} = vconv.fp32.bf16 %yl1_{b}")
        e(f"  %yfh1_{b} = vconv.fp32.bf16 %yh1_{b}")
        e(f"  %yf1_{b} = concat(%yfl1_{b}, %yfh1_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %uf1_{b} = vsub.f32x64 %yf1_{b}, {cval}, %m60")
        e(f"  %ulo1_{b} = slice %uf1_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %uhi1_{b} = slice %uf1_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ubl1_{b} = vconv.bf16.fp32 %ulo1_{b}")
        e(f"  %ubh1_{b} = vconv.bf16.fp32 %uhi1_{b}")
        e(f"  vst.512.bf16x32 %ubl1_{b}, %up1, {b * 128}")
        e(f"  vst.512.bf16x32 %ubh1_{b}, %up1, {b * 128 + 64}")
    for sc, cval, ooff in [(0, c10, 0), (1, c11, 256)]:
        e(f"  %qlo_{sc} = slice {cval}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{sc} = slice {cval}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qcl_{sc} = vconv.bf16.fp32 %qlo_{sc}")
        e(f"  %qch_{sc} = vconv.bf16.fp32 %qhi_{sc}")
        e(f"  %qcv_{sc} = concat(%qcl_{sc}, %qch_{sc}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %qs_{sc} = mmul.bf16bf16.m8n8k1 %qcv_{sc}, %veg, %m60")
        e(f"  %qslo_{sc} = slice %qs_{sc}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qshi_{sc} = slice %qs_{sc}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qbl_{sc} = vconv.bf16.fp32 %qslo_{sc}")
        e(f"  %qbh_{sc} = vconv.bf16.fp32 %qshi_{sc}")
        e(f"  vst.512.bf16x32 %qbl_{sc}, %op, {ooff}")
        e(f"  vst.512.bf16x32 %qbh_{sc}, %op, {ooff + 64}")
    e("  return")
    e("}")
    e("")

    # Fused Row-5 QK@U (O += QK@U, 2-way sv=0,1 interleaved!) + scale*U -> BFP8 6-block push (drops 2 dummy zero pushes!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_qk_u_and_pack_udec_low("
        "%u_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%qk_base: reg<aie2p.ep>, %qk_off: reg<aie2p.er>, "
        "%scr_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %um = mov.modifier %u_off")
    e("  %qkm = mov.modifier %qk_off")
    e("  %om = mov.modifier %o_off")
    e("  %r2048 = mov.i32 2048")
    e("  %r2624 = mov.i32 2624")
    e("  %m2048 = mov.modifier %r2048")
    e("  %m2624 = mov.modifier %r2624")
    e("  %r256 = mov.i32 256")
    e("  %m256 = mov.modifier %r256")
    e("  %yp = padda.modifier %u_base, %um")
    e("  %qkp = padda.modifier %qk_base, %qkm")
    e("  %sb0 = copy %scr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %sb1 = copy %scr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %op = padda.modifier %sb0, %om")
    e("  %dstp = padda.modifier %sb1, %m2048")
    e("  %dp = padda.modifier %scr_base, %m2624")
    e("  %ctrl60 = mova.i32 60")
    e("  %ctrl_mma = mova.i32 780")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %o0l = vlda.512.bf16x32 %op, 0")
    e("  %o0h = vldb.512.bf16x32 %op, 64")
    e("  %o1l = vlda.512.bf16x32 %op, 256")
    e("  %o1h = vldb.512.bf16x32 %op, 320")
    e("  %o0fl = vconv.fp32.bf16 %o0l")
    e("  %o0fh = vconv.fp32.bf16 %o0h")
    e("  %o1fl = vconv.fp32.bf16 %o1l")
    e("  %o1fh = vconv.fp32.bf16 %o1h")
    e("  %c00_init = concat(%o0fl, %o0fh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %c01_init = concat(%o1fl, %o1fh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %qki = mov.load-fifo.pointer %qkp")
    e("  %qkposi = mova.fifo.position 0")
    e("  %qkf_p, %qkf_f, %qkf_pos = vlda.fill.512.empty %qki, %qkposi")
    e("  %pst0 = mov.store-fifo.pointer %dstp")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    qp, qf, qpos = "%qkf_p", "%qkf_f", "%qkf_pos"
    c00, c01 = "%c00_init", "%c01_init"
    for mb in range(3):
        yptr = ["%yp", "%yp1", "%yp2"][mb]
        qop = "vlda.pop.bfp16ebs8.buffered64" if mb == 0 else "vlda.pop.bfp16ebs8"
        e(f"  %qk{mb}, %qp_a{mb}, %qf_a{mb}, %qpos_a{mb} = {qop} {qp}, {qf}, {qpos}")
        if mb < 2:
            e(f"  %qkd{mb}, %qp_b{mb}, %qf_b{mb}, %qpos_b{mb} = vlda.pop.bfp16ebs8 %qp_a{mb}, %qf_a{mb}, %qpos_a{mb}")
            qp, qf, qpos = f"%qp_b{mb}", f"%qf_b{mb}", f"%qpos_b{mb}"
        e(f"  %dl_{mb} = vlda.512.bf16x32 %dp, {mb * 128}")
        e(f"  %dh_{mb} = vldb.512.bf16x32 %dp, {mb * 128 + 64}")
        e(f"  %dv_{mb} = concat(%dl_{mb}, %dh_{mb}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %ul_m{mb}_0 = vlda.512.bf16x32 {yptr}, 0")
        e(f"  %uh_m{mb}_0 = vldb.512.bf16x32 {yptr}, 64")
        e(f"  %ul_m{mb}_1 = vlda.512.bf16x32 {yptr}, 128")
        e(f"  %uh_m{mb}_1 = vldb.512.bf16x32 {yptr}, 192")
        for sv in range(2):
            tag = f"m{mb}_{sv}"
            e(f"  %rtl_{tag} = vshuffle %ul_{tag}, %uh_{tag}, %m52")
            e(f"  %rth_{tag} = vshuffle %ul_{tag}, %uh_{tag}, %m53")
            e(f"  %uv_{tag} = concat(%ul_{tag}, %uh_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %ud_m{mb}_0 = mmul.bf16bf16.m8n8k1 %uv_m{mb}_0, %dv_{mb}, %ctrl60")
        e(f"  %ud_m{mb}_1 = mmul.bf16bf16.m8n8k1 %uv_m{mb}_1, %dv_{mb}, %ctrl60")
        for sv in range(2):
            tag = f"m{mb}_{sv}"
            e(f"  %rfl_{tag} = vconv.fp32.bf16 %rtl_{tag}")
            e(f"  %rfh_{tag} = vconv.fp32.bf16 %rth_{tag}")
            e(f"  %rac_{tag} = concat(%rfl_{tag}, %rfh_{tag}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            e(f"  %rb_{tag} = vconv.bfp16ebs8.fp32 %rac_{tag}")
        e(f"  %nc00_{mb} = mma.bfp16ebs8.m8n8k8 {c00}, %qk{mb}, %rb_m{mb}_0, %ctrl_mma")
        e(f"  %nc01_{mb} = mma.bfp16ebs8.m8n8k8 {c01}, %qk{mb}, %rb_m{mb}_1, %ctrl_mma")
        c00, c01 = f"%nc00_{mb}", f"%nc01_{mb}"
        for sv in range(2):
            tag = f"m{mb}_{sv}"
            e(f"  %udl_{tag} = slice %ud_{tag}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %udh_{tag} = slice %ud_{tag}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bl_{tag} = vconv.bf16.fp32 %udl_{tag}")
            e(f"  %bh_{tag} = vconv.bf16.fp32 %udh_{tag}")
        for sv in range(2):
            tag = f"m{mb}_{sv}"
            e(f"  %tl_{tag} = vshuffle %bl_{tag}, %bh_{tag}, %m52")
            e(f"  %th_{tag} = vshuffle %bl_{tag}, %bh_{tag}, %m53")
        for sv in range(2):
            tag = f"m{mb}_{sv}"
            e(f"  %fl_{tag} = vconv.fp32.bf16 %tl_{tag}")
            e(f"  %fh_{tag} = vconv.fp32.bf16 %th_{tag}")
            e(f"  %ac_{tag} = concat(%fl_{tag}, %fh_{tag}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if fp is None:
                e(f"  %f_{tag}, %p_{tag}, %pos_{tag} = vst.push.bfp16ebs8.from.fp32.empty %ac_{tag}, {pp}, {posp}")
            else:
                e(f"  %f_{tag}, %p_{tag}, %pos_{tag} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac_{tag}, {pp}, {posp}")
            fp, pp, posp = f"%f_{tag}", f"%p_{tag}", f"%pos_{tag}"
        if mb < 2:
            e(f"  %yp{mb+1} = padda.modifier {yptr}, %m256")
    e(f"  %dff, %dpf, %dposf = vst.flush.512 {fp}, {pp}, {posp}")
    e(f"  %r0lo = slice {c00}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e(f"  %r0hi = slice {c00}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e(f"  %r1lo = slice {c01}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e(f"  %r1hi = slice {c01}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %b0l = vconv.bf16.fp32 %r0lo")
    e("  %b0h = vconv.bf16.fp32 %r0hi")
    e("  %b1l = vconv.bf16.fp32 %r1lo")
    e("  %b1h = vconv.bf16.fp32 %r1hi")
    e("  vst.512.bf16x32 %b0l, %op, 0")
    e("  vst.512.bf16x32 %b0h, %op, 64")
    e("  vst.512.bf16x32 %b1l, %op, 256")
    e("  vst.512.bf16x32 %b1h, %op, 320")
    e("  return")
    e("}")
    e("")

    # Dedicated low-IR 2-way interleaved 8-token Gated GroupRMSNorm for Row 5 Consumer!
    # Materializes 1.0f internally (0 live mbms x4 across calls -> eliminates 256 B caller spill!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_gated_gnorm_8tok_low("
        "%scr_base: reg<aie2p.ep>, %ho_base: reg<aie2p.ep>, %out_base: reg<aie2p.ep>, "
        "%out_off: reg<aie2p.er>, %von_off: reg<aie2p.er>, %eps: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %r2048 = mov.i32 2048")
    e("  %r5184 = mov.i32 5184")
    e("  %m2048 = mov.modifier %r2048")
    e("  %m5184 = mov.modifier %r5184")
    e("  %mo = mov.modifier %out_off")
    e("  %mvon = mov.modifier %von_off")
    e("  %sb0 = copy %scr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pp0 = padda.modifier %sb0, %m2048")
    e("  %vp = padda.modifier %scr_base, %mvon")
    e("  %gp0 = padda.modifier %ho_base, %m5184")
    e("  %op0 = padda.modifier %out_base, %mo")
    e("  %vl = vlda.512.bf16x32 %vp, 0")
    e("  %vh = vldb.512.bf16x32 %vp, 64")
    e("  %von_b = concat(%vl, %vh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %r1f = mov.i32 1065353216")
    e("  %v1f = vbcst.32 %r1f")
    e("  %a1f = vmov.vector512.to.accumulator512 %v1f")
    e("  %a2f = concat(%a1f, %a1f) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %ones_f = concat(%a2f, %a2f) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %ones = vconv.bfp16ebs8.fp32 %ones_f")
    e("  %veps = vbcst.32 %eps")
    e("  %aeps1 = vmov.vector512.to.accumulator512 %veps")
    e("  %aeps2 = concat(%aeps1, %aeps1) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %aeps4 = concat(%aeps2, %aeps2) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %m60 = mova.i32 60")
    e("  %ctrl = mova.i32 781")
    e("  %m256 = mova.modifier 256")
    e("  %one = mova.i32 1")
    e("  %cnt4 = mova.i32 4")
    e("  low.br ^gnloop(%pp0: reg<aie2p.ep>, %gp0: reg<aie2p.ep>, %op0: reg<aie2p.ep>, %cnt4: reg<aie2p.er>)")
    e("^gnloop(%pp: reg<aie2p.ep>, %gp: reg<aie2p.ep>, %op: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %o0l = vlda.512.bf16x32 %pp, 0")
    e("  %o0h = vldb.512.bf16x32 %pp, 64")
    e("  %g0l = vlda.512.bf16x32 %gp, 0")
    e("  %g0h = vldb.512.bf16x32 %gp, 64")
    e("  %o1l = vlda.512.bf16x32 %pp, 128")
    e("  %o1h = vldb.512.bf16x32 %pp, 192")
    e("  %g1l = vlda.512.bf16x32 %gp, 128")
    e("  %g1h = vldb.512.bf16x32 %gp, 192")
    e("  %of0 = concat(%o0l, %o0h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %sg0 = concat(%g0l, %g0h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %of1 = concat(%o1l, %o1h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %sg1 = concat(%g1l, %g1h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %gt0 = mmul.bf16bf16.m8n8k1 %of0, %sg0, %m60")
    e("  %gt1 = mmul.bf16bf16.m8n8k1 %of1, %sg1, %m60")
    e("  %gt0l = slice %gt0[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gt0h = slice %gt0[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gt1l = slice %gt1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gt1h = slice %gt1[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gb0l = vconv.bf16.fp32 %gt0l")
    e("  %gb0h = vconv.bf16.fp32 %gt0h")
    e("  %gb1l = vconv.bf16.fp32 %gt1l")
    e("  %gb1h = vconv.bf16.fp32 %gt1h")
    e("  %gb0 = concat(%gb0l, %gb0h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %gb1 = concat(%gb1l, %gb1h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    # Start sq0/sq1 AND pre-multiply gv0/gv1 = gb * von_b in parallel!
    e("  %sq0 = mmul.bf16bf16.m8n8k1 %gb0, %gb0, %m60")
    e("  %sq1 = mmul.bf16bf16.m8n8k1 %gb1, %gb1, %m60")
    e("  %gv0 = mmul.bf16bf16.m8n8k1 %gb0, %von_b, %m60")
    e("  %gv1 = mmul.bf16bf16.m8n8k1 %gb1, %von_b, %m60")
    e("  %sq0_b = vconv.bfp16ebs8.fp32 %sq0")
    e("  %sq1_b = vconv.bfp16ebs8.fp32 %sq1")
    e("  %rs0 = mmul.bfp16ebs8.m8n8k8 %ones, %sq0_b, %ctrl")
    e("  %rs1 = mmul.bfp16ebs8.m8n8k8 %ones, %sq1_b, %ctrl")
    e("  %gv0l = slice %gv0[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gv0h = slice %gv0[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gv1l = slice %gv1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gv1h = slice %gv1[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gvb0l = vconv.bf16.fp32 %gv0l")
    e("  %gvb0h = vconv.bf16.fp32 %gv0h")
    e("  %gvb1l = vconv.bf16.fp32 %gv1l")
    e("  %gvb1h = vconv.bf16.fp32 %gv1h")
    e("  %gvb0 = concat(%gvb0l, %gvb0h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %gvb1 = concat(%gvb1l, %gvb1h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %rs0_b = vconv.bfp16ebs8.fp32 %rs0")
    e("  %rs1_b = vconv.bfp16ebs8.fp32 %rs1")
    e("  %tot0 = mmul.bfp16ebs8.m8n8k8 %rs0_b, %ones, %ctrl")
    e("  %tot1 = mmul.bfp16ebs8.m8n8k8 %rs1_b, %ones, %ctrl")
    e("  %sfw0 = vadd.f32x64 %tot0, %aeps4, %m60")
    e("  %sfw1 = vadd.f32x64 %tot1, %aeps4, %m60")
    e("  %sfq0 = slice %sfw0[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %sfq1 = slice %sfw1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %vf0 = vmov.accumulator512.to.vector512 %sfq0")
    e("  %vf1 = vmov.accumulator512.to.vector512 %sfq1")
    e("  %gvar0 = vextract.32.imm %vf0, 0")
    e("  %gvar1 = vextract.32.imm %vf1, 0")
    e("  %grs0 = invsqrt.f32 %gvar0")
    e("  %grs1 = invsqrt.f32 %gvar1")
    e("  %bv0 = vbcst.32 %grs0")
    e("  %bv1 = vbcst.32 %grs1")
    e("  %ba0 = vmov.vector512.to.accumulator512 %bv0")
    e("  %ba1 = vmov.vector512.to.accumulator512 %bv1")
    e("  %ba0_2 = concat(%ba0, %ba0) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %ba1_2 = concat(%ba1, %ba1) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %bb0 = vconv.bf16.fp32 %ba0_2")
    e("  %bb1 = vconv.bf16.fp32 %ba1_2")
    e("  %vgrs0 = concat(%bb0, %bb0) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %vgrs1 = concat(%bb1, %bb1) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %gn0 = mmul.bf16bf16.m8n8k1 %gvb0, %vgrs0, %m60")
    e("  %gn1 = mmul.bf16bf16.m8n8k1 %gvb1, %vgrs1, %m60")
    e("  %gn0l = slice %gn0[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gn0h = slice %gn0[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gn1l = slice %gn1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %gn1h = slice %gn1[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %g0bl = vconv.bf16.fp32 %gn0l")
    e("  %g0bh = vconv.bf16.fp32 %gn0h")
    e("  %g1bl = vconv.bf16.fp32 %gn1l")
    e("  %g1bh = vconv.bf16.fp32 %gn1h")
    e("  vst.512.bf16x32 %g0bl, %op, 0")
    e("  vst.512.bf16x32 %g0bh, %op, 64")
    e("  vst.512.bf16x32 %g1bl, %op, 128")
    e("  vst.512.bf16x32 %g1bh, %op, 192")
    e("  %ppn = padda.modifier %pp, %m256")
    e("  %gpn = padda.modifier %gp, %m256")
    e("  %opn = padda.modifier %op, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^gncont, ^gndone : reg<aie2p.er>")
    e("^gncont:")
    e("  low.br ^gnloop(%ppn: reg<aie2p.ep>, %gpn: reg<aie2p.ep>, %opn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^gndone:")
    e("  return")
    e("}")
    e("")

    # Producer W = M_be @ K_T: pre-loads all 6 M_be BFP8 blocks ONCE before 8-tile loop, mmul on s=0, s+1 pipelined K_T!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @prod_mma_k24_w_low("
        "%m_base: reg<aie2p.ep>, %m_off: reg<aie2p.er>, "
        "%k_base: reg<aie2p.ep>, %k_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %mm = mov.modifier %m_off")
    e("  %km = mov.modifier %k_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %mp = padda.modifier %m_base, %mm")
    e("  %kp0 = padda.modifier %k_base, %km")
    e("  %dp0 = padda.modifier %dst_base, %dm")
    e("  %ctrl = mova.i32 780")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %m512 = mova.modifier 512")
    e("  %one = mova.i32 1")
    e("  %cnt8 = mova.i32 8")
    e("  %mpi = mov.load-fifo.pointer %mp")
    e("  %mposi = mova.fifo.position 0")
    e("  %mp_0, %mf_0, %mpos_0 = vlda.fill.512.empty %mpi, %mposi")
    e("  %a0_0, %mp_1, %mf_1, %mpos_1 = vlda.pop.bfp16ebs8.buffered64 %mp_0, %mf_0, %mpos_0")
    e("  %a1_0, %mp_2, %mf_2, %mpos_2 = vlda.pop.bfp16ebs8 %mp_1, %mf_1, %mpos_1")
    e("  %a0_1, %mp_3, %mf_3, %mpos_3 = vlda.pop.bfp16ebs8 %mp_2, %mf_2, %mpos_2")
    e("  %a1_1, %mp_4, %mf_4, %mpos_4 = vlda.pop.bfp16ebs8 %mp_3, %mf_3, %mpos_3")
    e("  %a0_2, %mp_5, %mf_5, %mpos_5 = vlda.pop.bfp16ebs8 %mp_4, %mf_4, %mpos_4")
    e("  %a1_2, %mp_6, %mf_6, %mpos_6 = vlda.pop.bfp16ebs8 %mp_5, %mf_5, %mpos_5")
    e("  low.br ^wloop(%kp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt8: reg<aie2p.er>)")
    e("^wloop(%kp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %kc = copy %kp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bpi = mov.load-fifo.pointer %kc")
    e("  %bposi = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
    e("  %b0_0, %bp_1, %bf_1, %bpos_1 = vldb.pop.bfp16ebs8.buffered64 %bp_0, %bf_0, %bpos_0")
    e("  %b1_0, %bp_2, %bf_2, %bpos_2 = vldb.pop.bfp16ebs8 %bp_1, %bf_1, %bpos_1")
    e("  %b0_1, %bp_3, %bf_3, %bpos_3 = vldb.pop.bfp16ebs8 %bp_2, %bf_2, %bpos_2")
    e("  %b1_1, %bp_4, %bf_4, %bpos_4 = vldb.pop.bfp16ebs8 %bp_3, %bf_3, %bpos_3")
    e("  %c00_0 = mmul.bfp16ebs8.m8n8k8 %a0_0, %b0_0, %ctrl")
    e("  %c01_0 = mmul.bfp16ebs8.m8n8k8 %a0_0, %b1_0, %ctrl")
    e("  %c10_0 = mmul.bfp16ebs8.m8n8k8 %a1_0, %b0_0, %ctrl")
    e("  %c11_0 = mmul.bfp16ebs8.m8n8k8 %a1_0, %b1_0, %ctrl")
    e("  %b0_2, %bp_5, %bf_5, %bpos_5 = vldb.pop.bfp16ebs8 %bp_4, %bf_4, %bpos_4")
    e("  %b1_2, %bp_6, %bf_6, %bpos_6 = vldb.pop.bfp16ebs8 %bp_5, %bf_5, %bpos_5")
    e("  %c00_1 = mma.bfp16ebs8.m8n8k8 %c00_0, %a0_1, %b0_1, %ctrl")
    e("  %c01_1 = mma.bfp16ebs8.m8n8k8 %c01_0, %a0_1, %b1_1, %ctrl")
    e("  %c10_1 = mma.bfp16ebs8.m8n8k8 %c10_0, %a1_1, %b0_1, %ctrl")
    e("  %c11_1 = mma.bfp16ebs8.m8n8k8 %c11_0, %a1_1, %b1_1, %ctrl")
    e("  %c00_2 = mma.bfp16ebs8.m8n8k8 %c00_1, %a0_2, %b0_2, %ctrl")
    e("  %c01_2 = mma.bfp16ebs8.m8n8k8 %c01_1, %a0_2, %b1_2, %ctrl")
    e("  %c10_2 = mma.bfp16ebs8.m8n8k8 %c10_1, %a1_2, %b0_2, %ctrl")
    e("  %c11_2 = mma.bfp16ebs8.m8n8k8 %c11_1, %a1_2, %b1_2, %ctrl")
    for nm, val, boff in [("00", "%c00_2", 0), ("10", "%c10_2", 128), ("01", "%c01_2", 256), ("11", "%c11_2", 384)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  vst.512.bf16x32 %blo_{nm}, %dp, {boff}")
        e(f"  vst.512.bf16x32 %bhi_{nm}, %dp, {boff + 64}")
    e("  %kpn = padda.modifier %kp, %m576")
    e("  %dpn = padda.modifier %dp, %m512")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^wcont, ^wdone : reg<aie2p.er>")
    e("^wcont:")
    e("  low.br ^wloop(%kpn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^wdone:")
    e("  return")
    e("}")
    e("")

    # Producer Y = M_b @ V_T DIRECTLY into %ho_buf+7808+4608 (ZERO work_buf/yu_blks/copy_512b_n bounce!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @prod_mma_k24_y_direct_low("
        "%mb_base: reg<aie2p.ep>, %mb_off: reg<aie2p.er>, "
        "%vt_base: reg<aie2p.ep>, %vt_off: reg<aie2p.er>, "
        "%ho_base: reg<aie2p.ep>, %ho_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %mm = mov.modifier %mb_off")
    e("  %vm = mov.modifier %vt_off")
    e("  %hm = mov.modifier %ho_off")
    e("  %mp0 = padda.modifier %mb_base, %mm")
    e("  %vp0 = padda.modifier %vt_base, %vm")
    e("  %dp0 = padda.modifier %ho_base, %hm")
    e("  %ctrl = mova.i32 780")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %r768 = mov.i32 768")
    e("  %m768 = mov.modifier %r768")
    e("  %m512 = mova.modifier 512")
    e("  %one = mova.i32 1")
    e("  %cnt4 = mova.i32 4")
    e("  %vp_save = copy %vp0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %dp_save = copy %dp0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mp1_src = copy %mp0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mp1 = padda.modifier %mp1_src, %m576")
    # Pass 0: M_b pair 0 (mb=0, mb=1)
    e("  %mpi0 = mov.load-fifo.pointer %mp0")
    e("  %mposi0 = mova.fifo.position 0")
    e("  %p0_0, %f0_0, %pos0_0 = vlda.fill.512.empty %mpi0, %mposi0")
    e("  %a0_0, %p0_1, %f0_1, %pos0_1 = vlda.pop.bfp16ebs8.buffered64 %p0_0, %f0_0, %pos0_0")
    e("  %a1_0, %p0_2, %f0_2, %pos0_2 = vlda.pop.bfp16ebs8 %p0_1, %f0_1, %pos0_1")
    e("  %a0_1, %p0_3, %f0_3, %pos0_3 = vlda.pop.bfp16ebs8 %p0_2, %f0_2, %pos0_2")
    e("  %a1_1, %p0_4, %f0_4, %pos0_4 = vlda.pop.bfp16ebs8 %p0_3, %f0_3, %pos0_3")
    e("  %a0_2, %p0_5, %f0_5, %pos0_5 = vlda.pop.bfp16ebs8 %p0_4, %f0_4, %pos0_4")
    e("  %a1_2, %p0_6, %f0_6, %pos0_6 = vlda.pop.bfp16ebs8 %p0_5, %f0_5, %pos0_5")
    e("  low.br ^y0loop(%vp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt4: reg<aie2p.er>)")
    e("^y0loop(%vp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %vc = copy %vp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bpi = mov.load-fifo.pointer %vc")
    e("  %bposi = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
    e("  %b0_0, %bp_1, %bf_1, %bpos_1 = vldb.pop.bfp16ebs8.buffered64 %bp_0, %bf_0, %bpos_0")
    e("  %b1_0, %bp_2, %bf_2, %bpos_2 = vldb.pop.bfp16ebs8 %bp_1, %bf_1, %bpos_1")
    e("  %b0_1, %bp_3, %bf_3, %bpos_3 = vldb.pop.bfp16ebs8 %bp_2, %bf_2, %bpos_2")
    e("  %b1_1, %bp_4, %bf_4, %bpos_4 = vldb.pop.bfp16ebs8 %bp_3, %bf_3, %bpos_3")
    e("  %c00_0 = mmul.bfp16ebs8.m8n8k8 %a0_0, %b0_0, %ctrl")
    e("  %c01_0 = mmul.bfp16ebs8.m8n8k8 %a0_0, %b1_0, %ctrl")
    e("  %c10_0 = mmul.bfp16ebs8.m8n8k8 %a1_0, %b0_0, %ctrl")
    e("  %c11_0 = mmul.bfp16ebs8.m8n8k8 %a1_0, %b1_0, %ctrl")
    e("  %b0_2, %bp_5, %bf_5, %bpos_5 = vldb.pop.bfp16ebs8 %bp_4, %bf_4, %bpos_4")
    e("  %b1_2, %bp_6, %bf_6, %bpos_6 = vldb.pop.bfp16ebs8 %bp_5, %bf_5, %bpos_5")
    e("  %c00_1 = mma.bfp16ebs8.m8n8k8 %c00_0, %a0_1, %b0_1, %ctrl")
    e("  %c01_1 = mma.bfp16ebs8.m8n8k8 %c01_0, %a0_1, %b1_1, %ctrl")
    e("  %c10_1 = mma.bfp16ebs8.m8n8k8 %c10_0, %a1_1, %b0_1, %ctrl")
    e("  %c11_1 = mma.bfp16ebs8.m8n8k8 %c11_0, %a1_1, %b1_1, %ctrl")
    e("  %c00_2 = mma.bfp16ebs8.m8n8k8 %c00_1, %a0_2, %b0_2, %ctrl")
    e("  %c01_2 = mma.bfp16ebs8.m8n8k8 %c01_1, %a0_2, %b1_2, %ctrl")
    e("  %c10_2 = mma.bfp16ebs8.m8n8k8 %c10_1, %a1_2, %b0_2, %ctrl")
    e("  %c11_2 = mma.bfp16ebs8.m8n8k8 %c11_1, %a1_2, %b1_2, %ctrl")
    for nm, val, boff in [("00", "%c00_2", 0), ("01", "%c01_2", 128), ("10", "%c10_2", 256), ("11", "%c11_2", 384)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  vst.512.bf16x32 %blo_{nm}, %dp, {boff}")
        e(f"  vst.512.bf16x32 %bhi_{nm}, %dp, {boff + 64}")
    e("  %vpn = padda.modifier %vp, %m576")
    e("  %dpn = padda.modifier %dp, %m768")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^y0cont, ^y0done : reg<aie2p.er>")
    e("^y0cont:")
    e("  low.br ^y0loop(%vpn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^y0done:")
    # Pass 1: M_b pair 1 (mb=2 only: pops e0, skip, e1, skip, e2 -> ONLY 2 MMAs/step!)
    e("  %mpi1 = mov.load-fifo.pointer %mp1")
    e("  %mposi1 = mova.fifo.position 0")
    e("  %p1_0, %f1_0, %pos1_0 = vlda.fill.512.empty %mpi1, %mposi1")
    e("  %e0_0, %p1_1, %f1_1, %pos1_1 = vlda.pop.bfp16ebs8.buffered64 %p1_0, %f1_0, %pos1_0")
    e("  %ed0,  %p1_2, %f1_2, %pos1_2 = vlda.pop.bfp16ebs8 %p1_1, %f1_1, %pos1_1")
    e("  %e0_1, %p1_3, %f1_3, %pos1_3 = vlda.pop.bfp16ebs8 %p1_2, %f1_2, %pos1_2")
    e("  %ed1,  %p1_4, %f1_4, %pos1_4 = vlda.pop.bfp16ebs8 %p1_3, %f1_3, %pos1_3")
    e("  %e0_2, %p1_5, %f1_5, %pos1_5 = vlda.pop.bfp16ebs8 %p1_4, %f1_4, %pos1_4")
    e("  %dp1_0 = padda.modifier %dp_save, %m512")
    e("  %cnt4_1 = mova.i32 4")
    e("  low.br ^y1loop(%vp_save: reg<aie2p.ep>, %dp1_0: reg<aie2p.ep>, %cnt4_1: reg<aie2p.er>)")
    e("^y1loop(%vp1: reg<aie2p.ep>, %dp1: reg<aie2p.ep>, %rem1: reg<aie2p.er>):")
    e("  %vc1 = copy %vp1 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bpi1 = mov.load-fifo.pointer %vc1")
    e("  %bposi1 = mova.fifo.position 0")
    e("  %qb_0, %qf_0, %qpos_0 = vldb.fill.512.empty %bpi1, %bposi1")
    e("  %qb0_0, %qb_1, %qf_1, %qpos_1 = vldb.pop.bfp16ebs8.buffered64 %qb_0, %qf_0, %qpos_0")
    e("  %qb1_0, %qb_2, %qf_2, %qpos_2 = vldb.pop.bfp16ebs8 %qb_1, %qf_1, %qpos_1")
    e("  %qb0_1, %qb_3, %qf_3, %qpos_3 = vldb.pop.bfp16ebs8 %qb_2, %qf_2, %qpos_2")
    e("  %qb1_1, %qb_4, %qf_4, %qpos_4 = vldb.pop.bfp16ebs8 %qb_3, %qf_3, %qpos_3")
    e("  %d00_0 = mmul.bfp16ebs8.m8n8k8 %e0_0, %qb0_0, %ctrl")
    e("  %d01_0 = mmul.bfp16ebs8.m8n8k8 %e0_0, %qb1_0, %ctrl")
    e("  %qb0_2, %qb_5, %qf_5, %qpos_5 = vldb.pop.bfp16ebs8 %qb_4, %qf_4, %qpos_4")
    e("  %qb1_2, %qb_6, %qf_6, %qpos_6 = vldb.pop.bfp16ebs8 %qb_5, %qf_5, %qpos_5")
    e("  %d00_1 = mma.bfp16ebs8.m8n8k8 %d00_0, %e0_1, %qb0_1, %ctrl")
    e("  %d01_1 = mma.bfp16ebs8.m8n8k8 %d01_0, %e0_1, %qb1_1, %ctrl")
    e("  %d00_2 = mma.bfp16ebs8.m8n8k8 %d00_1, %e0_2, %qb0_2, %ctrl")
    e("  %d01_2 = mma.bfp16ebs8.m8n8k8 %d01_1, %e0_2, %qb1_2, %ctrl")
    for nm, val, boff in [("y00", "%d00_2", 0), ("y01", "%d01_2", 128)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  vst.512.bf16x32 %blo_{nm}, %dp1, {boff}")
        e(f"  vst.512.bf16x32 %bhi_{nm}, %dp1, {boff + 64}")
    e("  %vp1n = padda.modifier %vp1, %m576")
    e("  %dp1n = padda.modifier %dp1, %m768")
    e("  %rem1n = sub %rem1, %one")
    e("  low.cond_br %rem1n, ^y1cont, ^y1done : reg<aie2p.er>")
    e("^y1cont:")
    e("  low.br ^y1loop(%vp1n: reg<aie2p.ep>, %dp1n: reg<aie2p.ep>, %rem1n: reg<aie2p.er>)")
    e("^y1done:")
    e("  return")
    e("}")
    e("")

    # Zero-spill Row-5 in-place BFP16EBS8 state update: takes scalar exp_end (4 B) instead of
    # 256 B diag_f accumulator, computing diag_b once from scr+3136 (id_blk) before ^ploop!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_s_decay_mma_k24_bfp8("
        "%scr_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%k_base: reg<aie2p.ep>, %k_off: reg<aie2p.er>, "
        "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
        "%exp_end: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %um = mov.modifier %u_off")
    e("  %km = mov.modifier %k_off")
    e("  %sm = mov.modifier %s_off")
    e("  %r3136 = mov.i32 3136")
    e("  %mi = mov.modifier %r3136")
    e("  %sb_u = copy %scr_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %u_orig = padda.modifier %sb_u, %um")
    e("  %idp = padda.modifier %scr_base, %mi")
    e("  %kp0 = padda.modifier %k_base, %km")
    e("  %sp0 = padda.modifier %s_base, %sm")
    e("  %veev = vbcst.32 %exp_end")
    e("  %veea = vmov.vector512.to.accumulator512 %veev")
    e("  %veea2 = concat(%veea, %veea) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %veeb2 = vconv.bf16.fp32 %veea2")
    e("  %veeb4 = concat(%veeb2, %veeb2) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %idl = vlda.512.bf16x32 %idp, 0")
    e("  %idh = vldb.512.bf16x32 %idp, 64")
    e("  %idv = concat(%idl, %idh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %m60 = mova.i32 60")
    e("  %diag_f = mmul.bf16bf16.m8n8k1 %idv, %veeb4, %m60")
    e("  %diag_b = vconv.bfp16ebs8.fp32 %diag_f")
    e("  %ctrl_mul = mova.i32 781")
    e("  %ctrl_mma = mova.i32 780")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %one = mova.i32 1")
    e("  %cnt4 = mova.i32 4")
    e("  %upi = mov.load-fifo.pointer %u_orig")
    e("  %uposi = mova.fifo.position 0")
    e("  %up_0, %uf_0, %upos_0 = vlda.fill.512.empty %upi, %uposi")
    e("  %ua0_0, %up_1, %uf_1, %upos_1 = vlda.pop.bfp16ebs8.buffered64 %up_0, %uf_0, %upos_0")
    e("  %ua1_0, %up_2, %uf_2, %upos_2 = vlda.pop.bfp16ebs8 %up_1, %uf_1, %upos_1")
    e("  %ua0_1, %up_3, %uf_3, %upos_3 = vlda.pop.bfp16ebs8 %up_2, %uf_2, %upos_2")
    e("  %ua1_1, %up_4, %uf_4, %upos_4 = vlda.pop.bfp16ebs8 %up_3, %uf_3, %upos_3")
    e("  %ua0_2, %up_5, %uf_5, %upos_5 = vlda.pop.bfp16ebs8 %up_4, %uf_4, %upos_4")
    e("  %ua1_2, %up_6, %uf_6, %upos_6 = vlda.pop.bfp16ebs8 %up_5, %uf_5, %upos_5")
    e("  low.br ^ploop(%kp0: reg<aie2p.ep>, %sp0: reg<aie2p.ep>, %cnt4: reg<aie2p.er>)")
    e("^ploop(%kp: reg<aie2p.ep>, %sp: reg<aie2p.ep>, %prem: reg<aie2p.er>):")
    e("  %sp_rd = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %spi = mov.load-fifo.pointer %sp_rd")
    e("  %sposi = mova.fifo.position 0")
    e("  %sp_f, %sf_f, %spos_f = vlda.fill.512.empty %spi, %sposi")
    e("  %s00, %sp_1, %sf_1, %spos_1 = vlda.pop.bfp16ebs8.buffered64 %sp_f, %sf_f, %spos_f")
    e("  %s10, %sp_2, %sf_2, %spos_2 = vlda.pop.bfp16ebs8 %sp_1, %sf_1, %spos_1")
    e("  %s01, %sp_3, %sf_3, %spos_3 = vlda.pop.bfp16ebs8 %sp_2, %sf_2, %spos_2")
    e("  %s11, %sp_4, %sf_4, %spos_4 = vlda.pop.bfp16ebs8 %sp_3, %sf_3, %spos_3")
    e("  %c00_i = mmul.bfp16ebs8.m8n8k8 %s00, %diag_b, %ctrl_mul")
    e("  %c10_i = mmul.bfp16ebs8.m8n8k8 %s10, %diag_b, %ctrl_mul")
    e("  %c01_i = mmul.bfp16ebs8.m8n8k8 %s01, %diag_b, %ctrl_mul")
    e("  %c11_i = mmul.bfp16ebs8.m8n8k8 %s11, %diag_b, %ctrl_mul")
    e("  %kc0 = copy %kp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bpi0 = mov.load-fifo.pointer %kc0")
    e("  %bposi0 = mova.fifo.position 0")
    e("  %bp0_0, %bf0_0, %bpos0_0 = vldb.fill.512.empty %bpi0, %bposi0")
    e("  %eb0_0, %ebp0_0, %ebf0_0, %ebpos0_0 = vldb.pop.bfp16ebs8.buffered64 %bp0_0, %bf0_0, %bpos0_0")
    e("  %eb1_0, %ebp1_0, %ebf1_0, %ebpos1_0 = vldb.pop.bfp16ebs8 %ebp0_0, %ebf0_0, %ebpos0_0")
    e("  %eb0_1, %ebp0_1, %ebf0_1, %ebpos0_1 = vldb.pop.bfp16ebs8 %ebp1_0, %ebf1_0, %ebpos1_0")
    e("  %eb1_1, %ebp1_1, %ebf1_1, %ebpos1_1 = vldb.pop.bfp16ebs8 %ebp0_1, %ebf0_1, %ebpos0_1")
    e("  %ec00_0 = mma.bfp16ebs8.m8n8k8 %c00_i, %ua0_0, %eb0_0, %ctrl_mma")
    e("  %ec01_0 = mma.bfp16ebs8.m8n8k8 %c01_i, %ua0_0, %eb1_0, %ctrl_mma")
    e("  %ec10_0 = mma.bfp16ebs8.m8n8k8 %c10_i, %ua1_0, %eb0_0, %ctrl_mma")
    e("  %ec11_0 = mma.bfp16ebs8.m8n8k8 %c11_i, %ua1_0, %eb1_0, %ctrl_mma")
    e("  %eb0_2, %ebp0_2, %ebf0_2, %ebpos0_2 = vldb.pop.bfp16ebs8 %ebp1_1, %ebf1_1, %ebpos1_1")
    e("  %eb1_2, %ebp1_2, %ebf1_2, %ebpos1_2 = vldb.pop.bfp16ebs8 %ebp0_2, %ebf0_2, %ebpos0_2")
    e("  %ec00_1 = mma.bfp16ebs8.m8n8k8 %ec00_0, %ua0_1, %eb0_1, %ctrl_mma")
    e("  %ec01_1 = mma.bfp16ebs8.m8n8k8 %ec01_0, %ua0_1, %eb1_1, %ctrl_mma")
    e("  %ec10_1 = mma.bfp16ebs8.m8n8k8 %ec10_0, %ua1_1, %eb0_1, %ctrl_mma")
    e("  %ec11_1 = mma.bfp16ebs8.m8n8k8 %ec11_0, %ua1_1, %eb1_1, %ctrl_mma")
    e("  %ec00_2 = mma.bfp16ebs8.m8n8k8 %ec00_1, %ua0_2, %eb0_2, %ctrl_mma")
    e("  %ec01_2 = mma.bfp16ebs8.m8n8k8 %ec01_1, %ua0_2, %eb1_2, %ctrl_mma")
    e("  %ec10_2 = mma.bfp16ebs8.m8n8k8 %ec10_1, %ua1_2, %eb0_2, %ctrl_mma")
    e("  %ec11_2 = mma.bfp16ebs8.m8n8k8 %ec11_1, %ua1_2, %eb1_2, %ctrl_mma")
    e("  %t00, %sp_5, %sf_5, %spos_5 = vlda.pop.bfp16ebs8 %sp_4, %sf_4, %spos_4")
    e("  %t10, %sp_6, %sf_6, %spos_6 = vlda.pop.bfp16ebs8 %sp_5, %sf_5, %spos_5")
    e("  %t01, %sp_7, %sf_7, %spos_7 = vlda.pop.bfp16ebs8 %sp_6, %sf_6, %spos_6")
    e("  %t11, %sp_8, %sf_8, %spos_8 = vlda.pop.bfp16ebs8 %sp_7, %sf_7, %spos_7")
    e("  %kp1 = padda.modifier %kp, %m576")
    e("  %kc1 = copy %kp1 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bpi1 = mov.load-fifo.pointer %kc1")
    e("  %bposi1 = mova.fifo.position 0")
    e("  %bp1_0, %bf1_0, %bpos1_0 = vldb.fill.512.empty %bpi1, %bposi1")
    e("  %sp_wr = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pst0 = mov.store-fifo.pointer %sp_wr")
    e("  %pos0 = mova.fifo.store.position 0")
    e("  %wf0, %wp0, %wpos0 = vst.push.bfp16ebs8.from.fp32.empty %ec00_2, %pst0, %pos0")
    e("  %wf1, %wp1, %wpos1 = vst.push.bfp16ebs8.from.fp32 %wf0, %ec10_2, %wp0, %wpos0")
    e("  %wf2, %wp2, %wpos2 = vst.push.bfp16ebs8.from.fp32 %wf1, %ec01_2, %wp1, %wpos1")
    e("  %wf3, %wp3, %wpos3 = vst.push.bfp16ebs8.from.fp32 %wf2, %ec11_2, %wp2, %wpos2")
    e("  %d00_i = mmul.bfp16ebs8.m8n8k8 %t00, %diag_b, %ctrl_mul")
    e("  %d10_i = mmul.bfp16ebs8.m8n8k8 %t10, %diag_b, %ctrl_mul")
    e("  %d01_i = mmul.bfp16ebs8.m8n8k8 %t01, %diag_b, %ctrl_mul")
    e("  %d11_i = mmul.bfp16ebs8.m8n8k8 %t11, %diag_b, %ctrl_mul")
    e("  %ob0_0, %obp0_0, %obf0_0, %obpos0_0 = vldb.pop.bfp16ebs8.buffered64 %bp1_0, %bf1_0, %bpos1_0")
    e("  %ob1_0, %obp1_0, %obf1_0, %obpos1_0 = vldb.pop.bfp16ebs8 %obp0_0, %obf0_0, %obpos0_0")
    e("  %ob0_1, %obp0_1, %obf0_1, %obpos0_1 = vldb.pop.bfp16ebs8 %obp1_0, %obf1_0, %obpos1_0")
    e("  %ob1_1, %obp1_1, %obf1_1, %obpos1_1 = vldb.pop.bfp16ebs8 %obp0_1, %obf0_1, %obpos0_1")
    e("  %oc00_0 = mma.bfp16ebs8.m8n8k8 %d00_i, %ua0_0, %ob0_0, %ctrl_mma")
    e("  %oc01_0 = mma.bfp16ebs8.m8n8k8 %d01_i, %ua0_0, %ob1_0, %ctrl_mma")
    e("  %oc10_0 = mma.bfp16ebs8.m8n8k8 %d10_i, %ua1_0, %ob0_0, %ctrl_mma")
    e("  %oc11_0 = mma.bfp16ebs8.m8n8k8 %d11_i, %ua1_0, %ob1_0, %ctrl_mma")
    e("  %ob0_2, %obp0_2, %obf0_2, %obpos0_2 = vldb.pop.bfp16ebs8 %obp1_1, %obf1_1, %obpos1_1")
    e("  %ob1_2, %obp1_2, %obf1_2, %obpos1_2 = vldb.pop.bfp16ebs8 %obp0_2, %obf0_2, %obpos0_2")
    e("  %oc00_1 = mma.bfp16ebs8.m8n8k8 %oc00_0, %ua0_1, %ob0_1, %ctrl_mma")
    e("  %oc01_1 = mma.bfp16ebs8.m8n8k8 %oc01_0, %ua0_1, %ob1_1, %ctrl_mma")
    e("  %oc10_1 = mma.bfp16ebs8.m8n8k8 %oc10_0, %ua1_1, %ob0_1, %ctrl_mma")
    e("  %oc11_1 = mma.bfp16ebs8.m8n8k8 %oc11_0, %ua1_1, %ob1_1, %ctrl_mma")
    e("  %oc00_2 = mma.bfp16ebs8.m8n8k8 %oc00_1, %ua0_2, %ob0_2, %ctrl_mma")
    e("  %oc01_2 = mma.bfp16ebs8.m8n8k8 %oc01_1, %ua0_2, %ob1_2, %ctrl_mma")
    e("  %oc10_2 = mma.bfp16ebs8.m8n8k8 %oc10_1, %ua1_2, %ob0_2, %ctrl_mma")
    e("  %oc11_2 = mma.bfp16ebs8.m8n8k8 %oc11_1, %ua1_2, %ob1_2, %ctrl_mma")
    e("  %wf4, %wp4, %wpos4 = vst.push.bfp16ebs8.from.fp32 %wf3, %oc00_2, %wp3, %wpos3")
    e("  %wf5, %wp5, %wpos5 = vst.push.bfp16ebs8.from.fp32 %wf4, %oc10_2, %wp4, %wpos4")
    e("  %wf6, %wp6, %wpos6 = vst.push.bfp16ebs8.from.fp32 %wf5, %oc01_2, %wp5, %wpos5")
    e("  %wf7, %wp7, %wpos7 = vst.push.bfp16ebs8.from.fp32 %wf6, %oc11_2, %wp6, %wpos6")
    e("  %wff, %wpf, %wposf = vst.flush.512 %wf7, %wp7, %wpos7")
    e("  %kpn = padda.modifier %kp1, %m576")
    e("  %spn = padda.modifier %sp, %m576")
    e("  %premn = sub %prem, %one")
    e("  low.cond_br %premn, ^pcont, ^pdone : reg<aie2p.er>")
    e("^pcont:")
    e("  low.br ^ploop(%kpn: reg<aie2p.ep>, %spn: reg<aie2p.ep>, %premn: reg<aie2p.er>)")
    e("^pdone:")
    e("  return")
    e("}")
    e("")

    # Row-5 unpack_s_bfp8_pkt with explicit dst_off; loads I_8x8 directly from scr+3136 (zero mbms x4 live across calls!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_unpack_s_bfp8_pkt("
        "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %scr_base: reg<aie2p.ep>) asm {"
    )
    e("  set.rounding 12")
    e("  %sm = mov.modifier %s_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %r3136 = mov.i32 3136")
    e("  %mi = mov.modifier %r3136")
    e("  %sp0 = padda.modifier %s_base, %sm")
    e("  %dp0 = padda.modifier %dst_base, %dm")
    e("  %ip = padda.modifier %scr_base, %mi")
    e("  %idl = vlda.512.bf16x32 %ip, 0")
    e("  %idh = vldb.512.bf16x32 %ip, 64")
    e("  %idfl = vconv.fp32.bf16 %idl")
    e("  %idfh = vconv.fp32.bf16 %idh")
    e("  %id_f = concat(%idfl, %idfh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %id_b = vconv.bfp16ebs8.fp32 %id_f")
    e("  %ctrl = mova.i32 781")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %m128 = mova.modifier 128")
    e("  %r1024 = mov.i32 1024")
    e("  %m1024 = mov.modifier %r1024")
    e("  %one = mova.i32 1")
    e("  %cnt2 = mova.i32 2")
    e("  low.br ^uloop(%sp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt2: reg<aie2p.er>)")
    e("^uloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %spc = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %spi = mov.load-fifo.pointer %spc")
    e("  %sposi = mova.fifo.position 0")
    e("  %pf, %ff, %posf = vlda.fill.512.empty %spi, %sposi")
    cp, cf, cpos = "%pf", "%ff", "%posf"
    e("  %dpc = copy %dp : reg<aie2p.ep> -> reg<aie2p.ep>")
    cur_dp = "%dpc"
    for b in range(8):
        op = "vlda.pop.bfp16ebs8.buffered64" if (b == 0) else "vlda.pop.bfp16ebs8"
        e(f"  %sb_{b}, %p_{b}, %f_{b}, %pos_{b} = {op} {cp}, {cf}, {cpos}")
        cp, cf, cpos = f"%p_{b}", f"%f_{b}", f"%pos_{b}"
        e(f"  %acc_{b} = mmul.bfp16ebs8.m8n8k8 %sb_{b}, %id_b, %ctrl")
        e(f"  %lo_{b} = slice %acc_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %hi_{b} = slice %acc_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{b} = vconv.bf16.fp32 %lo_{b}")
        e(f"  %bhi_{b} = vconv.bf16.fp32 %hi_{b}")
        e(f"  vst.512.bf16x32 %blo_{b}, {cur_dp}, 0")
        e(f"  vst.512.bf16x32 %bhi_{b}, {cur_dp}, 64")
        if b < 7:
            e(f"  %dp_{b+1} = padda.modifier {cur_dp}, %m128")
            cur_dp = f"%dp_{b+1}"
    e("  %spn = padda.modifier %sp, %m576")
    e("  %dpn = padda.modifier %dp, %m1024")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ucont, ^udone : reg<aie2p.er>")
    e("^ucont:")
    e("  low.br ^uloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^udone:")
    e("  return")
    e("}")
    e("")

    # In-register 8x8 lower-triangular inverse: M_d = (I - L)(I + L^2)(I + L^4) with ZERO intermediate SRAM!
    def _emit_bf16_to_bfp8_t(tag, vl, vh, transpose):
        if transpose:
            e(f"  %t_{tag}l = vshuffle {vl}, {vh}, %m52")
            e(f"  %t_{tag}h = vshuffle {vl}, {vh}, %m53")
            vl, vh = f"%t_{tag}l", f"%t_{tag}h"
        e(f"  %f_{tag}l = vconv.fp32.bf16 {vl}")
        e(f"  %f_{tag}h = vconv.fp32.bf16 {vh}")
        e(f"  %a_{tag} = concat(%f_{tag}l, %f_{tag}h) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %b_{tag} = vconv.bfp16ebs8.fp32 %a_{tag}")

    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @inv_diag_8x8_low("
        "%base: reg<aie2p.ep>, %l_off: reg<aie2p.er>, %m_off: reg<aie2p.er>, "
        "%id_f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %lm = mov.modifier %l_off")
    e("  %mm = mov.modifier %m_off")
    e("  %bl = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bm = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %lp = padda.modifier %bl, %lm")
    e("  %mp = padda.modifier %bm, %mm")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %m60 = mova.i32 60")
    e("  %ctrl = mova.i32 781")
    e("  %ll = vlda.512.bf16x32 %lp, 0")
    e("  %lh = vldb.512.bf16x32 %lp, 64")
    e("  %f_lal = vconv.fp32.bf16 %ll")
    e("  %f_lah = vconv.fp32.bf16 %lh")
    e("  %a_la = concat(%f_lal, %f_lah) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %b_la = vconv.bfp16ebs8.fp32 %a_la")
    _emit_bf16_to_bfp8_t("lb", "%ll", "%lh", True)
    e("  %l2_f = mmul.bfp16ebs8.m8n8k8 %b_la, %b_lb, %ctrl")
    e("  %t2_f = vsub.f32x64 %id_f, %a_la, %m60")
    e("  %b_t2 = vconv.bfp16ebs8.fp32 %t2_f")
    e("  %t3_f = vadd.f32x64 %id_f, %l2_f, %m60")
    e("  %t3lo = slice %t3_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t3hi = slice %t3_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t3bl = vconv.bf16.fp32 %t3lo")
    e("  %t3bh = vconv.bf16.fp32 %t3hi")
    _emit_bf16_to_bfp8_t("t3", "%t3bl", "%t3bh", True)
    e("  %t0_f = mmul.bfp16ebs8.m8n8k8 %b_t2, %b_t3, %ctrl")
    e("  %b_t0 = vconv.bfp16ebs8.fp32 %t0_f")
    e("  %b_l2a = vconv.bfp16ebs8.fp32 %l2_f")
    e("  %l2lo = slice %l2_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %l2hi = slice %l2_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %l2bl = vconv.bf16.fp32 %l2lo")
    e("  %l2bh = vconv.bf16.fp32 %l2hi")
    _emit_bf16_to_bfp8_t("l2b", "%l2bl", "%l2bh", True)
    e("  %l4_f = mmul.bfp16ebs8.m8n8k8 %b_l2a, %b_l2b, %ctrl")
    e("  %t4_f = vadd.f32x64 %id_f, %l4_f, %m60")
    e("  %t4lo = slice %t4_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t4hi = slice %t4_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t4bl = vconv.bf16.fp32 %t4lo")
    e("  %t4bh = vconv.bf16.fp32 %t4hi")
    _emit_bf16_to_bfp8_t("t4", "%t4bl", "%t4bh", True)
    e("  %md_f = mmul.bfp16ebs8.m8n8k8 %b_t0, %b_t4, %ctrl")
    e("  %mdlo = slice %md_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %mdhi = slice %md_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %mdbl = vconv.bf16.fp32 %mdlo")
    e("  %mdbh = vconv.bf16.fp32 %mdhi")
    e("  vst.512.bf16x32 %mdbl, %mp, 0")
    e("  vst.512.bf16x32 %mdbh, %mp, 64")
    e("  return")
    e("}")
    e("")

    # In-register 24x24 off-diagonal inverse: M10, M21, M20 with native 1-cycle vneg.f32x64!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @inv_offdiag_24x24_low("
        "%base: reg<aie2p.ep>) asm {"
    )
    e("  set.rounding 12")
    e("  %r_lo = mov.i32 23040")
    e("  %r_hi = mov.i32 23552")
    e("  %mlo = mov.modifier %r_lo")
    e("  %mhi = mov.modifier %r_hi")
    e("  %b0 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %b1 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %plo = padda.modifier %b0, %mlo")
    e("  %phi = padda.modifier %b1, %mhi")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %m60 = mova.i32 60")
    e("  %ctrl = mova.i32 781")
    e("  %ctrl_a = mova.i32 780")
    def _ld_bfp8(tag, ptr, off, transpose):
        e(f"  %ld_{tag}l = vlda.512.bf16x32 {ptr}, {off}")
        e(f"  %ld_{tag}h = vldb.512.bf16x32 {ptr}, {off + 64}")
        _emit_bf16_to_bfp8_t(tag, f"%ld_{tag}l", f"%ld_{tag}h", transpose)
    def _acc_to_bfp8_t(tag, acc):
        e(f"  %lo_{tag} = slice {acc}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %hi_{tag} = slice {acc}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %bl_{tag} = vconv.bf16.fp32 %lo_{tag}")
        e(f"  %bh_{tag} = vconv.bf16.fp32 %hi_{tag}")
        _emit_bf16_to_bfp8_t(tag, f"%bl_{tag}", f"%bh_{tag}", True)
    def _neg_store(tag, acc, ptr, off):
        e(f"  %nf_{tag} = vneg.f32x64 {acc}, %m60")
        e(f"  %nlo_{tag} = slice %nf_{tag}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %nhi_{tag} = slice %nf_{tag}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %nbl_{tag} = vconv.bf16.fp32 %nlo_{tag}")
        e(f"  %nbh_{tag} = vconv.bf16.fp32 %nhi_{tag}")
        e(f"  vst.512.bf16x32 %nbl_{tag}, {ptr}, {off}")
        e(f"  vst.512.bf16x32 %nbh_{tag}, {ptr}, {off + 64}")
    # 1) M10 (slot 7 = plo+384) = -M11(phi+0) @ (A10(plo-384) @ M00(plo+256))
    _ld_bfp8("a10", "%plo", -384, False)
    _ld_bfp8("m00t", "%plo", 256, True)
    e("  %t10 = mmul.bfp16ebs8.m8n8k8 %b_a10, %b_m00t, %ctrl")
    _acc_to_bfp8_t("t10t", "%t10")
    _ld_bfp8("m11", "%phi", 0, False)
    e("  %p10 = mmul.bfp16ebs8.m8n8k8 %b_m11, %b_t10t, %ctrl")
    _neg_store("m10", "%p10", "%plo", 384)
    # 2) M21 (slot 10 = phi+256) = -M22(phi+384) @ (A21(plo+0) @ M11(phi+0))
    _ld_bfp8("a21", "%plo", 0, False)
    _ld_bfp8("m11t", "%phi", 0, True)
    e("  %t21 = mmul.bfp16ebs8.m8n8k8 %b_a21, %b_m11t, %ctrl")
    _acc_to_bfp8_t("t21t", "%t21")
    _ld_bfp8("m22", "%phi", 384, False)
    e("  %p21 = mmul.bfp16ebs8.m8n8k8 %b_m22, %b_t21t, %ctrl")
    _neg_store("m21", "%p21", "%phi", 256)
    # 3) M20 (slot 9 = phi+128) = -M22 @ (A20(plo-128) @ M00 + A21 @ M10(plo+384))
    _ld_bfp8("a20", "%plo", -128, False)
    e("  %t20a = mmul.bfp16ebs8.m8n8k8 %b_a20, %b_m00t, %ctrl")
    _ld_bfp8("m10t", "%plo", 384, True)
    e("  %t20 = mma.bfp16ebs8.m8n8k8 %t20a, %b_a21, %b_m10t, %ctrl_a")
    _acc_to_bfp8_t("t20t", "%t20")
    e("  %p20 = mmul.bfp16ebs8.m8n8k8 %b_m22, %b_t20t, %ctrl")
    _neg_store("m20", "%p20", "%phi", 128)
    e("  return")
    e("}")
    e("")


def _emit_pack_handoff_helpers(L: list[str]) -> None:
    e = L.append
    # Producer Half 0 direct finish: W_Q_bfp8 (4,608 B) and Y_bf16 (3,072 B) were ALREADY written directly
    # into %ho_buf+7808 by @gdp_wy_part1! Only write meta_128B (128 B) + anti-hoist %hv_dst[1936]!
    e(f"func.def inline @gdp_pack_ho_half0_meta(%scratch: buffer, %ho_buf: buffer, %hv_dst: view<{HO_HALF_I32}xi32>) {{")
    e("  %o_aux = index.constant 20480 : offset")
    e("  %o_sc_beta = index.constant 26624 : offset")
    e("  %o_sc_ieg = index.constant 26880 : offset")
    e(f"  %o_meta = index.constant {HO_HALF_BYTES + 7680} : offset")
    e("  %aux_f32 = buffer.view %scratch[%o_aux] : buffer -> view<512xf32>")
    e("  %sc_beta = buffer.view %scratch[%o_sc_beta] : buffer -> view<64xbf16>")
    e("  %sc_ieg = buffer.view %scratch[%o_sc_ieg] : buffer -> view<64xbf16>")
    e("  %ho_meta_bf = buffer.view %ho_buf[%o_meta] : buffer -> view<64xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c231 = index.constant 231 : index")
    e("  %c1936 = index.constant 1936 : index")
    e("  %vieg = vector.load %sc_ieg[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  %eg8_b = vector.load %sc_beta[%c32] : view<64xbf16> -> vector<8xbf16>")
    e("  %exp_end = view.load %aux_f32[%c231] : view<512xf32> -> f32")
    e("  %vee = low.invoke @f32_to_splat64_bf16(%exp_end) : (f32) -> (vector<64xbf16>)")
    e("  %vdk = low.invoke @vmul_bf16x64_f32(%vieg, %vee) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vdk_b = low.invoke @vtrunc_f32x64_bf16(%vdk) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  vector.store %vdk_b, %ho_meta_bf[%c0] : vector<64xbf16>, view<64xbf16>")
    e("  vector.store %eg8_b, %ho_meta_bf[%c24] : vector<8xbf16>, view<64xbf16>")
    e("  %ee_i32 = scalar.bitcast %exp_end : f32 to i32")
    e(f"  view.store %ee_i32, %hv_dst[%c1936] : i32, view<{HO_HALF_I32}xi32>")
    e("  func.return")
    e("}")
    e("")

    # Half 1: K_T_bfp8 (4,608 B, 9x512) + direct pack QK_bfp8 (576 B, 0 copy!) + gate_bf16 (1,024 B, 2x512)
    e(f"func.def inline @gdp_pack_ho_half1(%scratch: buffer, %ho_buf: buffer, %hv_dst: view<{HO_HALF_I32}xi32>) {{")
    e("  %i_kt = scalar.constant 15872 : i32")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e("  %i9 = scalar.constant 9 : i32")
    e("  %i_pblk = scalar.constant 25600 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i_gate = scalar.constant 21504 : i32")
    e("  %i5184 = scalar.constant 5184 : i32")
    e("  low.invoke @copy_512b_n(%scratch, %i_kt, %ho_buf, %i0, %i9) : (buffer, i32, buffer, i32, i32)")
    e("  low.invoke @pack_8blks_bf16_to_bfp8_n(%scratch, %i_pblk, %ho_buf, %i4608, %i1) : (buffer, i32, buffer, i32, i32)")
    e("  low.invoke @copy_512b_n(%scratch, %i_gate, %ho_buf, %i5184, %i2) : (buffer, i32, buffer, i32, i32)")
    e("  %o_gate = index.constant 21504 : offset")
    e("  %gate_i32 = buffer.view %scratch[%o_gate] : buffer -> view<256xi32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1296 = index.constant 1296 : index")
    e("  %g0 = view.load %gate_i32[%c0] : view<256xi32> -> i32")
    e(f"  view.store %g0, %hv_dst[%c1296] : i32, view<{HO_HALF_I32}xi32>")
    e("  func.return")
    e("}")
    e("")


def _emit_c5_wy_part2_helpers(L: list[str]) -> None:
    e = L.append
    # Phase 2A (Half 0): broadcast dec_m_blks, compute U = Y - W@S -> u_buf, O_0 = Q@S*veg -> scr[0..2048),
    # then read exp_end from %v0_src[1936] AFTER vb2 loop so channel.release cannot hoist above mma/wy2sub!
    e(
        "func.def inline @c5_wy2_half0("
        f"%s_buf: buffer, %ho_buf: buffer, %ho_base_off: i32, %v0_src: view<{HO_HALF_I32}xi32>, %u_buf: buffer, %scr: buffer) -> (f32) {{"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c1936 = index.constant 1936 : index")
    e("  %o_dec = index.constant 2624 : offset")
    e("  %dec_m_blks = buffer.view %scr[%o_dec] : buffer -> view<4x64xbf16>")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i8 = scalar.constant 8 : i32")
    e("  %i32 = scalar.constant 32 : i32")
    e("  %i128 = scalar.constant 128 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i768 = scalar.constant 768 : i32")
    e("  %i2048 = scalar.constant 2048 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i2624 = scalar.constant 2624 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i7680 = scalar.constant 7680 : i32")

    e("  scf.for %mb = [%c0 to %c4 step %c1] {")
    e("    %mb_i = index.cast %mb : index to i32")
    e("    %mb_hi = scalar.shrui %mb_i, %i1 : i32")
    e("    %mb_lo = scalar.andi %mb_i, %i1 : i32")
    e("    %s_o0 = scalar.muli %mb_hi, %i32 : i32")
    e("    %s_o1 = scalar.addi %i7680, %s_o0 : i32")
    e("    %s_off = scalar.addi %ho_base_off, %s_o1 : i32")
    e("    %d_o0 = scalar.muli %mb_i, %i128 : i32")
    e("    %d_off = scalar.addi %i2624, %d_o0 : i32")
    e("    %smode = scalar.addi %i8, %mb_lo : i32")
    e("    low.invoke @bcast_row_8x8(%ho_buf, %s_off, %scr, %d_off, %smode) : (buffer, i32, buffer, i32, i32)")
    e("  }")

    e("  scf.for %vb2 = [%c0 to %c4 step %c1] {")
    e("    %vb2_i = index.cast %vb2 : index to i32")
    e("    %sb0 = scalar.muli %vb2_i, %i2304 : i32")
    e("    %u_off = scalar.muli %vb2_i, %i768 : i32")
    e("    %y_o0 = scalar.addi %i4608, %u_off : i32")
    e("    %y_off = scalar.addi %ho_base_off, %y_o0 : i32")
    e("    %o_boff = scalar.muli %vb2_i, %i512 : i32")
    e("    scf.for %wp = [%c0 to %c2 step %c1] {")
    e("      %wp_i = index.cast %wp : index to i32")
    e("      %ao0 = scalar.muli %wp_i, %i2304 : i32")
    e("      %ao1 = scalar.addi %ho_base_off, %ao0 : i32")
    e("      low.invoke @c5_mma128_fused_low(%ho_buf, %ao1, %s_buf, %sb0, %y_off, %u_buf, %u_off, %scr, %o_boff, %wp_i) : (buffer, i32, buffer, i32, i32, buffer, i32, buffer, i32, i32)")
    e("    }")
    e("  }")
    e(f"  %ee_i32 = view.load %v0_src[%c1936] : view<{HO_HALF_I32}xi32> -> i32")
    e("  %exp_end = scalar.bitcast %ee_i32 : i32 to f32")
    e("  func.return %exp_end : f32")
    e("}")
    e("")

    # Phase 2B (Half 1): O += QK@U, S = dec*S + U_dec^T @ K_T, gather_o_4tok, low-IR 2-way GroupRMSNorm!
    e(
        "func.def inline @c5_wy2_half1("
        f"%s_buf: buffer, %ho_buf: buffer, %v1_src: view<{HO_HALF_I32}xi32>, %u_buf: buffer, %scr: buffer, "
        "%out_buf: buffer, %out_bf16_off: index, %von_idx: index, %exp_end: f32) {"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c1296 = index.constant 1296 : index")
    e("  %o_u0 = index.constant 0 : offset")
    e("  %o_id = index.constant 3136 : offset")
    e("  %u_gate_i32 = buffer.view %u_buf[%o_u0] : buffer -> view<256xi32>")
    e("  %id_v_view = buffer.view %scr[%o_id] : buffer -> view<64xbf16>")

    e("  %i0 = scalar.constant 0 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e("  %i64 = scalar.constant 64 : i32")
    e("  %i128 = scalar.constant 128 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i768 = scalar.constant 768 : i32")
    e("  %i2048 = scalar.constant 2048 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i2560 = scalar.constant 2560 : i32")
    e("  %i3264 = scalar.constant 3264 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")

    e("  scf.for %vb2 = [%c0 to %c4 step %c1] {")
    e("    %vb2_i = index.cast %vb2 : index to i32")
    e("    %sb0 = scalar.muli %vb2_i, %i2304 : i32")
    e("    %u_off = scalar.muli %vb2_i, %i768 : i32")
    e("    %o_boff = scalar.muli %vb2_i, %i512 : i32")
    e("    low.invoke @c5_qk_u_and_pack_udec_low(%u_buf, %u_off, %ho_buf, %i4608, %scr, %o_boff) : (buffer, i32, buffer, i32, buffer, i32)")
    e("    low.invoke @c5_s_decay_mma_k24_bfp8(%scr, %i2048, %ho_buf, %i0, %s_buf, %sb0, %exp_end) : (buffer, i32, buffer, i32, buffer, i32, f32)")
    e("  }")

    e("  low.invoke @gather_o_4tok(%scr, %i0, %scr, %i2048) : (buffer, i32, buffer, i32)")
    e("  low.invoke @gather_o_4tok(%scr, %i64, %scr, %i2560) : (buffer, i32, buffer, i32)")
    e("  %gn_eps64 = scalar.constant 0.08192 : f32")
    e("  %out_bf_i = index.cast %out_bf16_off : index to i32")
    e("  %out_byte_off = scalar.muli %out_bf_i, %i2 : i32")
    e("  %von_i = index.cast %von_idx : index to i32")
    e("  %von_rel = scalar.muli %von_i, %i128 : i32")
    e("  %von_byte_off = scalar.addi %i3264, %von_rel : i32")
    e("  low.invoke @c5_gated_gnorm_8tok_low(%scr, %ho_buf, %out_buf, %out_byte_off, %von_byte_off, %gn_eps64) : (buffer, buffer, buffer, i32, i32, f32)")
    e(f"  %anti_hoist = view.load %v1_src[%c1296] : view<{HO_HALF_I32}xi32> -> i32")
    e("  view.store %anti_hoist, %u_gate_i32[%c0] : i32, view<256xi32>")
    e("  func.return")
    e("}")
    e("")


def _emit_32core_pipeline(L: list[str], seq_len: int, kernel_name: str, warm: bool = False, bfp8_in: bool = True) -> None:
    e = L.append
    assert seq_len % (GDP_CHUNK * OUT_CHUNKS_PER_PKT) == 0
    in_pkt_b = IN_PKT_BYTES_BFP8 if bfp8_in else IN_PKT_BYTES
    hdr_base = HDR_PKTS_PER_HEAD_BFP8 if bfp8_in else HDR_PKTS_PER_HEAD
    n_tok_grps = seq_len // IN_TOKS_PER_PKT
    n_out_y = seq_len // (GDP_CHUNK * OUT_CHUNKS_PER_PKT)
    n_chunks = n_out_y * 2
    n_out_pkts = n_out_y + S_OUT_PKTS
    hdr_pkts = (hdr_base + 3) if warm else hdr_base
    n_in_pkts_col = HEADS_PER_COL * (hdr_pkts + n_tok_grps)
    n_in_groups = hdr_pkts + n_tok_grps
    n_ho_pkts_per_head = (3 if warm else 1) + 2 * n_chunks  # 1 (or 3 warm) header + 2 halves per chunk!

    in_i32 = in_pkt_b // 4
    out_i32 = OUT_PKT_BYTES // 4
    pair_out_bytes = 2 * OUT_PKT_BYTES
    pair_out_i32 = pair_out_bytes // 4
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    tpout = f"tile<{pair_out_i32}xi32>"
    tho = f"tile<{HO_HALF_I32}xi32>"

    e(f"func.def inline @gdp_col_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_in_pkts_col} : index")
    e(f"  %step = index.constant {in_pkt_b} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @gdp_col_dist3(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>, %d2: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_in_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    for i in range(3):
        e(f"    %r{i}, %v{i} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
        e(f"    channel.copy %r{i} -> %w{i} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")

    # Simple 1-to-1 handoff forwarder (Producer core -> Row 5 Consumer core!)
    e(f"func.def inline @gdp_ho_fwd(%src: channel<{tho}>, %dst: channel<{tho}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_ho_pkts_per_head} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tho}>, write<{tho}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @gdp_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_out_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @gdp_pout_fwd(%src: channel<{tpout}>, %dst: channel<{tpout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_out_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tpout}> -> (read<{tpout}>, view<{pair_out_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tpout}> -> (write<{tpout}>, view<{pair_out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tpout}>, write<{tpout}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @gdp_h0_egress(%dst: buffer, %base: offset, %src: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_out_pkts} : index")
    e(f"  %step = index.constant {OUT_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @gdp_pair_egress(%dst: buffer, %base: offset, %src: channel<{tpout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_out_pkts} : index")
    e(f"  %step = index.constant {pair_out_bytes} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tpout}> -> (read<{tpout}>, view<{pair_out_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{pair_out_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{pair_out_i32}xi32> to view<{pair_out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tpout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%raw_in: buffer, %y_s_out: buffer) {"
    )
    e("  %ru, %yu = buffer.assume.noalias %raw_in, %y_s_out : buffer, buffer")
    e("  %rg, %yg = buffer.assume.alignment %ru, %yu {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %cap4 = index.constant 4 : index")
    e("  %cap6 = index.constant 6 : index")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_b} : offset")
    e(f"  %sz_in6 = index.constant {6 * in_pkt_b} : offset")
    e(f"  %sz_out = index.constant {OUT_PKT_BYTES} : offset")
    e(f"  %sz_out4 = index.constant {4 * OUT_PKT_BYTES} : offset")
    e(f"  %sz_pout = index.constant {pair_out_bytes} : offset")
    e(f"  %sz_pout4 = index.constant {4 * pair_out_bytes} : offset")
    e(f"  %sz_ho = index.constant {HO_HALF_BYTES} : offset")
    e(f"  %sz_ho2 = index.constant {2 * HO_HALF_BYTES} : offset")
    e("  %sz_s = index.constant 9216 : offset")
    e(f"  %sz_scratch = index.constant {37120 if bfp8_in else 36992} : offset")
    e(f"  %sz_c5_scr = index.constant {C5_SCRATCH_BYTES} : offset")
    e(f"  %sz_c5_u = index.constant {C5_U_BYTES} : offset")

    for col in range(8):
        # Memtile [col, 1]: lcm(3,6)=6 BDs for mt_ich + cap=4 for mt_och0 & mt_ochp (62,976 B / 524,288 B = 12%)
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_in6 : buffer")
        e(f"  %mt_iv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<6x{in_i32}xi32>")
        e(f"  %mt_ich_{col} = channel.bind<fifo> %mt_iv_{col}, %cap6 : view<6x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_o0_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_out4 : buffer")
        e(f"  %mt_ov0_{col} = buffer.view %mt_o0_{col}[%o] : buffer -> view<4x{out_i32}xi32>")
        e(f"  %mt_och0_{col} = channel.bind<fifo> %mt_ov0_{col}, %cap4 : view<4x{out_i32}xi32>, index -> channel<{tout}>")
        e(f"  %mt_op_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_pout4 : buffer")
        e(f"  %mt_ovp_{col} = buffer.view %mt_op_{col}[%o] : buffer -> view<4x{pair_out_i32}xi32>")
        e(f"  %mt_ochp_{col} = channel.bind<fifo> %mt_ovp_{col}, %cap4 : view<4x{pair_out_i32}xi32>, index -> channel<{tpout}>")

        # Row 5 Consumer core [col, 5]: BANK-STAGGERED allocation order (62,848 B / 65,536 B, 0% S-vs-ho/scr conflicts!):
        e(f"  %c5p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        for r in range(3):
            e(f"  %c5_s_{col}_{r} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_s : buffer")
        e(f"  %c5_o0b_{col} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_out : buffer")
        e(f"  %c5_o0v_{col} = buffer.view %c5_o0b_{col}[%o] : buffer -> view<1x{out_i32}xi32>")
        e(f"  %c5_o0ch_{col} = channel.bind<fifo> %c5_o0v_{col}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
        e(f"  %c5_outb_{col} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_pout : buffer")
        e(f"  %c5_outv_{col} = buffer.view %c5_outb_{col}[%o] : buffer -> view<1x{pair_out_i32}xi32>")
        e(f"  %c5_och_{col} = channel.bind<fifo> %c5_outv_{col}, %cap1 : view<1x{pair_out_i32}xi32>, index -> channel<{tpout}>")
        for r in range(2):
            e(f"  %c5_hob_{col}_{r} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_ho : buffer")
            e(f"  %c5_hov_{col}_{r} = buffer.view %c5_hob_{col}_{r}[%o] : buffer -> view<1x{HO_HALF_I32}xi32>")
            e(f"  %c5_hoch_{col}_{r} = channel.bind<fifo> %c5_hov_{col}_{r}, %cap1 : view<1x{HO_HALF_I32}xi32>, index -> channel<{tho}>")
        for sl in range(2):
            e(f"  %c5_ub_{col}_{sl} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_c5_u : buffer")
            e(f"  %c5_scr_{col}_{sl} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_c5_scr : buffer")

        # Rows 2, 3, 4 Producer cores: scr (36,992) + 2x in (12,800) + 2x ho (15,616) = 65,408 B / 65,536 B!
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  %pool_{h} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %scrb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_scratch : buffer")
            e(f"  %inb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_in2 : buffer")
            e(f"  %inv_{h} = buffer.view %inb_{h}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %ich_{h} = channel.bind<fifo> %inv_{h}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %hob_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_ho2 : buffer")
            e(f"  %hov_{h} = buffer.view %hob_{h}[%o] : buffer -> view<2x{HO_HALF_I32}xi32>")
            e(f"  %hoch_{h} = channel.bind<fifo> %hov_{h}, %cap2 : view<2x{HO_HALF_I32}xi32>, index -> channel<{tho}>")

    # Data movement strands (all 1-to-1!)
    for col in range(8):
        hs = [col * 3 + r for r in range(3)]
        col_out_total = 3 * n_out_pkts * OUT_PKT_BYTES
        e(f"  %ci_off_{col} = index.constant {col * n_in_pkts_col * in_pkt_b} : offset")
        e(f"  %co0_off_{col} = index.constant {col * col_out_total} : offset")
        e(f"  %cop_off_{col} = index.constant {col * col_out_total + n_out_pkts * OUT_PKT_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdp_col_ingress(%rg, %ci_off_{col}, %mt_ich_{col}) : (buffer, offset, channel<{tin}>) }}")
        dsts = ", ".join(f"%ich_{h}" for h in hs)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdp_col_dist3(%mt_ich_{col}, {dsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        for r in range(2):
            h = hs[r]
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{ func.call @gdp_ho_fwd(%hoch_{h}, %c5_hoch_{col}_{r}) : (channel<{tho}>, channel<{tho}>) }}")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{ func.call @gdp_out_fwd(%c5_o0ch_{col}, %mt_och0_{col}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdp_h0_egress(%yg, %co0_off_{col}, %mt_och0_{col}) : (buffer, offset, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{ func.call @gdp_pout_fwd(%c5_och_{col}, %mt_ochp_{col}) : (channel<{tpout}>, channel<{tpout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdp_pair_egress(%yg, %cop_off_{col}, %mt_ochp_{col}) : (buffer, offset, channel<{tpout}>) }}")

    # 24 Producer strands (Rows 2, 3, 4)
    for col in range(8):
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %c9 = index.constant 9 : index")
            e("    %c15 = index.constant 15 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c1408 = index.constant 1408 : index")
            e("    %c1600 = index.constant 1600 : index")
            e("    %c2112 = index.constant 2112 : index")
            e(f"    %n_chunks = index.constant {n_chunks} : index")
            e("    %z64b = vector.splatf 0.0 : vector<64xbf16>")
            e("    %one_b = scalar.constant 1.0 : bf16")
            e("    %o_cw = index.constant 27136 : offset")
            e("    %o_hist = index.constant 32768 : offset")
            e("    %o_aux = index.constant 20480 : offset")
            e("    %o_m = index.constant 22528 : offset")
            e(f"    %hist_v = buffer.view %scrb_{h}[%o_hist] : buffer -> view<2112xbf16>")
            if not warm:
                e("    scf.for %hi = [%c0 to %c2112 step %c64] {")
                e("      vector.store %z64b, %hist_v[%hi] : vector<64xbf16>, view<2112xbf16>")
                e("    }")
            e(f"    %cw_i32 = buffer.view %scrb_{h}[%o_cw] : buffer -> view<1408xi32>")
            e(f"    %aux_i32 = buffer.view %scrb_{h}[%o_aux] : buffer -> view<512xi32>")
            if bfp8_in:
                e(f"    %o_eye = index.constant {SCR_EYE8_OFF} : offset")
                e(f"    %eye_i32 = buffer.view %scrb_{h}[%o_eye] : buffer -> view<32xi32>")
                e("    %c512 = index.constant 512 : index")
                e("    %c704 = index.constant 704 : index")
                e("    %c736 = index.constant 736 : index")
                e("    %c896 = index.constant 896 : index")
                e(f"    %hr0, %hv0 = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e("    scf.for %wi0 = [%c0 to %c896 step %c16] {")
                e(f"      %wv0 = vector.load %hv0[%wi0] : view<{in_i32}xi32> -> vector<16xi32>")
                e("      vector.store %wv0, %cw_i32[%wi0] : vector<16xi32>, view<1408xi32>")
                e("    }")
                e(f"    channel.release %hr0 : read<{tin}>")
                e(f"    %hr1, %hv1 = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e("    scf.for %wi1 = [%c0 to %c736 step %c16] {")
                e(f"      %wv1 = vector.load %hv1[%wi1] : view<{in_i32}xi32> -> vector<16xi32>")
                e("      %in_cw1 = index.cmp ult, %wi1, %c512 : index")
                e("      scf.if %in_cw1 {")
                e("        %cw_dst = index.add %wi1, %c896 : index")
                e("        %cw_cl = index.assume %cw_dst [range(%cw_dst, 896, 1392)] : index")
                e("        vector.store %wv1, %cw_i32[%cw_cl] : vector<16xi32>, view<1408xi32>")
                e("      } else {")
                e("        %in_aux1 = index.cmp ult, %wi1, %c704 : index")
                e("        scf.if %in_aux1 {")
                e("          %ai_raw = index.sub %wi1, %c512 : index")
                e("          %acl = index.assume %ai_raw [range(%ai_raw, 0, 176)] : index")
                e("          vector.store %wv1, %aux_i32[%acl] : vector<16xi32>, view<512xi32>")
                e("        } else {")
                e("          %ei_raw = index.sub %wi1, %c704 : index")
                e("          %ecl = index.assume %ei_raw [range(%ei_raw, 0, 16)] : index")
                e("          vector.store %wv1, %eye_i32[%ecl] : vector<16xi32>, view<32xi32>")
                e("        }")
                e("      }")
                e("    }")
                e(f"    channel.release %hr1 : read<{tin}>")
            else:
                e(f"    %hr0, %hv0 = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e("    scf.for %wi = [%c0 to %c1600 step %c16] {")
                e(f"      %wv = vector.load %hv0[%wi] : view<{in_i32}xi32> -> vector<16xi32>")
                e("      %in_cw = index.cmp ult, %wi, %c1408 : index")
                e("      scf.if %in_cw {")
                e("        %wcl = index.assume %wi [range(%wi, 0, 1392)] : index")
                e("        vector.store %wv, %cw_i32[%wcl] : vector<16xi32>, view<1408xi32>")
                e("      } else {")
                e("        %ai_raw = index.sub %wi, %c1408 : index")
                e("        %acl = index.assume %ai_raw [range(%ai_raw, 0, 176)] : index")
                e("        vector.store %wv, %aux_i32[%acl] : vector<16xi32>, view<512xi32>")
                e("      }")
                e("    }")
                e(f"    channel.release %hr0 : read<{tin}>")
            # Send initial header packet (von_b = 128 B)
            e(f"    %aux_bf0 = buffer.view %scrb_{h}[%o_aux] : buffer -> view<64xbf16>")
            e(f"    %ho_bf0 = buffer.view %hob_{h}[%o] : buffer -> view<64xbf16>")
            e(f"    %hw0, %hv_ho0 = channel.reserve %hoch_{h} : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
            e("    %von_hdr = vector.load %aux_bf0[%c0] : view<64xbf16> -> vector<64xbf16>")
            e("    vector.store %von_hdr, %ho_bf0[%c0] : vector<64xbf16>, view<64xbf16>")
            e(f"    channel.publish %hw0 : write<{tho}>")
            if warm:
                # Warm pkt 1: conv_init (2,112 bf16 = 1,056 i32) -> %hist_i32[0..1056)
                e("    %c1056 = index.constant 1056 : index")
                e("    %c1152 = index.constant 1152 : index")
                e(f"    %hist_i32 = buffer.view %scrb_{h}[%o_hist] : buffer -> view<1056xi32>")
                e(f"    %hrc, %hvc = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e("    scf.for %ci = [%c0 to %c1056 step %c16] {")
                e(f"      %cv = vector.load %hvc[%ci] : view<{in_i32}xi32> -> vector<16xi32>")
                e("      vector.store %cv, %hist_i32[%ci] : vector<16xi32>, view<1056xi32>")
                e("    }")
                e(f"    channel.release %hrc : read<{tin}>")
                # Warm pkts 2 & 3: S_init_lo (4,608 B = 1,152 i32) and S_init_hi -> forward to Row 5 over %hoch_{h}
                for sp_i in range(2):
                    e(f"    %hrs{sp_i}, %hvs{sp_i} = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                    e(f"    %hws{sp_i}, %hvo_s{sp_i} = channel.reserve %hoch_{h} : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
                    e(f"    scf.for %si{sp_i} = [%c0 to %c1152 step %c16] {{")
                    e(f"      %sv{sp_i} = vector.load %hvs{sp_i}[%si{sp_i}] : view<{in_i32}xi32> -> vector<16xi32>")
                    e(f"      vector.store %sv{sp_i}, %hvo_s{sp_i}[%si{sp_i}] : vector<16xi32>, view<{HO_HALF_I32}xi32>")
                    e("    }")
                    e(f"    channel.release %hrs{sp_i} : read<{tin}>")
                    e(f"    channel.publish %hws{sp_i} : write<{tho}>")
            # Init I_8x8 in m_blks[15] once
            e(f"    %m_blks_init = buffer.view %scrb_{h}[%o_m] : buffer -> view<16x64xbf16>")
            e("    vector.store %z64b, %m_blks_init[%c15, %c0] : vector<64xbf16>, view<16x64xbf16>")
            e("    scf.for %ir = [%c0 to %c8 step %c1] {")
            e("      %id_i = index.mul %ir, %c9 : index")
            e("      view.store %one_b, %m_blks_init[%c15, %id_i] : bf16, view<16x64xbf16>")
            e("    }")
            e("    scf.for %ck = [%c0 to %n_chunks step %c1] {")
            if bfp8_in:
                e(f"      %hw_a, %hv_a = channel.reserve %hoch_{h} : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
            e("      scf.for %pk = [%c0 to %c2 step %c1] {")
            e(f"        %ir, %iv = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("        %tk_b = index.mul %pk, %c4 : index")
            if bfp8_in:
                # hdr_pkts = 2 (cold, even -> slot=pk) or 5 (warm, odd -> slot=1-pk)
                if warm:
                    e("        %in_slot = index.sub %c1, %pk : index")
                    e("        %in_sl_i = index.cast %in_slot : index to i32")
                else:
                    e("        %in_sl_i = index.cast %pk : index to i32")
                e(f"        %i_in_pkt = scalar.constant {IN_PKT_BYTES_BFP8} : i32")
                e("        %in_off_b = scalar.muli %in_sl_i, %i_in_pkt : i32")
                e(f"        low.invoke @gdp_unpack_4tok_bfp8_low(%inb_{h}, %in_off_b, %scrb_{h}, %hob_{h}) : (buffer, i32, buffer, buffer)")
                e(f"        func.call @gdp_prep_4tok(%hob_{h}, %c0, %scrb_{h}, %tk_b) : (buffer, index, buffer, index)")
            elif warm:
                e(f"        func.call @gdp_prep_4tok(%inb_{h}, %pk, %scrb_{h}, %tk_b) : (buffer, index, buffer, index)")
            else:
                e("        %in_slot = index.sub %c1, %pk : index")
                e(f"        func.call @gdp_prep_4tok(%inb_{h}, %in_slot, %scrb_{h}, %tk_b) : (buffer, index, buffer, index)")
            e(f"        channel.release %ir : read<{tin}>")
            e("      }")
            e(f"      func.call @gdp_chunk_meta(%scrb_{h}) : (buffer)")
            if not bfp8_in:
                e(f"      %hw_a, %hv_a = channel.reserve %hoch_{h} : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"      func.call @gdp_wy_part1(%scrb_{h}, %hob_{h}) : (buffer, buffer)")
            e(f"      func.call @gdp_pack_ho_half0_meta(%scrb_{h}, %hob_{h}, %hv_a) : (buffer, buffer, view<{HO_HALF_I32}xi32>)")
            e(f"      channel.publish %hw_a : write<{tho}>")
            e(f"      %hw_b, %hv_b = channel.reserve %hoch_{h} : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"      func.call @gdp_pack_ho_half1(%scrb_{h}, %hob_{h}, %hv_b) : (buffer, buffer, view<{HO_HALF_I32}xi32>)")
            e(f"      channel.publish %hw_b : write<{tho}>")
            e("    }")
            e("  }")

    # 8 Consumer strands (Row 5)
    for col in range(8):
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e("    low.invoke @set_rne() : () -> ()")
        e("    %c0 = index.constant 0 : index")
        e("    %c1 = index.constant 1 : index")
        e("    %c2 = index.constant 2 : index")
        e("    %c8 = index.constant 8 : index")
        e("    %c9 = index.constant 9 : index")
        e("    %c64 = index.constant 64 : index")
        e("    %c4608 = index.constant 4608 : index")
        e(f"    %n_out_y = index.constant {n_out_y} : index")
        e("    %z64b = vector.splatf 0.0 : vector<64xbf16>")
        e("    %one_b = scalar.constant 1.0 : bf16")
        if not warm:
            for r in range(3):
                e(f"    %s_bf_{r} = buffer.view %c5_s_{col}_{r}[%o] : buffer -> view<4608xbf16>")
            e("    scf.for %si = [%c0 to %c4608 step %c64] {")
            for r in range(3):
                e(f"      vector.store %z64b, %s_bf_{r}[%si] : vector<64xbf16>, view<4608xbf16>")
            e("    }")
        e("    %o_id = index.constant 3136 : offset")
        for sl in range(2):
            e(f"    %id_v_init_{sl} = buffer.view %c5_scr_{col}_{sl}[%o_id] : buffer -> view<64xbf16>")
            e(f"    vector.store %z64b, %id_v_init_{sl}[%c0] : vector<64xbf16>, view<64xbf16>")
        e("    scf.for %ir = [%c0 to %c8 step %c1] {")
        e("      %id_i = index.mul %ir, %c9 : index")
        for sl in range(2):
            e(f"      view.store %one_b, %id_v_init_{sl}[%id_i] : bf16, view<64x64xbf16>" if False else f"      view.store %one_b, %id_v_init_{sl}[%id_i] : bf16, view<64xbf16>")
        e("    }")
        if warm:
            e("    %c16_s = index.constant 16 : index")
            e("    %c1152_s = index.constant 1152 : index")
            e("    %o_s_hi = index.constant 4608 : offset")
        for r in range(3):
            ho_ch = f"%c5_hoch_{col}_{r}" if r < 2 else f"%hoch_{col * 3 + 2}"
            ho_buf = f"%c5_hob_{col}_{r}" if r < 2 else f"%hob_{col * 3 + 2}"
            sl = 0 if r == 0 else 1
            e(f"    %hr_{r}, %hv_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"    %ho_hdr_bf_{r} = buffer.view {ho_buf}[%o] : buffer -> view<64xbf16>")
            e(f"    %von_off_{r} = index.constant {3264 + r * 128} : offset")
            e(f"    %von_dst_{r} = buffer.view %c5_scr_{col}_{sl}[%von_off_{r}] : buffer -> view<64xbf16>")
            e(f"    %von_v_{r} = vector.load %ho_hdr_bf_{r}[%c0] : view<64xbf16> -> vector<64xbf16>")
            e(f"    vector.store %von_v_{r}, %von_dst_{r}[%c0] : vector<64xbf16>, view<64xbf16>")
            e(f"    channel.release %hr_{r} : read<{tho}>")
            if warm:
                e(f"    %s_lo_i32_{r} = buffer.view %c5_s_{col}_{r}[%o] : buffer -> view<1152xi32>")
                e(f"    %s_hi_i32_{r} = buffer.view %c5_s_{col}_{r}[%o_s_hi] : buffer -> view<1152xi32>")
                e(f"    %hs0_{r}, %hvs0_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
                e(f"    scf.for %sli_{r} = [%c0 to %c1152_s step %c16_s] {{")
                e(f"      %slv_{r} = vector.load %hvs0_{r}[%sli_{r}] : view<{HO_HALF_I32}xi32> -> vector<16xi32>")
                e(f"      vector.store %slv_{r}, %s_lo_i32_{r}[%sli_{r}] : vector<16xi32>, view<1152xi32>")
                e("    }")
                e(f"    channel.release %hs0_{r} : read<{tho}>")
                e(f"    %hs1_{r}, %hvs1_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
                e(f"    scf.for %shi_{r} = [%c0 to %c1152_s step %c16_s] {{")
                e(f"      %shv_{r} = vector.load %hvs1_{r}[%shi_{r}] : view<{HO_HALF_I32}xi32> -> vector<16xi32>")
                e(f"      vector.store %shv_{r}, %s_hi_i32_{r}[%shi_{r}] : vector<16xi32>, view<1152xi32>")
                e("    }")
                e(f"    channel.release %hs1_{r} : read<{tho}>")
        e("    %c512 = index.constant 512 : index")
        e("    %c1024 = index.constant 1024 : index")
        e("    scf.for %op = [%c0 to %n_out_y step %c1] {")
        e(f"      %ow0, %ov0 = channel.reserve %c5_o0ch_{col} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
        e(f"      %owp, %ovp = channel.reserve %c5_och_{col} : channel<{tpout}> -> (write<{tpout}>, view<{pair_out_i32}xi32>)")
        e("      scf.for %sub = [%c0 to %c2 step %c1] {")
        e("        %o_sub = index.mul %sub, %c512 : index")
        e("        %o_h2_sub = index.add %c1024, %o_sub : index")
        # 2-slot pipelined schedule: r0_H0 -> r1_H0 -> r0_H1 -> r2_H0 -> r1_H1 -> r2_H1 (0 Half0->Half1 DMA stall!)
        def emit_h0(r: int, sl: int) -> None:
            ho_ch = f"%c5_hoch_{col}_{r}" if r < 2 else f"%hoch_{col * 3 + 2}"
            ho_buf = f"%c5_hob_{col}_{r}" if r < 2 else f"%hob_{col * 3 + 2}"
            ho_off_c = "0" if r < 2 else str(HO_HALF_BYTES)
            e(f"        %ho_off0_{r} = scalar.constant {ho_off_c} : i32")
            e(f"        %a0_{r}, %v0_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"        %ee_{r} = func.call @c5_wy2_half0(%c5_s_{col}_{r}, {ho_buf}, %ho_off0_{r}, %v0_{r}, %c5_ub_{col}_{sl}, %c5_scr_{col}_{sl}) : (buffer, buffer, i32, view<{HO_HALF_I32}xi32>, buffer, buffer) -> (f32)")
            e(f"        channel.release %a0_{r} : read<{tho}>")

        def emit_h1(r: int, sl: int) -> None:
            ho_ch = f"%c5_hoch_{col}_{r}" if r < 2 else f"%hoch_{col * 3 + 2}"
            ho_buf = f"%c5_hob_{col}_{r}" if r < 2 else f"%hob_{col * 3 + 2}"
            out_b = f"%c5_o0b_{col}" if r == 0 else f"%c5_outb_{col}"
            out_off = "%o_sub" if r < 2 else "%o_h2_sub"
            von_c = ["%c0", "%c1", "%c2"][r]
            e(f"        %a1_{r}, %v1_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"        func.call @c5_wy2_half1(%c5_s_{col}_{r}, {ho_buf}, %v1_{r}, %c5_ub_{col}_{sl}, %c5_scr_{col}_{sl}, {out_b}, {out_off}, {von_c}, %ee_{r}) : (buffer, buffer, view<{HO_HALF_I32}xi32>, buffer, buffer, buffer, index, index, f32)")
            e(f"        channel.release %a1_{r} : read<{tho}>")

        # Zero-DMA-stall 2-slot schedule: r0_H0(sl0) -> r2_H0(sl1) -> r2_H1(sl1) -> r1_H0(sl1) -> r0_H1(sl0) -> r1_H1(sl1)!
        # Guarantees >=3,200..5,600 compute cycles between release and next acquire on BOTH c5_hoch_0 and c5_hoch_1 (>>1,952 cyc stream DMA)!
        emit_h0(0, 0)
        emit_h0(2, 1)
        emit_h1(2, 1)
        emit_h0(1, 1)
        emit_h1(0, 0)
        emit_h1(1, 1)
        e("      }")
        e(f"      channel.publish %ow0 : write<{tout}>")
        e(f"      channel.publish %owp : write<{tpout}>")
        e("    }")
        # Dump final S[0..2] (8 packets each)
        e("    %i0_s = scalar.constant 0 : i32")
        e("    %i1152_s = scalar.constant 1152 : i32")
        e("    %i2048_s = scalar.constant 2048 : i32")
        e("    scf.for %sp = [%c0 to %c8 step %c1] {")
        e("      %sp_i = index.cast %sp : index to i32")
        e("      %s_off = scalar.muli %sp_i, %i1152_s : i32")
        e(f"      %sw0, %sv0 = channel.reserve %c5_o0ch_{col} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
        e(f"      low.invoke @c5_unpack_s_bfp8_pkt(%c5_s_{col}_0, %s_off, %c5_o0b_{col}, %i0_s, %c5_scr_{col}_0) : (buffer, i32, buffer, i32, buffer)")
        e(f"      channel.publish %sw0 : write<{tout}>")
        e(f"      %swp, %svp = channel.reserve %c5_och_{col} : channel<{tpout}> -> (write<{tpout}>, view<{pair_out_i32}xi32>)")
        e(f"      low.invoke @c5_unpack_s_bfp8_pkt(%c5_s_{col}_1, %s_off, %c5_outb_{col}, %i0_s, %c5_scr_{col}_0) : (buffer, i32, buffer, i32, buffer)")
        e(f"      low.invoke @c5_unpack_s_bfp8_pkt(%c5_s_{col}_2, %s_off, %c5_outb_{col}, %i2048_s, %c5_scr_{col}_0) : (buffer, i32, buffer, i32, buffer)")
        e(f"      channel.publish %swp : write<{tpout}>")
        e("    }")
        e("  }")
    e("}")
    e("")


def generate_gdp_fast32_module(seq_len: int = 2048, warm: bool = False, bfp8_in: bool = True) -> str:
    L: list[str] = []
    e = L.append
    tag = "BFP16EBS8-In" if bfp8_in else "BF16-In"
    e(f"// Strike 7 32-Core (24 Producer + 8 Consumer) AIE2P Chunkwise WY GDP Prefill ({tag}, L={seq_len})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    g24._emit_fast24_low_ops(L, "tile")
    _emit_extra_low_ops(L, "tile")
    g24._emit_fast24_math_helpers(L)
    ch_lines: list[str] = []
    g24._emit_fast24_chunk_helpers(ch_lines)
    # Transform @gdp_prep_4tok (when bfp8_in) and @gdp_wy_part1 for 32-core Producer:
    # 0) If bfp8_in: point @gdp_prep_4tok input offset to SCR_UNP_OFF (14,080 B) inside %scratch
    # 1) Accept %ho_buf directly to eliminate 15x512 B Half-0 copy + QK copy
    # 2) Place sbfp1 at 16384 (Bank 1) during K@K^T to eliminate Bank-0 contention
    # 3) Use native vsub/vadd/vneg @inv_diag_8x8_low + @inv_offdiag_24x24_low
    # 4) Use pre-loaded @prod_mma_k24_y_direct_low (direct to %ho_buf+7808+4608, skips 2 dead MMAs!)
    # 5) Use pre-loaded @prod_mma_k24_w_low + direct pack W_Q to %ho_buf+7808+0!
    skip_mode = None
    for cl in ch_lines:
        if bfp8_in and cl.strip() == "%o0_in = index.scale %in_slot, %sz_pkt : index, offset -> offset":
            L.append(f"  %o0_in = index.constant {SCR_UNP_OFF} : offset")
            continue
        if bfp8_in and cl.strip() == "%in_b0 = scalar.muli %slot_i, %i6400_c : i32":
            L.append(f"  %in_b0 = scalar.constant {SCR_UNP_OFF} : i32")
            continue
        if cl.startswith("func.def inline @gdp_wy_part1(%scratch: buffer)"):
            L.append("func.def inline @gdp_wy_part1(%scratch: buffer, %ho_buf: buffer) {")
            continue
        if "scalar.addi %i_sbfp, %i2304 : i32" in cl:
            L.append("  %i_sbfp1 = scalar.constant 16384 : i32")
            continue
        if "scf.for %op = [%c0 to %c19 step %c1]" in cl:
            skip_mode = "inv"
            L.append("  %im_0 = scalar.constant 22528 : i32")
            L.append("  %im_2 = scalar.constant 22784 : i32")
            L.append("  %im_5 = scalar.constant 23168 : i32")
            L.append("  %im_6 = scalar.constant 23296 : i32")
            L.append("  %im_8 = scalar.constant 23552 : i32")
            L.append("  %im_11 = scalar.constant 23936 : i32")
            L.append("  low.invoke @inv_diag_8x8_low(%scratch, %im_0, %im_6, %id_f) : (buffer, i32, i32, vector<64xf32>)")
            L.append("  low.invoke @inv_diag_8x8_low(%scratch, %im_2, %im_8, %id_f) : (buffer, i32, i32, vector<64xf32>)")
            L.append("  low.invoke @inv_diag_8x8_low(%scratch, %im_5, %im_11, %id_f) : (buffer, i32, i32, vector<64xf32>)")
            L.append("  low.invoke @inv_offdiag_24x24_low(%scratch) : (buffer)")
            continue
        if skip_mode == "inv":
            if cl.strip() == "}":
                skip_mode = None
            continue
        if "scf.for %vb2 = [%c0 to %c4 step %c1]" in cl and skip_mode is None:
            if not any("func.def inline @gdp_wy_part2" in x for x in L):
                skip_mode = "y_loop"
                L.append(f"  %i_ho_y = scalar.constant {HO_HALF_BYTES + 4608} : i32")
                L.append("  low.invoke @prod_mma_k24_y_direct_low(%scratch, %i_mb, %scratch, %i_vt, %ho_buf, %i_ho_y) : (buffer, i32, buffer, i32, buffer, i32)")
                continue
        if skip_mode == "y_loop":
            if cl == "  }":
                skip_mode = None
            continue
        if "low.invoke @s_decay_mma_k24_n(%scratch, %mbe_off, %scratch, %i_kt, %scratch, %i_kq" in cl:
            L.append("    low.invoke @prod_mma_k24_w_low(%scratch, %mbe_off, %scratch, %i_kt, %scratch, %i_kq) : (buffer, i32, buffer, i32, buffer, i32)")
            continue
        if "%dst_base = scalar.addi %i_sbfp, %dst_base0 : i32" in cl:
            L.append(f"    %i_ho_w = scalar.constant {HO_HALF_BYTES} : i32")
            L.append("    %dst_base = scalar.addi %i_ho_w, %dst_base0 : i32")
            continue
        if "low.invoke @pack_8blks_bf16_to_bfp8_n(%scratch, %i_kq, %scratch, %dst_base, %i4)" in cl:
            L.append("    low.invoke @pack_8blks_bf16_to_bfp8_n(%scratch, %i_kq, %ho_buf, %dst_base, %i4) : (buffer, i32, buffer, i32, i32)")
            continue
        if "low.invoke @pack_8blks_bf16_to_bfp8_n(%scratch, %i_pblk, %scratch, %i_qk, %i1)" in cl:
            continue
        L.append(cl)
    _emit_pack_handoff_helpers(L)
    _emit_c5_wy_part2_helpers(L)
    _emit_32core_pipeline(L, seq_len, "nc16_gdp_fused_24core", warm=warm, bfp8_in=bfp8_in)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for L in (512, 2048, 4096):
        src = generate_gdp_fast32_module(seq_len=L, warm=False)
        p = args.out_dir / f"nc16_4k_gdp_{L}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")
        src_w = generate_gdp_fast32_module(seq_len=L, warm=True)
        pw = args.out_dir / f"nc16_4k_gdp_{L}_warm.loom"
        pw.write_text(src_w)
        print(f"Wrote {pw} ({len(src_w)} B)")


if __name__ == "__main__":
    main()
