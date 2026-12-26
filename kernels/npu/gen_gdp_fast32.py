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

GDP_HEADS = gbase.GDP_HEADS
GDP_CHUNK = gbase.GDP_CHUNK
HEADS_PER_COL = gbase.HEADS_PER_COL
IN_TOKS_PER_PKT = gbase.IN_TOKS_PER_PKT
IN_PKT_BYTES = gbase.IN_PKT_BYTES
HDR_PKTS_PER_HEAD = gbase.HDR_PKTS_PER_HEAD
OUT_CHUNKS_PER_PKT = gbase.OUT_CHUNKS_PER_PKT
OUT_PKT_BYTES = gbase.OUT_PKT_BYTES
S_OUT_PKTS = gbase.S_OUT_PKTS

pack_gdp_fused_inputs = gbase.pack_gdp_fused_inputs
unpack_gdp_fused_outputs = gbase.unpack_gdp_fused_outputs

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
    for k in range(8):
        e(f"  %u{k} = vlda.512.bf16x32 %sp4, {k * 64}")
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

    # Fused Row-5 K=128 Looped MMA + Epilogue (U = Y - W@S or Q@S * veg) in registers!
    # Keeps compact 4-iter K-loop (optimal Loom scheduling) while eliminating 24 calls/chunk + 12 KB/chunk SRAM round-trips!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_mma128_fused_low("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
        "%y_off: reg<aie2p.er>, %u_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%scr_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>, "
        "%veg: reg<aie2p.vec256 x4>, %neg1_64b: reg<aie2p.vec256 x4>, %z64f: reg<aie2p.mbms x4>, %is_wp1: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_off")
    e("  %bm = mov.modifier %b_off")
    e("  %ba = copy %a_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %aptr0 = padda.modifier %ba, %am")
    e("  %bptr0 = padda.modifier %b_base, %bm")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %ctrl = mova.i32 780")
    e("  %m60 = mova.i32 60")
    e("  %one = mova.i32 1")
    e("  %cnt0 = mova.i32 4")
    e("  %z00 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %z01 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %z10 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %z11 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e(
        "  low.br ^k128(%aptr0: reg<aie2p.ep>, %bptr0: reg<aie2p.ep>, "
        "%z00: reg<aie2p.mbms x4>, %z01: reg<aie2p.mbms x4>, %z10: reg<aie2p.mbms x4>, %z11: reg<aie2p.mbms x4>, %cnt0: reg<aie2p.er>)"
    )
    e(
        "^k128(%lap: reg<aie2p.ep>, %lbp: reg<aie2p.ep>, "
        "%lc00: reg<aie2p.mbms x4>, %lc01: reg<aie2p.mbms x4>, %lc10: reg<aie2p.mbms x4>, %lc11: reg<aie2p.mbms x4>, %rem: reg<aie2p.er>):"
    )
    e("  %lap_c = copy %lap : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %lbp_c = copy %lbp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %lapi = mov.load-fifo.pointer %lap_c")
    e("  %laposi = mova.fifo.position 0")
    e("  %apf, %aff, %aposf = vlda.fill.512.empty %lapi, %laposi")
    e("  %lbpi = mov.load-fifo.pointer %lbp_c")
    e("  %lbposi = mova.fifo.position 0")
    e("  %bpf, %bff, %bposf = vldb.fill.512.empty %lbpi, %lbposi")
    cap, caf, capos = "%apf", "%aff", "%aposf"
    cbp, cbf, cbpos = "%bpf", "%bff", "%bposf"
    c00, c01, c10, c11 = "%lc00", "%lc01", "%lc10", "%lc11"
    for s in range(4):
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %la0_{s}, %lap0_{s}, %laf0_{s}, %lapos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %la1_{s}, %lap1_{s}, %laf1_{s}, %lapos1_{s} = vlda.pop.bfp16ebs8 %lap0_{s}, %laf0_{s}, %lapos0_{s}")
        e(f"  %lb0_{s}, %lbp0_{s}, %lbf0_{s}, %lbpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %lb1_{s}, %lbp1_{s}, %lbf1_{s}, %lbpos1_{s} = vldb.pop.bfp16ebs8 %lbp0_{s}, %lbf0_{s}, %lbpos0_{s}")
        cap, caf, capos = f"%lap1_{s}", f"%laf1_{s}", f"%lapos1_{s}"
        cbp, cbf, cbpos = f"%lbp1_{s}", f"%lbf1_{s}", f"%lbpos1_{s}"
        e(f"  %nc00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, %la0_{s}, %lb0_{s}, %ctrl")
        e(f"  %nc01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, %la0_{s}, %lb1_{s}, %ctrl")
        e(f"  %nc10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, %la1_{s}, %lb0_{s}, %ctrl")
        e(f"  %nc11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, %la1_{s}, %lb1_{s}, %ctrl")
        c00, c01, c10, c11 = f"%nc00_{s}", f"%nc01_{s}", f"%nc10_{s}", f"%nc11_{s}"
    e("  %lapn = padda.modifier %lap, %m576")
    e("  %lbpn = padda.modifier %lbp, %m576")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^k128_c, ^k128_d : reg<aie2p.er>")
    e("^k128_c:")
    e(
        f"  low.br ^k128(%lapn: reg<aie2p.ep>, %lbpn: reg<aie2p.ep>, "
        f"{c00}: reg<aie2p.mbms x4>, {c01}: reg<aie2p.mbms x4>, {c10}: reg<aie2p.mbms x4>, {c11}: reg<aie2p.mbms x4>, %remn: reg<aie2p.er>)"
    )
    e("^k128_d:")
    # Convert 4 accumulators to BF16 in registers (NO scr+2048 store/load round-trip!)
    for nm, val in [("00", c00), ("01", c01), ("10", c10), ("11", c11)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  %cv_{nm} = concat(%blo_{nm}, %bhi_{nm}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %my = mov.modifier %y_off")
    e("  %mu = mov.modifier %u_off")
    e("  %by = copy %a_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %yp0 = padda.modifier %by, %my")
    e("  %up0 = padda.modifier %u_base, %mu")
    e("  %m512 = mova.modifier 512")
    e("  low.cond_br %is_wp1, ^wp1, ^wp0 : reg<aie2p.er>")
    e("^wp0:")
    for b, nm in enumerate(["00", "01", "10", "11"]):
        off = b * 128
        e(f"  %yl_{b} = vlda.512.bf16x32 %yp0, {off}")
        e(f"  %yh_{b} = vlda.512.bf16x32 %yp0, {off + 64}")
        e(f"  %yfl_{b} = vconv.fp32.bf16 %yl_{b}")
        e(f"  %yfh_{b} = vconv.fp32.bf16 %yh_{b}")
        e(f"  %yf_{b} = concat(%yfl_{b}, %yfh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %uf_{b} = mma.bf16bf16.m8n8k1 %yf_{b}, %cv_{nm}, %neg1_64b, %m60")
        e(f"  %ulo_{b} = slice %uf_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %uhi_{b} = slice %uf_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ubl_{b} = vconv.bf16.fp32 %ulo_{b}")
        e(f"  %ubh_{b} = vconv.bf16.fp32 %uhi_{b}")
        e(f"  vst.512.bf16x32 %ubl_{b}, %up0, {off}")
        e(f"  vst.512.bf16x32 %ubh_{b}, %up0, {off + 64}")
    e("  return")
    e("^wp1:")
    e("  %yp1 = padda.modifier %yp0, %m512")
    e("  %up1 = padda.modifier %up0, %m512")
    e("  %mo = mov.modifier %o_off")
    e("  %op = padda.modifier %scr_base, %mo")
    for b, nm in enumerate(["00", "01"]):
        off = b * 128
        e(f"  %yl1_{b} = vlda.512.bf16x32 %yp1, {off}")
        e(f"  %yh1_{b} = vlda.512.bf16x32 %yp1, {off + 64}")
        e(f"  %yfl1_{b} = vconv.fp32.bf16 %yl1_{b}")
        e(f"  %yfh1_{b} = vconv.fp32.bf16 %yh1_{b}")
        e(f"  %yf1_{b} = concat(%yfl1_{b}, %yfh1_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %uf1_{b} = mma.bf16bf16.m8n8k1 %yf1_{b}, %cv_{nm}, %neg1_64b, %m60")
        e(f"  %ulo1_{b} = slice %uf1_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %uhi1_{b} = slice %uf1_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ubl1_{b} = vconv.bf16.fp32 %ulo1_{b}")
        e(f"  %ubh1_{b} = vconv.bf16.fp32 %uhi1_{b}")
        e(f"  vst.512.bf16x32 %ubl1_{b}, %up1, {off}")
        e(f"  vst.512.bf16x32 %ubh1_{b}, %up1, {off + 64}")
    for sc, nm, ooff in [(0, "10", 0), (1, "11", 256)]:
        e(f"  %qs_{sc} = mmul.bf16bf16.m8n8k1 %cv_{nm}, %veg, %m60")
        e(f"  %qslo_{sc} = slice %qs_{sc}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qshi_{sc} = slice %qs_{sc}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qbl_{sc} = vconv.bf16.fp32 %qslo_{sc}")
        e(f"  %qbh_{sc} = vconv.bf16.fp32 %qshi_{sc}")
        e(f"  vst.512.bf16x32 %qbl_{sc}, %op, {ooff}")
        e(f"  vst.512.bf16x32 %qbh_{sc}, %op, {ooff + 64}")
    e("  return")
    e("}")
    e("")

    # Fused Row-5 QK@U (O += QK@U, 2 blocks only) + scale*U -> BFP8 push (loads U ONCE, 0 raw U SRAM round-trip!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @c5_qk_u_and_pack_udec_low("
        "%u_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%qk_base: reg<aie2p.ep>, %qk_off: reg<aie2p.er>, "
        "%scr_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>, "
        "%z64f: reg<aie2p.mbms x4>) asm {"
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
    # Load O_00 (op+0) and O_01 (op+256) into FP32 accumulators
    e("  %o0l = vlda.512.bf16x32 %op, 0")
    e("  %o0h = vlda.512.bf16x32 %op, 64")
    e("  %o1l = vlda.512.bf16x32 %op, 256")
    e("  %o1h = vlda.512.bf16x32 %op, 320")
    e("  %o0fl = vconv.fp32.bf16 %o0l")
    e("  %o0fh = vconv.fp32.bf16 %o0h")
    e("  %o1fl = vconv.fp32.bf16 %o1l")
    e("  %o1fh = vconv.fp32.bf16 %o1h")
    e("  %c00_init = concat(%o0fl, %o0fh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %c01_init = concat(%o1fl, %o1fh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    # Pop QK blocks a0_0, _, a0_1, _, a0_2, _ from qkp (6 blocks = 432 B)
    e("  %qki = mov.load-fifo.pointer %qkp")
    e("  %qkposi = mova.fifo.position 0")
    e("  %qkf_p, %qkf_f, %qkf_pos = vlda.fill.512.empty %qki, %qkposi")
    e("  %qk0, %qp0, %qf0, %qpos0 = vlda.pop.bfp16ebs8.buffered64 %qkf_p, %qkf_f, %qkf_pos")
    e("  %qkd0, %qp1, %qf1, %qpos1 = vlda.pop.bfp16ebs8 %qp0, %qf0, %qpos0")
    e("  %qk1, %qp2, %qf2, %qpos2 = vlda.pop.bfp16ebs8 %qp1, %qf1, %qpos1")
    e("  %qkd1, %qp3, %qf3, %qpos3 = vlda.pop.bfp16ebs8 %qp2, %qf2, %qpos2")
    e("  %qk2, %qp4, %qf4, %qpos4 = vlda.pop.bfp16ebs8 %qp3, %qf3, %qpos3")
    # Load dec_m_blks[0..2]
    for mb in range(3):
        e(f"  %dl_{mb} = vlda.512.bf16x32 %dp, {mb * 128}")
        e(f"  %dh_{mb} = vlda.512.bf16x32 %dp, {mb * 128 + 64}")
        e(f"  %dv_{mb} = concat(%dl_{mb}, %dh_{mb}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %pst0 = mov.store-fifo.pointer %dstp")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    c00, c01 = "%c00_init", "%c01_init"
    for mb in range(3):
        yptr = ["%yp", "%yp1", "%yp2"][mb]
        for sv in range(2):
            tag = f"m{mb}_{sv}"
            off = sv * 128
            e(f"  %ul_{tag} = vlda.512.bf16x32 {yptr}, {off}")
            e(f"  %uh_{tag} = vlda.512.bf16x32 {yptr}, {off + 64}")
            # 1) Raw U transpose -> BFP8 -> accumulate into O (c00 for sv=0, c01 for sv=1)
            e(f"  %rtl_{tag} = vshuffle %ul_{tag}, %uh_{tag}, %m52")
            e(f"  %rth_{tag} = vshuffle %ul_{tag}, %uh_{tag}, %m53")
            e(f"  %rfl_{tag} = vconv.fp32.bf16 %rtl_{tag}")
            e(f"  %rfh_{tag} = vconv.fp32.bf16 %rth_{tag}")
            e(f"  %rac_{tag} = concat(%rfl_{tag}, %rfh_{tag}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            e(f"  %rb_{tag} = vconv.bfp16ebs8.fp32 %rac_{tag}")
            if sv == 0:
                e(f"  %nc00_{mb} = mma.bfp16ebs8.m8n8k8 {c00}, %qk{mb}, %rb_{tag}, %ctrl_mma")
                c00 = f"%nc00_{mb}"
            else:
                e(f"  %nc01_{mb} = mma.bfp16ebs8.m8n8k8 {c01}, %qk{mb}, %rb_{tag}, %ctrl_mma")
                c01 = f"%nc01_{mb}"
            # 2) Scaled U_dec -> transpose -> push to scr+2048 store-fifo
            e(f"  %uv_{tag} = concat(%ul_{tag}, %uh_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %ud_{tag} = mmul.bf16bf16.m8n8k1 %uv_{tag}, %dv_{mb}, %ctrl60")
            e(f"  %udl_{tag} = slice %ud_{tag}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %udh_{tag} = slice %ud_{tag}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bl_{tag} = vconv.bf16.fp32 %udl_{tag}")
            e(f"  %bh_{tag} = vconv.bf16.fp32 %udh_{tag}")
            e(f"  %tl_{tag} = vshuffle %bl_{tag}, %bh_{tag}, %m52")
            e(f"  %th_{tag} = vshuffle %bl_{tag}, %bh_{tag}, %m53")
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
    e(f"  %df_z0, %dp_z0, %dpos_z0 = vst.push.bfp16ebs8.from.fp32 {fp}, %z64f, {pp}, {posp}")
    e("  %df_z1, %dp_z1, %dpos_z1 = vst.push.bfp16ebs8.from.fp32 %df_z0, %z64f, %dp_z0, %dpos_z0")
    e("  %dff, %dpf, %dposf = vst.flush.512 %df_z1, %dp_z1, %dpos_z1")
    # Store updated O_00 (op+0) and O_01 (op+256)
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
    e("  %idh = vlda.512.bf16x32 %ip, 64")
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
        "%id_f: reg<aie2p.mbms x4>, %one64b: reg<aie2p.vec256 x4>, %neg1_64b: reg<aie2p.vec256 x4>) asm {"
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
    # Load L once
    e("  %ll = vlda.512.bf16x32 %lp, 0")
    e("  %lh = vlda.512.bf16x32 %lp, 64")
    e("  %lv = concat(%ll, %lh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    # L2 = L @ L
    _emit_bf16_to_bfp8_t("la", "%ll", "%lh", False)
    _emit_bf16_to_bfp8_t("lb", "%ll", "%lh", True)
    e("  %l2_f = mmul.bfp16ebs8.m8n8k8 %b_la, %b_lb, %ctrl")
    # T2 = I - L (in FP32 -> directly bfp8!)
    e("  %t2_f = mma.bf16bf16.m8n8k1 %id_f, %lv, %neg1_64b, %m60")
    e("  %b_t2 = vconv.bfp16ebs8.fp32 %t2_f")
    # Convert L2 -> BF16 for I + L2 and L2^2
    e("  %l2lo = slice %l2_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %l2hi = slice %l2_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %l2bl = vconv.bf16.fp32 %l2lo")
    e("  %l2bh = vconv.bf16.fp32 %l2hi")
    e("  %l2v = concat(%l2bl, %l2bh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    # T3 = I + L2 -> transpose -> bfp8
    e("  %t3_f = mma.bf16bf16.m8n8k1 %id_f, %l2v, %one64b, %m60")
    e("  %t3lo = slice %t3_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t3hi = slice %t3_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t3bl = vconv.bf16.fp32 %t3lo")
    e("  %t3bh = vconv.bf16.fp32 %t3hi")
    _emit_bf16_to_bfp8_t("t3", "%t3bl", "%t3bh", True)
    # T0 = T2 @ T3 = (I - L)(I + L2)
    e("  %t0_f = mmul.bfp16ebs8.m8n8k8 %b_t2, %b_t3, %ctrl")
    e("  %b_t0 = vconv.bfp16ebs8.fp32 %t0_f")
    # L4 = L2 @ L2
    _emit_bf16_to_bfp8_t("l2a", "%l2bl", "%l2bh", False)
    _emit_bf16_to_bfp8_t("l2b", "%l2bl", "%l2bh", True)
    e("  %l4_f = mmul.bfp16ebs8.m8n8k8 %b_l2a, %b_l2b, %ctrl")
    e("  %l4lo = slice %l4_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %l4hi = slice %l4_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %l4bl = vconv.bf16.fp32 %l4lo")
    e("  %l4bh = vconv.bf16.fp32 %l4hi")
    e("  %l4v = concat(%l4bl, %l4bh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    # T4 = I + L4 -> transpose -> bfp8
    e("  %t4_f = mma.bf16bf16.m8n8k1 %id_f, %l4v, %one64b, %m60")
    e("  %t4lo = slice %t4_f[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t4hi = slice %t4_f[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %t4bl = vconv.bf16.fp32 %t4lo")
    e("  %t4bh = vconv.bf16.fp32 %t4hi")
    _emit_bf16_to_bfp8_t("t4", "%t4bl", "%t4bh", True)
    # M_d = T0 @ T4 -> BF16 store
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

    # In-register 24x24 off-diagonal inverse: M10, M21, M20 with ZERO T0/T1 SRAM round-trips!
    # m_blks centered at 22528 + 512 = 23040 -> slots 0..11 at -512, -384, -256, -128, 0, 128, 256, 384, 512(use p_hi)...
    # Center p_lo at 22528+512=23040 (slots 0..7 at -512..+384), p_hi at 22528+1024=23552 (slots 8..11 at 0..+384)!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @inv_offdiag_24x24_low("
        "%base: reg<aie2p.ep>, %neg1_64b: reg<aie2p.vec256 x4>) asm {"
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
        e(f"  %ld_{tag}h = vlda.512.bf16x32 {ptr}, {off + 64}")
        _emit_bf16_to_bfp8_t(tag, f"%ld_{tag}l", f"%ld_{tag}h", transpose)
    def _acc_to_bfp8_t(tag, acc):
        e(f"  %lo_{tag} = slice {acc}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %hi_{tag} = slice {acc}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %bl_{tag} = vconv.bf16.fp32 %lo_{tag}")
        e(f"  %bh_{tag} = vconv.bf16.fp32 %hi_{tag}")
        _emit_bf16_to_bfp8_t(tag, f"%bl_{tag}", f"%bh_{tag}", True)
    def _neg_store(tag, acc, ptr, off):
        e(f"  %lo_{tag} = slice {acc}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %hi_{tag} = slice {acc}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %bl_{tag} = vconv.bf16.fp32 %lo_{tag}")
        e(f"  %bh_{tag} = vconv.bf16.fp32 %hi_{tag}")
        e(f"  %bv_{tag} = concat(%bl_{tag}, %bh_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %nf_{tag} = mmul.bf16bf16.m8n8k1 %bv_{tag}, %neg1_64b, %m60")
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
    # Half 0: W_Q_bfp8 (4,608 B) + Y_bf16 (3,072 B) + meta_128B (128 B) = 7,808 B
    # Ends with a view store to %hv_dst[1936] so channel.publish cannot hoist above copy_128b_n!
    e(f"func.def inline @gdp_pack_ho_half0(%scratch: buffer, %ho_buf: buffer, %hv_dst: view<{HO_HALF_I32}xi32>) {{")
    e("  %o_aux = index.constant 20480 : offset")
    e("  %o_sc_beta = index.constant 26624 : offset")
    e("  %o_sc_ieg = index.constant 26880 : offset")
    e("  %o_meta = index.constant 7680 : offset")
    e("  %aux_f32 = buffer.view %scratch[%o_aux] : buffer -> view<512xf32>")
    e("  %sc_beta = buffer.view %scratch[%o_sc_beta] : buffer -> view<64xbf16>")
    e("  %sc_ieg = buffer.view %scratch[%o_sc_ieg] : buffer -> view<64xbf16>")
    e("  %ho_meta_bf = buffer.view %ho_buf[%o_meta] : buffer -> view<64xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c231 = index.constant 231 : index")
    e("  %c1936 = index.constant 1936 : index")
    e("  %i_sbfp = scalar.constant 11264 : i32")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i9 = scalar.constant 9 : i32")
    e("  low.invoke @copy_512b_n(%scratch, %i_sbfp, %ho_buf, %i0, %i9) : (buffer, i32, buffer, i32, i32)")
    e("  %i8192 = scalar.constant 8192 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i6 = scalar.constant 6 : i32")
    e("  low.invoke @copy_512b_n(%scratch, %i8192, %ho_buf, %i4608, %i6) : (buffer, i32, buffer, i32, i32)")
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

    # Half 1: K_T_bfp8 (4,608 B) + QK_bfp8 (576 B) + gate_bf16 (1,024 B) -> 6,208 B in 7,808 B pkt
    # Ends with a view store to %hv_dst so channel.publish cannot be hoisted above copy_128b_n!
    e(f"func.def inline @gdp_pack_ho_half1(%scratch: buffer, %ho_buf: buffer, %hv_dst: view<{HO_HALF_I32}xi32>) {{")
    e("  %i_kt = scalar.constant 15872 : i32")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i9 = scalar.constant 9 : i32")
    e("  low.invoke @copy_512b_n(%scratch, %i_kt, %ho_buf, %i0, %i9) : (buffer, i32, buffer, i32, i32)")
    e("  %i4096 = scalar.constant 4096 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e("  low.invoke @copy_512b_n(%scratch, %i4096, %ho_buf, %i4608, %i2) : (buffer, i32, buffer, i32, i32)")
    e("  %o_gate = index.constant 21504 : offset")
    e("  %gate_i32 = buffer.view %scratch[%o_gate] : buffer -> view<256xi32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c1296 = index.constant 1296 : index")  # 5184 / 4 = 1296
    e("  scf.for %gi = [%c0 to %c256 step %c16] {")
    e("    %gv = vector.load %gate_i32[%gi] : view<256xi32> -> vector<16xi32>")
    e("    %dg = index.add %c1296, %gi : index")
    e(f"    vector.store %gv, %hv_dst[%dg] : vector<16xi32>, view<{HO_HALF_I32}xi32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_c5_wy_part2_helpers(L: list[str]) -> None:
    e = L.append
    # Phase 2A (Half 0): broadcast dec_m_blks, compute U = Y - W@S -> u_buf, O_0 = Q@S*veg -> scr[0..2048),
    # then read exp_end from %v0_src[1936] AFTER vb2 loop so channel.release cannot hoist above mma/wy2sub!
    e(
        "func.def inline @c5_wy2_half0("
        f"%s_buf: buffer, %ho_buf: buffer, %v0_src: view<{HO_HALF_I32}xi32>, %u_buf: buffer, %scr: buffer) -> (f32) {{"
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
    e("  %neg1_64b = vector.splatf -1.0 : vector<64xbf16>")
    e("  %z64f = vector.splatf 0.0 : vector<64xf32>")

    e("  scf.for %mb = [%c0 to %c4 step %c1] {")
    e("    %mb_i = index.cast %mb : index to i32")
    e("    %mb_hi = scalar.shrui %mb_i, %i1 : i32")
    e("    %mb_lo = scalar.andi %mb_i, %i1 : i32")
    e("    %s_o0 = scalar.muli %mb_hi, %i32 : i32")
    e("    %s_off = scalar.addi %i7680, %s_o0 : i32")
    e("    %d_o0 = scalar.muli %mb_i, %i128 : i32")
    e("    %d_off = scalar.addi %i2624, %d_o0 : i32")
    e("    %smode = scalar.addi %i8, %mb_lo : i32")
    e("    low.invoke @bcast_row_8x8(%ho_buf, %s_off, %scr, %d_off, %smode) : (buffer, i32, buffer, i32, i32)")
    e("  }")
    e("  %veg_8x8 = vector.load %dec_m_blks[%c3, %c0] : view<4x64xbf16> -> vector<64xbf16>")

    e("  scf.for %vb2 = [%c0 to %c4 step %c1] {")
    e("    %vb2_i = index.cast %vb2 : index to i32")
    e("    %sb0 = scalar.muli %vb2_i, %i2304 : i32")
    e("    %u_off = scalar.muli %vb2_i, %i768 : i32")
    e("    %y_off = scalar.addi %i4608, %u_off : i32")
    e("    %o_boff = scalar.muli %vb2_i, %i512 : i32")
    e("    scf.for %wp = [%c0 to %c2 step %c1] {")
    e("      %wp_i = index.cast %wp : index to i32")
    e("      %ao1 = scalar.muli %wp_i, %i2304 : i32")
    e("      low.invoke @c5_mma128_fused_low(%ho_buf, %ao1, %s_buf, %sb0, %y_off, %u_buf, %u_off, %scr, %o_boff, %veg_8x8, %neg1_64b, %z64f, %wp_i) : (buffer, i32, buffer, i32, i32, buffer, i32, buffer, i32, vector<64xbf16>, vector<64xbf16>, vector<64xf32>, i32)")
    e("    }")
    e("  }")
    e(f"  %ee_i32 = view.load %v0_src[%c1936] : view<{HO_HALF_I32}xi32> -> i32")
    e("  %exp_end = scalar.bitcast %ee_i32 : i32 to f32")
    e("  func.return %exp_end : f32")
    e("}")
    e("")

    # Phase 2B (Half 1): O += QK@U, S = dec*S + U_dec^T @ K_T, gather_o_4tok, 2-way interleaved GroupRMSNorm!
    # Reads gate from %v1_src (the channel.acquire view) AFTER vb2 loop into dead %u_buf so channel.release cannot hoist!
    e(
        "func.def inline @c5_wy2_half1("
        f"%s_buf: buffer, %ho_buf: buffer, %v1_src: view<{HO_HALF_I32}xi32>, %u_buf: buffer, %scr: buffer, "
        "%out_buf: buffer, %out_bf16_off: index, %von_idx: index, %exp_end: f32) {"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c1296 = index.constant 1296 : index")
    e("  %o_u0 = index.constant 0 : offset")
    e("  %o_pblk = index.constant 2048 : offset")
    e("  %o_id = index.constant 3136 : offset")
    e("  %o_von0 = index.constant 3264 : offset")
    e("  %sz_von = index.constant 128 : offset")
    e("  %o_von_rel = index.scale %von_idx, %sz_von : index, offset -> offset")
    e("  %o_von = index.add %o_von0, %o_von_rel : offset")
    e("  %o_gate_ho = index.constant 5184 : offset")
    e("  %u_gate_i32 = buffer.view %u_buf[%o_u0] : buffer -> view<256xi32>")
    e("  %ho_gate_bf = buffer.view %ho_buf[%o_gate_ho] : buffer -> view<512xbf16>")
    e("  %pblk = buffer.view %scr[%o_pblk] : buffer -> view<8x64xbf16>")
    e("  %id_v_view = buffer.view %scr[%o_id] : buffer -> view<64xbf16>")
    e("  %von_view = buffer.view %scr[%o_von] : buffer -> view<64xbf16>")
    e("  %o_out0 = index.constant 0 : offset")
    e("  %out_bf = buffer.view %out_buf[%o_out0] : buffer -> view<2048xbf16>")

    e("  %i0 = scalar.constant 0 : i32")
    e("  %i64 = scalar.constant 64 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i768 = scalar.constant 768 : i32")
    e("  %i2048 = scalar.constant 2048 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i2560 = scalar.constant 2560 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %z64f = vector.splatf 0.0 : vector<64xf32>")
    e("  %ones64f = vector.splatf 1.0 : vector<64xf32>")

    e("  %vee = low.invoke @f32_to_splat64_bf16(%exp_end) : (f32) -> (vector<64xbf16>)")
    e("  %id_v = vector.load %id_v_view[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  %diag_dec_f = low.invoke @vmul_bf16x64_f32(%id_v, %vee) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")

    e("  scf.for %vb2 = [%c0 to %c4 step %c1] {")
    e("    %vb2_i = index.cast %vb2 : index to i32")
    e("    %sb0 = scalar.muli %vb2_i, %i2304 : i32")
    e("    %u_off = scalar.muli %vb2_i, %i768 : i32")
    e("    %o_boff = scalar.muli %vb2_i, %i512 : i32")
    e("    low.invoke @c5_qk_u_and_pack_udec_low(%u_buf, %u_off, %ho_buf, %i4608, %scr, %o_boff, %z64f) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("    low.invoke @s_decay_mma_k24_bfp8(%scr, %i2048, %ho_buf, %i0, %s_buf, %sb0, %diag_dec_f) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("  }")

    e("  low.invoke @gather_o_4tok(%scr, %i0, %scr, %i2048) : (buffer, i32, buffer, i32)")
    e("  low.invoke @gather_o_4tok(%scr, %i64, %scr, %i2560) : (buffer, i32, buffer, i32)")
    e("  %gn_eps64 = scalar.constant 0.08192 : f32")
    e("  %von_b = vector.load %von_view[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  scf.for %t = [%c0 to %c8 step %c2] {")
    e("    %tp1 = index.add %t, %c1 : index")
    e("    %of_b0 = vector.load %pblk[%t, %c0] : view<8x64xbf16> -> vector<64xbf16>")
    e("    %of_b1 = vector.load %pblk[%tp1, %c0] : view<8x64xbf16> -> vector<64xbf16>")
    e("    %oo0 = index.mul %t, %c64 : index")
    e("    %oo1 = index.add %oo0, %c64 : index")
    e("    %sg_b0 = vector.load %ho_gate_bf[%oo0] : view<512xbf16> -> vector<64xbf16>")
    e("    %sg_b1 = vector.load %ho_gate_bf[%oo1] : view<512xbf16> -> vector<64xbf16>")
    e("    %gated0 = low.invoke @vmul_bf16x64_f32(%of_b0, %sg_b0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gated1 = low.invoke @vmul_bf16x64_f32(%of_b1, %sg_b1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gated_b0 = low.invoke @vtrunc_f32x64_bf16(%gated0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gated_b1 = low.invoke @vtrunc_f32x64_bf16(%gated1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gsq0 = low.invoke @vmul_bf16x64_f32(%gated_b0, %gated_b0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gsq1 = low.invoke @vmul_bf16x64_f32(%gated_b1, %gated_b1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gvar0 = low.invoke @vsum64_f32_low(%gsq0, %gn_eps64, %ones64f) : (vector<64xf32>, f32, vector<64xf32>) -> (f32)")
    e("    %gvar1 = low.invoke @vsum64_f32_low(%gsq1, %gn_eps64, %ones64f) : (vector<64xf32>, f32, vector<64xf32>) -> (f32)")
    e("    %grs0 = scalar.rsqrtf<afn> %gvar0 : f32")
    e("    %grs1 = scalar.rsqrtf<afn> %gvar1 : f32")
    e("    %vgrs0 = low.invoke @f32_to_splat64_bf16(%grs0) : (f32) -> (vector<64xbf16>)")
    e("    %vgrs1 = low.invoke @f32_to_splat64_bf16(%grs1) : (f32) -> (vector<64xbf16>)")
    e("    %sc0 = low.invoke @vmul_bf16x64_f32(%von_b, %vgrs0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sc1 = low.invoke @vmul_bf16x64_f32(%von_b, %vgrs1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vsc0 = low.invoke @vtrunc_f32x64_bf16(%sc0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %vsc1 = low.invoke @vtrunc_f32x64_bf16(%sc1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gn0 = low.invoke @vmul_bf16x64_f32(%gated_b0, %vsc0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gn1 = low.invoke @vmul_bf16x64_f32(%gated_b1, %vsc1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gn0_b = low.invoke @vtrunc_f32x64_bf16(%gn0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gn1_b = low.invoke @vtrunc_f32x64_bf16(%gn1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %od0 = index.add %out_bf16_off, %oo0 : index")
    e("    %od1 = index.add %out_bf16_off, %oo1 : index")
    e("    vector.store %gn0_b, %out_bf[%od0] : vector<64xbf16>, view<2048xbf16>")
    e("    vector.store %gn1_b, %out_bf[%od1] : vector<64xbf16>, view<2048xbf16>")
    e("  }")
    e(f"  %anti_hoist = view.load %v1_src[%c1296] : view<{HO_HALF_I32}xi32> -> i32")
    e("  view.store %anti_hoist, %u_gate_i32[%c0] : i32, view<256xi32>")
    e("  func.return")
    e("}")
    e("")


def _emit_32core_pipeline(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (GDP_CHUNK * OUT_CHUNKS_PER_PKT) == 0
    n_tok_grps = seq_len // IN_TOKS_PER_PKT
    n_out_y = seq_len // (GDP_CHUNK * OUT_CHUNKS_PER_PKT)
    n_chunks = n_out_y * 2
    n_out_pkts = n_out_y + S_OUT_PKTS
    n_in_pkts_col = HEADS_PER_COL * (HDR_PKTS_PER_HEAD + n_tok_grps)
    n_in_groups = HDR_PKTS_PER_HEAD + n_tok_grps
    n_ho_pkts_per_head = 1 + 2 * n_chunks  # 1 header + 2 halves per chunk!

    in_i32 = IN_PKT_BYTES // 4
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
    e(f"  %step = index.constant {IN_PKT_BYTES} : offset")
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
    e(f"  %sz_in2 = index.constant {2 * IN_PKT_BYTES} : offset")
    e(f"  %sz_out = index.constant {OUT_PKT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * OUT_PKT_BYTES} : offset")
    e(f"  %sz_pout = index.constant {pair_out_bytes} : offset")
    e(f"  %sz_ho = index.constant {HO_HALF_BYTES} : offset")
    e("  %sz_s = index.constant 9216 : offset")
    e("  %sz_scratch = index.constant 36992 : offset")
    e(f"  %sz_c5_scr = index.constant {C5_SCRATCH_BYTES} : offset")
    e(f"  %sz_c5_u = index.constant {C5_U_BYTES} : offset")

    for col in range(8):
        # Memtile [col, 1]
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_iv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_ich_{col} = channel.bind<fifo> %mt_iv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_o0_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_out2 : buffer")
        e(f"  %mt_ov0_{col} = buffer.view %mt_o0_{col}[%o] : buffer -> view<2x{out_i32}xi32>")
        e(f"  %mt_och0_{col} = channel.bind<fifo> %mt_ov0_{col}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")

        # Row 5 Consumer core [col, 5]: 2-slot pipelined (slot0 for r=0,2; slot1 for r=1) -> 62,848 B / 65,536 B!
        # r=2 (Row 4) is north-south neighbor -> Row 5 acquires %hoch_{h2} directly from Row 4 shared memory (0 DMA queues)!
        e(f"  %c5p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        for r in range(3):
            e(f"  %c5_s_{col}_{r} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_s : buffer")
            if r < 2:
                e(f"  %c5_hob_{col}_{r} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_ho : buffer")
                e(f"  %c5_hov_{col}_{r} = buffer.view %c5_hob_{col}_{r}[%o] : buffer -> view<1x{HO_HALF_I32}xi32>")
                e(f"  %c5_hoch_{col}_{r} = channel.bind<fifo> %c5_hov_{col}_{r}, %cap1 : view<1x{HO_HALF_I32}xi32>, index -> channel<{tho}>")
        for sl in range(2):
            e(f"  %c5_ub_{col}_{sl} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_c5_u : buffer")
            e(f"  %c5_scr_{col}_{sl} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_c5_scr : buffer")
        e(f"  %c5_o0b_{col} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_out : buffer")
        e(f"  %c5_o0v_{col} = buffer.view %c5_o0b_{col}[%o] : buffer -> view<1x{out_i32}xi32>")
        e(f"  %c5_o0ch_{col} = channel.bind<fifo> %c5_o0v_{col}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
        e(f"  %c5_outb_{col} = buffer.alloca<workgroup> pool(%c5p_{col}) align(64) %sz_pout : buffer")
        e(f"  %c5_outv_{col} = buffer.view %c5_outb_{col}[%o] : buffer -> view<1x{pair_out_i32}xi32>")
        e(f"  %c5_och_{col} = channel.bind<fifo> %c5_outv_{col}, %cap1 : view<1x{pair_out_i32}xi32>, index -> channel<{tpout}>")

        # Rows 2, 3, 4 Producer cores: scr (36,992) + 2x in (12,800) + 1x ho (7,808) = 57,600 B / 65,536 B!
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  %pool_{h} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %scrb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_scratch : buffer")
            e(f"  %inb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_in2 : buffer")
            e(f"  %inv_{h} = buffer.view %inb_{h}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %ich_{h} = channel.bind<fifo> %inv_{h}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %hob_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_ho : buffer")
            e(f"  %hov_{h} = buffer.view %hob_{h}[%o] : buffer -> view<1x{HO_HALF_I32}xi32>")
            e(f"  %hoch_{h} = channel.bind<fifo> %hov_{h}, %cap1 : view<1x{HO_HALF_I32}xi32>, index -> channel<{tho}>")

    # Data movement strands (all 1-to-1!)
    for col in range(8):
        hs = [col * 3 + r for r in range(3)]
        col_out_total = 3 * n_out_pkts * OUT_PKT_BYTES
        e(f"  %ci_off_{col} = index.constant {col * n_in_pkts_col * IN_PKT_BYTES} : offset")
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
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{ func.call @gdp_pair_egress(%yg, %cop_off_{col}, %c5_och_{col}) : (buffer, offset, channel<{tpout}>) }}")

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
            e("    scf.for %hi = [%c0 to %c2112 step %c64] {")
            e("      vector.store %z64b, %hist_v[%hi] : vector<64xbf16>, view<2112xbf16>")
            e("    }")
            e(f"    %cw_i32 = buffer.view %scrb_{h}[%o_cw] : buffer -> view<1408xi32>")
            e(f"    %aux_i32 = buffer.view %scrb_{h}[%o_aux] : buffer -> view<512xi32>")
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
            # Init I_8x8 in m_blks[15] once
            e(f"    %m_blks_init = buffer.view %scrb_{h}[%o_m] : buffer -> view<16x64xbf16>")
            e("    vector.store %z64b, %m_blks_init[%c15, %c0] : vector<64xbf16>, view<16x64xbf16>")
            e("    scf.for %ir = [%c0 to %c8 step %c1] {")
            e("      %id_i = index.mul %ir, %c9 : index")
            e("      view.store %one_b, %m_blks_init[%c15, %id_i] : bf16, view<16x64xbf16>")
            e("    }")
            e("    scf.for %ck = [%c0 to %n_chunks step %c1] {")
            e("      scf.for %pk = [%c0 to %c2 step %c1] {")
            e(f"        %ir, %iv = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("        %tk_b = index.mul %pk, %c4 : index")
            e("        %in_slot = index.sub %c1, %pk : index")
            e(f"        func.call @gdp_prep_4tok(%inb_{h}, %in_slot, %scrb_{h}, %tk_b) : (buffer, index, buffer, index)")
            e(f"        channel.release %ir : read<{tin}>")
            e("      }")
            e(f"      func.call @gdp_chunk_meta(%scrb_{h}) : (buffer)")
            e(f"      func.call @gdp_wy_part1(%scrb_{h}) : (buffer)")
            e(f"      %hw_a, %hv_a = channel.reserve %hoch_{h} : channel<{tho}> -> (write<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"      func.call @gdp_pack_ho_half0(%scrb_{h}, %hob_{h}, %hv_a) : (buffer, buffer, view<{HO_HALF_I32}xi32>)")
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
            e(f"      view.store %one_b, %id_v_init_{sl}[%id_i] : bf16, view<64xbf16>")
        e("    }")
        for r in range(3):
            ho_ch = f"%c5_hoch_{col}_{r}" if r < 2 else f"%hoch_{col * 3 + 2}"
            ho_buf = f"%c5_hob_{col}_{r}" if r < 2 else f"%hob_{col * 3 + 2}"
            sl = 1 if r == 1 else 0
            e(f"    %hr_{r}, %hv_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"    %ho_hdr_bf_{r} = buffer.view {ho_buf}[%o] : buffer -> view<64xbf16>")
            e(f"    %von_off_{r} = index.constant {3264 + r * 128} : offset")
            e(f"    %von_dst_{r} = buffer.view %c5_scr_{col}_{sl}[%von_off_{r}] : buffer -> view<64xbf16>")
            e(f"    %von_v_{r} = vector.load %ho_hdr_bf_{r}[%c0] : view<64xbf16> -> vector<64xbf16>")
            e(f"    vector.store %von_v_{r}, %von_dst_{r}[%c0] : vector<64xbf16>, view<64xbf16>")
            e(f"    channel.release %hr_{r} : read<{tho}>")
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
            e(f"        %a0_{r}, %v0_{r} = channel.acquire {ho_ch} : channel<{tho}> -> (read<{tho}>, view<{HO_HALF_I32}xi32>)")
            e(f"        %ee_{r} = func.call @c5_wy2_half0(%c5_s_{col}_{r}, {ho_buf}, %v0_{r}, %c5_ub_{col}_{sl}, %c5_scr_{col}_{sl}) : (buffer, buffer, view<{HO_HALF_I32}xi32>, buffer, buffer) -> (f32)")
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

        emit_h0(0, 0)
        emit_h0(1, 1)
        emit_h1(0, 0)
        emit_h0(2, 0)
        emit_h1(1, 1)
        emit_h1(2, 0)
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


def generate_gdp_fast32_module(seq_len: int = 2048) -> str:
    L: list[str] = []
    e = L.append
    e(f"// Stage-3 32-Core (24 Producer + 8 Consumer) AIE2P Chunkwise WY GDP Prefill (L={seq_len})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    g24._emit_fast24_low_ops(L, "tile")
    _emit_extra_low_ops(L, "tile")
    g24._emit_fast24_math_helpers(L)
    ch_lines: list[str] = []
    g24._emit_fast24_chunk_helpers(ch_lines)
    # Replace the 19-call inv19 table loop in @gdp_wy_part1 with in-register @inv_diag_8x8_low (3x) + @inv_offdiag_24x24_low (1x)!
    skip_inv = False
    for cl in ch_lines:
        if "scf.for %op = [%c0 to %c19 step %c1]" in cl:
            skip_inv = True
            L.append("  %im_0 = scalar.constant 22528 : i32")
            L.append("  %im_2 = scalar.constant 22784 : i32")
            L.append("  %im_5 = scalar.constant 23168 : i32")
            L.append("  %im_6 = scalar.constant 23296 : i32")
            L.append("  %im_8 = scalar.constant 23552 : i32")
            L.append("  %im_11 = scalar.constant 23936 : i32")
            L.append("  low.invoke @inv_diag_8x8_low(%scratch, %im_0, %im_6, %id_f, %one64b, %neg1_64b) : (buffer, i32, i32, vector<64xf32>, vector<64xbf16>, vector<64xbf16>)")
            L.append("  low.invoke @inv_diag_8x8_low(%scratch, %im_2, %im_8, %id_f, %one64b, %neg1_64b) : (buffer, i32, i32, vector<64xf32>, vector<64xbf16>, vector<64xbf16>)")
            L.append("  low.invoke @inv_diag_8x8_low(%scratch, %im_5, %im_11, %id_f, %one64b, %neg1_64b) : (buffer, i32, i32, vector<64xf32>, vector<64xbf16>, vector<64xbf16>)")
            L.append("  low.invoke @inv_offdiag_24x24_low(%scratch, %neg1_64b) : (buffer, vector<64xbf16>)")
            continue
        if skip_inv:
            if cl.strip() == "}":
                skip_inv = False
            continue
        L.append(cl)
    _emit_pack_handoff_helpers(L)
    _emit_c5_wy_part2_helpers(L)
    _emit_32core_pipeline(L, seq_len, "nc16_gdp_fused_24core")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for L in (512, 2048):
        src = generate_gdp_fast32_module(seq_len=L)
        p = args.out_dir / f"nc16_4k_gdp_{L}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
