#!/usr/bin/env python3
"""Ultra-fast 32-core AIE2P 12-bit sign-fused HUF_PAIR W2 decoder (1-dispatch/expert, direct GEMM-B).

Key architectural breakthroughs over V1/V2 single-stream 10-bit decoder:
  1. 12-bit sign-fused LUT (2 contexts x 4096 x u32 = 32 KiB) streamed once via `channel.fanout`
     to all 32 tiles (0x DRAM duplication).
  2. 4-way interleaved 2-pass column decoder (cols 0..3 -> 3 KiB L1 scratch `lo_tmp`, then cols 4..7
     + combine + direct `bfp16ebs8` emit!):
     - All 4 columns in a pass share ONE `lut_ptr` per row-pair `rp` -> ZERO per-lane context offset adds!
     - `v_bp` vector computes `(bof, sh_lo, sh_hi)` on `mv` slot in parallel with `alu` shifts.
     - 4 independent column bitstreams hide 100% of AIE2P's 7-cycle L1 `lda` latency with 0 spills!
     - Zero transpose needed: decoded bytes `(e0..e7)` at row-pair `rp` directly form the 8-byte
       mantissa blocks of rows `2*rp` and `2*rp+1`!
  3. 1-dispatch/expert across 32 cores (16 `step8`s/core = 512 `step8`s = 4,096 cols, 49,152 pairs/core),
     emitting exact `[768, 9 B] = 6,912 B` per `step8` in `[6_col, 8_st, 16_r, 9_B]` order!

Core L1 SRAM budget (<= 64 KiB):
  - ev core: 32,768 (LUT) + 12,288 (in cap=2) + 13,824 (out cap=2) + 3,072 (lo_tmp) = 61,952 B (60.5 KiB)
  - od core: 32,768 (LUT) + 6,912 (out cap=1) + 3,072 (lo_tmp) = 42,752 B (41.75 KiB)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import numpy as np

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

W2_LUT_BYTES = 32768            # 2 contexts x 4096 x u32
W2_COL_STR_BYTES = 640          # >= 576 B worst-case (384 pairs * 12 bits) + 64 B pad
W2_HDR_BYTES = 1024             # [0..768): e_val[768], [768..816): ctx_bits[12 x u32], [816..1024): pad
W2_STEP8_IN_BYTES = W2_HDR_BYTES + 8 * W2_COL_STR_BYTES  # 6,144 B
W2_STEP8_OUT_BYTES = 768 * 9    # 6,912 B = [6_col, 8_st, 16_r, 9_B]
W2_LO_TMP_BYTES = 384 * 8       # 3,072 B = [384_rp, 2_u32 (lo_lo, lo_hi)]
W2_STEP8_PER_CORE = 16          # 32 cores x 16 = 512 step8s = 4,096 K columns
W2_GEMM_B_ACTIVE_BYTES = 512 * W2_STEP8_OUT_BYTES  # 3,538,944 B (cols 0..5)


def _emit_w2_pass1_lo_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Pass 1: 4-way interleaved decode of columns 0..3 -> 3,072 B L1 scratch `lo_tmp` (384 x 2 u32)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%lo_tmp: reg<aie2p.ep>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_3 = mova.i32 3")
    e("  %c_8 = mova.i32 8")
    e("  %c_14 = mova.i32 14")
    e("  %c_16 = mova.i32 16")
    e("  %c_24 = mova.i32 24")
    e("  %c_31 = mova.i32 31")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n8 = mova.i32 -8")
    e("  %c_n24 = mova.i32 -24")
    e("  %c_m255 = mova.i32 255")
    e("  %c_m3ffc = mov.i32 16380")
    e("  %m16 = mova.modifier 16")
    e("  %m4 = mova.modifier 4")
    e("  %v_0 = vbcst.32 %c_0")
    e("  %v_2 = vbcst.32 %c_2")
    e("  %v_31 = vbcst.32 %c_31")

    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    # ctx_ptr = in_p + 768 (12 x u32 = 384 bits, 1 bit per rp!)
    e("  %in_cp0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_768 = mov.i32 768")
    e("  %m768 = mov.modifier %c_768")
    e("  %ctx_p0 = padda.modifier %in_cp0, %m768")

    # str_0..3 = in_p + 1024 + k * 640
    e("  %c_1024 = mov.i32 1024")
    e("  %m1024 = mov.modifier %c_1024")
    e("  %str_0 = padda.modifier %in_p, %m1024")
    e("  %c_640 = mov.i32 640")
    e("  %m640 = mov.modifier %c_640")
    e("  %str_0_cp = copy %str_0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_1 = padda.modifier %str_0_cp, %m640")
    e("  %str_1_cp = copy %str_1 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_2 = padda.modifier %str_1_cp, %m640")
    e("  %str_2_cp = copy %str_2 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_3 = padda.modifier %str_2_cp, %m640")

    # Outer loop: 12 words of 32 ctx bits = 384 row-pairs (inner loop: 16 iters x 2 rp = 32 rp!)
    e("  %n_cw = mova.i32 12")
    e("  low.br ^cw_loop(%n_cw: reg<aie2p.er>, %v_0: reg<aie2p.vec256 x2>, %ctx_p0: reg<aie2p.ep>, %lo_tmp: reg<aie2p.ep>)")
    e("^cw_loop(%rem_w: reg<aie2p.er>, %vbp_w: reg<aie2p.vec256 x2>, %ctx_w: reg<aie2p.ep>, %lo_w: reg<aie2p.ep>):")
    e("  %dj0 = add.address-index.immediate %c_0, 0")
    e("  %cword = lda.i32.index %ctx_w, %dj0")
    e("  %n_pair = mova.i32 16")
    e("  low.br ^rp_loop(%n_pair: reg<aie2p.er>, %vbp_w: reg<aie2p.vec256 x2>, %cword: reg<aie2p.er>, %lo_w: reg<aie2p.ep>)")
    e("^rp_loop(%rem_p: reg<aie2p.er>, %vbp_c: reg<aie2p.vec256 x2>, %cw_c: reg<aie2p.er>, %lo_c: reg<aie2p.ep>):")

    # 2 row-pairs (rp0, rp1) per iteration across all 4 columns = 8 pairs/iter!
    # Compute shared ctx offset for rp0 (bit 0 of cw_c) and rp1 (bit 1 of cw_c)!
    e("  %cb0 = and %cw_c, %c_1")
    e("  %co0 = lshl %cb0, %c_14")
    e("  %cw_s1 = lshl %cw_c, %c_n1")
    e("  %cb1 = and %cw_s1, %c_1")
    e("  %co1 = lshl %cb1, %c_14")
    e("  %cw_n = lshl %cw_s1, %c_n1")

    # Vector bit-offset arithmetic on mv slot for all 4 columns
    e("  %vbof = vband %vbp_c, %v_31")
    e("  %vshl = vsub.32 %v_2, %vbof")
    e("  %vshh = vsub.32 %v_31, %vbof")

    # Phase A: stream loads for cols 0..3
    for k in range(4):
        lane = 12 + k
        e(f"  %bp_{k} = vextract.32.imm %vbp_c, {lane}")
        e(f"  %bo0_{k} = lshl %bp_{k}, %c_n3")
        e(f"  %bo_{k} = and %bo0_{k}, %c_n4")
        e(f"  %dj0_{k} = add.address-index.immediate %bo_{k}, 0")
        e(f"  %dj1_{k} = add.address-index.immediate %bo_{k}, 4")
        e(f"  %w0_{k} = lda.i32.index %str_{k}, %dj0_{k}")
        e(f"  %w1_{k} = lda.i32.index %str_{k}, %dj1_{k}")

    # Phase B: build win_s2 + rp0 LUT loads (all 4 cols share %co0!)
    for k in range(4):
        lane = 12 + k
        e(f"  %shl_{k} = vextract.32.imm %vshl, {lane}")
        e(f"  %shh_{k} = vextract.32.imm %vshh, {lane}")
        e(f"  %lo_{k} = lshl %w0_{k}, %shl_{k}")
        e(f"  %w1s_{k} = lshl %w1_{k}, %c_3")
        e(f"  %hi_{k} = lshl %w1s_{k}, %shh_{k}")
        e(f"  %win_{k} = or %lo_{k}, %hi_{k}")
        e(f"  %o0a_{k} = and %win_{k}, %c_m3ffc")
        e(f"  %o0_{k} = add.nc %o0a_{k}, %co0")
        e(f"  %djl0_{k} = add.address-index.immediate %o0_{k}, 0")
        e(f"  %e0_{k} = lda.i32.index %lut_base, %djl0_{k}")

    # Phase C: rp0 advance + rp1 LUT loads (all 4 cols share %co1!)
    for k in range(4):
        e(f"  %nt0_{k} = ashl %e0_{k}, %c_n24")
        e(f"  %winb_{k} = lshl %win_{k}, %nt0_{k}")
        e(f"  %o1a_{k} = and %winb_{k}, %c_m3ffc")
        e(f"  %o1_{k} = add.nc %o1a_{k}, %co1")
        e(f"  %djl1_{k} = add.address-index.immediate %o1_{k}, 0")
        e(f"  %e1_{k} = lda.i32.index %lut_base, %djl1_{k}")

    # Phase D: rp1 advance + v_bp update + pack 4 cols into 4 u32 words via vpush.hi.8 (0 alu!)
    #   word 0 = lo_lo[rp0] = [e0_0.lo, e0_1.lo, e0_2.lo, e0_3.lo]
    #   word 1 = lo_hi[rp0] = [e0_0.hi, e0_1.hi, e0_2.hi, e0_3.hi]
    #   word 2 = lo_lo[rp1] = [e1_0.lo, e1_1.lo, e1_2.lo, e1_3.lo]
    #   word 3 = lo_hi[rp1] = [e1_0.hi, e1_1.hi, e1_2.hi, e1_3.hi]
    for k in range(4):
        e(f"  %nt1_{k} = ashl %e1_{k}, %c_n24")
        e(f"  %nt01_{k} = add.nc %nt0_{k}, %nt1_{k}")
        prev_nt = "%v_0" if k == 0 else f"%vnt_{k - 1}"
        e(f"  %vnt_{k} = vpush.hi.32 {prev_nt}, %nt01_{k}")
    e("  %vbp_n = vsub.32 %vbp_c, %vnt_3")

    cur_vp = "%v_0"
    for k in range(4):
        e(f"  %vp0_{k} = vpush.hi.8 {cur_vp}, %e0_{k}")
        cur_vp = f"%vp0_{k}"
    for k in range(4):
        e(f"  %e0h_{k} = lshl %e0_{k}, %c_n8")
        e(f"  %vp1_{k} = vpush.hi.8 {cur_vp}, %e0h_{k}")
        cur_vp = f"%vp1_{k}"
    for k in range(4):
        e(f"  %vp2_{k} = vpush.hi.8 {cur_vp}, %e1_{k}")
        cur_vp = f"%vp2_{k}"
    for k in range(4):
        e(f"  %e1h_{k} = lshl %e1_{k}, %c_n8")
        e(f"  %vp3_{k} = vpush.hi.8 {cur_vp}, %e1h_{k}")
        cur_vp = f"%vp3_{k}"

    for wi in range(4):
        e(f"  %lw_{wi} = vextract.32.imm {cur_vp}, {12 + wi}")
        e(f"  st %lw_{wi}, %lo_c, {wi * 4}")

    e("  %lo_n = padda.modifier %lo_c, %m16")
    e("  %rem_pn = add.nc.immediate %rem_p, -1")
    e("  low.cond_br %rem_pn, ^rp_cont, ^rp_done : reg<aie2p.er>")
    e("^rp_cont:")
    e("  low.br ^rp_loop(%rem_pn: reg<aie2p.er>, %vbp_n: reg<aie2p.vec256 x2>, %cw_n: reg<aie2p.er>, %lo_n: reg<aie2p.ep>)")
    e("^rp_done:")
    e("  %ctx_wn = padda.modifier %ctx_w, %m4")
    e("  %rem_wn = add.nc.immediate %rem_w, -1")
    e("  low.cond_br %rem_wn, ^cw_cont, ^cw_done : reg<aie2p.er>")
    e("^cw_cont:")
    e("  low.br ^cw_loop(%rem_wn: reg<aie2p.er>, %vbp_n: reg<aie2p.vec256 x2>, %ctx_wn: reg<aie2p.ep>, %lo_n: reg<aie2p.ep>)")
    e("^cw_done:")
    e("  return")
    e("}")


def _emit_w2_pass2_hi_emit_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Pass 2: 4-way interleaved decode of columns 4..7 + combine with `lo_tmp` -> emit 6,912 B GEMM-B."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%lo_tmp: reg<aie2p.ep>, %out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_3 = mova.i32 3")
    e("  %c_14 = mova.i32 14")
    e("  %c_31 = mova.i32 31")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n8 = mova.i32 -8")
    e("  %c_n24 = mova.i32 -24")
    e("  %c_m3ffc = mov.i32 16380")
    e("  %m16 = mova.modifier 16")
    e("  %m32 = mova.modifier 32")
    e("  %m4 = mova.modifier 4")
    e("  %v_0 = vbcst.32 %c_0")
    e("  %v_2 = vbcst.32 %c_2")
    e("  %v_31 = vbcst.32 %c_31")

    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %sc_p0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %in_cp0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_768 = mov.i32 768")
    e("  %m768 = mov.modifier %c_768")
    e("  %ctx_p0 = padda.modifier %in_cp0, %m768")

    # str_4..7 = in_p + 1024 + 4*640 + k*640 = in_p + 3584 + k*640
    e("  %c_3584 = mov.i32 3584")
    e("  %m3584 = mov.modifier %c_3584")
    e("  %str_0 = padda.modifier %in_p, %m3584")
    e("  %c_640 = mov.i32 640")
    e("  %m640 = mov.modifier %c_640")
    e("  %str_0_cp = copy %str_0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_1 = padda.modifier %str_0_cp, %m640")
    e("  %str_1_cp = copy %str_1 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_2 = padda.modifier %str_1_cp, %m640")
    e("  %str_2_cp = copy %str_2 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_3 = padda.modifier %str_2_cp, %m640")

    e("  %m_os = mov.modifier %out_slot_off")
    e("  %out_p0 = padda.modifier %out_base, %m_os")

    e("  %n_cw = mova.i32 12")
    e(
        "  low.br ^cw_loop(%n_cw: reg<aie2p.er>, %v_0: reg<aie2p.vec256 x2>, "
        "%ctx_p0: reg<aie2p.ep>, %sc_p0: reg<aie2p.ep>, %lo_tmp: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>)"
    )
    e(
        "^cw_loop(%rem_w: reg<aie2p.er>, %vbp_w: reg<aie2p.vec256 x2>, "
        "%ctx_w: reg<aie2p.ep>, %sc_w: reg<aie2p.ep>, %lo_w: reg<aie2p.ep>, %out_w: reg<aie2p.ep>):"
    )
    e("  %dj0 = add.address-index.immediate %c_0, 0")
    e("  %cword = lda.i32.index %ctx_w, %dj0")
    e("  %n_pair = mova.i32 16")
    e(
        "  low.br ^rp_loop(%n_pair: reg<aie2p.er>, %vbp_w: reg<aie2p.vec256 x2>, "
        "%cword: reg<aie2p.er>, %sc_w: reg<aie2p.ep>, %lo_w: reg<aie2p.ep>, %out_w: reg<aie2p.ep>)"
    )
    e(
        "^rp_loop(%rem_p: reg<aie2p.er>, %vbp_c: reg<aie2p.vec256 x2>, "
        "%cw_c: reg<aie2p.er>, %sc_c: reg<aie2p.ep>, %lo_c: reg<aie2p.ep>, %out_c: reg<aie2p.ep>):"
    )
    e("  %cb0 = and %cw_c, %c_1")
    e("  %co0 = lshl %cb0, %c_14")
    e("  %cw_s1 = lshl %cw_c, %c_n1")
    e("  %cb1 = and %cw_s1, %c_1")
    e("  %co1 = lshl %cb1, %c_14")
    e("  %cw_n = lshl %cw_s1, %c_n1")

    e("  %vbof = vband %vbp_c, %v_31")
    e("  %vshl = vsub.32 %v_2, %vbof")
    e("  %vshh = vsub.32 %v_31, %vbof")

    for k in range(4):
        lane = 12 + k
        e(f"  %bp_{k} = vextract.32.imm %vbp_c, {lane}")
        e(f"  %bo0_{k} = lshl %bp_{k}, %c_n3")
        e(f"  %bo_{k} = and %bo0_{k}, %c_n4")
        e(f"  %dj0_{k} = add.address-index.immediate %bo_{k}, 0")
        e(f"  %dj1_{k} = add.address-index.immediate %bo_{k}, 4")
        e(f"  %w0_{k} = lda.i32.index %str_{k}, %dj0_{k}")
        e(f"  %w1_{k} = lda.i32.index %str_{k}, %dj1_{k}")

    for k in range(4):
        lane = 12 + k
        e(f"  %shl_{k} = vextract.32.imm %vshl, {lane}")
        e(f"  %shh_{k} = vextract.32.imm %vshh, {lane}")
        e(f"  %lo_{k} = lshl %w0_{k}, %shl_{k}")
        e(f"  %w1s_{k} = lshl %w1_{k}, %c_3")
        e(f"  %hi_{k} = lshl %w1s_{k}, %shh_{k}")
        e(f"  %win_{k} = or %lo_{k}, %hi_{k}")
        e(f"  %o0a_{k} = and %win_{k}, %c_m3ffc")
        e(f"  %o0_{k} = add.nc %o0a_{k}, %co0")
        e(f"  %djl0_{k} = add.address-index.immediate %o0_{k}, 0")
        e(f"  %e0_{k} = lda.i32.index %lut_base, %djl0_{k}")

    for k in range(4):
        e(f"  %nt0_{k} = ashl %e0_{k}, %c_n24")
        e(f"  %winb_{k} = lshl %win_{k}, %nt0_{k}")
        e(f"  %o1a_{k} = and %winb_{k}, %c_m3ffc")
        e(f"  %o1_{k} = add.nc %o1a_{k}, %co1")
        e(f"  %djl1_{k} = add.address-index.immediate %o1_{k}, 0")
        e(f"  %e1_{k} = lda.i32.index %lut_base, %djl1_{k}")

    # Load 4 lo_tmp words + 4 e_val bytes while e1_0..3 are in flight!
    for wi in range(4):
        e(f"  %djt_{wi} = add.address-index.immediate %c_0, {wi * 4}")
        e(f"  %lt_{wi} = lda.i32.index %lo_c, %djt_{wi}")
        e(f"  %ev_{wi} = lda.u8 %sc_c, {wi}")

    for k in range(4):
        e(f"  %nt1_{k} = ashl %e1_{k}, %c_n24")
        e(f"  %nt01_{k} = add.nc %nt0_{k}, %nt1_{k}")
        prev_nt = "%v_0" if k == 0 else f"%vnt_{k - 1}"
        e(f"  %vnt_{k} = vpush.hi.32 {prev_nt}, %nt01_{k}")
    e("  %vbp_n = vsub.32 %vbp_c, %vnt_3")

    # Pack hi halves (cols 4..7) for the 4 rows via vpush.hi.8 into %vp3_3 (lanes 12..15)
    cur_vp = "%v_0"
    for k in range(4):
        e(f"  %vp0_{k} = vpush.hi.8 {cur_vp}, %e0_{k}")
        cur_vp = f"%vp0_{k}"
    for k in range(4):
        e(f"  %e0h_{k} = lshl %e0_{k}, %c_n8")
        e(f"  %vp1_{k} = vpush.hi.8 {cur_vp}, %e0h_{k}")
        cur_vp = f"%vp1_{k}"
    for k in range(4):
        e(f"  %vp2_{k} = vpush.hi.8 {cur_vp}, %e1_{k}")
        cur_vp = f"%vp2_{k}"
    for k in range(4):
        e(f"  %e1h_{k} = lshl %e1_{k}, %c_n8")
        e(f"  %vp3_{k} = vpush.hi.8 {cur_vp}, %e1h_{k}")
        cur_vp = f"%vp3_{k}"

    # Combine 4 rows x (e_out + lo32 + hi32 = 9 B) = 36 B -> 9 x st!
    cur_vo = "%v_0"
    for wi in range(4):
        e(f"  %ht_{wi} = vextract.32.imm {cur_vp}, {12 + wi}")
        e(f"  %mnz_{wi} = or %lt_{wi}, %ht_{wi}")
        e(f"  %sel_{wi} = copy %mnz_{wi} : reg<aie2p.er> -> reg<aie2p.mr27_select>")
        e(f"  %eo_{wi} = sel.eqz %ev_{wi}, %c_0, %sel_{wi}")
        e(f"  %vo_{wi}_e = vpush.hi.8 {cur_vo}, %eo_{wi}")
        e(f"  %vo_{wi}_l = vpush.hi.32 %vo_{wi}_e, %lt_{wi}")
        e(f"  %vo_{wi}_h = vpush.hi.32 %vo_{wi}_l, %ht_{wi}")
        cur_vo = f"%vo_{wi}_h"

    for wi in range(8):
        e(f"  %ow_{wi} = vextract.32.imm {cur_vo}, {7 + wi}")
        e(f"  st %ow_{wi}, %out_c, {wi * 4}")
    e("  %ow_8 = vextract.32.imm %vo_3_h, 15")
    e("  %out_c2 = padda.modifier %out_c, %m32")
    e("  st %ow_8, %out_c2, 0")
    e("  %out_n = padda.modifier %out_c2, %m4")

    e("  %lo_n = padda.modifier %lo_c, %m16")
    e("  %sc_n = padda.modifier %sc_c, %m4")
    e("  %rem_pn = add.nc.immediate %rem_p, -1")
    e("  low.cond_br %rem_pn, ^rp_cont, ^rp_done : reg<aie2p.er>")
    e("^rp_cont:")
    e(
        "  low.br ^rp_loop(%rem_pn: reg<aie2p.er>, %vbp_n: reg<aie2p.vec256 x2>, "
        "%cw_n: reg<aie2p.er>, %sc_n: reg<aie2p.ep>, %lo_n: reg<aie2p.ep>, %out_n: reg<aie2p.ep>)"
    )
    e("^rp_done:")
    e("  %ctx_wn = padda.modifier %ctx_w, %m4")
    e("  %rem_wn = add.nc.immediate %rem_w, -1")
    e("  low.cond_br %rem_wn, ^cw_cont, ^cw_done : reg<aie2p.er>")
    e("^cw_cont:")
    e(
        "  low.br ^cw_loop(%rem_wn: reg<aie2p.er>, %vbp_n: reg<aie2p.vec256 x2>, "
        "%ctx_wn: reg<aie2p.ep>, %sc_n: reg<aie2p.ep>, %lo_n: reg<aie2p.ep>, %out_n: reg<aie2p.ep>)"
    )
    e("^cw_done:")
    e("  return")
    e("}")


def _emit_copy_6912_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy of 6,912 B (108 x 64 B = 27 x 256 B)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m256 = mova.modifier 256")
    e("  %cnt = mova.i32 27")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(4):
        ld_op = "vlda.512.i32x16" if (i & 1) == 0 else "vldb.512.i32x16"
        e(f"  %v{i} = {ld_op} %sp, {i * 64}")
    for i in range(4):
        e(f"  vst.512.i32x16 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")


def generate_w2_fast_loom(kernel_name: str = "nc16_v7_huf_pair_w2_fast") -> str:
    """Generate 32-core 1-dispatch/expert HUF_PAIR W2 -> GEMM-B Loom IR."""
    lines: list[str] = []
    e = lines.append
    lut_i32 = W2_LUT_BYTES // 4         # 8,192
    in_i32 = W2_STEP8_IN_BYTES // 4     # 1,536
    out_i32 = W2_STEP8_OUT_BYTES // 4   # 1,728
    tlut = f"tile<{lut_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    pair_in_pkts = 2 * W2_STEP8_PER_CORE  # 32

    e("// 32-core AIE2P 12-bit sign-fused 4-way interleaved HUF_PAIR W2 -> GEMM-B decoder")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_w2_pass1_lo_uk(lines, "tile", "w2_pass1_lo")
    e("")
    _emit_w2_pass2_hi_emit_uk(lines, "tile", "w2_pass2_hi_emit")
    e("")
    _emit_copy_6912_uk(lines, "tile", "copy_6912")
    e("")

    e(f"func.def inline @w2_lut_ing(%src: buffer, %dst: channel<{tlut}>) {{")
    e("  %o = index.constant 0 : offset")
    e(f"  %ext = buffer.view %src[%o] : buffer -> view<{lut_i32}xi32>")
    e(f"  %w, %v = channel.reserve %dst : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    e(f"  %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{lut_i32}xi32> to view<{lut_i32}xi32> -> kernel.async.token")
    e("  %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("  kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"  channel.publish %w : write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @w2_lut_dist4(%src: channel<{tlut}>, "
        f"%d0: channel<{tlut}>, %d1: channel<{tlut}>, %d2: channel<{tlut}>, %d3: channel<{tlut}>) {{"
    )
    e(f"  %r, %sv = channel.acquire %src : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tlut}> -> (read<{tlut}>, read<{tlut}>, read<{tlut}>, read<{tlut}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tlut}>, write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_in_pkts} : index")
    e(f"  %step = index.constant {W2_STEP8_IN_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @w2_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin}>) {{"
    )
    e(f"  func.call @w2_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin}>)")
    e(f"  func.call @w2_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_in_fwd(%src: channel<{tin}>, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_in_pkts} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_in_pkts} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_out_egr_pair(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_in_pkts} : index")
    e(f"  %step = index.constant {W2_STEP8_OUT_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%lut_in: buffer, %in_p0: buffer, %in_p1: buffer, %gemm_out: buffer) {"
    )
    e("  %lu, %s0u, %s1u, %ou = buffer.assume.noalias %lut_in, %in_p0, %in_p1, %gemm_out : buffer, buffer, buffer, buffer")
    e("  %lg, %s0g, %s1g, %og = buffer.assume.alignment %lu, %s0u, %s1u, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mt = index.constant {pair_in_pkts} : index")
    e(f"  %sz_lut = index.constant {W2_LUT_BYTES} : offset")
    e(f"  %sz_mtin = index.constant {pair_in_pkts * W2_STEP8_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * W2_STEP8_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {W2_STEP8_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * W2_STEP8_OUT_BYTES} : offset")
    e(f"  %sz_lo = index.constant {W2_LO_TMP_BYTES} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_lut_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_lut : buffer")
        e(f"  %mt_lutv_{col} = buffer.view %mt_lut_{col}[%o] : buffer -> view<1x{lut_i32}xi32>")
        e(f"  %mt_lutch_{col} = channel.bind<fifo> %mt_lutv_{col}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtin : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<{pair_in_pkts}x{in_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap_mt : view<{pair_in_pkts}x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_out1 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{cid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %ll_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_lut : buffer")
            e(f"  %lv_{cid} = buffer.view %ll_{cid}[%o] : buffer -> view<1x{lut_i32}xi32>")
            e(f"  %lch_{cid} = channel.bind<fifo> %lv_{cid}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
            e(f"  %lot_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_lo : buffer")
            if is_ev:
                e(f"  %il_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_in2 : buffer")
                e(f"  %iv_{cid} = buffer.view %il_{cid}[%o] : buffer -> view<2x{in_i32}xi32>")
                e(f"  %ich_{cid} = channel.bind<fifo> %iv_{cid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
                e(f"  %ol_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_out2 : buffer")
                e(f"  %ov_{cid} = buffer.view %ol_{cid}[%o] : buffer -> view<2x{out_i32}xi32>")
                e(f"  %och_{cid} = channel.bind<fifo> %ov_{cid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            else:
                e(f"  %ol_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_out1 : buffer")
                for sn in ("ir", "id", "or", "od"):
                    e(f"  %{sn}_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(4) %sz8 : buffer")
                    e(f"  %{sn}v_{cid} = buffer.view %{sn}_{cid}[%o] : buffer -> view<2x1xi32>")
                    e(f"  %{sn}ch_{cid} = channel.bind<fifo> %{sn}v_{cid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    pair_in_bytes = pair_in_pkts * W2_STEP8_IN_BYTES
    pair_out_bytes = pair_in_pkts * W2_STEP8_OUT_BYTES
    for col in range(8):
        c0, c1, c2, c3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        p0, p1 = col * 2, col * 2 + 1
        e(f"  %inoff_{col} = index.constant {col * pair_in_bytes} : offset")
        e(f"  %outoff_{p0} = index.constant {p0 * pair_out_bytes} : offset")
        e(f"  %outoff_{p1} = index.constant {p1 * pair_out_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_lut_ing(%lg, %mt_lutch_{col}) : (buffer, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_lut_dist4(%mt_lutch_{col}, %lch_{c0}, %lch_{c1}, %lch_{c2}, %lch_{c3}) : (channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin}>, buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %c16 = index.constant {W2_STEP8_PER_CORE} : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e(f"    %i_in1 = scalar.constant {W2_STEP8_IN_BYTES} : i32")
            e(f"    %i_op1 = scalar.constant {W2_STEP8_OUT_BYTES} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e("    scf.for %s8 = [%c0 to %c16 step %c1] {")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %iro, %ivo = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %irw, %irv = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %irw : write<tile<1xi32>>")
                e(f"      %owe, %ove = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                e(f"      low.invoke @w2_pass1_lo(%ll_{cid}, %il_{cid}, %i_0, %lot_{cid}) : (buffer, buffer, i32, buffer)")
                e(f"      low.invoke @w2_pass2_hi_emit(%ll_{cid}, %il_{cid}, %i_0, %lot_{cid}, %ol_{cid}, %i_0) : (buffer, buffer, i32, buffer, buffer, i32)")
                e(f"      channel.publish %owe : write<{tout}>")
                e(f"      %orr, %orv = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      %owo, %ovo = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                e(f"      low.invoke @copy_6912(%ol_{od_cid}, %ol_{cid}, %i_op1) : (buffer, buffer, i32)")
                e(f"      channel.publish %owo : write<{tout}>")
                e("      channel.release %orr : read<tile<1xi32>>")
                e(f"      %odw, %odv = channel.reserve %odch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %odw : write<tile<1xi32>>")
                e(f"      %idr, %idv = channel.acquire %idch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %idr : read<tile<1xi32>>")
                e(f"      channel.release %iro : read<{tin}>")
                e(f"      channel.release %ire : read<{tin}>")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")
                e(f"      low.invoke @w2_pass1_lo(%ll_{cid}, %il_{ev_cid}, %i_in1, %lot_{cid}) : (buffer, buffer, i32, buffer)")
                e(f"      low.invoke @w2_pass2_hi_emit(%ll_{cid}, %il_{ev_cid}, %i_in1, %lot_{cid}, %ol_{cid}, %i_0) : (buffer, buffer, i32, buffer, buffer, i32)")
                e(f"      %orw, %orv = channel.reserve %orch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %orw : write<tile<1xi32>>")
                e(f"      %odr, %odv = channel.acquire %odch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %odr : read<tile<1xi32>>")
                e(f"      %idw, %idv = channel.reserve %idch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %idw : write<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %lr : read<{tlut}>")
            e("  }")

    e("}")
    return "\n".join(lines) + "\n"


def compile_w2_fast(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_huf_pair_w2_fast",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_w2_fast_loom(kernel_name))
    cmd = [
        loom_compile,
        str(loom_path),
        f"--target={AIE2P_TARGET}",
        "--format=xdna",
        f"--output={xdna_path}",
        "--compile-report=details",
        f"--compile-report-output={rep_path}",
    ]
    subprocess.run(cmd, check=True)
    return json.loads(rep_path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--loom-compile", type=str, default=LOOM_COMPILE_DEFAULT)
    args = ap.parse_args()
    rep = compile_w2_fast(args.out_dir, args.loom_compile)
    sched = rep.get("schedule", {})
    alloc = rep.get("allocation", {})
    em = rep.get("emission", {})
    e0, e1 = rep["entries"]["rows"][0], rep["entries"]["rows"][1]
    print(
        f"[OK] nc16_v7_huf_pair_w2_fast: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"ev_code={e0['code_byte_count']} B od_code={e1['code_byte_count']} B "
        f"ev_inst={e0['instruction_count']} od_inst={e1['instruction_count']} "
        f"od_coissue={e1['coissued_instruction_count']}/{e1['instruction_count']}"
    )


if __name__ == "__main__":
    main()
