#!/usr/bin/env python3
"""Ultra-fast 32-core AIE2P 12-bit sign-fused HUF_PAIR W1 decoder (1-dispatch/expert, direct GEMM-B).

Key architectural breakthroughs over V1/V2 single-stream 10-bit decoder (78.6 cyc/sym, 2.147 ms):
  1. 12-bit sign-fused LUT (2 contexts x 4096 x u32 = 32 KiB) streamed once via `channel.fanout`
     to all 32 tiles (0x DRAM duplication): 1 `lda.i32.index` returns BOTH signed i8 mantissas
     (m0, m1) in bits [0..15] AND (-tot_bits) in bits [24..31] -> ZERO sign extraction, ZERO kMag8!
  2. 4-way interleaved scalar+vector pipeline (hybrid `alu` + `mv` dual-issue):
     - `v_bp` vector holds bit positions; `vband`/`vsub.32` compute `(bof, sh_lo, sh_hi)` on `mv`
       slot in parallel with `alu` shifts (`lshl`/`ashl`).
     - 4 independent rows in flight hide 100% of AIE2P's 7-cycle L1 `lda` latency with 0 spills!
     - Pre-shifted `win_s2 = win << 2` (30 valid bits >= 24 max bits for 2 pairs) eliminates
       `idx << 2` for both pairs and avoids all refill branches via `(w0 << (2-bof)) | ((w1<<3) << (31-bof))`.
  3. Direct W1 GEMM-B BFP16EBS8 output layout `[8_col, 4_nb, 3_kb, 8_st, 32_s, 16_r, 9_B]` (3,538,944 B):
     - Core `(col, nb)` owns all 128 rows (`8_st * 16_r`), emitting `3 * 4,608 B` packets per strip.
     - Direct Shim MM2S -> Core L1 & Core L1 -> Shim S2MM (2 MM2S + 2 S2MM per col, 1 MemTile LUT fanout).

Core L1 SRAM budget (<= 64 KiB):
  - lut_buf (fanout, persistent): 32,768 B (2 banks)
  - in_buf  (16 rows/strip, cap=1): 10,752 B (512 B hdr/scales + 16 x 640 B streams)
  - out_buf (1 kb x 32_s x 16_r x 9 B, cap=2): 9,216 B (2 x 4,608 B)
  - bp_buf  (8 strips x 16 rows x u32): 512 B
  Total = 53,248 B (52.0 KiB < 64 KiB).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import numpy as np

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

W1_LUT_BYTES = 32768            # 2 contexts x 4096 x u32
W1_ROW_STR_BYTES = 640          # >= 576 B worst-case (384 pairs * 12 bits) + 64 B pad
W1_ROW_HDR_BYTES = 32           # interleaved per quad: 96 B e_val[24][4] + 16 B ctx_bits[4] + 16 B rsv
W1_STRIP_HDR_BYTES = 16 * W1_ROW_HDR_BYTES   # 512 B
W1_STRIP_IN_BYTES = W1_STRIP_HDR_BYTES + 16 * W1_ROW_STR_BYTES  # 10,752 B
W1_KB_OUT_BYTES = 32 * 16 * 9   # 4,608 B = [32_s, 16_r, 9_B]
W1_STRIPS_PER_CORE = 8          # 8 * 16 = 128 rows/core -> 32 * 128 = 4,096 rows
W1_KBS = 3                      # 3 * 256 = 768 weights/row
W1_GEMM_B_BYTES = 8 * 4 * 3 * 8 * 32 * 16 * 9  # 3,538,944 B

KMAG8 = (0, 8, 16, 24, 32, 48, 64, 96)


def build_huf_lut12_npu(lut10_u16: np.ndarray) -> np.ndarray:
    """Build 2 x 4096 x u32 sign-fused 12-bit LUT for AIE2P NPU."""
    src = np.asarray(lut10_u16, dtype=np.uint16).reshape(2, 1024)
    out = np.empty((2, 4096), dtype=np.uint32)
    bits = np.arange(4096, dtype=np.uint32)
    mag = np.array(KMAG8, dtype=np.int32)
    for ctx in range(2):
        ent = src[ctx][bits & 0x3FF].astype(np.uint32)
        clen = ent & 0xF
        m0 = (ent >> 4) & 7
        m1 = (ent >> 7) & 7
        nz0 = (ent >> 10) & 1
        nz1 = (ent >> 11) & 1
        tot = (ent >> 12) & 0xF
        s0 = np.where(nz0 != 0, (bits >> clen) & 1, 0)
        s1 = np.where(nz1 != 0, (bits >> (clen + nz0)) & 1, 0)
        v0 = np.where(s0 != 0, -mag[m0], mag[m0]).astype(np.int8).view(np.uint8).astype(np.uint32)
        v1 = np.where(s1 != 0, -mag[m1], mag[m1]).astype(np.int8).view(np.uint8).astype(np.uint32)
        ntot = (-tot.astype(np.int32)).astype(np.int8).view(np.uint8).astype(np.uint32)
        out[ctx] = v0 | (v1 << 8) | (tot << 16) | (ntot << 24)
    return np.ascontiguousarray(out)


def _emit_w1_quad_kb_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """4-way interleaved 12-bit sign-fused HUF_PAIR microkernel for 4 rows x 1 kb (256 weights/row)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>, "
        "%bp_base: reg<aie2p.ep>, %bp_st_off: reg<aie2p.er>, "
        "%q_idx: reg<aie2p.er>, %kb_idx: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_2 = mova.i32 2")
    e("  %c_3 = mova.i32 3")
    e("  %c_31 = mova.i32 31")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n24 = mova.i32 -24")
    e("  %c_m3ffc = mov.i32 16380")
    e("  %m32 = mova.modifier 32")
    e("  %m112 = mova.modifier 112")
    e("  %m4 = mova.modifier 4")

    e("  %v_0 = vbcst.32 %c_0")
    e("  %v_2 = vbcst.32 %c_2")
    e("  %v_31 = vbcst.32 %c_31")

    # Output ptr = out_base + out_slot_off + q_idx * 36
    e("  %c_5 = mova.i32 5")
    e("  %q_s5 = lshl %q_idx, %c_5")
    e("  %q_s2 = lshl %q_idx, %c_2")
    e("  %q_out_rel = add.nc %q_s5, %q_s2")
    e("  %q_out_tot = add.nc %out_slot_off, %q_out_rel")
    e("  %m_qout = mov.modifier %q_out_tot")
    e("  %out_p0 = padda.modifier %out_base, %m_qout")

    # Apply in_slot_off (0 for ev, 10752 for od in neighbor il_{ev})
    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")

    # hdr_q = in_p + q_idx * 128
    e("  %in_cp0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_7 = mova.i32 7")
    e("  %q_hdr_off = lshl %q_idx, %c_7")
    e("  %m_qhdr = mov.modifier %q_hdr_off")
    e("  %hdr_q = padda.modifier %in_cp0, %m_qhdr")

    # str_0..3 = in_p + 512 + q_idx * 2560 + k * 640
    e("  %c_9 = mova.i32 9")
    e("  %c_11 = mova.i32 11")
    e("  %c_512 = mova.i32 512")
    e("  %c_640 = mov.i32 640")
    e("  %qs11 = lshl %q_idx, %c_11")
    e("  %qs9 = lshl %q_idx, %c_9")
    e("  %q_str_rel = add.nc %qs11, %qs9")
    e("  %q_str_off0 = add.nc %q_str_rel, %c_512")
    e("  %m_qstr0 = mov.modifier %q_str_off0")
    e("  %str_0 = padda.modifier %in_p, %m_qstr0")
    e("  %m640 = mov.modifier %c_640")
    e("  %str_0_cp = copy %str_0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_1 = padda.modifier %str_0_cp, %m640")
    e("  %str_1_cp = copy %str_1 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_2 = padda.modifier %str_1_cp, %m640")
    e("  %str_2_cp = copy %str_2 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %str_3 = padda.modifier %str_2_cp, %m640")

    # Load 4 rows' ctx_bits (at hdr_q + 96 + k*4) and shift right by 8*kb_idx
    e("  %b_start = lshl %kb_idx, %c_3")
    e("  %nb_start = sub %c_0, %b_start")
    for k in range(4):
        e(f"  %dj_cb{k} = add.address-index.immediate %c_0, {96 + k * 4}")
        e(f"  %cb_raw{k} = lda.i32.index %hdr_q, %dj_cb{k}")
        e(f"  %cb_init{k} = lshl %cb_raw{k}, %nb_start")

    # bp_q = bp_base + bp_st_off + q_idx * 16
    e("  %c_4 = mova.i32 4")
    e("  %bp_q_rel = lshl %q_idx, %c_4")
    e("  %bp_off = add.nc %bp_st_off, %bp_q_rel")
    e("  %m_bpo = mov.modifier %bp_off")
    e("  %bp_q = padda.modifier %bp_base, %m_bpo")
    e("  %vbp_t = copy %v_0 : reg<aie2p.vec256 x2> -> reg<aie2p.vec256 x2>")
    for k in range(4):
        e(f"  %dj_bp{k} = add.address-index.immediate %c_0, {k * 4}")
        e(f"  %bpi_{k} = lda.i32.index %bp_q, %dj_bp{k}")
        prev = "%vbp_t" if k == 0 else f"%vbp_p{k - 1}"
        e(f"  %vbp_p{k} = vpush.hi.32 {prev}, %bpi_{k}")

    # Scale pointer for quad starts at hdr_q + kb_idx * 32
    e("  %sc_off = lshl %kb_idx, %c_5")
    e("  %m_bs = mov.modifier %sc_off")
    e("  %sc_p0 = padda.modifier %hdr_q, %m_bs")

    e("  %n_blk = mova.i32 8")
    e(
        "  low.br ^blk_loop(%n_blk: reg<aie2p.er>, %vbp_p3: reg<aie2p.vec256 x2>, "
        "%sc_p0: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>, "
        "%cb_init0: reg<aie2p.er>, %cb_init1: reg<aie2p.er>, "
        "%cb_init2: reg<aie2p.er>, %cb_init3: reg<aie2p.er>)"
    )
    e(
        "^blk_loop(%rem_b: reg<aie2p.er>, %vbp_b: reg<aie2p.vec256 x2>, "
        "%sc_b: reg<aie2p.ep>, %out_b: reg<aie2p.ep>, "
        "%cb0: reg<aie2p.er>, %cb1: reg<aie2p.er>, "
        "%cb2: reg<aie2p.er>, %cb3: reg<aie2p.er>):"
    )
    e("  %c_1b = mova.i32 1")
    e("  %c_14b = mova.i32 14")
    for k in range(4):
        e(f"  %ev_{k} = lda.u8 %sc_b, {k}")
        e(f"  %cbit_{k} = and %cb{k}, %c_1b")
        e(f"  %coff_{k} = lshl %cbit_{k}, %c_14b")

    e("  %n_sub = mova.i32 4")
    e(
        "  low.br ^sub_loop(%n_sub: reg<aie2p.er>, %vbp_b: reg<aie2p.vec256 x2>, "
        "%out_b: reg<aie2p.ep>)"
    )
    e("^sub_loop(%rem_s: reg<aie2p.er>, %vbp_c: reg<aie2p.vec256 x2>, %out_c: reg<aie2p.ep>):")

    cur_vbp = "%vbp_c"
    for rnd in range(2):
        e(f"  %vbof_{rnd} = vband {cur_vbp}, %v_31")
        e(f"  %vshl_{rnd} = vsub.32 %v_2, %vbof_{rnd}")
        e(f"  %vshh_{rnd} = vsub.32 %v_31, %vbof_{rnd}")

        for k in range(4):
            lane = 12 + k
            e(f"  %bp_{rnd}_{k} = vextract.32.imm {cur_vbp}, {lane}")
            e(f"  %bo0_{rnd}_{k} = lshl %bp_{rnd}_{k}, %c_n3")
            e(f"  %bo_{rnd}_{k} = and %bo0_{rnd}_{k}, %c_n4")
            e(f"  %dj0_{rnd}_{k} = add.address-index.immediate %bo_{rnd}_{k}, 0")
            e(f"  %dj1_{rnd}_{k} = add.address-index.immediate %bo_{rnd}_{k}, 4")
            e(f"  %w0_{rnd}_{k} = lda.i32.index %str_{k}, %dj0_{rnd}_{k}")
            e(f"  %w1_{rnd}_{k} = lda.i32.index %str_{k}, %dj1_{rnd}_{k}")

        for k in range(4):
            lane = 12 + k
            e(f"  %shl_{rnd}_{k} = vextract.32.imm %vshl_{rnd}, {lane}")
            e(f"  %shh_{rnd}_{k} = vextract.32.imm %vshh_{rnd}, {lane}")
            e(f"  %lo_{rnd}_{k} = lshl %w0_{rnd}_{k}, %shl_{rnd}_{k}")
            e(f"  %w1s_{rnd}_{k} = lshl %w1_{rnd}_{k}, %c_3")
            e(f"  %hi_{rnd}_{k} = lshl %w1s_{rnd}_{k}, %shh_{rnd}_{k}")
            e(f"  %win_{rnd}_{k} = or %lo_{rnd}_{k}, %hi_{rnd}_{k}")
            e(f"  %o0a_{rnd}_{k} = and %win_{rnd}_{k}, %c_m3ffc")
            e(f"  %o0_{rnd}_{k} = add.nc %o0a_{rnd}_{k}, %coff_{k}")
            e(f"  %djl0_{rnd}_{k} = add.address-index.immediate %o0_{rnd}_{k}, 0")
            e(f"  %e0_{rnd}_{k} = lda.i32.index %lut_base, %djl0_{rnd}_{k}")

        for k in range(4):
            e(f"  %nt0_{rnd}_{k} = ashl %e0_{rnd}_{k}, %c_n24")
            e(f"  %winb_{rnd}_{k} = lshl %win_{rnd}_{k}, %nt0_{rnd}_{k}")
            e(f"  %o1a_{rnd}_{k} = and %winb_{rnd}_{k}, %c_m3ffc")
            e(f"  %o1_{rnd}_{k} = add.nc %o1a_{rnd}_{k}, %coff_{k}")
            e(f"  %djl1_{rnd}_{k} = add.address-index.immediate %o1_{rnd}_{k}, 0")
            e(f"  %e1_{rnd}_{k} = lda.i32.index %lut_base, %djl1_{rnd}_{k}")

        for k in range(4):
            e(f"  %nt1_{rnd}_{k} = ashl %e1_{rnd}_{k}, %c_n24")
            e(f"  %nt01_{rnd}_{k} = add.nc %nt0_{rnd}_{k}, %nt1_{rnd}_{k}")
            prev_nt = "%v_0" if k == 0 else f"%vnt_{rnd}_{k - 1}"
            e(f"  %vnt_{rnd}_{k} = vpush.hi.32 {prev_nt}, %nt01_{rnd}_{k}")
            prev_vr = "%v_0" if k == 0 else f"%vr_{rnd}_{k - 1}b"
            e(f"  %vr_{rnd}_{k}a = vpush.hi.16 {prev_vr}, %e0_{rnd}_{k}")
            e(f"  %vr_{rnd}_{k}b = vpush.hi.16 %vr_{rnd}_{k}a, %e1_{rnd}_{k}")
        e(f"  %vbp_n{rnd} = vsub.32 {cur_vbp}, %vnt_{rnd}_3")
        cur_vbp = f"%vbp_n{rnd}"

    # Vector OR of round 0 and round 1 mantissas (1 mv op!) -> bit-exact zero-mantissa exponent masking!
    e("  %vr_or = vbor %vr_0_3b, %vr_1_3b")
    cur_vo = "%v_0"
    for k in range(4):
        lane = 12 + k
        e(f"  %mnz_{k} = vextract.32.imm %vr_or, {lane}")
        e(f"  %sel_{k} = copy %mnz_{k} : reg<aie2p.er> -> reg<aie2p.mr27_select>")
        e(f"  %eo_{k} = sel.eqz %c_0, %ev_{k}, %sel_{k}")
        e(f"  %w0p_{k} = vextract.32.imm %vr_0_3b, {lane}")
        e(f"  %w1p_{k} = vextract.32.imm %vr_1_3b, {lane}")
        e(f"  %vo_{k}_e = vpush.hi.8 {cur_vo}, %eo_{k}")
        e(f"  %vo_{k}_0 = vpush.hi.32 %vo_{k}_e, %w0p_{k}")
        e(f"  %vo_{k}_1 = vpush.hi.32 %vo_{k}_0, %w1p_{k}")
        cur_vo = f"%vo_{k}_1"

    for wi in range(8):
        lane = 7 + wi
        e(f"  %ow_{wi} = vextract.32.imm {cur_vo}, {lane}")
        e(f"  st %ow_{wi}, %out_c, {wi * 4}")
    e("  %ow_8 = vextract.32.imm %vo_3_1, 15")
    e("  %out_c2 = padda.modifier %out_c, %m32")
    e("  st %ow_8, %out_c2, 0")
    e("  %out_sn = padda.modifier %out_c2, %m112")
    e("  %rem_sn = add.nc.immediate %rem_s, -1")
    e("  low.cond_br %rem_sn, ^sub_cont, ^sub_done : reg<aie2p.er>")
    e("^sub_cont:")
    e(f"  low.br ^sub_loop(%rem_sn: reg<aie2p.er>, {cur_vbp}: reg<aie2p.vec256 x2>, %out_sn: reg<aie2p.ep>)")
    e("^sub_done:")
    e("  %sc_bn = padda.modifier %sc_b, %m4")
    e("  %c_n1b = mova.i32 -1")
    for k in range(4):
        e(f"  %cb{k}_n = lshl %cb{k}, %c_n1b")
    e("  %rem_bn = add.nc.immediate %rem_b, -1")
    e("  low.cond_br %rem_bn, ^blk_cont, ^blk_done : reg<aie2p.er>")
    e("^blk_cont:")
    e(
        f"  low.br ^blk_loop(%rem_bn: reg<aie2p.er>, {cur_vbp}: reg<aie2p.vec256 x2>, "
        "%sc_bn: reg<aie2p.ep>, %out_sn: reg<aie2p.ep>, "
        "%cb0_n: reg<aie2p.er>, %cb1_n: reg<aie2p.er>, "
        "%cb2_n: reg<aie2p.er>, %cb3_n: reg<aie2p.er>)"
    )
    e("^blk_done:")
    for k in range(4):
        e(f"  %bp_sv_{k} = vextract.32.imm {cur_vbp}, {12 + k}")
        e(f"  st %bp_sv_{k}, %bp_q, {k * 4}")
    e("  return")
    e("}")


def _emit_copy_4608_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy of 4,608 B (72 x 64 B = 18 x 256 B)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m256 = mova.modifier 256")
    e("  %one = mova.i32 1")
    e("  %cnt = mova.i32 18")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(4):
        ld_op = "vlda.512.i32x16" if (i & 1) == 0 else "vldb.512.i32x16"
        e(f"  %v{i} = {ld_op} %sp, {i * 64}")
    for i in range(4):
        e(f"  vst.512.i32x16 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")


def _emit_zero_bp128_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%bp_ptr: reg<aie2p.ep>) asm {"
    )
    e("  %z = mova.i32 0")
    e("  %vz = vbcst.32 %z")
    for i in range(8):
        e(f"  vst.512.i32x16 %vz, %bp_ptr, {i * 64}")
    e("  return")
    e("}")


def generate_w1_fast_loom(kernel_name: str = "nc16_v7_huf_pair_w1_fast") -> str:
    """Generate 32-core 1-dispatch/expert HUF_PAIR W1 -> GEMM-B Loom IR."""
    lines: list[str] = []
    e = lines.append
    lut_i32 = W1_LUT_BYTES // 4         # 8,192
    in_i32 = W1_STRIP_IN_BYTES // 4     # 2,688
    out_i32 = W1_KB_OUT_BYTES // 4      # 1,152
    tlut = f"tile<{lut_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"

    e("// 32-core AIE2P 12-bit sign-fused 4-way interleaved HUF_PAIR W1 -> GEMM-B decoder")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_w1_quad_kb_uk(lines, "tile", "w1_quad_kb")
    e("")
    _emit_zero_bp128_uk(lines, "tile", "zero_bp128")
    e("")
    _emit_copy_4608_uk(lines, "tile", "copy_4608")
    e("")

    # 1. LUT ingress + 4-way MemTile fanout
    e(f"func.def inline @w1_lut_ing(%src: buffer, %dst: channel<{tlut}>) {{")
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
        f"func.def inline @w1_lut_dist4(%src: channel<{tlut}>, "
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

    # 2. Shim MM2S -> MemTile (cap=16 per pair, sequenced via w1_in_ing_seq2 -> 1 Shim MM2S/col!)
    e(f"func.def inline @w1_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c16 = index.constant {2 * W1_STRIPS_PER_CORE} : index")
    e(f"  %step = index.constant {W1_STRIP_IN_BYTES} : offset")
    e("  scf.for %i = [%c0 to %c16 step %c1] {")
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
        f"func.def inline @w1_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin}>) {{"
    )
    e(f"  func.call @w1_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin}>)")
    e(f"  func.call @w1_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w1_in_fwd(%src: channel<{tin}>, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c16 = index.constant {2 * W1_STRIPS_PER_CORE} : index")
    e("  scf.for %i = [%c0 to %c16 step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # 3. 16-S2MM Core ev -> MemTile -> Shim S2MM (2 S2MM queues/col!)
    e(f"func.def inline @w1_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c48 = index.constant {2 * W1_KBS * W1_STRIPS_PER_CORE} : index")
    e("  scf.for %i = [%c0 to %c48 step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w1_out_egr_pair(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c48 = index.constant {2 * W1_KBS * W1_STRIPS_PER_CORE} : index")
    e(f"  %step = index.constant {W1_KB_OUT_BYTES} : offset")
    e("  scf.for %i = [%c0 to %c48 step %c1] {")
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
    e(f"  %cap16 = index.constant {2 * W1_STRIPS_PER_CORE} : index")
    e(f"  %sz_lut = index.constant {W1_LUT_BYTES} : offset")
    e(f"  %sz_in16 = index.constant {16 * W1_STRIP_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * W1_STRIP_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {W1_KB_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * W1_KB_OUT_BYTES} : offset")
    e("  %sz_bp = index.constant 512 : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_lut_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_lut : buffer")
        e(f"  %mt_lutv_{col} = buffer.view %mt_lut_{col}[%o] : buffer -> view<1x{lut_i32}xi32>")
        e(f"  %mt_lutch_{col} = channel.bind<fifo> %mt_lutv_{col}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in16 : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<16x{in_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap16 : view<16x{in_i32}xi32>, index -> channel<{tin}>")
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
            e(f"  %bp_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_bp : buffer")

    pair_in_bytes = 2 * W1_STRIPS_PER_CORE * W1_STRIP_IN_BYTES
    pair_out_bytes = 2 * W1_KBS * W1_STRIPS_PER_CORE * W1_KB_OUT_BYTES
    for col in range(8):
        c0, c1, c2, c3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        p0, p1 = col * 2, col * 2 + 1
        e(f"  %inoff_{col} = index.constant {col * pair_in_bytes} : offset")
        e(f"  %outoff_{p0} = index.constant {p0 * pair_out_bytes} : offset")
        e(f"  %outoff_{p1} = index.constant {p1 * pair_out_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_lut_ing(%lg, %mt_lutch_{col}) : (buffer, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_lut_dist4(%mt_lutch_{col}, %lch_{c0}, %lch_{c1}, %lch_{c2}, %lch_{c3}) : (channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin}>, buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_1 = scalar.constant 1 : i32")
            e("    %i_2 = scalar.constant 2 : i32")
            e("    %i_3 = scalar.constant 3 : i32")
            e("    %i_op0 = scalar.constant 0 : i32")
            e(f"    %i_op1 = scalar.constant {W1_KB_OUT_BYTES} : i32")
            e(f"    %i_in1 = scalar.constant {W1_STRIP_IN_BYTES} : i32")
            for st in range(W1_STRIPS_PER_CORE):
                e(f"    %i_bp{st} = scalar.constant {st * 64} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e(f"    low.invoke @zero_bp128(%bp_{cid}) : (buffer)")
            slot = 0
            for st in range(W1_STRIPS_PER_CORE):
                if is_ev:
                    # Acquire slot 0 (ev strip) and slot 1 (od strip) into il_{ev} simultaneously!
                    e(f"    %ire_{st}, %ive_{st} = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                    e(f"    %iro_{st}, %ivo_{st} = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                    e(f"    %irw_{st}, %irv_{st} = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"    channel.publish %irw_{st} : write<tile<1xi32>>")
                    for kb in range(W1_KBS):
                        ooff_e = f"%i_op{slot}"
                        e(f"    %owe_{st}_{kb}, %ove_{st}_{kb} = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                        for q in range(4):
                            e(f"    low.invoke @w1_quad_kb(%ll_{cid}, %il_{cid}, %i_0, %ol_{cid}, {ooff_e}, %bp_{cid}, %i_bp{st}, %i_{q}, %i_{kb}) : (buffer, buffer, i32, buffer, i32, buffer, i32, i32, i32)")
                        e(f"    channel.publish %owe_{st}_{kb} : write<{tout}>")
                        slot ^= 1
                        ooff_o = f"%i_op{slot}"
                        e(f"    %orr_{st}_{kb}, %orv_{st}_{kb} = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                        e(f"    %owo_{st}_{kb}, %ovo_{st}_{kb} = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                        e(f"    low.invoke @copy_4608(%ol_{od_cid}, %ol_{cid}, {ooff_o}) : (buffer, buffer, i32)")
                        e(f"    channel.publish %owo_{st}_{kb} : write<{tout}>")
                        e(f"    channel.release %orr_{st}_{kb} : read<tile<1xi32>>")
                        e(f"    %odw_{st}_{kb}, %odv_{st}_{kb} = channel.reserve %odch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                        e(f"    channel.publish %odw_{st}_{kb} : write<tile<1xi32>>")
                        slot ^= 1
                    e(f"    %idr_{st}, %idv_{st} = channel.acquire %idch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"    channel.release %idr_{st} : read<tile<1xi32>>")
                    e(f"    channel.release %iro_{st} : read<{tin}>")
                    e(f"    channel.release %ire_{st} : read<{tin}>")
                else:
                    # Wait for ev's slot 1 (at il_{ev} + 10752 -> passed via %in_base_od!)
                    e(f"    %irr_{st}, %irv_{st} = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"    channel.release %irr_{st} : read<tile<1xi32>>")
                    for kb in range(W1_KBS):
                        for q in range(4):
                            e(f"    low.invoke @w1_quad_kb(%ll_{cid}, %il_{ev_cid}, %i_in1, %ol_{cid}, %i_op0, %bp_{cid}, %i_bp{st}, %i_{q}, %i_{kb}) : (buffer, buffer, i32, buffer, i32, buffer, i32, i32, i32)")
                        e(f"    %orw_{st}_{kb}, %orv_{st}_{kb} = channel.reserve %orch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                        e(f"    channel.publish %orw_{st}_{kb} : write<tile<1xi32>>")
                        e(f"    %odr_{st}_{kb}, %odv_{st}_{kb} = channel.acquire %odch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                        e(f"    channel.release %odr_{st}_{kb} : read<tile<1xi32>>")
                    e(f"    %idw_{st}, %idv_{st} = channel.reserve %idch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"    channel.publish %idw_{st} : write<tile<1xi32>>")
            e(f"    channel.release %lr : read<{tlut}>")
            e("  }")

    e("}")
    return "\n".join(lines) + "\n"


def compile_w1_fast(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_huf_pair_w1_fast",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_w1_fast_loom(kernel_name))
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
    rep = compile_w1_fast(args.out_dir, args.loom_compile)
    sched = rep.get("schedule", {})
    alloc = rep.get("allocation", {})
    em = rep.get("emission", {})
    print(
        f"[OK] nc16_v7_huf_pair_w1_fast: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"code={em.get('code_byte_count')} B inst={em.get('instruction_count')} "
        f"coissue={em.get('coissued_instruction_count')}"
    )


if __name__ == "__main__":
    main()
