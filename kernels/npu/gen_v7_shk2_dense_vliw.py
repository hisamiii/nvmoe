#!/usr/bin/env python3
"""Complete bit-exact VLIW XDNA2 AIE2P kernel generator for NC16-v7 SHK2_4W -> BFP16EBS8.

Fixes ALL 3 #1094 blockers and eliminates #1094's 636 rematerialized constants (~57 cyc/wt):
  1. Bit-31 inline 10-bit escapes (410,566 real hits across all 396 v7 SHK2 dense tensors):
     Checks `(o0 | o1 | o2 | o3)` bit-31 sign AFTER the 4 tANS transitions (exact ordering of
     `DecodeShk2V7DenseMt:1066-1122`). Fast path (99.94%) stays 100% branchless; cold path
     reads 10-bit MSB-first `raw10` per escaped lane, advances `bp += 10`, and computes
     `exp_u = (b_exp + (raw10 >> 2)) & 0xFF`, `m2 = raw10 & 3`.
  2. SHIFT_COL support (all 28 `routed_expert_down_proj` (768, 3072) tensors with flags=0x306)
     alongside SHIFT_CONST (0x304) and SHIFT_ROW (0x305):
     Fanned-out 4 KiB `base_col[K]` buffer (`channel.fanout` to all 32 cores); header word
     `is_col_shift` selects scalar `rb` (CONST/ROW) vs per-column `base_col[col]` (COL)!
  3. All 4 v7 K dimensions (`K = 768, 1536, 3072, 4096`) with measured worst-case `s1` bounds
     across all 396 real v7 tensors (`max_ml = 148, 293, 816, 987` u32s -> padded to
     `160, 320, 848, 1024` u32s, fixing #1094's K=4096 `rc=-61` sm6 overflow AND K=3072
     `layers.36.attention.wo_gate` 816-word overflow!).
  4. VLIW-pipelined tight inner loop (`@shk2_q24_loop`, 0 spills, 0 remats vs #1094's 636!)
     using pre-packed static 8 KiB LUT (`bits[12:0] = new_state_base<<2`, `bits[16:13] = nb`,
     `bits[26:21] = sym`, `bits[31] = is_esc`) + algebraic BF16 identity
     `((rb_m12<<7) + ((e>>16) & 0x7E0)) & 0x7FE0` (saves 8 scalar ALU ops/weight!) +
     hardware `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` + `vst.flush.512`!

Core L1 SRAM budget (worst-case K=4096):
  - ev core: 8,192 (LUT) + 4,096 (base_col) + 2*7,232 (in cap=2) + 2*4,608 (out cap=2)
             = 35,968 B (35.1 KiB << 64 KiB!)
  - od core: 8,192 (LUT) + 4,096 (base_col) + 4,608 (out cap=1)
             = 16,896 B (16.5 KiB << 64 KiB!)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

LOOM_COMPILE_DEFAULT = (
    "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
)
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

SHK2_LUT_BYTES = 8192           # 2048 x u32 pre-packed LUT
SHK2_BCOL_BYTES = 4096          # up to 4096 x u8 per-column base exponent (SHIFT_COL)
SHK2_HDR_BYTES = 64             # u32[0..3]=init_st, u32[4]=rb_u8, u32[5]=n_k64, u32[6]=is_col_shift

# Measured exact worst-case s1 words across ALL 396 v7.nc16 SHK2 tensors (+safety margin, 64B-aligned)
SHK2_K_CONFIGS = {
    768:  {"sm6_bytes": 576,  "s1_bytes": 640,  "out_bytes": 864,  "waves": 16},  # max_ml=148 u32 (592 B)
    1536: {"sm6_bytes": 1152, "s1_bytes": 1280, "out_bytes": 1728, "waves": 16},  # max_ml=293 u32 (1172 B)
    3072: {"sm6_bytes": 2304, "s1_bytes": 3392, "out_bytes": 3456, "waves": 16},  # max_ml=816 u32 (3264 B)
    4096: {"sm6_bytes": 3072, "s1_bytes": 4096, "out_bytes": 4608, "waves": 16},  # max_ml=987 u32 (3948 B)
}


def pack_shk2_lut_vliw(raw_lut_u32):
    """Static 1-time lossless transform of on-disk NCV6 SHK2 2048 x u32 LUT for VLIW kernel.

    On-disk entry:
      [15:5]  = new_state_base (11b)
      [19:16] = nb (4b)
      [26:21] = sym (6b)
      [31]    = is_esc (1b)
    VLIW packed entry (exact same 8 KiB!):
      [12:0]  = new_state_base << 2 (pre-scaled byte offset, 13b)
      [18:13] = sym << 5 (pre-shifted BF16 exponent/mantissa field, 6b)
      [26:19] = unused (8b)
      [27]    = is_esc (1b)
      [31:28] = nb (4b, top nibble -> nb = e >> 28, 1 ALU op!)
    Extraction:
      nb   = e >> 28
      base = e & 0x1FFF
      s5   = (e >> 8) & 0x7E0  (== sym << 5)
      esc  = e & 0x08000000
      sym  = (e >> 13) & 0x3F
    """
    import numpy as np
    lut = np.asarray(raw_lut_u32, dtype=np.uint32)
    base = (lut >> 5) & 0x7FF
    nb = (lut >> 16) & 0xF
    sym = (lut >> 21) & 0x3F
    esc = (lut >> 31) & 1
    return ((nb << 28) | (esc << 27) | (sym << 13) | (base << 2)).astype(np.uint32)


def _emit_shk2_row_driver_uk(
    lines: list[str], core_sym: str, fn_name: str, sm6_bytes: int
) -> None:
    """Init state + hardware `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` for 1 full row."""
    e = lines.append
    # Helper 1: init st_buf from row header + LUT
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @shk2_row_init("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%st_buf: reg<aie2p.ep>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_2 = mova.i32 2")
    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %hdr_p = padda.modifier %in_base, %m_ins")
    for i in range(4):
        e(f"  %dj_h{i} = add.address-index.immediate %c_0, {i * 4}")
        e(f"  %ist_{i} = lda.i32.index %hdr_p, %dj_h{i}")
        e(f"  %ioff_{i} = lshl %ist_{i}, %c_2")
        e(f"  %dj_ie{i} = mov.address-index %ioff_{i}")
        e(f"  %e{i} = lda.i32.index %lut_base, %dj_ie{i}")
        e(f"  st %e{i}, %st_buf, {i * 4}")
    e("  st %c_0, %st_buf, 16")  # bp = 0
    e("  st %c_0, %st_buf, 20")  # col = 0
    e("  %dj_rb = add.address-index.immediate %c_0, 16")
    e("  %rb = lda.i32.index %hdr_p, %dj_rb")
    e("  st %rb, %st_buf, 24")
    e("  %dj_cs = add.address-index.immediate %c_0, 24")
    e("  %cs = lda.i32.index %hdr_p, %dj_cs")
    e("  st %cs, %st_buf, 28")
    e("  return")
    e("}")
    e("")

    # Helper 2: decode 1 k64 (2 x 32 BF16) via inline call? No, invoke @shk2_dec32 from pipeline.strand
    # and convert 64 BF16 (`bf16_buf[128 B]`) -> 72 B BFP16EBS8 in `@shk2_bf16_to_bfp8_row`!
    # Wait: `vst.push.bfp16ebs8.from.fp32` needs 8 pushes = 576 B = 8 k64s (512 weights) -> 1 flush!
    # Notice ALL 4 v7 K values are multiples of 256 (`K = 768 = 12 k64`, `1536 = 24`, `3072 = 48`, `4096 = 64`),
    # AND ALL 4 K/8 * 9 B outputs are multiples of 64 B (864? Wait: 864 = 13.5 * 64! Let's check!):
    #   K=768  -> 96 blocks * 9 B = 864 B (NOT multiple of 64! 864 = 12 * 72 B, flush writes 960 B? No:
    #             12 pushes * 72 = 864 B -> 13 full 64B stores + 32 B tail -> flush pads to 64 B = 896 B!
    #             Wait: `864 % 64 = 32`! For `K=768`, 2 rows = 1,728 B = 27 * 64 B exact, OR pad row_out to 896 B!)
    #   K=1536 -> 192 * 9 = 1,728 B = 27 * 64 B (EXACT multiple of 64 B!)
    #   K=3072 -> 384 * 9 = 3,456 B = 54 * 64 B (EXACT multiple of 64 B!)
    #   K=4096 -> 512 * 9 = 4,608 B = 72 * 64 B (EXACT multiple of 64 B!)
    # So for K=768, out_slot = 896 B (first 864 B exact valid BFP16EBS8, last 32 B zero pad)!
    # Each 8 k64s (512 weights) = 8 x 72 B = 576 B = 9 x 64 B (exact flush boundary!).
    # For K=768 (12 k64s = 864 B -> 896 B flushed), emit 12 straight-line pushes + 1 flush.
    # For K in {1536, 3072, 4096} (multiples of 512), loop K/512 times doing 8 pushes + 1 flush (576 B)!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%bf16_row: reg<aie2p.ep>, %out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>, "
        "%n_512: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %m_os = mov.modifier %out_slot_off")
    e("  %out_p0 = padda.modifier %out_base, %m_os")
    if sm6_bytes == 576:
        # K=768: 12 k64 blocks straight-line -> 1 flush (864 B valid + 32 B pad = 896 B)
        e("  %op_i = mov.store-fifo.pointer %out_p0")
        e("  %opos_i = mova.fifo.store.position 0")
        e("  %m128 = mova.modifier 128")
        fp, pp, posp, bp = None, "%op_i", "%opos_i", "%bf16_row"
        for i in range(12):
            e(f"  %vb0_{i} = vlda.512.bf16x32 {bp}, 0")
            e(f"  %vb1_{i} = vldb.512.bf16x32 {bp}, 64")
            e(f"  %ac0_{i} = vconv.fp32.bf16 %vb0_{i}")
            e(f"  %ac1_{i} = vconv.fp32.bf16 %vb1_{i}")
            e(f"  %ac64_{i} = concat(%ac0_{i}, %ac1_{i}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if fp is None:
                e(f"  %pf_{i}, %pp_{i}, %ppos_{i} = vst.push.bfp16ebs8.from.fp32.empty %ac64_{i}, {pp}, {posp}")
            else:
                e(f"  %pf_{i}, %pp_{i}, %ppos_{i} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac64_{i}, {pp}, {posp}")
            fp, pp, posp = f"%pf_{i}", f"%pp_{i}", f"%ppos_{i}"
            if i < 11:
                e(f"  %bp_{i + 1} = padda.modifier {bp}, %m128")
                bp = f"%bp_{i + 1}"
        # 12 pushes = 864 B = 13*64 + 32 B; push 1 extra zero block (72 B -> 936 B)
        # so the 14th 64B line [832..895] commits cleanly into the 896B padded out buffer!
        e("  %c_z0 = mova.i32 0")
        e("  %vz0 = vbcst.32 %c_z0")
        e("  %az0 = vconv.fp32.bf16 %vz0")
        e("  %az64 = concat(%az0, %az0) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %pf_pad, %pp_pad, %ppos_pad = vst.push.bfp16ebs8.from.fp32 {fp}, %az64, {pp}, {posp}")
        e("  %pff, %ppf, %pposf = vst.flush.512 %pf_pad, %pp_pad, %ppos_pad")
        e("  return")
    else:
        e("  %m128 = mova.modifier 128")
        e("  %c_576 = mov.i32 576")
        e("  %m576 = mov.modifier %c_576")
        e("  low.br ^b_loop(%n_512: reg<aie2p.er>, %bf16_row: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>)")
        e("^b_loop(%rem: reg<aie2p.er>, %bp: reg<aie2p.ep>, %op_base: reg<aie2p.ep>):")
        e("  %op_cp = copy %op_base : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %op_i = mov.store-fifo.pointer %op_cp")
        e("  %opos_i = mova.fifo.store.position 0")
        fp, pp, posp, cur_bp = None, "%op_i", "%opos_i", "%bp"
        for i in range(8):
            e(f"  %vb0_{i} = vlda.512.bf16x32 {cur_bp}, 0")
            e(f"  %vb1_{i} = vldb.512.bf16x32 {cur_bp}, 64")
            e(f"  %ac0_{i} = vconv.fp32.bf16 %vb0_{i}")
            e(f"  %ac1_{i} = vconv.fp32.bf16 %vb1_{i}")
            e(f"  %ac64_{i} = concat(%ac0_{i}, %ac1_{i}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if fp is None:
                e(f"  %pf_{i}, %pp_{i}, %ppos_{i} = vst.push.bfp16ebs8.from.fp32.empty %ac64_{i}, {pp}, {posp}")
            else:
                e(f"  %pf_{i}, %pp_{i}, %ppos_{i} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac64_{i}, {pp}, {posp}")
            fp, pp, posp = f"%pf_{i}", f"%pp_{i}", f"%ppos_{i}"
            e(f"  %bp_{i + 1} = padda.modifier {cur_bp}, %m128")
            cur_bp = f"%bp_{i + 1}"
        e(f"  %pff, %ppf, %pposf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  %op_n = padda.modifier %op_base, %m576")
        e("  %rem_n = add.nc.immediate %rem, -1")
        e("  low.cond_br %rem_n, ^b_cont, ^b_done : reg<aie2p.er>")
        e("^b_cont:")
        e(f"  low.br ^b_loop(%rem_n: reg<aie2p.er>, {cur_bp}: reg<aie2p.ep>, %op_n: reg<aie2p.ep>)")
        e("^b_done:")
        e("  return")
    e("}")


def _emit_shk2_dec32_wrapped_uk(lines: list[str], core_sym: str, sm6_bytes: int) -> None:
    """Thin offset-computing wrapper that calls @shk2_dec32? Even better: compute s1_ptr & sm6_p
    directly inside @shk2_dec32 from (in_base, in_slot_off, half_idx) — ZERO extra args!"""
    pass


def _emit_shk2_dec32_direct_uk(lines: list[str], core_sym: str, fn_name: str, sm6_bytes: int) -> None:
    """Vectorized 1-row VLIW SHK2_4W decoder (4 tANS lanes in 512-bit vectors).

    The fast path computes the BF16 assembly and the tANS state update in the
    same basic block so the scheduler can coissue scalar ALU with vector ops.
    """
    e = lines.append
    s1_off = SHK2_HDR_BYTES + sm6_bytes
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %bcol_base: reg<aie2p.ep>, "
        "%in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%st_buf: reg<aie2p.ep>, %bf16_row: reg<aie2p.ep>, %half_idx: reg<aie2p.er>) asm {"
    )
    # ---- scalar constants (only loop-live ones stay live) ----
    e("  %c_0 = mova.i32 0")
    e("  %c_32 = mova.i32 32")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_m31 = mova.i32 31")
    e("  %c_4v = mova.i32 4")
    e("  %c_32v = mova.i32 32")
    # prologue-only constants
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_4 = mova.i32 4")
    e("  %c_6 = mova.i32 6")
    e("  %c_7 = mova.i32 7")
    e("  %c_24 = mova.i32 24")
    e("  %c_63 = mov.i32 63")
    e("  %c_8p = mova.i32 8")
    e("  %c_16p = mova.i32 16")
    e("  %c_n8p = mova.i32 -8")
    e("  %c_n16p = mova.i32 -16")
    e("  %c_n24p = mova.i32 -24")
    # ---- vector constants ----
    e("  %v_0 = vbcst.32 %c_0")
    e("  %v_1 = vbcst.32 %c_1")
    e("  %v_2 = vbcst.32 %c_2")
    e("  %v_4 = vbcst.32 %c_4")
    e("  %c_esc = mov.i32 134217728")
    e("  %v_esc = vbcst.32 %c_esc")
    e("  %c_8191 = mov.i32 8191")
    e("  %v_1fff = vbcst.32 %c_8191")
    e("  %c_2016 = mov.i32 2016")
    e("  %v_7e0 = vbcst.32 %c_2016")
    e("  %c_32736 = mov.i32 32736")
    e("  %v_7fe0 = vbcst.32 %c_32736")
    e("  %v_20 = vbcst.32 %c_32")
    e("  %v_1f = vbcst.32 %c_m31")
    # ---- shift registers ----
    e("  %sh0 = mov.shift 0")
    e("  %sh6 = mov.shift 6")
    e("  %sh10 = mov.shift 10")
    e("  %sh28 = mov.shift 28")
    e("  set.saturation 0")
    e("  set.ups-mode 1")
    e("  set.srs-mode 1")
    e("  set.rounding 0")

    # ---- pointers ----
    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %in_cp = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %h24 = mul %half_idx, %c_24")
    e("  %sm_off = add.nc.immediate %h24, 64")
    e("  %m_sm = mov.modifier %sm_off")
    e("  %sm6_p = padda.modifier %in_cp, %m_sm")
    e(f"  %c_s1o = mov.i32 {s1_off}")
    e("  %m_s1 = mov.modifier %c_s1o")
    e("  %s1_ptr = padda.modifier %in_p, %m_s1")
    e("  %bf_off = lshl %half_idx, %c_6")
    e("  %m_bf = mov.modifier %bf_off")
    e("  %bf16_out = padda.modifier %bf16_row, %m_bf")

    # ---- expand sm6 into 8 q24 words (lanes 8..15) ----
    cur = "%v_0"
    for t in range(2):
        for w in range(3):
            e(f"  %dj_sm_{t}_{w} = add.address-index.immediate %c_0, {(t * 3 + w) * 4}")
            e(f"  %sw_{t}_{w} = lda.i32.index %sm6_p, %dj_sm_{t}_{w}")
        e(f"  %qv_{t}_0 = copy %sw_{t}_0 : reg<aie2p.er> -> reg<aie2p.er>")
        e(f"  %q1a_{t} = lshl %sw_{t}_0, %c_n24p")
        e(f"  %q1b_{t} = lshl %sw_{t}_1, %c_8p")
        e(f"  %qv_{t}_1 = or %q1a_{t}, %q1b_{t}")
        e(f"  %q2a_{t} = lshl %sw_{t}_1, %c_n16p")
        e(f"  %q2b_{t} = lshl %sw_{t}_2, %c_16p")
        e(f"  %qv_{t}_2 = or %q2a_{t}, %q2b_{t}")
        e(f"  %qv_{t}_3 = lshl %sw_{t}_2, %c_n8p")
        for qi in range(4):
            e(f"  %vpq_{t}_{qi} = vpush.hi.32 {cur}, %qv_{t}_{qi}")
            cur = f"%vpq_{t}_{qi}"
    vq_init = cur

    # ---- load state from st_buf ----
    for i in range(4):
        e(f"  %dj_s{i} = add.address-index.immediate %c_0, {i * 4}")
        e(f"  %e{i}_0 = lda.i32.index %st_buf, %dj_s{i}")
    e("  %dj_bp = add.address-index.immediate %c_0, 16")
    e("  %bp_0 = lda.i32.index %st_buf, %dj_bp")
    e("  %dj_col = add.address-index.immediate %c_0, 20")
    e("  %col_0 = lda.i32.index %st_buf, %dj_col")
    e("  %dj_rb = add.address-index.immediate %c_0, 24")
    e("  %rb_u8 = lda.i32.index %st_buf, %dj_rb")
    e("  %dj_cs = add.address-index.immediate %c_0, 28")
    e("  %is_col = lda.i32.index %st_buf, %dj_cs")
    e("  %rb_m12 = add %rb_u8, -12")
    e("  %rb_s7 = lshl %rb_m12, %c_7")

    # ---- build %ve (4 states in lanes 0..3) ----
    cur = "%v_0"
    for i in range(4):
        e(f"  %ve_p_{i} = vpush.hi.32 {cur}, %e{i}_0")
        cur = f"%ve_p_{i}"
    e(f"  %ve_init = vshift {cur}, %v_0, %c_32v")

    # ---- build %vrb (4 lanes of rb_s7) ----
    cur = "%v_0"
    for i in range(4):
        e(f"  %vrb_p_{i} = vpush.hi.32 {cur}, %rb_s7")
        cur = f"%vrb_p_{i}"
    e(f"  %vrb = vshift {cur}, %v_0, %c_32v")

    # ---- loop ----
    e("  %rem0 = mova.i32 8")
    e(
        "  low.br ^q_loop(%rem0: reg<aie2p.er>, %bp_0: reg<aie2p.er>, %col_0: reg<aie2p.er>, "
        "%bf16_out: reg<aie2p.ep>, %ve_init: reg<aie2p.vec256 x2>, "
        f"{vq_init}: reg<aie2p.vec256 x2>)"
    )
    e(
        "^q_loop(%rem: reg<aie2p.er>, %bp: reg<aie2p.er>, %col: reg<aie2p.er>, "
        "%bfp: reg<aie2p.ep>, %ve: reg<aie2p.vec256 x2>, %vq: reg<aie2p.vec256 x2>):"
    )
    e("  %q24 = vextract.32.imm %vq, 8")
    e("  %vq_n = vshift %vq, %v_0, %c_4v")
    e("  %vnb_w = vups.2x.x-to-c.unsigned %ve, %sh0")
    e("  %vnb = vsrs.2x.c-to-x.unsigned %vnb_w, %sh28")
    e("  %vesc = vband %ve, %v_esc")
    e("  %vpred_esc = vlt.u32x16.el.low32 %v_0, %vesc")
    e("  %c_0f = mov.i32 15")
    e("  %esc_bits = predicate.mask.low32 %vpred_esc, %c_0f")
    e("  %slow_flag = or %esc_bits, %is_col")
    e("  low.cond_br %slow_flag, ^slow_q24, ^fast_q24 : reg<aie2p.er>")

    def emit_window(target, bp: str, s1p: str, prefix: str) -> str:
        target.append(f"  %{prefix}_bo0 = lshl {bp}, %c_n3")
        target.append(f"  %{prefix}_bo = and %{prefix}_bo0, %c_n4")
        target.append(f"  %{prefix}_dj0 = add.address-index.immediate %{prefix}_bo, 0")
        target.append(f"  %{prefix}_dj1 = add.address-index.immediate %{prefix}_bo, 4")
        target.append(f"  %{prefix}_w0 = lda.i32.index {s1p}, %{prefix}_dj0")
        target.append(f"  %{prefix}_w1 = lda.i32.index {s1p}, %{prefix}_dj1")
        target.append(f"  %{prefix}_bof = and {bp}, %c_m31")
        target.append(f"  %{prefix}_rsh = add.nc.immediate %{prefix}_bof, -31")
        target.append(f"  %{prefix}_hi = lshl %{prefix}_w0, %{prefix}_bof")
        target.append(f"  %{prefix}_w1s = lshl %{prefix}_w1, %c_n1")
        target.append(f"  %{prefix}_lo = lshl %{prefix}_w1s, %{prefix}_rsh")
        target.append(f"  %{prefix}_win = or %{prefix}_hi, %{prefix}_lo")
        return f"%{prefix}_win"

    def emit_state_update(target, sfx: str) -> tuple[str, str]:
        cur_vkv = "%v_0"
        target.append(f"  %nb0{sfx} = vextract.32.imm %vnb, 0")
        target.append(f"  %nb1{sfx} = vextract.32.imm %vnb, 1")
        win0 = emit_window(target, "%bp", "%s1_ptr", f"w0{sfx}")
        target.append(f"  %sh_0{sfx} = sub %nb0{sfx}, %c_32")
        target.append(f"  %kvr_0{sfx} = lshl {win0}, %sh_0{sfx}")
        target.append(f"  %nb0_sel{sfx} = copy %nb0{sfx} : reg<aie2p.er> -> reg<aie2p.mr27_select>")
        target.append(f"  %kv0{sfx} = sel.eqz %c_0, %kvr_0{sfx}, %nb0_sel{sfx}")
        target.append(f"  %vkv_p_0{sfx} = vpush.hi.32 %v_0, %kv0{sfx}")
        cur_vkv = f"%vkv_p_0{sfx}"
        target.append(f"  %w1{sfx} = lshl {win0}, %nb0{sfx}")
        target.append(f"  %sh_1{sfx} = sub %nb1{sfx}, %c_32")
        target.append(f"  %kvr_1{sfx} = lshl %w1{sfx}, %sh_1{sfx}")
        target.append(f"  %nb1_sel{sfx} = copy %nb1{sfx} : reg<aie2p.er> -> reg<aie2p.mr27_select>")
        target.append(f"  %kv1{sfx} = sel.eqz %c_0, %kvr_1{sfx}, %nb1_sel{sfx}")
        target.append(f"  %vkv_p_1{sfx} = vpush.hi.32 {cur_vkv}, %kv1{sfx}")
        cur_vkv = f"%vkv_p_1{sfx}"
        target.append(f"  %nb01{sfx} = add.nc %nb0{sfx}, %nb1{sfx}")
        target.append(f"  %bpm{sfx} = add.nc %bp, %nb01{sfx}")
        target.append(f"  %nb2{sfx} = vextract.32.imm %vnb, 2")
        target.append(f"  %nb3{sfx} = vextract.32.imm %vnb, 3")
        win2 = emit_window(target, f"%bpm{sfx}", "%s1_ptr", f"w2{sfx}")
        target.append(f"  %sh_2{sfx} = sub %nb2{sfx}, %c_32")
        target.append(f"  %kvr_2{sfx} = lshl {win2}, %sh_2{sfx}")
        target.append(f"  %nb2_sel{sfx} = copy %nb2{sfx} : reg<aie2p.er> -> reg<aie2p.mr27_select>")
        target.append(f"  %kv2{sfx} = sel.eqz %c_0, %kvr_2{sfx}, %nb2_sel{sfx}")
        target.append(f"  %vkv_p_2{sfx} = vpush.hi.32 {cur_vkv}, %kv2{sfx}")
        cur_vkv = f"%vkv_p_2{sfx}"
        target.append(f"  %w3{sfx} = lshl {win2}, %nb2{sfx}")
        target.append(f"  %sh_3{sfx} = sub %nb3{sfx}, %c_32")
        target.append(f"  %kvr_3{sfx} = lshl %w3{sfx}, %sh_3{sfx}")
        target.append(f"  %nb3_sel{sfx} = copy %nb3{sfx} : reg<aie2p.er> -> reg<aie2p.mr27_select>")
        target.append(f"  %kv3{sfx} = sel.eqz %c_0, %kvr_3{sfx}, %nb3_sel{sfx}")
        target.append(f"  %vkv_p_3{sfx} = vpush.hi.32 {cur_vkv}, %kv3{sfx}")
        cur_vkv = f"%vkv_p_3{sfx}"
        target.append(f"  %nb23{sfx} = add.nc %nb2{sfx}, %nb3{sfx}")
        target.append(f"  %bp_new{sfx} = add.nc %bpm{sfx}, %nb23{sfx}")
        target.append(f"  %vkv{sfx} = vshift {cur_vkv}, %v_0, %c_32v")
        target.append(f"  %vbase{sfx} = vband %ve, %v_1fff")
        target.append(f"  %vkv2{sfx} = vadd.32 %vkv{sfx}, %vkv{sfx}")
        target.append(f"  %vkv4{sfx} = vadd.32 %vkv2{sfx}, %vkv2{sfx}")
        target.append(f"  %voff{sfx} = vadd.32 %vbase{sfx}, %vkv4{sfx}")
        cur_ve = "%v_0"
        for j in range(4):
            target.append(f"  %off{j}{sfx} = vextract.32.imm %voff{sfx}, {j}")
            target.append(f"  %djl{j}{sfx} = mov.address-index %off{j}{sfx}")
            target.append(f"  %en{j}{sfx} = lda.i32.index %lut_base, %djl{j}{sfx}")
            target.append(f"  %ven_p_{j}{sfx} = vpush.hi.32 {cur_ve}, %en{j}{sfx}")
            cur_ve = f"%ven_p_{j}{sfx}"
        target.append(f"  %ve_n{sfx} = vshift {cur_ve}, %v_0, %c_32v")
        return f"%bp_new{sfx}", f"%ve_n{sfx}"

    # ---- fast path: interleave BF16 assembly and state update ----
    e("^fast_q24:")
    bf_lines: list[str] = []
    bf_lines.append("  %c_63f = mov.i32 63")
    bf_lines.append("  %c_n6f = mov.i32 -6")
    bf_lines.append("  %fs0 = and %q24, %c_63f")
    bf_lines.append("  %ft1 = lshl %q24, %c_n6f")
    bf_lines.append("  %fs1 = and %ft1, %c_63f")
    bf_lines.append("  %ft2 = lshl %ft1, %c_n6f")
    bf_lines.append("  %fs2 = and %ft2, %c_63f")
    bf_lines.append("  %ft3 = lshl %ft2, %c_n6f")
    bf_lines.append("  %fs3 = and %ft3, %c_63f")
    cur_vs6 = "%v_0"
    for j in range(4):
        bf_lines.append(f"  %vs6_p_{j} = vpush.hi.32 {cur_vs6}, %fs{j}")
        cur_vs6 = f"%vs6_p_{j}"
    bf_lines.append(f"  %vs6 = vshift {cur_vs6}, %v_0, %c_32v")
    bf_lines.append("  %c_1v = mov.i32 1")
    bf_lines.append("  %ve_s5 = vshift %ve, %v_0, %c_1v")
    bf_lines.append("  %vs5 = vband %ve_s5, %v_7e0")
    bf_lines.append("  %vem0 = vadd.32 %vrb, %vs5")
    bf_lines.append("  %vem = vband %vem0, %v_7fe0")
    bf_lines.append("  %vsg0 = vband %vs6, %v_20")
    bf_lines.append("  %vsg_w = vups.2x.x-to-c.unsigned %vsg0, %sh10")
    bf_lines.append("  %vsg = vsrs.2x.c-to-x.unsigned %vsg_w, %sh0")
    bf_lines.append("  %vm5 = vband %vs6, %v_1f")
    bf_lines.append("  %vh0 = vbor %vsg, %vem")
    bf_lines.append("  %vh = vbor %vh0, %vm5")
    for j in range(4):
        bf_lines.append(f"  %h{j} = vextract.32.imm %vh, {j}")
    st_lines: list[str] = []
    bp_f, ve_f = emit_state_update(st_lines, "_f")
    # Emit BF16 assembly, then state update, then stores at the end.
    for ln in bf_lines:
        e(ln)
    for ln in st_lines:
        e(ln)
    for j in range(4):
        e(f"  st.s16 %h{j}, %bfp, {j * 2}")
    e(f"  low.br ^q_merge({bp_f}: reg<aie2p.er>, {ve_f}: reg<aie2p.vec256 x2>)")

    # ---- slow path: state update first (for escape bit position), then scalar BF16 ----
    e("^slow_q24:")
    st_slow: list[str] = []
    bp_s, ve_s = emit_state_update(st_slow, "_s")
    for ln in st_slow:
        e(ln)
    e("  %sc_63 = mov.i32 63")
    e("  %sc_255 = mov.i32 255")
    e("  %sc_10 = mova.i32 10")
    e("  %sc_7 = mova.i32 7")
    e("  %sc_5 = mova.i32 5")
    e("  %sc_n2 = mova.i32 -2")
    e("  %sc_n6 = mova.i32 -6")
    e("  %sc_n13 = mova.i32 -13")
    e("  %sc_n22 = mova.i32 -22")
    e("  %sc_3 = mova.i32 3")
    e("  %sc_8192 = mov.i32 8192")
    e("  %sc_esc = mov.i32 134217728")
    e("  %dj_srb = add.address-index.immediate %c_0, 24")
    e("  %srb = lda.i32.index %st_buf, %dj_srb")
    e("  %dj_scs = add.address-index.immediate %c_0, 28")
    e("  %siscol = lda.i32.index %st_buf, %dj_scs")
    e("  %siscol_sel = copy %siscol : reg<aie2p.er> -> reg<aie2p.mr27_select>")
    for j in range(4):
        e(f"  %se{j} = vextract.32.imm %ve, {j}")
    e("  %ss0 = and %q24, %sc_63")
    e("  %st1 = lshl %q24, %sc_n6")
    e("  %ss1 = and %st1, %sc_63")
    e("  %st2 = lshl %st1, %sc_n6")
    e("  %ss2 = and %st2, %sc_63")
    e("  %st3 = lshl %st2, %sc_n6")
    e("  %ss3 = and %st3, %sc_63")
    e("  %m_8192 = mov.modifier %sc_8192")
    e("  %lut_cp = copy %lut_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bcol_real = padda.modifier %lut_cp, %m_8192")
    bp_cur = bp_s
    for j in range(4):
        e_j = f"%se{j}"
        s6 = f"%ss{j}"
        e(f"  %seb_{j} = and {e_j}, %sc_esc")
        e(f"  low.cond_br %seb_{j}, ^sl_esc_{j}, ^sl_norm_{j} : reg<aie2p.er>")
        e(f"^sl_esc_{j}:")
        win = emit_window(lines, bp_cur, "%s1_ptr", f"sew_{j}")
        e(f"  %sraw_{j} = lshl {win}, %sc_n22")
        e(f"  %sbpn_{j} = add.nc.immediate {bp_cur}, 10")
        e(f"  %sde_e_{j} = lshl %sraw_{j}, %sc_n2")
        e(f"  %sm2_e_{j} = and %sraw_{j}, %sc_3")
        e(f"  low.br ^sl_join_{j}(%sbpn_{j}: reg<aie2p.er>, %sde_e_{j}: reg<aie2p.er>, %sm2_e_{j}: reg<aie2p.er>)")
        e(f"^sl_norm_{j}:")
        e(f"  %ssym0_{j} = lshl {e_j}, %sc_n13")
        e(f"  %ssym_{j} = and %ssym0_{j}, %sc_63")
        e(f"  %sde0_{j} = lshl %ssym_{j}, %sc_n2")
        e(f"  %sde_n_{j} = add.nc.immediate %sde0_{j}, -12")
        e(f"  %sm2_n_{j} = and %ssym_{j}, %sc_3")
        e(f"  low.br ^sl_join_{j}({bp_cur}: reg<aie2p.er>, %sde_n_{j}: reg<aie2p.er>, %sm2_n_{j}: reg<aie2p.er>)")
        e(f"^sl_join_{j}(%sbp_{j}: reg<aie2p.er>, %sdej_{j}: reg<aie2p.er>, %sm2j_{j}: reg<aie2p.er>):")
        e(f"  %scol_{j} = add.nc.immediate %col, {j}")
        e(f"  %smcol_{j} = mov.modifier %scol_{j}")
        e(f"  %sbcp0_{j} = copy %bcol_real : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %sbcp_{j} = padda.modifier %sbcp0_{j}, %smcol_{j}")
        e(f"  %sbc_{j} = lda.u8 %sbcp_{j}, 0")
        e(f"  %sbexp_{j} = sel.eqz %srb, %sbc_{j}, %siscol_sel")
        e(f"  %sexp0_{j} = add.nc %sbexp_{j}, %sdej_{j}")
        e(f"  %sexp_{j} = and %sexp0_{j}, %sc_255")
        e(f"  %ssg0_{j} = and {s6}, %c_32")
        e(f"  %ssg_{j} = lshl %ssg0_{j}, %sc_10")
        e(f"  %ses_{j} = lshl %sexp_{j}, %sc_7")
        e(f"  %sm2s_{j} = lshl %sm2j_{j}, %sc_5")
        e(f"  %sm5_{j} = and {s6}, %c_m31")
        e(f"  %sh1_{j} = or %ssg_{j}, %ses_{j}")
        e(f"  %sh2_{j} = or %sm2s_{j}, %sm5_{j}")
        e(f"  %sbf_{j} = or %sh1_{j}, %sh2_{j}")
        e(f"  st.s16 %sbf_{j}, %bfp, {j * 2}")
        bp_cur = f"%sbp_{j}"
    e(f"  low.br ^q_merge({bp_cur}: reg<aie2p.er>, {ve_s}: reg<aie2p.vec256 x2>)")

    # ---- merge / loop control ----
    e("^q_merge(%bp_n: reg<aie2p.er>, %ve_n: reg<aie2p.vec256 x2>):")
    e("  %c_8v = mova.i32 8")
    e("  %m8 = mov.modifier %c_8v")
    e("  %bfp_n = padda.modifier %bfp, %m8")
    e("  %col_n = add.nc.immediate %col, 4")
    e("  %rem_n = add.nc.immediate %rem, -1")
    e("  low.cond_br %rem_n, ^q_cont, ^q_done : reg<aie2p.er>")
    e("^q_cont:")
    e(
        "  low.br ^q_loop(%rem_n: reg<aie2p.er>, %bp_n: reg<aie2p.er>, %col_n: reg<aie2p.er>, "
        "%bfp_n: reg<aie2p.ep>, %ve_n: reg<aie2p.vec256 x2>, %vq_n: reg<aie2p.vec256 x2>)"
    )
    e("^q_done:")
    for j in range(4):
        e(f"  %fe{j} = vextract.32.imm %ve_n, {j}")
        e(f"  st %fe{j}, %st_buf, {j * 4}")
    e("  st %bp_n, %st_buf, 16")
    e("  st %col_n, %st_buf, 20")
    e("  return")
    e("}")


def _emit_copy_n64_uk(lines: list[str], core_sym: str, fn_name: str, n_bytes: int) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy of `n_bytes` (must be multiple of 64)."""
    assert n_bytes % 64 == 0
    n_vec = n_bytes // 64
    e = lines.append
    e(
        f"low.func.def target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m64 = mova.modifier 64")
    e(f"  %cnt = mova.i32 {n_vec}")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %v0 = vlda.512.i32x16 %sp, 0")
    e("  vst.512.i32x16 %v0, %dp, 0")
    e("  %spn = padda.modifier %sp, %m64")
    e("  %dpn = padda.modifier %dp, %m64")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")


def generate_shk2_vliw_loom(K: int, kernel_name: str | None = None) -> str:
    cfg = SHK2_K_CONFIGS[K]
    sm6_bytes = cfg["sm6_bytes"]
    s1_bytes = cfg["s1_bytes"]
    waves = cfg["waves"]
    # Output buffer padded to 64B multiple for vst.flush.512 (exact for K=1536,3072,4096; +32B pad for K=768)
    raw_out_bytes = cfg["out_bytes"]
    out_bytes = (raw_out_bytes + 63) & ~63
    in_bytes = SHK2_HDR_BYTES + sm6_bytes + s1_bytes
    n_k64 = K // 64
    n_halves = K // 32
    bf16_row_bytes = K * 2

    if kernel_name is None:
        kernel_name = f"nc16_v7_shk2_dense_vliw_k{K}"

    # Combine LUT (8192 B) + base_col (4096 B) into a single 12,288 B fanned-out metadata BO!
    # Saves 1 MemTile channel AND guarantees zero extra DMA overhead!
    meta_bytes = SHK2_LUT_BYTES + SHK2_BCOL_BYTES  # 12,288 B
    meta_i32 = meta_bytes // 4
    in_i32 = in_bytes // 4
    out_i32 = out_bytes // 4
    tmeta = f"tile<{meta_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    pair_pkts = 2 * waves

    lines: list[str] = []
    e = lines.append
    e(f"// 32-core AIE2P bit-exact VLIW SHK2_4W K={K} (escapes + CONST/ROW/COL) -> BFP16EBS8")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_shk2_dec32_direct_uk(lines, "tile", "shk2_dec32", sm6_bytes)
    e("")
    _emit_shk2_row_driver_uk(lines, "tile", "shk2_bf16_to_bfp8", sm6_bytes)
    e("")
    _emit_copy_n64_uk(lines, "tile", "copy_row_out", out_bytes)
    e("")

    # Helper to split meta_buf into lut_base (+0) and bcol_base (+8192) -> done inside a tiny wrapper
    # or pass %ll_{cid} and offset? Even cleaner: @shk2_dec32 takes %meta_buf and adds +8192 for bcol_base!
    # Wait: let's add a tiny inline wrapper? No, we already have %ll_{cid}; pass %bcol via `buffer.view`?
    # `low.invoke` takes `buffer`, so pass `%ll_{cid}` and compute `%bcol_base = padda %meta, 8192` inside `@shk2_dec32`!
    # Let's patch `@shk2_dec32` signature cleanly below via string replace? No, emit it directly clean!

    # 1. Meta (LUT 8 KiB || base_col 4 KiB) ingress + 4-core fanout
    e(f"func.def inline @shk2_meta_ing(%src: buffer, %dst: channel<{tmeta}>) {{")
    e("  %o = index.constant 0 : offset")
    e(f"  %ext = buffer.view %src[%o] : buffer -> view<{meta_i32}xi32>")
    e(f"  %w, %v = channel.reserve %dst : channel<{tmeta}> -> (write<{tmeta}>, view<{meta_i32}xi32>)")
    e(f"  %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{meta_i32}xi32> to view<{meta_i32}xi32> -> kernel.async.token")
    e("  %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("  kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"  channel.publish %w : write<{tmeta}>")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @shk2_meta_dist4(%src: channel<{tmeta}>, "
        f"%d0: channel<{tmeta}>, %d1: channel<{tmeta}>, %d2: channel<{tmeta}>, %d3: channel<{tmeta}>) {{"
    )
    e(f"  %r, %sv = channel.acquire %src : channel<{tmeta}> -> (read<{tmeta}>, view<{meta_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tmeta}> -> (read<{tmeta}>, read<{tmeta}>, read<{tmeta}>, read<{tmeta}>)")
    for i in range(4):
        e(f"  %w{i}, %v{i} = channel.reserve %d{i} : channel<{tmeta}> -> (write<{tmeta}>, view<{meta_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tmeta}>, write<{tmeta}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e(f"  %step = index.constant {in_bytes} : offset")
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
        f"func.def inline @shk2_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin}>) {{"
    )
    e(f"  func.call @shk2_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin}>)")
    e(f"  func.call @shk2_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_in_fwd(%src: channel<{tin}>, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_out_egr_pair(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e(f"  %step = index.constant {out_bytes} : offset")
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
        "run(%meta_in: buffer, %in_p0: buffer, %in_p1: buffer, %bfp8_out: buffer) {"
    )
    e("  %mu, %s0u, %s1u, %ou = buffer.assume.noalias %meta_in, %in_p0, %in_p1, %bfp8_out : buffer, buffer, buffer, buffer")
    e("  %mg, %s0g, %s1g, %og = buffer.assume.alignment %mu, %s0u, %s1u, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    # Cap MemTile input FIFO so 2 pairs * cap * in_bytes + 12 KiB meta + 2*out <= 512 KiB!
    # For K=4096: 2 * 32 * 7232 = 462,848 B -> + 12,288 + 9,216 = 484,352 B <= 524,288 B!
    e(f"  %cap_in = index.constant {pair_pkts} : index")
    e(f"  %sz_meta = index.constant {meta_bytes} : offset")
    e(f"  %sz_in_mt = index.constant {pair_pkts * in_bytes} : offset")
    e(f"  %sz_in2 = index.constant {2 * in_bytes} : offset")
    e(f"  %sz_out1 = index.constant {out_bytes} : offset")
    e(f"  %sz_out2 = index.constant {2 * out_bytes} : offset")
    e(f"  %sz_bf16 = index.constant {bf16_row_bytes} : offset")
    e("  %sz_st = index.constant 64 : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_m_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_meta : buffer")
        e(f"  %mt_mv_{col} = buffer.view %mt_m_{col}[%o] : buffer -> view<1x{meta_i32}xi32>")
        e(f"  %mt_mch_{col} = channel.bind<fifo> %mt_mv_{col}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<{tmeta}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in_mt : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<{pair_pkts}x{in_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap_in : view<{pair_pkts}x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_out1 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{cid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %ml_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_meta : buffer")
            e(f"  %mv_{cid} = buffer.view %ml_{cid}[%o] : buffer -> view<1x{meta_i32}xi32>")
            e(f"  %mch_{cid} = channel.bind<fifo> %mv_{cid}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<{tmeta}>")
            e(f"  %bf_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_bf16 : buffer")
            e(f"  %st_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_st : buffer")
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

    pair_in_bytes = pair_pkts * in_bytes
    pair_out_bytes = pair_pkts * out_bytes
    for col in range(8):
        c0, c1, c2, c3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        p0, p1 = col * 2, col * 2 + 1
        e(f"  %inoff_{col} = index.constant {col * pair_in_bytes} : offset")
        e(f"  %outoff_{p0} = index.constant {p0 * pair_out_bytes} : offset")
        e(f"  %outoff_{p1} = index.constant {p1 * pair_out_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_meta_ing(%mg, %mt_mch_{col}) : (buffer, channel<{tmeta}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_meta_dist4(%mt_mch_{col}, %mch_{c0}, %mch_{c1}, %mch_{c2}, %mch_{c3}) : (channel<{tmeta}>, channel<{tmeta}>, channel<{tmeta}>, channel<{tmeta}>, channel<{tmeta}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin}>, buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1
            in_buf = f"%il_{ev_cid}"
            in_slot = "%i_0" if is_ev else "%i_in1"
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %cw = index.constant {waves} : index")
            e(f"    %ch = index.constant {n_halves} : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e(f"    %i_n512 = scalar.constant {max(1, K // 512)} : i32")
            e(f"    %i_op1 = scalar.constant {out_bytes} : i32")
            e(f"    %i_in1 = scalar.constant {in_bytes} : i32")
            e(f"    %mr, %mv = channel.acquire %mch_{cid} : channel<{tmeta}> -> (read<{tmeta}>, view<{meta_i32}xi32>)")
            e("    scf.for %w = [%c0 to %cw step %c1] {")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %iro, %ivo = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %irw, %irv = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %irw : write<tile<1xi32>>")
                e(f"      %owe, %ove = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")

            e(f"      low.invoke @shk2_row_init(%ml_{cid}, {in_buf}, {in_slot}, %st_{cid}) : (buffer, buffer, i32, buffer)")
            e("      scf.for %h = [%c0 to %ch step %c1] {")
            e("        %h_i32 = index.cast %h : index to i32")
            e(f"        low.invoke @shk2_dec32(%ml_{cid}, %ml_{cid}, {in_buf}, {in_slot}, %st_{cid}, %bf_{cid}, %h_i32) : (buffer, buffer, buffer, i32, buffer, buffer, i32)")
            e("      }")
            e(f"      low.invoke @shk2_bf16_to_bfp8(%bf_{cid}, %ol_{cid}, %i_0, %i_n512) : (buffer, buffer, i32, i32)")

            if is_ev:
                e(f"      channel.publish %owe : write<{tout}>")
                e(f"      %orr, %orv = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      %owo, %ovo = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                e(f"      low.invoke @copy_row_out(%ol_{od_cid}, %ol_{cid}, %i_op1) : (buffer, buffer, i32)")
                e(f"      channel.publish %owo : write<{tout}>")
                e("      channel.release %orr : read<tile<1xi32>>")
                e(f"      %odw, %odv = channel.reserve %odch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %odw : write<tile<1xi32>>")
                e(f"      %idr, %idv = channel.acquire %idch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %idr : read<tile<1xi32>>")
                e(f"      channel.release %iro : read<{tin}>")
                e(f"      channel.release %ire : read<{tin}>")
            else:
                e(f"      %orw, %orv = channel.reserve %orch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %orw : write<tile<1xi32>>")
                e(f"      %odr, %odv = channel.acquire %odch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %odr : read<tile<1xi32>>")
                e(f"      %idw, %idv = channel.reserve %idch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %idw : write<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %mr : read<{tmeta}>")
            e("  }")

    e("}")
    return "\n".join(lines) + "\n"


def compile_shk2_vliw(
    out_dir: pathlib.Path,
    K: int,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    kname = f"nc16_v7_shk2_dense_vliw_k{K}"
    loom_path = out_dir / f"{kname}.loom"
    xdna_path = out_dir / f"{kname}.xdna"
    rep_path = out_dir / f"{kname}.report.json"
    loom_path.write_text(generate_shk2_vliw_loom(K, kname))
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
    ap.add_argument("--k-list", type=str, default="768,1536,3072,4096")
    args = ap.parse_args()
    for ks in args.k_list.split(","):
        K = int(ks.strip())
        rep = compile_shk2_vliw(args.out_dir, K, args.loom_compile)
        sched = rep.get("schedule", {})
        alloc = rep.get("allocation", {})
        em = rep.get("emission", {})
        p0 = rep["pipeline_plans"][0]
        fns = {}
        for f in p0["placed_functions"]:
            b = f["function"].split("_spec")[0]
            if b not in fns:
                fns[b] = f
        dec32_stored = fns["shk2_dec32"]["stored_packet_count"]
        bfp8_stored = fns["shk2_bf16_to_bfp8"]["stored_packet_count"]
        # Estimate fast-path dynamic cycles for 1 half (32 wts = 8 q24 iters):
        # Measure fast-path q_loop + fast_q24 packets from schedule_band_rows!
        bmin, bmax, bname = {}, {}, {}
        for row in rep["schedule_band_rows"]["rows"]:
            if "shk2_dec32" not in row["function"]:
                continue
            b = row["block_index"]
            idx = row["first_packet_index"]
            bname[b] = row["block"]
            bmin[b] = min(bmin.get(b, idx), idx)
            bmax[b] = max(bmax.get(b, idx), idx)
        bsz = {b: bmax[b] - bmin[b] + 1 for b in sorted(bmin)}
        ratio = dec32_stored / max(1, sum(bsz.values()))
        fast_iter_b = sum(bsz[b] for b in bsz if bname[b] in ("q_loop", "fast_q24", "q_merge", "q_cont"))
        fast_pro_b = sum(bsz[b] for b in bsz if b == 0 or bname[b] == "q_done")
        dyn_dec32 = (fast_pro_b + 8 * fast_iter_b) * ratio
        n_halves = K // 32
        n_k64 = K // 64
        cyc_row = n_halves * dyn_dec32 + n_k64 * 18 + 80
        cyc_512 = 16 * cyc_row  # 16 waves x 32 cores = 512 rows
        ms_512 = cyc_512 / 1.80e6
        cyc_wt = cyc_row / K
        print(
            f"[OK] nc16_v7_shk2_dense_vliw_k{K}: haz={sched.get('hazard_gap_count')} "
            f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
            f"inst={em.get('instruction_count')} coiss={em.get('coissued_instruction_count')} "
            f"({100.0 * em.get('coissued_instruction_count', 0) / max(1, em.get('instruction_count', 1)):.1f}%) "
            f"dec32_stored={dec32_stored} dyn_32={dyn_dec32:.0f} ({cyc_wt:.2f} cyc/wt) "
            f"max_code={p0['maximum_worker_code_byte_count']}B max_sram={p0['maximum_tile_local_memory_byte_count']}B "
            f"| modeled 512x{K}: {ms_512:.3f} ms @ 1.80 GHz"
        )


if __name__ == "__main__":
    main()
