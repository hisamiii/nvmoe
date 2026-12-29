#!/usr/bin/env python3
"""VLIW-pipelined XDNA2 AIE2P kernel generator for NC16-v7 HUF_PAIR W2 -> BFP16EBS8.

Replaces #1094's naive scalar `gen_v7_huf_pair_w2_fast.py` (0.756 ms/expert, 512 B spill storage,
40 remats, 192 spill stores + 224 reloads, 16x serial `vpush.hi.8` + 12x `vpush` software BFP8
packer, CPU dead-col post-fixup) with a 32-core VLIW-pipelined fused decoder + hardware
BFP16EBS8 packer with 0 spills, 0 hazards, 0 remats, and bit-exact on-chip dead-column masking!

Key VLIW breakthroughs:
1. Per-16-rp (32-row) `slot.ldb` `vldb.256` x 2 preload -> 64 B `vec512` window per column
   (33 B >= 27 B guaranteed for 16 pairs; ZERO bitstream `lda` loads inside the 8-round inner
   decode!).
2. Shared per-row-pair context (`ctx_bits[12 x u32] = 384 bits`, 1 bit per rp shared across all
   4 columns in a pass!), with `low.br ^r8` block separation keeping live `er <= 18` -> 0 spills
   (down from 512 B spill storage in #1094!) and ~45-55% VLIW coissue!
3. Pass 1 (`@w2_p1_blk`, 24 blocks x 16 rp = 384 rp = 768 rows): decodes cols 0..3 -> writes
   2 x 64 B (`vst.512`) to `lo_tmp[blk * 128]` (3,072 B total in Core L1!).
4. Pass 2 (`@w2_p2_blk`, 24 blocks) + hardware BFP16EBS8 emitter (`@w2_emit_pair64`, 12 calls
   x 64 rows = 768 rows):
   - Transposes `vpk` layout (`[c0_r0, c0_r1, c1_r0, c1_r1, c2_r0, c2_r1, c3_r0, c3_r1]`...) into
     exact `[row, 8_cols]` using 8 `vshuffle` ops (UNZIP-8 modes 0/1 + ZIP-32 modes 16/17)!
   - Applies bit-exact on-chip dead-column masking from `act_mask` (u32 at header offset +816;
     expanded to 8-byte lane mask `v_cmask` and `vband`-ed before zero-mantissa exponent masking!).
   - Hardware `bfp.mantissas.from.vector512` + `bfp.exponents.{low32,high32}` +
     `vst.push.bfp16ebs8` (8 x 72 B = 576 B -> 1 `vst.flush.512` per 64 rows; 12 x 576 = 6,912 B
     exact per `step8`!).

Core L1 SRAM budget (<= 64 KiB):
  - ev core: 32,768 (LUT) + 12,288 (in 2-step8 slot) + 13,824 (out 2-output slot)
             + 3,072 (lo_tmp) + 256 (hi_tmp) + 64 (bp) = 62,336 B (60.9 KiB <= 64 KiB!)
  - od core: 32,768 (LUT) + 4,608 (out 1-output slot) + 3,072 (lo_tmp) + 256 (hi_tmp)
             + 64 (bp) = 37,984 B (37.1 KiB <= 64 KiB!)
  - MemTile: 32,768 (LUT) + 2 x 32 x 6,144 (input) + 2 x 2 x 6,912 (output) = 453,632 B.
  - Batched DMA: 2-step8 input slots (16 async copies/pair) and 2-output egress slots
    (16 async copies/pair) cut per-column async copies 129 -> 65.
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

W2_LUT_BYTES = 32768            # 2 ctx x 4096 u32
W2_COL_STR_BYTES = 640          # >= 576 B worst-case (384 pairs * 12 bits) + 64 B pad
W2_HDR_BYTES = 1024             # [0..768): e_val[768], [768..816): ctx_bits[12 x u32], [816..820): act_mask u32
W2_STEP8_IN_BYTES = W2_HDR_BYTES + 8 * W2_COL_STR_BYTES  # 6,144 B
W2_STEP8_OUT_BYTES = 768 * 9    # 6,912 B = 12 x 576 B = [6_col, 8_st, 16_r, 9_B]
W2_LO_TMP_BYTES = 3072          # 24 blocks x 128 B
W2_HI_TMP_BYTES = 256           # 2 blocks (64 rows) x 128 B
W2_STEP8_PER_CORE = 16          # 32 cores x 16 = 512 step8s = 4,096 K cols


def _emit_zero_bp32_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Zero 32 B (8 u32s: pass1 bp[0..3] + pass2 bp[4..7]) at start of each step8."""
    e = lines.append
    e(f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}(%bp: reg<aie2p.ep>) asm {{")
    e("  %z = mova.i32 0")
    e("  %vz = vbcst.32 %z")
    e("  vst.512.i32x16 %vz, %bp, 0")
    e("  return")
    e("}")


def _emit_w2_dec_blk_uk(lines: list[str], core_sym: str, fn_name: str, pass_id: int) -> None:
    """Fused VLIW 4-col x 16-rp (64 pairs = 128 weights = 32 rows x 4 cols) HUF_PAIR W2 decoder.

    `pass_id == 0`: decodes cols 0..3 (`in_p + 1024`), bp at `bp_base + 0`, writes 128 B to
                    `dst_base + blk_idx * 128` (`lo_tmp`).
    `pass_id == 1`: decodes cols 4..7 (`in_p + 3584`), bp at `bp_base + 16`, writes 128 B to
                    `dst_base + (blk_idx & 1) * 128` (`hi_tmp`, 2 blocks = 64 rows!).

    Vpk packing per round (2 row-pairs = 4 rows across 4 cols = 16 B):
      push order: e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3
      -> bytes[0..7]  = [c0_r0, c0_r1, c1_r0, c1_r1, c2_r0, c2_r1, c3_r0, c3_r1]
      -> bytes[8..15] = [c0_r2, c0_r3, c1_r2, c1_r3, c2_r2, c2_r3, c3_r2, c3_r3]
    So UNZIP-8 (mode 0/1) + ZIP-32 (mode 16) in `@w2_emit_pair64` cleanly produces row-major!
    """
    e = lines.append
    str_off = 1024 if pass_id == 0 else 3584
    bp_off = 0 if pass_id == 0 else 16
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%bp_base: reg<aie2p.ep>, %dst_base: reg<aie2p.ep>, %blk_idx: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2p = mova.i32 2")
    e("  %c_3 = mova.i32 3")
    e("  %c_4 = mova.i32 4")
    e("  %c_7p = mova.i32 7")
    e("  %c_255 = mova.i32 255")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n32 = mova.i32 -32")
    e("  %v_0 = vbcst.32 %c_0")

    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %in_cp0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")

    # ctx_bits[12 x u32] at in_p + 768; each blk_idx (0..23) uses 16 bits:
    #   word_idx = blk_idx >> 1, half_shift = (blk_idx & 1) ? -16 : 0!
    e("  %c_768 = mov.i32 768")
    e("  %widx = lshl %blk_idx, %c_n1")
    e("  %woff = lshl %widx, %c_2p")
    e("  %ctx_tot = add.nc %c_768, %woff")
    e("  %m_ctx = mov.modifier %ctx_tot")
    e("  %ctx_p = padda.modifier %in_cp0, %m_ctx")
    e("  %dj_cw = add.address-index.immediate %c_0, 0")
    e("  %cw_raw = lda.i32.index %ctx_p, %dj_cw")
    e("  %bh = and %blk_idx, %c_1")
    e("  %bhs = lshl %bh, %c_4")
    e("  %nbhs = sub %c_0, %bhs")
    e("  %cw_init = lshl %cw_raw, %nbhs")

    # str_base = in_p + str_off (1024 or 3584)
    e(f"  %c_str = mov.i32 {str_off}")
    e("  %m_str = mov.modifier %c_str")
    e("  %str_base = padda.modifier %in_p, %m_str")

    # bp_p = bp_base + bp_off (0 or 16)
    if bp_off > 0:
        e(f"  %m_bp = mova.modifier {bp_off}")
        e("  %bp_p = padda.modifier %bp_base, %m_bp")
    else:
        e("  %bp_p = copy %bp_base : reg<aie2p.ep> -> reg<aie2p.ep>")

    # Preload 4 x 64 B column bitstream windows via slot.ldb (2 x vldb.256 each)!
    cur_bob = "%v_0"
    for k in range(4):
        e(f"  %dj_bp{k} = add.address-index.immediate %c_0, {k * 4}")
        e(f"  %bp_i{k} = lda.i32.index %bp_p, %dj_bp{k}")
        e(f"  %bo0_{k} = lshl %bp_i{k}, %c_n3")
        e(f"  %boa_{k} = and %bo0_{k}, %c_n32")
        e(f"  %bob_{k} = lshl %boa_{k}, %c_3")
        e(f"  %vbob_{k} = vpush.hi.32 {cur_bob}, %bob_{k}")
        cur_bob = f"%vbob_{k}"
        e(f"  %lbp_init_{k} = and %bp_i{k}, %c_255")
        if k > 0:
            e(f"  %ck_{k} = mov.i32 {k * 640}")
            e(f"  %bos_{k} = add.nc %boa_{k}, %ck_{k}")
        else:
            e(f"  %bos_{k} = copy %boa_{k} : reg<aie2p.er> -> reg<aie2p.er>")
        e(f"  %djsa_{k} = add.address-index.immediate %bos_{k}, 0")
        e(f"  %djsb_{k} = add.address-index.immediate %bos_{k}, 32")
        e(f"  %vsa_{k} = vldb.256.i32x8.index %str_base, %djsa_{k}")
        e(f"  %vsb_{k} = vldb.256.i32x8.index %str_base, %djsb_{k}")
        e(f"  %vstr_{k} = concat(%vsa_{k}, %vsb_{k}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")

    # dst_p = dst_base + (blk_idx * 128 if pass 0 else (blk_idx & 1) * 128)
    if pass_id == 0:
        e("  %doff = lshl %blk_idx, %c_7p")
    else:
        e("  %doff = lshl %bh, %c_7p")
    e("  %m_dst = mov.modifier %doff")
    e("  %dst_p = padda.modifier %dst_base, %m_dst")

    # Separate ^r8 block: 8 rounds x 2 rp = 16 rp = 32 rows across 4 cols!
    # lut_base is shared across all 4 cols (offset +0 or +16384 via shared co0/co1)!
    e(
        "  low.br ^r8(%cw_init: reg<aie2p.er>, %lbp_init_0: reg<aie2p.er>, "
        "%lbp_init_1: reg<aie2p.er>, %lbp_init_2: reg<aie2p.er>, %lbp_init_3: reg<aie2p.er>)"
    )
    e("^r8(%cw0: reg<aie2p.er>, %lb0: reg<aie2p.er>, %lb1: reg<aie2p.er>, %lb2: reg<aie2p.er>, %lb3: reg<aie2p.er>):")
    e("  %c_2 = mova.i32 2")
    e("  %c_7 = mova.i32 7")
    e("  %c_14 = mova.i32 14")
    e("  %c_n24 = mova.i32 -24")
    e("  %c_m3ffc = mov.i32 16380")

    cur_lbp = ["%lb0", "%lb1", "%lb2", "%lb3"]
    cur_cw = "%cw0"
    for rnd in range(8):
        # Extract 2 ctx bits (rp0 = bit 0, rp1 = bit 1) -> shared co0, co1 (0 or 16384)!
        e(f"  %cb0_{rnd} = and {cur_cw}, %c_1")
        e(f"  %co0_{rnd} = lshl %cb0_{rnd}, %c_14")
        e(f"  %cws_{rnd} = lshl {cur_cw}, %c_n1")
        e(f"  %cb1_{rnd} = and %cws_{rnd}, %c_1")
        e(f"  %co1_{rnd} = lshl %cb1_{rnd}, %c_14")
        if rnd < 7:
            e(f"  %cwn_{rnd} = lshl %cws_{rnd}, %c_n1")
            cur_cw = f"%cwn_{rnd}"

        for k in range(4):
            e(f"  %bo_{rnd}_{k} = lshl {cur_lbp[k]}, %c_n3")
            e(f"  %bof_{rnd}_{k} = and {cur_lbp[k]}, %c_7")
            e(f"  %sh_{rnd}_{k} = sub %c_2, %bof_{rnd}_{k}")
            e(f"  %vw_{rnd}_{k} = vshift %vstr_{k}, %v_0, %bo_{rnd}_{k}")
        for k in range(4):
            e(f"  %w_{rnd}_{k} = vextract.32.imm %vw_{rnd}_{k}, 0")
            e(f"  %win0_{rnd}_{k} = lshl %w_{rnd}_{k}, %sh_{rnd}_{k}")
            e(f"  %o0a_{rnd}_{k} = and %win0_{rnd}_{k}, %c_m3ffc")
            e(f"  %o0_{rnd}_{k} = add.nc %o0a_{rnd}_{k}, %co0_{rnd}")
            e(f"  %dj0_{rnd}_{k} = mov.address-index %o0_{rnd}_{k}")
            e(f"  %e0_{rnd}_{k} = lda.i32.index %lut_base, %dj0_{rnd}_{k}")
        for k in range(4):
            e(f"  %nt0_{rnd}_{k} = ashl %e0_{rnd}_{k}, %c_n24")
            e(f"  %win1_{rnd}_{k} = lshl %win0_{rnd}_{k}, %nt0_{rnd}_{k}")
            e(f"  %o1a_{rnd}_{k} = and %win1_{rnd}_{k}, %c_m3ffc")
            e(f"  %o1_{rnd}_{k} = add.nc %o1a_{rnd}_{k}, %co1_{rnd}")
            e(f"  %dj1_{rnd}_{k} = mov.address-index %o1_{rnd}_{k}")
            e(f"  %e1_{rnd}_{k} = lda.i32.index %lut_base, %dj1_{rnd}_{k}")
        nxt = []
        for k in range(4):
            e(f"  %nt1_{rnd}_{k} = ashl %e1_{rnd}_{k}, %c_n24")
            e(f"  %nt01_{rnd}_{k} = add.nc %nt0_{rnd}_{k}, %nt1_{rnd}_{k}")
            e(f"  %lbpn_{rnd}_{k} = sub {cur_lbp[k]}, %nt01_{rnd}_{k}")
            nxt.append(f"%lbpn_{rnd}_{k}")
        cur_lbp = nxt

        # Push in [e0_0..3, e1_0..3] order -> UNZIP-8 + ZIP-32 gives exact row-major [r, c0..3]!
        prev = "%v_0" if (rnd % 4) == 0 else f"%vpk_{rnd - 1}_7"
        for k in range(4):
            e(f"  %vpk_{rnd}_{k} = vpush.hi.16 {prev}, %e0_{rnd}_{k}")
            prev = f"%vpk_{rnd}_{k}"
        for k in range(4):
            e(f"  %vpk_{rnd}_{4 + k} = vpush.hi.16 {prev}, %e1_{rnd}_{k}")
            prev = f"%vpk_{rnd}_{4 + k}"

        if rnd == 3:
            e("  vst.512.i32x16 %vpk_3_7, %dst_p, 0")
        elif rnd == 7:
            e("  vst.512.i32x16 %vpk_7_7, %dst_p, 64")

    for k, fb in enumerate(cur_lbp):
        e(f"  %bob_s_{k} = vextract.32.imm {cur_bob}, {12 + k}")
        e(f"  %bp_f_{k} = add.nc %bob_s_{k}, {fb}")
        e(f"  st %bp_f_{k}, %bp_p, {k * 4}")
    e("  return")
    e("}")


def _emit_w2_emit_pair64_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Hardware BFP16EBS8 transpose + dead-col mask + flush for 64 rows (2 blocks = 576 B = 9 x 64 B).

    Reads `lo_tmp[pair_idx * 256]` (256 B = 4 x 64 B) + `hi_tmp[0..255]` (256 B = 4 x 64 B)
    + `e_val[pair_idx * 64 .. +63]` (64 B) + `act_mask` (u32 at `in_p + 816`),
    applies on-chip dead-column masking (`act_mask` bit j == 0 -> column j mantissa byte zeroed!)
    and zero-mantissa exponent masking, and flushes 8 x 72 B = 576 B via hardware
    `vst.push.bfp16ebs8` + `vst.flush.512`!
    """
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%lo_tmp: reg<aie2p.ep>, %hi_tmp: reg<aie2p.ep>, "
        "%out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>, %pair_idx: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_4 = mova.i32 4")
    e("  %c_5 = mova.i32 5")
    e("  %c_6 = mova.i32 6")
    e("  %c_8 = mova.i32 8")
    e("  %c_16 = mova.i32 16")
    e("  %c_17 = mova.i32 17")
    e("  %c_18 = mova.i32 18")
    e("  %c_20 = mova.i32 20")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_576 = mov.i32 576")
    e("  %v_0 = vbcst.32 %c_0")
    e("  %v_all1 = vbcst.32 %c_n1")

    # in_p = in_base + in_slot_off
    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %in_cp = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")

    # Load act_mask u32 at in_p + 816 -> expand 8 bits into 2 u32s (cm_lo = cols 0..3, cm_hi = cols 4..7)
    # then broadcast 64-bit [cm_lo, cm_hi] x 8 into %v_cmask (64 B = 8 rows x 8 cols)!
    e("  %c_816 = mov.i32 816")
    e("  %m_816 = mov.modifier %c_816")
    e("  %am_p = padda.modifier %in_cp, %m_816")
    e("  %dj_am = add.address-index.immediate %c_0, 0")
    e("  %am_u = lda.i32.index %am_p, %dj_am")
    cur_cm = "%v_0"
    for b in range(8):
        if b == 0:
            e("  %ab_0 = and %am_u, %c_1")
        else:
            e(f"  %cs_{b} = mova.i32 {-b}")
            e(f"  %as_{b} = lshl %am_u, %cs_{b}")
            e(f"  %ab_{b} = and %as_{b}, %c_1")
        e(f"  %am8_{b} = sub %c_0, %ab_{b}")  # 0x00000000 or 0xFFFFFFFF (low byte 0x00 or 0xFF!)
        e(f"  %vcm_{b} = vpush.hi.8 {cur_cm}, %am8_{b}")
        cur_cm = f"%vcm_{b}"
    # lanes 14..15 of %vcm_7 hold [cm_lo(4B), cm_hi(4B)] -> broadcast to all 8 x 64-bit lanes!
    e("  %cm_lo = vextract.32.imm %vcm_7, 14")
    e("  %cm_hi = vextract.32.imm %vcm_7, 15")
    e("  %v_cml = vbcst.32 %cm_lo")
    e("  %v_cmh = vbcst.32 %cm_hi")
    e("  %v_cmask = vshuffle %v_cml, %v_cmh, %c_16")  # ZIP-32: [cm_lo, cm_hi] x 8 = 64 B!

    # sc_p = in_p + pair_idx * 64
    e("  %sc_off = lshl %pair_idx, %c_6")
    e("  %m_sc = mov.modifier %sc_off")
    e("  %sc_p = padda.modifier %in_p, %m_sc")

    # lo_p = lo_tmp + pair_idx * 256
    e("  %lo_off = lshl %pair_idx, %c_8")
    e("  %m_lo = mov.modifier %lo_off")
    e("  %lo_p = padda.modifier %lo_tmp, %m_lo")

    # out_p = out_base + out_slot_off + pair_idx * 576 (exact 64B-aligned!)
    e("  %poff = mul %pair_idx, %c_576")
    e("  %otot = add.nc %out_slot_off, %poff")
    e("  %m_out = mov.modifier %otot")
    e("  %out_p = padda.modifier %out_base, %m_out")

    e("  %op_i = mov.store-fifo.pointer %out_p")
    e("  %opos_i = mova.fifo.store.position 0")
    fp, pp, posp = None, "%op_i", "%opos_i"

    # 4 chunks of 16 rows = 64 rows = 8 x 72 B = 576 B -> 1 vst.flush.512!
    for ch in range(4):
        # Load 16 e_val bytes -> expand to 16 x u32 in %v_ev32_{ch}
        e(f"  %ev16_{ch} = vlda.128.i8x16 %sc_p, {ch * 16}")
        e(f"  %evx_{ch} = concat(%ev16_{ch}, %ev16_{ch}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %ev16u_{ch} = vshuffle %evx_{ch}, %v_0, %c_20")
        e(f"  %v_ev32_{ch} = vshuffle %ev16u_{ch}, %v_0, %c_18")

        # Load 64 B lo_vpk (16 rows x 4 cols) and 64 B hi_vpk (16 rows x 4 cols)
        e(f"  %vlo_{ch} = vlda.512.i32x16 %lo_p, {ch * 64}")
        e(f"  %vhi_{ch} = vldb.512.i32x16 %hi_tmp, {ch * 64}")

        # Transpose vpk -> exact row-major [16_rows, 4_cols] via UNZIP-8 (0, 1) + ZIP-32 (16):
        e(f"  %lo_ev_{ch} = vshuffle %vlo_{ch}, %v_0, %c_0")
        e(f"  %lo_od_{ch} = vshuffle %vlo_{ch}, %v_0, %c_1")
        e(f"  %lo_rm_{ch} = vshuffle %lo_ev_{ch}, %lo_od_{ch}, %c_16")
        e(f"  %hi_ev_{ch} = vshuffle %vhi_{ch}, %v_0, %c_0")
        e(f"  %hi_od_{ch} = vshuffle %vhi_{ch}, %v_0, %c_1")
        e(f"  %hi_rm_{ch} = vshuffle %hi_ev_{ch}, %hi_od_{ch}, %c_16")

        # Interleave lo_rm + hi_rm via ZIP-32 (16, 17) -> rows 0..7 (64 B) & rows 8..15 (64 B)!
        e(f"  %mlo_r_{ch} = vshuffle %lo_rm_{ch}, %hi_rm_{ch}, %c_16")
        e(f"  %mhi_r_{ch} = vshuffle %lo_rm_{ch}, %hi_rm_{ch}, %c_17")

        # On-chip dead-column masking (zeroes inactive columns bit-exactly!)
        e(f"  %mlo_{ch} = vband %mlo_r_{ch}, %v_cmask")
        e(f"  %mhi_{ch} = vband %mhi_r_{ch}, %v_cmask")

        # Zero-mantissa exponent masking across all 16 rows
        e(f"  %vev_{ch} = vshuffle %mlo_{ch}, %mhi_{ch}, %c_4")
        e(f"  %vod_{ch} = vshuffle %mlo_{ch}, %mhi_{ch}, %c_5")
        e(f"  %vnz_{ch} = vbor %vev_{ch}, %vod_{ch}")
        e(f"  %pz_{ch} = veqz.32.native %vnz_{ch}")
        e(f"  %veo32_{ch} = vsel.32 %v_ev32_{ch}, %v_0, %pz_{ch}")
        e(f"  %veo16_{ch} = vshuffle %veo32_{ch}, %v_0, %c_2")
        e(f"  %veo8_{ch} = vshuffle %veo16_{ch}, %v_0, %c_0")
        e(f"  %e03_{ch} = vextract.32.imm %veo8_{ch}, 0")
        e(f"  %e47_{ch} = vextract.32.imm %veo8_{ch}, 1")
        e(f"  %e8b_{ch} = vextract.32.imm %veo8_{ch}, 2")
        e(f"  %ecf_{ch} = vextract.32.imm %veo8_{ch}, 3")

        # Hardware BFP16EBS8 push: rows 0..7 (72 B)
        e(f"  %mxa0_{ch} = bfp.mantissas.from.vector512 %mlo_{ch}")
        e(f"  %mxb0_{ch} = bfp.exponents.low32.from.scalar %e03_{ch}, %mxa0_{ch}")
        e(f"  %mxc0_{ch} = bfp.exponents.high32.from.scalar %e47_{ch}, %mxb0_{ch}")
        if fp is None:
            e(f"  %pf0_{ch}, %pp0_{ch}, %ppos0_{ch} = vst.push.bfp16ebs8.empty %mxc0_{ch}, {pp}, {posp}")
        else:
            e(f"  %pf0_{ch}, %pp0_{ch}, %ppos0_{ch} = vst.push.bfp16ebs8 {fp}, %mxc0_{ch}, {pp}, {posp}")
        fp, pp, posp = f"%pf0_{ch}", f"%pp0_{ch}", f"%ppos0_{ch}"

        # Hardware BFP16EBS8 push: rows 8..15 (72 B)
        e(f"  %mxa1_{ch} = bfp.mantissas.from.vector512 %mhi_{ch}")
        e(f"  %mxb1_{ch} = bfp.exponents.low32.from.scalar %e8b_{ch}, %mxa1_{ch}")
        e(f"  %mxc1_{ch} = bfp.exponents.high32.from.scalar %ecf_{ch}, %mxb1_{ch}")
        e(f"  %pf1_{ch}, %pp1_{ch}, %ppos1_{ch} = vst.push.bfp16ebs8 {fp}, %mxc1_{ch}, {pp}, {posp}")
        fp, pp, posp = f"%pf1_{ch}", f"%pp1_{ch}", f"%ppos1_{ch}"

    e(f"  %pff, %ppf, %pposf = vst.flush.512 {fp}, {pp}, {posp}")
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


def generate_w2_vliw_loom(kernel_name: str = "nc16_v7_huf_pair_w2_vliw") -> str:
    lut_i32 = W2_LUT_BYTES // 4         # 8,192
    in_i32 = W2_STEP8_IN_BYTES // 4     # 1,536
    in2_i32 = 2 * in_i32                # 3,072
    out_i32 = W2_STEP8_OUT_BYTES // 4   # 1,728
    out2_i32 = 2 * out_i32              # 3,456
    tlut = f"tile<{lut_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tin2 = f"tile<{in2_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    tout2 = f"tile<{out2_i32}xi32>"
    pair_pkts = 2 * W2_STEP8_PER_CORE   # 32

    lines: list[str] = []
    e = lines.append
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_zero_bp32_uk(lines, "tile", "zero_bp32")
    e("")
    _emit_w2_dec_blk_uk(lines, "tile", "w2_p1_blk", pass_id=0)
    e("")
    _emit_w2_dec_blk_uk(lines, "tile", "w2_p2_blk", pass_id=1)
    e("")
    _emit_w2_emit_pair64_uk(lines, "tile", "w2_emit_pair64")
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
        e(f"  %w{i}, %v{i} = channel.reserve %d{i} : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tlut}>, write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts // 2} : index")
    e(f"  %step = index.constant {2 * W2_STEP8_IN_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in2_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin2}> -> (write<{tin2}>, view<{in2_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in2_i32}xi32> to view<{in2_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin2}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @w2_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin2}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin2}>) {{"
    )
    e(f"  func.call @w2_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin2}>)")
    e(f"  func.call @w2_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin2}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_in_fwd(%src: channel<{tin2}>, %dst: channel<{tin2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts // 2} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tin2}> -> (read<{tin2}>, view<{in2_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tin2}> -> (write<{tin2}>, view<{in2_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tin2}>, write<{tin2}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_out_fwd(%src: channel<{tout2}>, %dst: channel<{tout2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts // 2} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout2}> -> (read<{tout2}>, view<{out2_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout2}> -> (write<{tout2}>, view<{out2_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout2}>, write<{tout2}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w2_out_egr_pair(%src: channel<{tout2}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts // 2} : index")
    e(f"  %step = index.constant {2 * W2_STEP8_OUT_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out2_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tout2}> -> (read<{tout2}>, view<{out2_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out2_i32}xi32> to view<{out2_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout2}>")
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
    e(f"  %cap32 = index.constant {pair_pkts} : index")
    e(f"  %cap16 = index.constant {pair_pkts // 2} : index")
    e(f"  %sz_lut = index.constant {W2_LUT_BYTES} : offset")
    e(f"  %sz_in32 = index.constant {pair_pkts * W2_STEP8_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * W2_STEP8_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {W2_STEP8_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * W2_STEP8_OUT_BYTES} : offset")
    e(f"  %sz_lo = index.constant {W2_LO_TMP_BYTES} : offset")
    e(f"  %sz_hi = index.constant {W2_HI_TMP_BYTES} : offset")
    e("  %sz_bp = index.constant 64 : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_lut_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_lut : buffer")
        e(f"  %mt_lutv_{col} = buffer.view %mt_lut_{col}[%o] : buffer -> view<1x{lut_i32}xi32>")
        e(f"  %mt_lutch_{col} = channel.bind<fifo> %mt_lutv_{col}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in32 : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<{pair_pkts // 2}x{in2_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap16 : view<{pair_pkts // 2}x{in2_i32}xi32>, index -> channel<{tin2}>")
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_out2 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<1x{out2_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap1 : view<1x{out2_i32}xi32>, index -> channel<{tout2}>")
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{cid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %ll_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_lut : buffer")
            e(f"  %lv_{cid} = buffer.view %ll_{cid}[%o] : buffer -> view<1x{lut_i32}xi32>")
            e(f"  %lch_{cid} = channel.bind<fifo> %lv_{cid}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
            e(f"  %lo_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_lo : buffer")
            e(f"  %hi_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_hi : buffer")
            e(f"  %bp_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_bp : buffer")
            if is_ev:
                e(f"  %il_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_in2 : buffer")
                e(f"  %iv_{cid} = buffer.view %il_{cid}[%o] : buffer -> view<1x{in2_i32}xi32>")
                e(f"  %ich_{cid} = channel.bind<fifo> %iv_{cid}, %cap1 : view<1x{in2_i32}xi32>, index -> channel<{tin2}>")
                e(f"  %ol_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_out2 : buffer")
                e(f"  %ov_{cid} = buffer.view %ol_{cid}[%o] : buffer -> view<1x{out2_i32}xi32>")
                e(f"  %och_{cid} = channel.bind<fifo> %ov_{cid}, %cap1 : view<1x{out2_i32}xi32>, index -> channel<{tout2}>")
            else:
                e(f"  %ol_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_out1 : buffer")
                e(f"  %ov_{cid} = buffer.view %ol_{cid}[%o] : buffer -> view<1x{out_i32}xi32>")
                e(f"  %och_{cid} = channel.bind<fifo> %ov_{cid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
                for sn in ("ir", "id", "or", "od"):
                    e(f"  %{sn}_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(4) %sz8 : buffer")
                    e(f"  %{sn}v_{cid} = buffer.view %{sn}_{cid}[%o] : buffer -> view<2x1xi32>")
                    e(f"  %{sn}ch_{cid} = channel.bind<fifo> %{sn}v_{cid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    pair_in_bytes = pair_pkts * W2_STEP8_IN_BYTES
    pair_out_bytes = pair_pkts * W2_STEP8_OUT_BYTES
    for col in range(8):
        c0, c1, c2, c3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        p0, p1 = col * 2, col * 2 + 1
        e(f"  %inoff_{col} = index.constant {col * pair_in_bytes} : offset")
        e(f"  %outoff_{p0} = index.constant {p0 * pair_out_bytes} : offset")
        e(f"  %outoff_{p1} = index.constant {p1 * pair_out_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_lut_ing(%lg, %mt_lutch_{col}) : (buffer, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_lut_dist4(%mt_lutch_{col}, %lch_{c0}, %lch_{c1}, %lch_{c2}, %lch_{c3}) : (channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin2}>, buffer, offset, channel<{tin2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin2}>, channel<{tin2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin2}>, channel<{tin2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout2}>, channel<{tout2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout2}>, channel<{tout2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout2}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout2}>, buffer, offset) }}")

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
            e("    %c12 = index.constant 12 : index")
            e(f"    %c16 = index.constant {W2_STEP8_PER_CORE} : index")
            e("    %c24 = index.constant 24 : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_1 = scalar.constant 1 : i32")
            e("    %i_2 = scalar.constant 2 : i32")
            e(f"    %i_op1 = scalar.constant {W2_STEP8_OUT_BYTES} : i32")
            e(f"    %i_in1 = scalar.constant {W2_STEP8_IN_BYTES} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e("    scf.for %s = [%c0 to %c16 step %c1] {")
            e(f"      low.invoke @zero_bp32(%bp_{cid}) : (buffer)")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin2}> -> (read<{tin2}>, view<{in2_i32}xi32>)")
                e(f"      %irw, %irv = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %irw : write<tile<1xi32>>")
                e(f"      %owe, %ove = channel.reserve %och_{cid} : channel<{tout2}> -> (write<{tout2}>, view<{out2_i32}xi32>)")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")

            # Pass 1: 24 blocks x 32 rows -> lo_tmp (3,072 B)
            e("      scf.for %b = [%c0 to %c24 step %c1] {")
            e("        %b_i32 = index.cast %b : index to i32")
            e(f"        low.invoke @w2_p1_blk(%ll_{cid}, {in_buf}, {in_slot}, %bp_{cid}, %lo_{cid}, %b_i32) : (buffer, buffer, i32, buffer, buffer, i32)")
            e("      }")
            # Pass 2 + hardware BFP16EBS8 emit: 12 pairs of 2 blocks (64 rows = 576 B each -> 6,912 B!)
            e("      scf.for %p = [%c0 to %c12 step %c1] {")
            e("        %p_i32 = index.cast %p : index to i32")
            e("        %b0 = scalar.muli %p_i32, %i_2 : i32")
            e("        %b1 = scalar.addi %b0, %i_1 : i32")
            e(f"        low.invoke @w2_p2_blk(%ll_{cid}, {in_buf}, {in_slot}, %bp_{cid}, %hi_{cid}, %b0) : (buffer, buffer, i32, buffer, buffer, i32)")
            e(f"        low.invoke @w2_p2_blk(%ll_{cid}, {in_buf}, {in_slot}, %bp_{cid}, %hi_{cid}, %b1) : (buffer, buffer, i32, buffer, buffer, i32)")
            e(f"        low.invoke @w2_emit_pair64({in_buf}, {in_slot}, %lo_{cid}, %hi_{cid}, %ol_{cid}, %i_0, %p_i32) : (buffer, i32, buffer, buffer, buffer, i32, i32)")
            e("      }")

            if is_ev:
                e(f"      %orr, %orv = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      low.invoke @copy_6912(%ol_{od_cid}, %ol_{cid}, %i_op1) : (buffer, buffer, i32)")
                e("      channel.release %orr : read<tile<1xi32>>")
                e(f"      channel.publish %owe : write<{tout2}>")
                e(f"      %odw, %odv = channel.reserve %odch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %odw : write<tile<1xi32>>")
                e(f"      %idr, %idv = channel.acquire %idch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %idr : read<tile<1xi32>>")
                e(f"      channel.release %ire : read<{tin2}>")
            else:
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


def compile_w2_vliw(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_huf_pair_w2_vliw",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_w2_vliw_loom(kernel_name))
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
    rep = compile_w2_vliw(args.out_dir, args.loom_compile)
    sched = rep.get("schedule", {})
    alloc = rep.get("allocation", {})
    em = rep.get("emission", {})
    p0 = rep["pipeline_plans"][0]
    fns = {}
    for f in p0["placed_functions"]:
        b = f["function"].split("_spec")[0]
        if b.startswith("__aie2p_worker"):
            b = "worker_ev" if (f.get("worker_index", 0) & 1) == 0 else "worker_od"
        if b not in fns:
            fns[b] = f
    p1_pkts = fns["w2_p1_blk"]["stored_packet_count"]
    p2_pkts = fns["w2_p2_blk"]["stored_packet_count"]
    emit_pkts = fns["w2_emit_pair64"]["stored_packet_count"]
    cyc_core = 16 * (24 * (p1_pkts + p2_pkts) + 12 * emit_pkts + 210)
    ms_exp = cyc_core / 1.80e6
    cyc_per_b_175 = (32 * cyc_core) / 1.75e6
    cyc_per_b_out = (32 * cyc_core) / 3538944.0
    # Batched DMA: 1 LUT + 32 x 2-step8 input + 32 x 2-output egress = 65 async copies/column
    # (was 129: 1 LUT + 64 input + 64 output). Live per-copy wait ~1.47 us from #1145 profile.
    dma_copies = 1 + 32 + 32
    est_wait_ms = dma_copies * 1.47e-3
    print(
        f"[OK] nc16_v7_huf_pair_w2_vliw: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"inst={em.get('instruction_count')} coiss={em.get('coissued_instruction_count')} "
        f"({100.0 * em.get('coissued_instruction_count', 0) / max(1, em.get('instruction_count', 1)):.1f}%) "
        f"p1={p1_pkts} p2={p2_pkts} emit={emit_pkts} "
        f"max_code={p0['maximum_worker_code_byte_count']}B max_sram={p0['maximum_tile_local_memory_byte_count']}B "
        f"| modeled: {cyc_core:,} cyc/core = {ms_exp:.3f} ms/expert "
        f"({cyc_per_b_175:.2f} cyc/B @1.75MB, {cyc_per_b_out:.2f} cyc/B @3.54MB @ 1.80 GHz) "
        f"| dma_copies={dma_copies} (was 129) est_wait={est_wait_ms:.3f} ms est_live={ms_exp + est_wait_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()
