#!/usr/bin/env python3
"""VLIW-pipelined XDNA2 AIE2P kernel generator for NC16-v7 HUF_PAIR W1 -> BFP16EBS8.

Replaces #1094's naive scalar `gen_v7_huf_pair_w1_fast.py` (0.694 ms/expert, ~23 cyc/B,
20% VLIW coissue, 12-deep serial `vpush` software BFP8 packer) with a 32-core VLIW-pipelined
fused decoder + hardware BFP16EBS8 packer.

Key VLIW optimizations:
1. Per-block `slot.ldb` `vldb.256` x 2 preload -> 64 B `vec512` window per row (33 B >= 27 B
   guaranteed for 16 pairs; ZERO bitstream `lda` loads inside the 8-round inner decode!).
2. Block-separated `low.br ^r8` 4-row interleaved 2-pairs/round VLIW loop with single `vpk`
   accumulator (fits AIE2P's `vec512` + `er` register budgets with 0 spills & 0 remats,
   ~48% VLIW coissue, ~479 pkts/quad-block including preload & bp update vs #1094's 1,450+!).
3. Hardware BFP16EBS8 emitter (`@w1_emit_blk`): `vshift` + `vshuffle` ZIP-32 transpose,
   on-chip bit-exact dead-row (`e_val == 0`) & zero-mantissa exponent masking (`veqz.32.native`
   + `vsel.32` + UNZIP-16/8), and hardware `bfp.mantissas.from.vector512` +
   `bfp.exponents.{low32,high32}` + `vst.push.bfp16ebs8` + `vst.flush.512` (8 x 72 B = 576 B).
4. Batched DMA: 2-strip input slots (8 async copies/pair) and 2-output egress slots
   (24 async copies/pair) cut per-column async copies 129 -> 65 while keeping the same
   64,064 B core L1 budget and 395,264 B MemTile budget.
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

W1_LUT_BYTES = 32768            # 2 ctx x 4096 u32
W1_STRIP_IN_BYTES = 10752       # 384 e_val + 64 ctx_bits + 64 pad + 16*640 bitstream
W1_KB_OUT_BYTES = 4608          # 32 sub-blocks x 16 rows x 9 B = 8 x 576 B
W1_STRIPS_PER_CORE = 8          # 8 strips x 16 rows = 128 rows = 1 nb
W1_KBS = 3                      # 3 kb x 256 = 768 cols


def _emit_zero_bp64_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Zero 64 B (16 rows x 4 B) of bit-position state at the start of each strip."""
    e = lines.append
    e(f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}(%bp: reg<aie2p.ep>) asm {{")
    e("  %z = mova.i32 0")
    e("  %vz = vbcst.32 %z")
    e("  vst.512.i32x16 %vz, %bp, 0")
    e("  return")
    e("}")


def _emit_w1_dec_qblk_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Fused VLIW 4-row x 16-pair (64 pairs = 128 weights) HUF_PAIR block decoder.

    Uses `low.br ^r8` to cleanly separate prologue constants from the 8-round VLIW body so
    `loom-compile` hits ~48% VLIW coissue with 0 spills and 0 remats. Emits 2 x 64 B (`vst.512`)
    into `mant_tmp + q_idx * 128` in `vpk` layout for `@w1_emit_blk`.
    """
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%bp_base: reg<aie2p.ep>, %mant_tmp: reg<aie2p.ep>, %q_idx: reg<aie2p.er>, %blk_idx: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_3 = mova.i32 3")
    e("  %c_4 = mova.i32 4")
    e("  %c_7p = mova.i32 7")
    e("  %c_9 = mova.i32 9")
    e("  %c_11 = mova.i32 11")
    e("  %c_14 = mova.i32 14")
    e("  %c_255 = mova.i32 255")
    e("  %c_384 = mov.i32 384")
    e("  %c_512 = mova.i32 512")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n32 = mova.i32 -32")
    e("  %v_0 = vbcst.32 %c_0")

    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %in_cp0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %q_s4 = lshl %q_idx, %c_4")
    e("  %ctx_off = add.nc %q_s4, %c_384")
    e("  %m_ctx = mov.modifier %ctx_off")
    e("  %ctx_p = padda.modifier %in_cp0, %m_ctx")

    e("  %qs11 = lshl %q_idx, %c_11")
    e("  %qs9 = lshl %q_idx, %c_9")
    e("  %q_str_rel = add.nc %qs11, %qs9")
    e("  %q_str_off = add.nc %q_str_rel, %c_512")
    e("  %m_qstr = mov.modifier %q_str_off")
    e("  %str_base = padda.modifier %in_p, %m_qstr")

    e("  %m_bpq = mov.modifier %q_s4")
    e("  %bp_q = padda.modifier %bp_base, %m_bpq")

    e("  %nblk = sub %c_0, %blk_idx")
    cur_bob = "%v_0"
    for k in range(4):
        e(f"  %dj_cb{k} = add.address-index.immediate %c_0, {k * 4}")
        e(f"  %cb_w{k} = lda.i32.index %ctx_p, %dj_cb{k}")
        e(f"  %cb_s{k} = lshl %cb_w{k}, %nblk")
        e(f"  %cbit_{k} = and %cb_s{k}, %c_1")
        e(f"  %coff_{k} = lshl %cbit_{k}, %c_14")
        e(f"  %m_co_{k} = mov.modifier %coff_{k}")
        e(f"  %lcp_{k} = copy %lut_base : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %lut_{k} = padda.modifier %lcp_{k}, %m_co_{k}")

        e(f"  %dj_bp{k} = add.address-index.immediate %c_0, {k * 4}")
        e(f"  %bp_i{k} = lda.i32.index %bp_q, %dj_bp{k}")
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

    e("  %q_s7 = lshl %q_idx, %c_7p")
    e("  %m_mq = mov.modifier %q_s7")
    e("  %dst_p = padda.modifier %mant_tmp, %m_mq")

    e("  low.br ^r8(%lbp_init_0: reg<aie2p.er>, %lbp_init_1: reg<aie2p.er>, %lbp_init_2: reg<aie2p.er>, %lbp_init_3: reg<aie2p.er>)")
    e("^r8(%lb0: reg<aie2p.er>, %lb1: reg<aie2p.er>, %lb2: reg<aie2p.er>, %lb3: reg<aie2p.er>):")
    e("  %c_2 = mova.i32 2")
    e("  %c_7 = mova.i32 7")
    e("  %c_n24 = mova.i32 -24")
    e("  %c_m3ffc = mov.i32 16380")

    cur_lbp = ["%lb0", "%lb1", "%lb2", "%lb3"]
    for rnd in range(8):
        for k in range(4):
            e(f"  %bo_{rnd}_{k} = lshl {cur_lbp[k]}, %c_n3")
            e(f"  %bof_{rnd}_{k} = and {cur_lbp[k]}, %c_7")
            e(f"  %sh_{rnd}_{k} = sub %c_2, %bof_{rnd}_{k}")
            e(f"  %vw_{rnd}_{k} = vshift %vstr_{k}, %v_0, %bo_{rnd}_{k}")
        for k in range(4):
            e(f"  %w_{rnd}_{k} = vextract.32.imm %vw_{rnd}_{k}, 0")
            e(f"  %win0_{rnd}_{k} = lshl %w_{rnd}_{k}, %sh_{rnd}_{k}")
            e(f"  %o0_{rnd}_{k} = and %win0_{rnd}_{k}, %c_m3ffc")
            e(f"  %dj0_{rnd}_{k} = mov.address-index %o0_{rnd}_{k}")
            e(f"  %e0_{rnd}_{k} = lda.i32.index %lut_{k}, %dj0_{rnd}_{k}")
        for k in range(4):
            e(f"  %nt0_{rnd}_{k} = ashl %e0_{rnd}_{k}, %c_n24")
            e(f"  %win1_{rnd}_{k} = lshl %win0_{rnd}_{k}, %nt0_{rnd}_{k}")
            e(f"  %o1_{rnd}_{k} = and %win1_{rnd}_{k}, %c_m3ffc")
            e(f"  %dj1_{rnd}_{k} = mov.address-index %o1_{rnd}_{k}")
            e(f"  %e1_{rnd}_{k} = lda.i32.index %lut_{k}, %dj1_{rnd}_{k}")
        nxt = []
        for k in range(4):
            e(f"  %nt1_{rnd}_{k} = ashl %e1_{rnd}_{k}, %c_n24")
            e(f"  %nt01_{rnd}_{k} = add.nc %nt0_{rnd}_{k}, %nt1_{rnd}_{k}")
            e(f"  %lbpn_{rnd}_{k} = sub {cur_lbp[k]}, %nt01_{rnd}_{k}")
            nxt.append(f"%lbpn_{rnd}_{k}")
        cur_lbp = nxt

        prev = "%v_0" if (rnd % 4) == 0 else f"%vpk_{rnd - 1}_3b"
        for k in range(4):
            e(f"  %vpk_{rnd}_{k}a = vpush.hi.16 {prev}, %e0_{rnd}_{k}")
            e(f"  %vpk_{rnd}_{k}b = vpush.hi.16 %vpk_{rnd}_{k}a, %e1_{rnd}_{k}")
            prev = f"%vpk_{rnd}_{k}b"

        if rnd == 3:
            e("  vst.512.i32x16 %vpk_3_3b, %dst_p, 0")
        elif rnd == 7:
            e("  vst.512.i32x16 %vpk_7_3b, %dst_p, 64")

    for k, fb in enumerate(cur_lbp):
        e(f"  %bob_s_{k} = vextract.32.imm {cur_bob}, {12 + k}")
        e(f"  %bp_f_{k} = add.nc %bob_s_{k}, {fb}")
        e(f"  st %bp_f_{k}, %bp_q, {k * 4}")
    e("  return")
    e("}")


def _emit_w1_bfp8_emit_blk_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Hardware BFP16EBS8 transpose + dead-row/zero-mantissa mask + flush for 1 MXFP4 block (576 B)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%mant_tmp: reg<aie2p.ep>, %out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>, "
        "%blk_idx: reg<aie2p.er>, %b_loc: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_2 = mova.i32 2")
    e("  %c_4 = mova.i32 4")
    e("  %c_5 = mova.i32 5")
    e("  %c_16 = mova.i32 16")
    e("  %c_17 = mova.i32 17")
    e("  %c_18 = mova.i32 18")
    e("  %c_20 = mova.i32 20")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_576 = mov.i32 576")
    e("  %v_0 = vbcst.32 %c_0")
    e("  %v_all1 = vbcst.32 %c_n1")

    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %sc_off = lshl %blk_idx, %c_4")
    e("  %m_sc = mov.modifier %sc_off")
    e("  %sc_p = padda.modifier %in_p, %m_sc")

    e("  %boff = mul %b_loc, %c_576")
    e("  %otot = add.nc %out_slot_off, %boff")
    e("  %m_out = mov.modifier %otot")
    e("  %out_p = padda.modifier %out_base, %m_out")

    e("  %ev16_w = vlda.128.i8x16 %sc_p, 0")
    e("  %ev16_x = concat(%ev16_w, %ev16_w) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %ev_u16 = vshuffle %ev16_x, %v_0, %c_20")
    e("  %v_ev32 = vshuffle %ev_u16, %v_0, %c_18")
    e("  %p_dead = veqz.32.native %v_ev32")
    e("  %v_am32 = vsel.32 %v_all1, %v_0, %p_dead")
    e("  %v_am_lo = vshuffle %v_am32, %v_am32, %c_16")
    e("  %v_am_hi = vshuffle %v_am32, %v_am32, %c_17")

    e("  %op_i = mov.store-fifo.pointer %out_p")
    e("  %opos_i = mova.fifo.store.position 0")
    fp, pp, posp = None, "%op_i", "%opos_i"

    for half in range(2):
        for q in range(4):
            ld_op = "vlda.512.i32x16" if (q & 1) == 0 else "vldb.512.i32x16"
            e(f"  %vq_{half}_{q} = {ld_op} %mant_tmp, {q * 128 + half * 64}")
            e(f"  %vs_{half}_{q} = vshift %vq_{half}_{q}, %v_0, %c_16")
            e(f"  %z0_{half}_{q} = vshuffle %vq_{half}_{q}, %vs_{half}_{q}, %c_16")
            e(f"  %z1_{half}_{q} = vshuffle %vq_{half}_{q}, %vs_{half}_{q}, %c_17")
            e(f"  %s0_{half}_{q} = slice %z0_{half}_{q}[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
            e(f"  %s1_{half}_{q} = slice %z1_{half}_{q}[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")

        for s_loc in range(2):
            sub = half * 2 + s_loc
            e(f"  %mlo_r_{sub} = concat(%s{s_loc}_{half}_0, %s{s_loc}_{half}_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %mhi_r_{sub} = concat(%s{s_loc}_{half}_2, %s{s_loc}_{half}_3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %mlo_{sub} = vband %mlo_r_{sub}, %v_am_lo")
            e(f"  %mhi_{sub} = vband %mhi_r_{sub}, %v_am_hi")

            e(f"  %vev_{sub} = vshuffle %mlo_{sub}, %mhi_{sub}, %c_4")
            e(f"  %vod_{sub} = vshuffle %mlo_{sub}, %mhi_{sub}, %c_5")
            e(f"  %vnz_{sub} = vbor %vev_{sub}, %vod_{sub}")
            e(f"  %pz_{sub} = veqz.32.native %vnz_{sub}")
            e(f"  %veo32_{sub} = vsel.32 %v_ev32, %v_0, %pz_{sub}")
            e(f"  %veo16_{sub} = vshuffle %veo32_{sub}, %v_0, %c_2")
            e(f"  %veo8_{sub} = vshuffle %veo16_{sub}, %v_0, %c_0")
            e(f"  %e03_{sub} = vextract.32.imm %veo8_{sub}, 0")
            e(f"  %e47_{sub} = vextract.32.imm %veo8_{sub}, 1")
            e(f"  %e8b_{sub} = vextract.32.imm %veo8_{sub}, 2")
            e(f"  %ecf_{sub} = vextract.32.imm %veo8_{sub}, 3")

            e(f"  %mxa0_{sub} = bfp.mantissas.from.vector512 %mlo_{sub}")
            e(f"  %mxb0_{sub} = bfp.exponents.low32.from.scalar %e03_{sub}, %mxa0_{sub}")
            e(f"  %mxc0_{sub} = bfp.exponents.high32.from.scalar %e47_{sub}, %mxb0_{sub}")
            if fp is None:
                e(f"  %pf0_{sub}, %pp0_{sub}, %ppos0_{sub} = vst.push.bfp16ebs8.empty %mxc0_{sub}, {pp}, {posp}")
            else:
                e(f"  %pf0_{sub}, %pp0_{sub}, %ppos0_{sub} = vst.push.bfp16ebs8 {fp}, %mxc0_{sub}, {pp}, {posp}")
            fp, pp, posp = f"%pf0_{sub}", f"%pp0_{sub}", f"%ppos0_{sub}"

            e(f"  %mxa1_{sub} = bfp.mantissas.from.vector512 %mhi_{sub}")
            e(f"  %mxb1_{sub} = bfp.exponents.low32.from.scalar %e8b_{sub}, %mxa1_{sub}")
            e(f"  %mxc1_{sub} = bfp.exponents.high32.from.scalar %ecf_{sub}, %mxb1_{sub}")
            e(f"  %pf1_{sub}, %pp1_{sub}, %ppos1_{sub} = vst.push.bfp16ebs8 {fp}, %mxc1_{sub}, {pp}, {posp}")
            fp, pp, posp = f"%pf1_{sub}", f"%pp1_{sub}", f"%ppos1_{sub}"

    e(f"  %pff, %ppf, %pposf = vst.flush.512 {fp}, {pp}, {posp}")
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
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")


def generate_w1_vliw_loom(kernel_name: str = "nc16_v7_huf_pair_w1_vliw") -> str:
    lut_i32 = W1_LUT_BYTES // 4         # 8192
    in_i32 = W1_STRIP_IN_BYTES // 4     # 2688
    in2_i32 = 2 * in_i32                # 5376
    out_i32 = W1_KB_OUT_BYTES // 4      # 1152
    out2_i32 = 2 * out_i32              # 2304
    tlut = f"tile<{lut_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tin2 = f"tile<{in2_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    tout2 = f"tile<{out2_i32}xi32>"

    lines: list[str] = []
    e = lines.append
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_zero_bp64_uk(lines, "tile", "zero_bp64")
    e("")
    _emit_w1_dec_qblk_uk(lines, "tile", "w1_dec_qblk")
    e("")
    _emit_w1_bfp8_emit_blk_uk(lines, "tile", "w1_emit_blk")
    e("")
    _emit_copy_4608_uk(lines, "tile", "copy_4608")
    e("")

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
        e(f"  %w{i}, %v{i} = channel.reserve %d{i} : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tlut}>, write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w1_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c8 = index.constant {W1_STRIPS_PER_CORE} : index")
    e(f"  %step = index.constant {2 * W1_STRIP_IN_BYTES} : offset")
    e("  scf.for %i = [%c0 to %c8 step %c1] {")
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
        f"func.def inline @w1_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin2}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin2}>) {{"
    )
    e(f"  func.call @w1_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin2}>)")
    e(f"  func.call @w1_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin2}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w1_in_fwd(%src: channel<{tin2}>, %dst: channel<{tin2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c8 = index.constant {W1_STRIPS_PER_CORE} : index")
    e("  scf.for %i = [%c0 to %c8 step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tin2}> -> (read<{tin2}>, view<{in2_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tin2}> -> (write<{tin2}>, view<{in2_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tin2}>, write<{tin2}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w1_out_fwd(%src: channel<{tout2}>, %dst: channel<{tout2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c24 = index.constant {W1_KBS * W1_STRIPS_PER_CORE} : index")
    e("  scf.for %i = [%c0 to %c24 step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout2}> -> (read<{tout2}>, view<{out2_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout2}> -> (write<{tout2}>, view<{out2_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout2}>, write<{tout2}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @w1_out_egr_pair(%src: channel<{tout2}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c24 = index.constant {W1_KBS * W1_STRIPS_PER_CORE} : index")
    e(f"  %step = index.constant {2 * W1_KB_OUT_BYTES} : offset")
    e("  scf.for %i = [%c0 to %c24 step %c1] {")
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
    e(f"  %cap16 = index.constant {2 * W1_STRIPS_PER_CORE} : index")
    e(f"  %cap8 = index.constant {W1_STRIPS_PER_CORE} : index")
    e(f"  %sz_lut = index.constant {W1_LUT_BYTES} : offset")
    e(f"  %sz_in16 = index.constant {16 * W1_STRIP_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * W1_STRIP_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {W1_KB_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * W1_KB_OUT_BYTES} : offset")
    e("  %sz_mant = index.constant 512 : offset")
    e("  %sz_bp = index.constant 64 : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_lut_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_lut : buffer")
        e(f"  %mt_lutv_{col} = buffer.view %mt_lut_{col}[%o] : buffer -> view<1x{lut_i32}xi32>")
        e(f"  %mt_lutch_{col} = channel.bind<fifo> %mt_lutv_{col}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in16 : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<8x{in2_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap8 : view<8x{in2_i32}xi32>, index -> channel<{tin2}>")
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
            e(f"  %mtmp_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_mant : buffer")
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
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin2}>, buffer, offset, channel<{tin2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin2}>, channel<{tin2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin2}>, channel<{tin2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout2}>, channel<{tout2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout2}>, channel<{tout2}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout2}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout2}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c3 = index.constant 3 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_8 = scalar.constant 8 : i32")
            e(f"    %i_op1 = scalar.constant {W1_KB_OUT_BYTES} : i32")
            e(f"    %i_in1 = scalar.constant {W1_STRIP_IN_BYTES} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e("    scf.for %st = [%c0 to %c8 step %c1] {")
            e(f"      low.invoke @zero_bp64(%bp_{cid}) : (buffer)")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin2}> -> (read<{tin2}>, view<{in2_i32}xi32>)")
                e(f"      %irw, %irv = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %irw : write<tile<1xi32>>")
                e("      scf.for %kb = [%c0 to %c3 step %c1] {")
                e("        %kb_i32 = index.cast %kb : index to i32")
                e("        %kb_b0 = scalar.muli %kb_i32, %i_8 : i32")
                e(f"        %owe, %ove = channel.reserve %och_{cid} : channel<{tout2}> -> (write<{tout2}>, view<{out2_i32}xi32>)")
                e("        scf.for %bl = [%c0 to %c8 step %c1] {")
                e("          %bl_i32 = index.cast %bl : index to i32")
                e("          %blk_i32 = scalar.addi %kb_b0, %bl_i32 : i32")
                e("          scf.for %q = [%c0 to %c4 step %c1] {")
                e("            %q_i32 = index.cast %q : index to i32")
                e(f"            low.invoke @w1_dec_qblk(%ll_{cid}, %il_{cid}, %i_0, %bp_{cid}, %mtmp_{cid}, %q_i32, %blk_i32) : (buffer, buffer, i32, buffer, buffer, i32, i32)")
                e("          }")
                e(f"          low.invoke @w1_emit_blk(%il_{cid}, %i_0, %mtmp_{cid}, %ol_{cid}, %i_0, %blk_i32, %bl_i32) : (buffer, i32, buffer, buffer, i32, i32, i32)")
                e("        }")
                e(f"        %orr, %orv = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        low.invoke @copy_4608(%ol_{od_cid}, %ol_{cid}, %i_op1) : (buffer, buffer, i32)")
                e("        channel.release %orr : read<tile<1xi32>>")
                e(f"        channel.publish %owe : write<{tout2}>")
                e(f"        %odw, %odv = channel.reserve %odch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %odw : write<tile<1xi32>>")
                e("      }")
                e(f"      %idr, %idv = channel.acquire %idch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %idr : read<tile<1xi32>>")
                e(f"      channel.release %ire : read<{tin2}>")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")
                e("      scf.for %kb = [%c0 to %c3 step %c1] {")
                e("        %kb_i32 = index.cast %kb : index to i32")
                e("        %kb_b0 = scalar.muli %kb_i32, %i_8 : i32")
                e("        scf.for %bl = [%c0 to %c8 step %c1] {")
                e("          %bl_i32 = index.cast %bl : index to i32")
                e("          %blk_i32 = scalar.addi %kb_b0, %bl_i32 : i32")
                e("          scf.for %q = [%c0 to %c4 step %c1] {")
                e("            %q_i32 = index.cast %q : index to i32")
                e(f"            low.invoke @w1_dec_qblk(%ll_{cid}, %il_{ev_cid}, %i_in1, %bp_{cid}, %mtmp_{cid}, %q_i32, %blk_i32) : (buffer, buffer, i32, buffer, buffer, i32, i32)")
                e("          }")
                e(f"          low.invoke @w1_emit_blk(%il_{ev_cid}, %i_in1, %mtmp_{cid}, %ol_{cid}, %i_0, %blk_i32, %bl_i32) : (buffer, i32, buffer, buffer, i32, i32, i32)")
                e("        }")
                e(f"        %orw, %orv = channel.reserve %orch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %orw : write<tile<1xi32>>")
                e(f"        %odr, %odv = channel.acquire %odch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %odr : read<tile<1xi32>>")
                e("      }")
                e(f"      %idw, %idv = channel.reserve %idch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %idw : write<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %lr : read<{tlut}>")
            e("  }")

    e("}")
    return "\n".join(lines) + "\n"


def compile_w1_vliw(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_huf_pair_w1_vliw",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_w1_vliw_loom(kernel_name))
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
    rep = compile_w1_vliw(args.out_dir, args.loom_compile)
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
    dec_pkts = fns["w1_dec_qblk"]["stored_packet_count"]
    emit_pkts = fns["w1_emit_blk"]["stored_packet_count"]
    cyc_core = 192 * (4 * dec_pkts + emit_pkts) + 24 * 140
    ms_exp = cyc_core / 1.80e6
    cyc_per_b_175 = (32 * cyc_core) / 1.75e6
    cyc_per_b_out = (32 * cyc_core) / 3538944.0
    # Batched DMA: 1 LUT + 16 x 2-strip input + 48 x 2-output egress = 65 async copies/column
    # (was 129: 1 LUT + 32 input + 96 output). Live per-copy wait ~1.43 us from #1145 profile.
    dma_copies = 1 + 16 + 48
    est_wait_ms = dma_copies * 1.43e-3
    print(
        f"[OK] nc16_v7_huf_pair_w1_vliw: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"inst={em.get('instruction_count')} coiss={em.get('coissued_instruction_count')} "
        f"({100.0 * em.get('coissued_instruction_count', 0) / max(1, em.get('instruction_count', 1)):.1f}%) "
        f"dec={dec_pkts} emit={emit_pkts} "
        f"max_code={p0['maximum_worker_code_byte_count']}B max_sram={p0['maximum_tile_local_memory_byte_count']}B "
        f"| modeled: {cyc_core:,} cyc/core = {ms_exp:.3f} ms/expert "
        f"({cyc_per_b_175:.2f} cyc/B @1.75MB, {cyc_per_b_out:.2f} cyc/B @3.54MB @ 1.80 GHz) "
        f"| dma_copies={dma_copies} (was 129) est_wait={est_wait_ms:.3f} ms est_live={ms_exp + est_wait_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()
