#!/usr/bin/env python3
"""Column-split XDNA2 AIE2P ELF: 3 codec columns + 5 BFP8 GEMM columns.

Columns 0..2 decode expert e+1 (HUF_PAIR W1 -> BFP16EBS8) into the ping-pong
`w_next` BO while columns 3..7 run a BFP8 GEMM on expert e from the `w_cur` BO.
The host alternates `w_cur`/`w_next` between calls so codec latency is hidden
behind GEMM at L=4k..32k.

Codec columns reuse the exact bit-exact `@w1_dec_qblk` + `@w1_emit_blk`
functions from `gen_v7_huf_pair_w1_vliw.py` (0-byte parity verified offline on
real v7.nc16 slabs). GEMM columns use the unrolled BFP8 microkernel from
`gen_4k_dense_sparse.py` (`mmul/mma.bfp16ebs8.m8n8k8`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_v7_huf_pair_w1_vliw as w1  # noqa: E402
import gen_4k_dense_sparse as g4k  # noqa: E402

LOOM_COMPILE_DEFAULT = w1.LOOM_COMPILE_DEFAULT
AIE2P_TARGET = w1.AIE2P_TARGET

CODEC_COLS = 3
GEMM_COLS = 5
GEMM_WORKERS_PER_COL = 2
GEMM_M_TILES = 64
GEMM_K_CHUNKS = 3
GEMM_REC_BYTES = 72
GEMM_K_STEPS = 32
GEMM_A_CHUNK_BYTES = GEMM_K_STEPS * GEMM_REC_BYTES  # 2304
GEMM_C_TILE_BYTES = 128  # 8x8 BF16
GEMM_C_BUF_BYTES = GEMM_M_TILES * GEMM_C_TILE_BYTES  # 8192


def generate_colsplit_loom(kernel_name: str = "nc16_v7_huf_pair_colsplit") -> str:
    lut_i32 = w1.W1_LUT_BYTES // 4
    in_i32 = w1.W1_STRIP_IN_BYTES // 4
    out_i32 = w1.W1_KB_OUT_BYTES // 4
    in2_i32 = 2 * in_i32
    out2_i32 = 2 * out_i32
    tlut = f"tile<{lut_i32}xi32>"
    tin2 = f"tile<{in2_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    tout2 = f"tile<{out2_i32}xi32>"
    ta = f"tile<{GEMM_A_CHUNK_BYTES // 4}xi32>"  # 576 i32
    tb = f"tile<{GEMM_A_CHUNK_BYTES // 4}xi32>"
    tc = f"tile<{GEMM_C_BUF_BYTES // 4}xi32>"  # 2048 i32

    lines: list[str] = []
    e = lines.append
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    w1._emit_zero_bp64_uk(lines, "tile", "zero_bp64")
    e("")
    w1._emit_w1_dec_qblk_uk(lines, "tile", "w1_dec_qblk")
    e("")
    w1._emit_w1_bfp8_emit_blk_uk(lines, "tile", "w1_emit_blk")
    e("")
    w1._emit_copy_4608_uk(lines, "tile", "copy_4608")
    e("")
    # GEMM microkernels: first K chunk uses mmul (no C load), later chunks use mma.
    g4k._emit_unrolled_dense_uk(
        lines, "tile", "gemm_uk_mmul",
        k_steps=GEMM_K_STEPS, m_blk=1, strip_bytes=GEMM_A_CHUNK_BYTES,
        c_m_row_stride=GEMM_C_TILE_BYTES, is_mmul=True,
    )
    e("")
    g4k._emit_unrolled_dense_uk(
        lines, "tile", "gemm_uk_mma",
        k_steps=GEMM_K_STEPS, m_blk=1, strip_bytes=GEMM_A_CHUNK_BYTES,
        c_m_row_stride=GEMM_C_TILE_BYTES, is_mmul=False,
    )
    e("")

    # Codec helper functions (same as optimized W1 kernel)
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
    e(f"func.def inline @w1_lut_dist4(%src: channel<{tlut}>, %d0: channel<{tlut}>, %d1: channel<{tlut}>, %d2: channel<{tlut}>, %d3: channel<{tlut}>) {{")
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
    e(f"  %c8 = index.constant {w1.W1_STRIPS_PER_CORE} : index")
    e(f"  %step = index.constant {2 * w1.W1_STRIP_IN_BYTES} : offset")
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
    e(f"func.def inline @w1_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin2}>, %s1: buffer, %b1: offset, %d1: channel<{tin2}>) {{")
    e(f"  func.call @w1_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin2}>)")
    e(f"  func.call @w1_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin2}>)")
    e("  func.return")
    e("}")
    e("")
    e(f"func.def inline @w1_in_fwd(%src: channel<{tin2}>, %dst: channel<{tin2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %c8 = index.constant {w1.W1_STRIPS_PER_CORE} : index")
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
    e(f"  %c24 = index.constant {w1.W1_KBS * w1.W1_STRIPS_PER_CORE} : index")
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
    e(f"  %c24 = index.constant {w1.W1_KBS * w1.W1_STRIPS_PER_CORE} : index")
    e(f"  %step = index.constant {2 * w1.W1_KB_OUT_BYTES} : offset")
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
        "run(%lut_in: buffer, %in_p0: buffer, %in_p1: buffer, %w_cur: buffer, %w_next: buffer, %act_in: buffer, %out: buffer) {"
    )
    e("  %lu, %s0u, %s1u, %wcu, %wnu, %au, %ou = buffer.assume.noalias %lut_in, %in_p0, %in_p1, %w_cur, %w_next, %act_in, %out : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
    e("  %lg, %s0g, %s1g, %wcg, %wng, %ag, %og = buffer.assume.alignment %lu, %s0u, %s1u, %wcu, %wnu, %au, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap8 = index.constant {w1.W1_STRIPS_PER_CORE} : index")
    e(f"  %sz_lut = index.constant {w1.W1_LUT_BYTES} : offset")
    e(f"  %sz_in16 = index.constant {16 * w1.W1_STRIP_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * w1.W1_STRIP_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {w1.W1_KB_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * w1.W1_KB_OUT_BYTES} : offset")
    e("  %sz_mant = index.constant 512 : offset")
    e("  %sz_bp = index.constant 64 : offset")
    e("  %sz8 = index.constant 8 : offset")
    e(f"  %sz_ga = index.constant {GEMM_A_CHUNK_BYTES} : offset")
    e(f"  %sz_gc = index.constant {GEMM_C_BUF_BYTES} : offset")

    # Codec columns 0..2: MemTile + L1 allocations
    for col in range(CODEC_COLS):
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
            e(f"  %mtmp_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_mant : buffer")
            e(f"  %bp_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_bp : buffer")

    # GEMM columns 3..7: L1 buffers + channels
    for col in range(CODEC_COLS, CODEC_COLS + GEMM_COLS):
        for r in range(GEMM_WORKERS_PER_COL):
            tid = col * 4 + r
            e(f"  %gpool_{tid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %gal_{tid} = buffer.alloca<workgroup> pool(%gpool_{tid}) align(64) %sz_ga : buffer")
            e(f"  %gav_{tid} = buffer.view %gal_{tid}[%o] : buffer -> view<1x{GEMM_A_CHUNK_BYTES // 4}xi32>")
            e(f"  %gach_{tid} = channel.bind<fifo> %gav_{tid}, %cap1 : view<1x{GEMM_A_CHUNK_BYTES // 4}xi32>, index -> channel<{ta}>")
            e(f"  %gbl_{tid} = buffer.alloca<workgroup> pool(%gpool_{tid}) align(64) %sz_ga : buffer")
            e(f"  %gbv_{tid} = buffer.view %gbl_{tid}[%o] : buffer -> view<1x{GEMM_A_CHUNK_BYTES // 4}xi32>")
            e(f"  %gbch_{tid} = channel.bind<fifo> %gbv_{tid}, %cap1 : view<1x{GEMM_A_CHUNK_BYTES // 4}xi32>, index -> channel<{tb}>")
            e(f"  %gcl_{tid} = buffer.alloca<workgroup> pool(%gpool_{tid}) align(64) %sz_gc : buffer")
            e(f"  %gcv_{tid} = buffer.view %gcl_{tid}[%o] : buffer -> view<1x{GEMM_C_BUF_BYTES // 4}xi32>")
            e(f"  %gcch_{tid} = channel.bind<fifo> %gcv_{tid}, %cap1 : view<1x{GEMM_C_BUF_BYTES // 4}xi32>, index -> channel<{tc}>")

    pair_in_bytes = 16 * w1.W1_STRIP_IN_BYTES
    pair_out_bytes = 2 * w1.W1_KBS * w1.W1_STRIPS_PER_CORE * w1.W1_KB_OUT_BYTES

    # Codec strands for columns 0..2
    for col in range(CODEC_COLS):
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
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_egr_pair(%mt_och_{p0}, %wng, %outoff_{p0}) : (channel<{tout2}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_out_egr_pair(%mt_och_{p1}, %wng, %outoff_{p1}) : (channel<{tout2}>, buffer, offset) }}")

    # Codec compute strands
    for col in range(CODEC_COLS):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1 if is_ev else cid - 1
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c3 = index.constant 3 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_8 = scalar.constant 8 : i32")
            e(f"    %i_in1 = scalar.constant {w1.W1_STRIP_IN_BYTES} : i32")
            e(f"    %i_op1 = scalar.constant {w1.W1_KB_OUT_BYTES} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e("    scf.for %s = [%c0 to %c8 step %c1] {")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin2}> -> (read<{tin2}>, view<{in2_i32}xi32>)")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")
            e("      scf.for %sub = [%c0 to %c2 step %c1] {")
            e("        %sub_i32 = index.cast %sub : index to i32")
            e("        %in_slot_off = scalar.muli %sub_i32, %i_in1 : i32")
            e(f"        low.invoke @zero_bp64(%bp_{cid}) : (buffer)")
            e("        scf.for %kb = [%c0 to %c3 step %c1] {")
            e("          %kb_i32 = index.cast %kb : index to i32")
            e("          %kb_b0 = scalar.muli %kb_i32, %i_8 : i32")
            if is_ev:
                e(f"          %owe, %ove = channel.reserve %och_{cid} : channel<{tout2}> -> (write<{tout2}>, view<{out2_i32}xi32>)")
            else:
                e(f"          %owe, %ove = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e("          scf.for %bl = [%c0 to %c8 step %c1] {")
            e("            %bl_i32 = index.cast %bl : index to i32")
            e("            %blk_i32 = scalar.addi %kb_b0, %bl_i32 : i32")
            e("            scf.for %q = [%c0 to %c4 step %c1] {")
            e("              %q_i32 = index.cast %q : index to i32")
            e(f"              low.invoke @w1_dec_qblk(%ll_{cid}, %il_{ev_cid}, %in_slot_off, %bp_{cid}, %mtmp_{cid}, %q_i32, %blk_i32) : (buffer, buffer, i32, buffer, buffer, i32, i32)")
            e("            }")
            e(f"            low.invoke @w1_emit_blk(%il_{ev_cid}, %in_slot_off, %mtmp_{cid}, %ol_{cid}, %i_0, %blk_i32, %bl_i32) : (buffer, i32, buffer, buffer, i32, i32, i32)")
            e("          }")
            if is_ev:
                e(f"          %orr, %orv = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"          low.invoke @copy_4608(%ol_{od_cid}, %ol_{cid}, %i_op1) : (buffer, buffer, i32)")
                e(f"          channel.release %orr : read<tile<1xi32>>")
                e(f"          channel.publish %owe : write<{tout2}>")
            else:
                e(f"          channel.publish %owe : write<{tout}>")
            e("        }")
            e("      }")
            if is_ev:
                e(f"      channel.release %ire : read<{tin2}>")
            e("    }")
            e(f"    channel.release %lr : read<{tlut}>")
            e("  }")

    # GEMM worker strands for columns 3..7
    for col in range(CODEC_COLS, CODEC_COLS + GEMM_COLS):
        for r in range(GEMM_WORKERS_PER_COL):
            tid = col * 4 + r
            t = (col - CODEC_COLS) * 4 + r  # 0..19
            strip = t // 2
            row_half = t % 2
            st = strip // 2
            sip = strip % 2
            pair = strip // 16
            # B offset for kb=0 in w_cur
            b_base = (0 * 2 + pair) * pair_out_bytes + (st * 3) * (2 * w1.W1_KB_OUT_BYTES) + sip * w1.W1_KB_OUT_BYTES + row_half * GEMM_REC_BYTES
            c_out_base = t * GEMM_C_BUF_BYTES
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c3 = index.constant 3 : index")
            e(f"    %c64 = index.constant {GEMM_M_TILES} : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e(f"    %i_128 = scalar.constant {GEMM_C_TILE_BYTES} : i32")
            e(f"    %b_base = index.constant {b_base} : offset")
            e(f"    %c_out_base = index.constant {c_out_base} : offset")
            e(f"    %step_b = index.constant {2 * w1.W1_KB_OUT_BYTES} : offset")
            e(f"    %step_a = index.constant {GEMM_A_CHUNK_BYTES} : offset")
            e(f"    %step_a3 = index.constant {3 * GEMM_A_CHUNK_BYTES} : offset")
            # Reserve C write slot
            e(f"    %gcw, %gcv = channel.reserve %gcch_{tid} : channel<{tc}> -> (write<{tc}>, view<{GEMM_C_BUF_BYTES // 4}xi32>)")
            e("    scf.for %kb = [%c0 to %c3 step %c1] {")
            e("      %kb_i32 = index.cast %kb : index to i32")
            e("      %kb_off = index.scale %kb, %step_b : index, offset -> offset")
            e("      %boff = index.add %b_base, %kb_off : offset")
            e(f"      %bext = buffer.view %wcg[%boff] : buffer -> view<8x4x18xi32, #encoding.layout.strided<strides=[144, 36, 1]>>")
            e(f"      %gbw, %gbv = channel.reserve %gbch_{tid} : channel<{tb}> -> (write<{tb}>, view<{GEMM_A_CHUNK_BYTES // 4}xi32>)")
            e(f"      %gbt = kernel.async.copy %bext to %gbv {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<8x4x18xi32, #encoding.layout.strided<strides=[144, 36, 1]>> to view<{GEMM_A_CHUNK_BYTES // 4}xi32> -> kernel.async.token")
            e("      %gbg = kernel.async.group %gbt : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %gbg {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %gbw : write<{tb}>")
            e(f"      %gbr, %gbrv = channel.acquire %gbch_{tid} : channel<{tb}> -> (read<{tb}>, view<{GEMM_A_CHUNK_BYTES // 4}xi32>)")
            e("      scf.for %mt = [%c0 to %c64 step %c1] {")
            e("        %mt_i32 = index.cast %mt : index to i32")
            e("        %coff = scalar.muli %mt_i32, %i_128 : i32")
            e("        %mt3 = index.mul %mt, %c3 : index")
            e("        %a_idx = index.add %mt3, %kb : index")
            e("        %a_off = index.scale %a_idx, %step_a : index, offset -> offset")
            e(f"        %aext = buffer.view %ag[%a_off] : buffer -> view<{GEMM_A_CHUNK_BYTES // 4}xi32>")
            e(f"        %gaw, %gav = channel.reserve %gach_{tid} : channel<{ta}> -> (write<{ta}>, view<{GEMM_A_CHUNK_BYTES // 4}xi32>)")
            e(f"        %gat = kernel.async.copy %aext to %gav {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{GEMM_A_CHUNK_BYTES // 4}xi32> to view<{GEMM_A_CHUNK_BYTES // 4}xi32> -> kernel.async.token")
            e("        %gag = kernel.async.group %gat : kernel.async.token -> kernel.async.group")
            e("        kernel.async.wait %gag {newer_groups = 0} : kernel.async.group")
            e(f"        channel.publish %gaw : write<{ta}>")
            e(f"        %gar, %garv = channel.acquire %gach_{tid} : channel<{ta}> -> (read<{ta}>, view<{GEMM_A_CHUNK_BYTES // 4}xi32>)")
            e("        %is_k0 = index.cmp eq, %kb, %c0 : index")
            e("        scf.if %is_k0 {")
            e(f"          low.invoke @gemm_uk_mmul(%gal_{tid}, %i_0, %gbl_{tid}, %i_0, %gcl_{tid}, %coff) : (buffer, i32, buffer, i32, buffer, i32)")
            e("        } else {")
            e(f"          low.invoke @gemm_uk_mma(%gal_{tid}, %i_0, %gbl_{tid}, %i_0, %gcl_{tid}, %coff) : (buffer, i32, buffer, i32, buffer, i32)")
            e("        }")
            e(f"        channel.release %gar : read<{ta}>")
            e("      }")
            e(f"      channel.release %gbr : read<{tb}>")
            e("    }")
            e(f"    channel.publish %gcw : write<{tc}>")
            e(f"    %gcr, %gcrv = channel.acquire %gcch_{tid} : channel<{tc}> -> (read<{tc}>, view<{GEMM_C_BUF_BYTES // 4}xi32>)")
            e(f"    %cext = buffer.view %og[%c_out_base] : buffer -> view<{GEMM_C_BUF_BYTES // 4}xi32>")
            e(f"    %gct = kernel.async.copy %gcrv to %cext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{GEMM_C_BUF_BYTES // 4}xi32> to view<{GEMM_C_BUF_BYTES // 4}xi32> -> kernel.async.token")
            e("    %gcg = kernel.async.group %gct : kernel.async.token -> kernel.async.group")
            e("    kernel.async.wait %gcg {newer_groups = 0} : kernel.async.group")
            e(f"    channel.release %gcr : read<{tc}>")
            e("  }")

    e("}")
    return "\n".join(lines) + "\n"


def compile_colsplit(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_huf_pair_colsplit",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_colsplit_loom(kernel_name))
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
    rep = compile_colsplit(args.out_dir, args.loom_compile)
    sched = rep.get("schedule", {})
    alloc = rep.get("allocation", {})
    em = rep.get("emission", {})
    p0 = rep["pipeline_plans"][0]
    # Modeled overlap: 3 codec columns decode 3/8 of the expert per pass; 5 GEMM columns
    # run 10 workers x 64 M tiles x 3 K chunks x 32 K steps x 4 MMAs.
    codec_ms_per_pass = 0.226
    codec_ms_full_expert = codec_ms_per_pass * (8.0 / CODEC_COLS)
    gemm_mmacs = (GEMM_COLS * GEMM_WORKERS_PER_COL) * GEMM_M_TILES * GEMM_K_CHUNKS * GEMM_K_STEPS * 4 * 512
    gemm_ms_slice = gemm_mmacs / 29.5e12 * 1e3
    gemm_ms_full_l4k = (4096 * 4096 * 768) / 29.5e12 * 1e3 * (8.0 / GEMM_COLS)
    print(
        f"[OK] nc16_v7_huf_pair_colsplit: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"inst={em.get('instruction_count')} coiss={em.get('coissued_instruction_count')} "
        f"({100.0 * em.get('coissued_instruction_count', 0) / max(1, em.get('instruction_count', 1)):.1f}%) "
        f"max_code={p0['maximum_worker_code_byte_count']}B max_sram={p0['maximum_tile_local_memory_byte_count']}B "
        f"| cols={CODEC_COLS}codec+{GEMM_COLS}gemm workers={p0['workers']['count']} "
        f"| modeled codec={codec_ms_per_pass:.3f} ms/pass ({codec_ms_full_expert:.3f} ms/full expert) "
        f"gemm_slice={gemm_ms_slice:.4f} ms gemm_full_L4k={gemm_ms_full_l4k:.3f} ms"
    )


if __name__ == "__main__":
    main()
