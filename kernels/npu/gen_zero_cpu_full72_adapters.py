#!/usr/bin/env python3
"""Zero-CPU Full-72-Sublayer NPU Adapters (AIE2P XDNA2).

Closes the 4 remaining gaps from #1145 for full 72-sublayer golden logits parity:
  1. On-NPU weight layout repack adapters:
       - nc16_zcpu_wrepack_bshare_k{K}_n{N_half}: SHK2/DWZ48 linear-row BFP16EBS8
         -> #1078 B-Share half-BO [8_col, n_k, n_grp, spr=1, ks, 2_nh, 8_n, 9].
       - nc16_zcpu_huf_pkt_repack_w1: HUF_PAIR W1 codec output -> MoE GEMM B layout.
       - nc16_zcpu_huf_pkt_repack_w2: HUF_PAIR W2 codec output -> MoE GEMM B layout.
       - nc16_zcpu_huf_slab_repack: v7.nc16 wave-interleaved expert slab ->
         HUF_PAIR per-strip packet layout (descriptor-driven, metadata only on CPU).
  2. Full multi-tile dense GEMM expansion:
       - nc16_zcpu_dense_c_untile_ashare_m{M}_n{N}: A-Share 16-S2MM Dense-C BF16
         -> row-major [M, N] BF16 with optional BF16 K-chunk accumulate.
  3. Dynamic active-expert MoE dispatch loop: graph/runtime support (see
     runtime/npu_zero_cpu_fwd.cc) using the repacked HUF_PAIR packets + MoE GEMMs.
  4. Adjacent activation layout adapters:
       - nc16_zcpu_hcwr_to_dense_a_{L}: hcwr_bfp8 interleaved [S_new, x_norm] ->
         contiguous Dense-A BFP16EBS8 [L, 384 x 9 B].
       - nc16_zcpu_gdp_in_adapt_bfp8_{L}: GDP in_proj BF16 -> Strike 7 BFP16EBS8
         raw_in with 2 conv/decay header packets prepended per head.

All kernels are single-core (or 16-core) zero-ERT streaming DMA kernels compiled
through `loom-compile` with 0 hazards, 0 spills, and <= 48 KiB Core L1 SRAM.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_zero_cpu_fwd_kernels import _emit_common_helpers

LOOM_COMPILE_BIN = pathlib.Path(
    "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
)
XDNA_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"


def _emit_copy_helpers(L: List[str]) -> None:
    e = L.append
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @copy_nb(")
    e("    %src: reg<aie2p.ep>, %soff: reg<aie2p.er>,")
    e("    %dst: reg<aie2p.ep>, %doff: reg<aie2p.er>, %n: reg<aie2p.er>) asm {")
    e("  %sm = mov.modifier %soff")
    e("  %sp0 = padda.modifier %src, %sm")
    e("  %dm = mov.modifier %doff")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  low.br ^loop(%sp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %n: reg<aie2p.er>)")
    e("^loop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %v, %spn = lda.u8.post %sp, 1")
    e("  %dpn = st.i8.post %v, %dp, 1")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^loop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @copy_nw(")
    e("    %src: reg<aie2p.ep>, %soff: reg<aie2p.er>,")
    e("    %dst: reg<aie2p.ep>, %doff: reg<aie2p.er>, %n: reg<aie2p.er>) asm {")
    e("  %sm = mov.modifier %soff")
    e("  %sp0 = padda.modifier %src, %sm")
    e("  %dm = mov.modifier %doff")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  low.br ^loop(%sp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %n: reg<aie2p.er>)")
    e("^loop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %v, %spn = lda.i32.post %sp, 4")
    e("  %dpn = st.i32.post %v, %dp, 4")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^loop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @zero_nw(")
    e("    %dst: reg<aie2p.ep>, %doff: reg<aie2p.er>, %n: reg<aie2p.er>) asm {")
    e("  %dm = mov.modifier %doff")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %z = mova.i32 0")
    e("  low.br ^loop(%dp0: reg<aie2p.ep>, %n: reg<aie2p.er>)")
    e("^loop(%dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %dpn = st.i32.post %z, %dp, 4")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^loop(%dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")


def _emit_dma_in(L: List[str], tag: str, ch: str, view_n: int, src_buf: str,
                 src_off: str, dst_view: str, indent: int = 6) -> None:
    e = L.append
    sp = " " * indent
    e(f"{sp}%w_{tag}, %v_{tag} = channel.reserve {ch} : channel<tile<{view_n}xi32>> -> (write<tile<{view_n}xi32>>, view<{view_n}xi32>)")
    e(f"{sp}%ext_{tag} = buffer.view {src_buf}[{src_off}] : buffer -> view<{view_n}xi32>")
    e(f"{sp}%t_{tag} = kernel.async.copy %ext_{tag} to %v_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{view_n}xi32> to view<{view_n}xi32> -> kernel.async.token")
    e(f"{sp}%g_{tag} = kernel.async.group %t_{tag} : kernel.async.token -> kernel.async.group")
    e(f"{sp}kernel.async.wait %g_{tag} {{newer_groups = 0}} : kernel.async.group")
    e(f"{sp}channel.publish %w_{tag} : write<tile<{view_n}xi32>>")
    e(f"{sp}%r_{tag}, %sv_{tag} = channel.acquire {ch} : channel<tile<{view_n}xi32>> -> (read<tile<{view_n}xi32>>, view<{view_n}xi32>)")
    e(f"{sp}channel.release %r_{tag} : read<tile<{view_n}xi32>>")


def _emit_dma_out(L: List[str], tag: str, ch: str, view_n: int, dst_buf: str,
                  dst_off: str, indent: int = 6) -> None:
    e = L.append
    sp = " " * indent
    e(f"{sp}%ow_{tag}, %ov_{tag} = channel.reserve {ch} : channel<tile<{view_n}xi32>> -> (write<tile<{view_n}xi32>>, view<{view_n}xi32>)")
    e(f"{sp}channel.publish %ow_{tag} : write<tile<{view_n}xi32>>")
    e(f"{sp}%or_{tag}, %osv_{tag} = channel.acquire {ch} : channel<tile<{view_n}xi32>> -> (read<tile<{view_n}xi32>>, view<{view_n}xi32>)")
    e(f"{sp}%oext_{tag} = buffer.view {dst_buf}[{dst_off}] : buffer -> view<{view_n}xi32>")
    e(f"{sp}%ot_{tag} = kernel.async.copy %osv_{tag} to %oext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{view_n}xi32> to view<{view_n}xi32> -> kernel.async.token")
    e(f"{sp}%og_{tag} = kernel.async.group %ot_{tag} : kernel.async.token -> kernel.async.group")
    e(f"{sp}kernel.async.wait %og_{tag} {{newer_groups = 0}} : kernel.async.group")
    e(f"{sp}channel.release %or_{tag} : read<tile<{view_n}xi32>>")


# ---------------------------------------------------------------------------
# Gap 1a: SHK2/DWZ48 linear-row BFP16EBS8 -> #1078 B-Share half-BO
# ---------------------------------------------------------------------------
def generate_weight_repack_bshare(K: int, N_half: int, k_blk: int,
                                  kernel_name: str) -> str:
    """Single-core tile transpose for both B-Share halves (EV and OD).

    Bindings: (%src_ev, %src_od, %dst_ev, %dst_od)
    Each half: [N_half, K/8*9] linear rows -> [8_col, n_k, n_grp, ks, 16, 9].
    """
    assert N_half % 128 == 0 and K % k_blk == 0 and k_blk % 8 == 0
    n_k = K // k_blk
    ks = k_blk // 8
    n_grp = N_half // 128
    row_stride = (K // 8) * 9
    row_bytes = ks * 9
    tile_bytes = ks * 144
    n_tiles = 8 * n_k * n_grp
    assert row_bytes % 4 == 0 and tile_bytes % 4 == 0
    row_i32 = row_bytes // 4
    tile_i32 = tile_bytes // 4
    assert 2 * tile_bytes + row_bytes <= 49152

    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU weight repack: linear rows -> B-Share half-BOs (K={K}, N_half={N_half}, k_blk={k_blk})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%src_ev: buffer, %src_od: buffer, %dst_ev: buffer, %dst_od: buffer) {{")
    e("  %seu, %sou, %deu, %dou = buffer.assume.noalias %src_ev, %src_od, %dst_ev, %dst_od : buffer, buffer, buffer, buffer")
    e("  %seg, %sog, %deg, %dog = buffer.assume.alignment %seu, %sou, %deu, %dou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_row = index.constant {row_bytes} : offset")
    e(f"  %sz_meta = index.constant 64 : offset")
    e(f"  %sz_tile = index.constant {tile_bytes} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %inb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_row : buffer")
    e("  %srcb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e("  %dstb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e(f"  %iv = buffer.view %inb[%o] : buffer -> view<1x{row_i32}xi32>")
    e(f"  %ich = channel.bind<fifo> %iv, %cap1 : view<1x{row_i32}xi32>, index -> channel<tile<{row_i32}xi32>>")
    e(f"  %dv = buffer.view %dstb[%o] : buffer -> view<1x{tile_i32}xi32>")
    e(f"  %dch = channel.bind<fifo> %dv, %cap1 : view<1x{tile_i32}xi32>, index -> channel<tile<{tile_i32}xi32>>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c16 = index.constant 16 : index")
    e(f"    %nt = index.constant {n_tiles} : index")
    e(f"    %nk = index.constant {n_k} : index")
    e(f"    %ng = index.constant {n_grp} : index")
    e(f"    %ksn = index.constant {ks} : index")
    e(f"    %i_row_stride = scalar.constant {row_stride} : i32")
    e(f"    %i_row_bytes = scalar.constant {row_bytes} : i32")
    e(f"    %i_row_words = scalar.constant {row_i32} : i32")
    e(f"    %i_tile_bytes = scalar.constant {tile_bytes} : i32")
    e("    %i_9 = scalar.constant 9 : i32")
    e("    %i_144 = scalar.constant 144 : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    for half, (sbuf, dbuf, sglob, dglob) in enumerate([("%src_ev", "%dst_ev", "%seg", "%deg"), ("%src_od", "%dst_od", "%sog", "%dog")]):
        e(f"    // half {half}")
        e("    scf.for %ti = [%c0 to %nt step %c1] {")
        e("      %col = index.div %ti, %nk : index")
        e("      %rem0 = index.rem %ti, %nk : index")
        e("      %nki = index.div %rem0, %ng : index")
        e("      %ngi = index.rem %rem0, %ng : index")
        e("      %col_ng = index.mul %col, %ng : index")
        e("      %row_base = index.mul %col_ng, %c16 : index")
        e("      %ng16 = index.mul %ngi, %c16 : index")
        e("      %row0 = index.add %row_base, %ng16 : index")
        e("      %row0_i = index.cast %row0 : index to i32")
        e("      %src_base0 = scalar.muli %row0_i, %i_row_stride : i32")
        e("      %nki_i = index.cast %nki : index to i32")
        e("      %nki_off = scalar.muli %nki_i, %i_row_bytes : i32")
        e("      %src_base = scalar.addi %src_base0, %nki_off : i32")
        e("      scf.for %rr = [%c0 to %c16 step %c1] {")
        e("        %rr_i = index.cast %rr : index to i32")
        e("        %rr_off = scalar.muli %rr_i, %i_row_stride : i32")
        e("        %src_off = scalar.addi %src_base, %rr_off : i32")
        e("        %src_off_o = index.cast %src_off : i32 to offset")
        _emit_dma_in(L, f"r{half}", "%ich", row_i32, sglob, "%src_off_o", "%inb")
        e("        %dst_r = scalar.muli %rr_i, %i_row_bytes : i32")
        e("        low.invoke @copy_nw(%inb, %i_0, %srcb, %dst_r, %i_row_words) : (buffer, i32, buffer, i32, i32)")
        e("      }")
        e("      scf.for %ksi = [%c0 to %ksn step %c1] {")
        e("        %ksi_i = index.cast %ksi : index to i32")
        e("        %so_ks = scalar.muli %ksi_i, %i_9 : i32")
        e("        %do_ks = scalar.muli %ksi_i, %i_144 : i32")
        e("        scf.for %rr = [%c0 to %c16 step %c1] {")
        e("          %rr_i = index.cast %rr : index to i32")
        e("          %so_r = scalar.muli %rr_i, %i_row_bytes : i32")
        e("          %so = scalar.addi %so_r, %so_ks : i32")
        e("          %do_r = scalar.muli %rr_i, %i_9 : i32")
        e("          %do = scalar.addi %do_ks, %do_r : i32")
        e("          low.invoke @copy_nb(%srcb, %so, %dstb, %do, %i_9) : (buffer, i32, buffer, i32, i32)")
        e("        }")
        e("      }")
        e("      %ti_i = index.cast %ti : index to i32")
        e("      %dst_off_i = scalar.muli %ti_i, %i_tile_bytes : i32")
        e("      %dst_off_o = index.cast %dst_off_i : i32 to offset")
        _emit_dma_out(L, f"o{half}", "%dch", tile_i32, dglob, "%dst_off_o")
        e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Gap 1b: HUF_PAIR codec output -> MoE GEMM B layout
# ---------------------------------------------------------------------------
def generate_huf_pkt_repack_w1(kernel_name: str = "nc16_zcpu_huf_pkt_repack_w1") -> str:
    """Permute 768 x 4608 B HUF_PAIR W1 packets into MoE GEMM B layout.

    Source: [8_col, 2_pair, 8_strip, 3_kb, 2_eo, 4608 B]
    Dest  : [8_col, 4_nb, 3_nk, 8_strip_gemm, 4608 B]
    """
    pkt_bytes = 4608
    pkt_i32 = pkt_bytes // 4
    n_pkts = 8 * 4 * 3 * 8
    L: List[str] = []
    e = L.append
    e("// Zero-CPU HUF_PAIR W1 codec output -> MoE GEMM B layout (4608 B packet permutation)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%src_in: buffer, %dst_out: buffer) {{")
    e("  %su, %du = buffer.assume.noalias %src_in, %dst_out : buffer, buffer")
    e("  %sg, %dg = buffer.assume.alignment %su, %du {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_pkt = index.constant {pkt_bytes} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %inb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_pkt : buffer")
    e("  %outb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_pkt : buffer")
    e(f"  %iv = buffer.view %inb[%o] : buffer -> view<1x{pkt_i32}xi32>")
    e(f"  %ich = channel.bind<fifo> %iv, %cap1 : view<1x{pkt_i32}xi32>, index -> channel<tile<{pkt_i32}xi32>>")
    e(f"  %ov = buffer.view %outb[%o] : buffer -> view<1x{pkt_i32}xi32>")
    e(f"  %och = channel.bind<fifo> %ov, %cap1 : view<1x{pkt_i32}xi32>, index -> channel<tile<{pkt_i32}xi32>>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c2 = index.constant 2 : index")
    e("    %c3 = index.constant 3 : index")
    e("    %c4 = index.constant 4 : index")
    e("    %c8 = index.constant 8 : index")
    e("    %c24 = index.constant 24 : index")
    e("    %c64 = index.constant 64 : index")
    e("    %c96 = index.constant 96 : index")
    e(f"    %np = index.constant {n_pkts} : index")
    e(f"    %i_pkt = scalar.constant {pkt_bytes} : i32")
    e(f"    %i_words = scalar.constant {pkt_i32} : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    e("    scf.for %d = [%c0 to %np step %c1] {")
    e("      %col = index.div %d, %c96 : index")
    e("      %r0 = index.rem %d, %c96 : index")
    e("      %nb = index.div %r0, %c24 : index")
    e("      %r1 = index.rem %r0, %c24 : index")
    e("      %nk = index.div %r1, %c8 : index")
    e("      %sgm = index.rem %r1, %c8 : index")
    e("      %nb64 = index.mul %nb, %c64 : index")
    e("      %col8 = index.mul %col, %c8 : index")
    e("      %c0 = index.add %nb64, %col8 : index")
    e("      %c = index.add %c0, %sgm : index")
    e("      %c2v = index.div %c, %c2 : index")
    e("      %c1v = index.rem %c, %c2 : index")
    e("      %c2v3 = index.mul %c2v, %c3 : index")
    e("      %c2v3k = index.add %c2v3, %nk : index")
    e("      %c2v3k2 = index.mul %c2v3k, %c2 : index")
    e("      %sidx = index.add %c2v3k2, %c1v : index")
    e("      %sidx_i = index.cast %sidx : index to i32")
    e("      %soff_i = scalar.muli %sidx_i, %i_pkt : i32")
    e("      %soff_o = index.cast %soff_i : i32 to offset")
    _emit_dma_in(L, "i", "%ich", pkt_i32, "%sg", "%soff_o", "%inb")
    e("      low.invoke @copy_nw(%inb, %i_0, %outb, %i_0, %i_words) : (buffer, i32, buffer, i32, i32)")
    e("      %d_i = index.cast %d : index to i32")
    e("      %doff_i = scalar.muli %d_i, %i_pkt : i32")
    e("      %doff_o = index.cast %doff_i : i32 to offset")
    _emit_dma_out(L, "o", "%och", pkt_i32, "%dg", "%doff_o")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


def generate_huf_pkt_repack_w2(kernel_name: str = "nc16_zcpu_huf_pkt_repack_w2") -> str:
    """Scatter 512 x 6912 B HUF_PAIR W2 packets into MoE GEMM B layout.

    Source: [512_k_group, 768_rows, 9 B] (each packet = 768 rows x 8 K cols)
    Dest  : [8_col, 16_nk, 8_strip, 32_ks, 2_half, 8_r, 9] (cols 6,7 zero-padded)
    """
    src_pkt = 6912
    src_i32 = src_pkt // 4
    chunk = 144
    chunk_i32 = chunk // 4
    n_src = 512
    L: List[str] = []
    e = L.append
    e("// Zero-CPU HUF_PAIR W2 codec output -> MoE GEMM B layout (9 B block scatter, 6 valid cols)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%src_in: buffer, %dst_out: buffer) {{")
    e("  %su, %du = buffer.assume.noalias %src_in, %dst_out : buffer, buffer")
    e("  %sg, %dg = buffer.assume.alignment %su, %du {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_src = index.constant {src_pkt} : offset")
    e(f"  %sz_ch = index.constant {chunk} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %inb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_src : buffer")
    e("  %outb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_ch : buffer")
    e(f"  %iv = buffer.view %inb[%o] : buffer -> view<1x{src_i32}xi32>")
    e(f"  %ich = channel.bind<fifo> %iv, %cap1 : view<1x{src_i32}xi32>, index -> channel<tile<{src_i32}xi32>>")
    e(f"  %ov = buffer.view %outb[%o] : buffer -> view<1x{chunk_i32}xi32>")
    e(f"  %och = channel.bind<fifo> %ov, %cap1 : view<1x{chunk_i32}xi32>, index -> channel<tile<{chunk_i32}xi32>>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c6 = index.constant 6 : index")
    e("    %c8 = index.constant 8 : index")
    e("    %c16 = index.constant 16 : index")
    e("    %c32 = index.constant 32 : index")
    e("    %c128 = index.constant 128 : index")
    e(f"    %ns = index.constant {n_src} : index")
    e(f"    %i_src = scalar.constant {src_pkt} : i32")
    e(f"    %i_ch = scalar.constant {chunk} : i32")
    e(f"    %i_words = scalar.constant {chunk_i32} : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    e("    %i_9 = scalar.constant 9 : i32")
    e("    scf.for %s = [%c0 to %ns step %c1] {")
    e("      %s_i = index.cast %s : index to i32")
    e("      %soff_i = scalar.muli %s_i, %i_src : i32")
    e("      %soff_o = index.cast %soff_i : i32 to offset")
    _emit_dma_in(L, "i", "%ich", src_i32, "%sg", "%soff_o", "%inb")
    e("      %nk = index.div %s, %c32 : index")
    e("      %ks = index.rem %s, %c32 : index")
    e("      scf.for %nc = [%c0 to %c6 step %c1] {")
    e("        scf.for %st = [%c0 to %c8 step %c1] {")
    e("          %nc_i = index.cast %nc : index to i32")
    e("          %st_i = index.cast %st : index to i32")
    e("          %row0 = index.mul %nc, %c128 : index")
    e("          %st16 = index.mul %st, %c16 : index")
    e("          %row = index.add %row0, %st16 : index")
    e("          %row_i = index.cast %row : index to i32")
    e("          %src_off = scalar.muli %row_i, %i_9 : i32")
    e("          low.invoke @copy_nw(%inb, %src_off, %outb, %i_0, %i_words) : (buffer, i32, buffer, i32, i32)")
    e("          %nc16 = index.mul %nc, %c16 : index")
    e("          %ncnk = index.add %nc16, %nk : index")
    e("          %ncnk8 = index.mul %ncnk, %c8 : index")
    e("          %ncnk8s = index.add %ncnk8, %st : index")
    e("          %ncnk8s32 = index.mul %ncnk8s, %c32 : index")
    e("          %didx = index.add %ncnk8s32, %ks : index")
    e("          %didx_i = index.cast %didx : index to i32")
    e("          %doff_i = scalar.muli %didx_i, %i_ch : i32")
    e("          %doff_o = index.cast %doff_i : i32 to offset")
    _emit_dma_out(L, "o", "%och", chunk_i32, "%dg", "%doff_o")
    e("        }")
    e("      }")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Gap 1c: v7.nc16 wave-interleaved expert slab -> HUF_PAIR per-strip packets
# ---------------------------------------------------------------------------
def generate_huf_slab_repack(kernel_name: str = "nc16_zcpu_huf_slab_repack_w1",
                             pkt_bytes: int = 10752, hdr_bytes: int = 512) -> str:
    """Descriptor-driven strip packet assembly for HUF_PAIR W1/W2 codec inputs.

    Bindings: (%slab_in, %desc_in, %hdr_in, %out_packets)
      - desc_in: [n_strips, strip_pkt_bytes, hdr_bytes, 0, strip_desc_off[n_strips],
                  per-strip: n_blocks, n_blocks x (src_off_aligned, src_byte_off,
                  dst_row_off, row_stride, copy_len, n_rows)]
      - hdr_in : [n_strips, hdr_bytes] precomputed e_val/ctx_bits/pad header
      - out_packets: [n_strips, strip_pkt_bytes]
    """
    pkt_i32 = pkt_bytes // 4
    hdr_i32 = hdr_bytes // 4
    blk_bytes = 320
    blk_i32 = blk_bytes // 4
    desc_bytes = 1024
    desc_i32 = desc_bytes // 4
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU HUF_PAIR slab -> per-strip packet repack (pkt={pkt_bytes}, hdr={hdr_bytes})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%slab_in: buffer, %desc_in: buffer, %hdr_in: buffer, %out_packets: buffer) {{")
    e("  %su, %du, %hu, %ou = buffer.assume.noalias %slab_in, %desc_in, %hdr_in, %out_packets : buffer, buffer, buffer, buffer")
    e("  %sg, %dg, %hg, %og = buffer.assume.alignment %su, %du, %hu, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_pkt = index.constant {pkt_bytes} : offset")
    e(f"  %sz_hdr = index.constant {hdr_bytes} : offset")
    e(f"  %sz_blk = index.constant {blk_bytes} : offset")
    e(f"  %sz_desc = index.constant {desc_bytes} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %pktb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_pkt : buffer")
    e("  %hdrb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_hdr : buffer")
    e("  %blkb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_blk : buffer")
    e("  %descb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_desc : buffer")
    e(f"  %pv = buffer.view %pktb[%o] : buffer -> view<1x{pkt_i32}xi32>")
    e(f"  %pch = channel.bind<fifo> %pv, %cap1 : view<1x{pkt_i32}xi32>, index -> channel<tile<{pkt_i32}xi32>>")
    e(f"  %hv = buffer.view %hdrb[%o] : buffer -> view<1x{hdr_i32}xi32>")
    e(f"  %hch = channel.bind<fifo> %hv, %cap1 : view<1x{hdr_i32}xi32>, index -> channel<tile<{hdr_i32}xi32>>")
    e(f"  %bv = buffer.view %blkb[%o] : buffer -> view<1x{blk_i32}xi32>")
    e(f"  %bch = channel.bind<fifo> %bv, %cap1 : view<1x{blk_i32}xi32>, index -> channel<tile<{blk_i32}xi32>>")
    e(f"  %dvc = buffer.view %descb[%o] : buffer -> view<1x{desc_i32}xi32>")
    e(f"  %dch = channel.bind<fifo> %dvc, %cap1 : view<1x{desc_i32}xi32>, index -> channel<tile<{desc_i32}xi32>>")
    e(f"  %dv = buffer.view %descb[%o] : buffer -> view<{desc_i32}xi32>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c2 = index.constant 2 : index")
    e("    %c3 = index.constant 3 : index")
    e("    %c4 = index.constant 4 : index")
    e("    %c5 = index.constant 5 : index")
    e("    %c6 = index.constant 6 : index")
    e("    %c64 = index.constant 64 : index")
    e("    %c64_off = index.constant 64 : offset")
    e(f"    %i_pkt = scalar.constant {pkt_bytes} : i32")
    e(f"    %i_hdr = scalar.constant {hdr_bytes} : i32")
    e(f"    %i_hdr_words = scalar.constant {hdr_i32} : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    e("    %i_640 = scalar.constant 640 : i32")
    e("    %d0_o = index.constant 0 : offset")
    _emit_dma_in(L, "dh", "%dch", desc_i32, "%dg", "%d0_o", "%descb")
    e("    %n_strips = view.load %dv[%c0] : view<256xi32> -> i32")
    e("    %n_strips_x = index.cast %n_strips : i32 to index")
    e("    scf.for %si = [%c0 to %n_strips_x step %c1] {")
    e("    %si4a = index.add %si, %c4 : index")
    e("    %si4 = index.assume %si4a [range(%si4a, 0, 255)] : index")
    e("    %sdoff = view.load %dv[%si4] : view<256xi32> -> i32")
    e("    %sdoff_x0 = index.cast %sdoff : i32 to index")
    e("    %sdoff_x = index.assume %sdoff_x0 [range(%sdoff_x0, 0, 65536)] : index")
    e("    %sdoff_blk = index.div %sdoff_x, %c64 : index")
    e("    %sdoff_o = index.scale %sdoff_blk, %c64_off : index, offset -> offset")
    _emit_dma_in(L, "sd", "%dch", desc_i32, "%dg", "%sdoff_o", "%descb")
    e("    %si_i = index.cast %si : index to i32")
    e("    %hoff_i = scalar.muli %si_i, %i_hdr : i32")
    e("    %hoff_x0 = index.cast %hoff_i : i32 to index")
    e("    %hoff_x = index.assume %hoff_x0 [range(%hoff_x0, 0, 1048576)] : index")
    e("    %hoff_o = index.cast %hoff_x : index to offset")
    _emit_dma_in(L, "h", "%hch", hdr_i32, "%hg", "%hoff_o", "%hdrb")
    e("    low.invoke @copy_nw(%hdrb, %i_0, %pktb, %i_0, %i_hdr_words) : (buffer, i32, buffer, i32, i32)")
    e("    %n_blocks = view.load %dv[%c0] : view<256xi32> -> i32")
    e("    %n_blocks_x = index.cast %n_blocks : i32 to index")
    e("    scf.for %bi = [%c0 to %n_blocks_x step %c1] {")
    e("      %bi6 = index.mul %bi, %c6 : index")
    e("      %bi6_1a = index.add %bi6, %c1 : index")
    e("      %bi6_1 = index.assume %bi6_1a [range(%bi6_1a, 0, 255)] : index")
    e("      %src_al = view.load %dv[%bi6_1] : view<256xi32> -> i32")
    e("      %bi6_2a = index.add %bi6, %c2 : index")
    e("      %bi6_2 = index.assume %bi6_2a [range(%bi6_2a, 0, 255)] : index")
    e("      %src_bo = view.load %dv[%bi6_2] : view<256xi32> -> i32")
    e("      %bi6_3a = index.add %bi6, %c3 : index")
    e("      %bi6_3 = index.assume %bi6_3a [range(%bi6_3a, 0, 255)] : index")
    e("      %dst_ro = view.load %dv[%bi6_3] : view<256xi32> -> i32")
    e("      %bi6_4a = index.add %bi6, %c4 : index")
    e("      %bi6_4 = index.assume %bi6_4a [range(%bi6_4a, 0, 255)] : index")
    e("      %row_st = view.load %dv[%bi6_4] : view<256xi32> -> i32")
    e("      %bi6_5a = index.add %bi6, %c5 : index")
    e("      %bi6_5 = index.assume %bi6_5a [range(%bi6_5a, 0, 255)] : index")
    e("      %cp_len = view.load %dv[%bi6_5] : view<256xi32> -> i32")
    e("      %bi6_6a = index.add %bi6, %c6 : index")
    e("      %bi6_6 = index.assume %bi6_6a [range(%bi6_6a, 0, 255)] : index")
    e("      %n_rows = view.load %dv[%bi6_6] : view<256xi32> -> i32")
    e("      %src_al_x0 = index.cast %src_al : i32 to index")
    e("      %src_al_x = index.assume %src_al_x0 [range(%src_al_x0, 0, 4194304)] : index")
    e("      %src_al_blk = index.div %src_al_x, %c64 : index")
    e("      %src_al_o = index.scale %src_al_blk, %c64_off : index, offset -> offset")
    _emit_dma_in(L, "b", "%bch", blk_i32, "%sg", "%src_al_o", "%blkb")
    e("      %n_rows_x = index.cast %n_rows : i32 to index")
    e("      scf.for %rr = [%c0 to %n_rows_x step %c1] {")
    e("        %rr_i = index.cast %rr : index to i32")
    e("        %rs = scalar.muli %rr_i, %row_st : i32")
    e("        %so = scalar.addi %src_bo, %rs : i32")
    e("        %dr = scalar.muli %rr_i, %i_640 : i32")
    e("        %do = scalar.addi %dst_ro, %dr : i32")
    e("        low.invoke @copy_nb(%blkb, %so, %pktb, %do, %cp_len) : (buffer, i32, buffer, i32, i32)")
    e("      }")
    e("    }")
    e("    %poff_i = scalar.muli %si_i, %i_pkt : i32")
    e("    %poff_x0 = index.cast %poff_i : i32 to index")
    e("    %poff_x = index.assume %poff_x0 [range(%poff_x0, 0, 4194304)] : index")
    e("    %poff_o = index.cast %poff_x : index to offset")
    _emit_dma_out(L, "p", "%pch", pkt_i32, "%og", "%poff_o")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Gap 2: A-Share 16-S2MM Dense-C BF16 -> row-major [M, N_tile] BF16 (+ K-acc)
# ---------------------------------------------------------------------------
def _emit_transpose_16x16_bf16(L: List[str]) -> None:
    e = L.append
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @transpose_16x16_bf16(")
    e("    %src: reg<aie2p.ep>, %soff: reg<aie2p.er>,")
    e("    %dst: reg<aie2p.ep>, %doff: reg<aie2p.er>) asm {")
    e("  %sm = mov.modifier %soff")
    e("  %sp = padda.modifier %src, %sm")
    e("  %dm = mov.modifier %doff")
    e("  %dp = padda.modifier %dst, %dm")
    for r in range(16):
        rh, r8 = r // 8, r % 8
        for ch in range(2):
            src_off = ((rh * 2 + ch) * 64 + r8 * 8) * 2
            dst_off = (r * 16 + ch * 8) * 2
            e(f"  %ms_{r}_{ch} = mova.modifier {src_off}")
            e(f"  %spc_{r}_{ch} = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
            e(f"  %ps_{r}_{ch} = padda.modifier %spc_{r}_{ch}, %ms_{r}_{ch}")
            e(f"  %md_{r}_{ch} = mova.modifier {dst_off}")
            e(f"  %dpc_{r}_{ch} = copy %dp : reg<aie2p.ep> -> reg<aie2p.ep>")
            e(f"  %pd_{r}_{ch} = padda.modifier %dpc_{r}_{ch}, %md_{r}_{ch}")
            for c in range(8):
                e(f"  %v_{r}_{ch}_{c} = lda.u16 %ps_{r}_{ch}, {c * 2}")
                e(f"  st.s16 %v_{r}_{ch}_{c}, %pd_{r}_{ch}, {c * 2}")
    e("  return")
    e("}")
    e("")


def _emit_add_512_bf16(L: List[str]) -> None:
    e = L.append
    e("func.def noinline @add_512_bf16(%a_buf: buffer, %b_buf: buffer, %o_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %av = buffer.view %a_buf[%o0] : buffer -> view<256xbf16>")
    e("  %bv = buffer.view %b_buf[%o0] : buffer -> view<256xbf16>")
    e("  %ov = buffer.view %o_buf[%o0] : buffer -> view<256xbf16>")
    e("  %one_b = vector.splatf 1.0 : vector<64xbf16>")
    e("  scf.for %d = [%c0 to %c256 step %c64] {")
    e("    %va = vector.load %av[%d] : view<256xbf16> -> vector<64xbf16>")
    e("    %vb = vector.load %bv[%d] : view<256xbf16> -> vector<64xbf16>")
    e("    %s0 = low.invoke @vmul_bf16x64_f32(%va, %one_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %s1 = low.invoke @vmac_bf16x64_f32(%s0, %vb, %one_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sb = low.invoke @vtrunc_f32x64_bf16(%s1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %sb, %ov[%d] : vector<64xbf16>, view<256xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def generate_dense_c_untile_ashare(M: int, N_tile: int, m_blk: int,
                                   kernel_name: str) -> str:
    """A-Share 16-S2MM Dense-C BF16 -> row-major [M, N_tile] BF16 (+ BF16 acc)."""
    assert N_tile % 256 == 0 and M % (64 * m_blk) == 0
    n_mo = M // (64 * m_blk)
    half_strips = N_tile // 256
    n_tiles = 8 * 2 * n_mo * 2 * 2 * m_blk * half_strips
    tile_bytes = 512
    tile_i32 = tile_bytes // 4
    row_bytes = 32
    row_i32 = row_bytes // 4
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU A-Share Dense-C untile + BF16 K-acc (M={M}, N_tile={N_tile}, m_blk={m_blk})")
    _emit_common_helpers(L)
    _emit_copy_helpers(L)
    _emit_transpose_16x16_bf16(L)
    _emit_add_512_bf16(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%c_in: buffer, %acc_in: buffer, %out: buffer, %meta_in: buffer) {{")
    e("  %cu, %au, %ou, %mu = buffer.assume.noalias %c_in, %acc_in, %out, %meta_in : buffer, buffer, buffer, buffer")
    e("  %cg, %ag, %og, %mg = buffer.assume.alignment %cu, %au, %ou, %mu {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_tile = index.constant {tile_bytes} : offset")
    e(f"  %sz_row = index.constant {row_bytes} : offset")
    e(f"  %sz_meta = index.constant 64 : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %inb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e("  %outb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e("  %accb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e("  %metab = buffer.alloca<workgroup> pool(%pool) align(64) %sz_meta : buffer")
    e(f"  %iv = buffer.view %inb[%o] : buffer -> view<1x{tile_i32}xi32>")
    e(f"  %ich = channel.bind<fifo> %iv, %cap1 : view<1x{tile_i32}xi32>, index -> channel<tile<{tile_i32}xi32>>")
    e(f"  %av = buffer.view %accb[%o] : buffer -> view<1x{row_i32}xi32>")
    e(f"  %ach = channel.bind<fifo> %av, %cap1 : view<1x{row_i32}xi32>, index -> channel<tile<{row_i32}xi32>>")
    e(f"  %ov = buffer.view %outb[%o] : buffer -> view<1x{row_i32}xi32>")
    e(f"  %och = channel.bind<fifo> %ov, %cap1 : view<1x{row_i32}xi32>, index -> channel<tile<{row_i32}xi32>>")
    e(f"  %mvc = buffer.view %metab[%o] : buffer -> view<1x16xi32>")
    e(f"  %mch = channel.bind<fifo> %mvc, %cap1 : view<1x16xi32>, index -> channel<tile<16xi32>>")
    e(f"  %mv = buffer.view %metab[%o] : buffer -> view<16xi32>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c2 = index.constant 2 : index")
    e("    %c16 = index.constant 16 : index")
    e(f"    %nt = index.constant {n_tiles} : index")
    e(f"    %nhs = index.constant {half_strips} : index")
    e(f"    %nmb = index.constant {m_blk} : index")
    e(f"    %nmo = index.constant {n_mo} : index")
    e(f"    %i_tile = scalar.constant {tile_bytes} : i32")
    e(f"    %i_row = scalar.constant {row_bytes} : i32")
    e(f"    %i_ntile = scalar.constant {N_tile} : i32")
    e(f"    %i_16 = scalar.constant 16 : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    e("    %c32_off = index.constant 32 : offset")
    e("    %m0_o = index.constant 0 : offset")
    _emit_dma_in(L, "m", "%mch", 16, "%mg", "%m0_o", "%metab", indent=4)
    e("    %dst_stride = view.load %mv[%c0] : view<16xi32> -> i32")
    e("    %acc_en = view.load %mv[%c2] : view<16xi32> -> i32")
    e("    %acc_en_b = scalar.cmpi ne, %acc_en, %i_0 : i32")
    e("    scf.for %t = [%c0 to %nt step %c1] {")
    e("      %hs = index.rem %t, %nhs : index")
    e("      %t1 = index.div %t, %nhs : index")
    e("      %mb = index.rem %t1, %nmb : index")
    e("      %t2 = index.div %t1, %nmb : index")
    e("      %d4 = index.rem %t2, %c2 : index")
    e("      %t3 = index.div %t2, %c2 : index")
    e("      %d3 = index.rem %t3, %c2 : index")
    e("      %t4 = index.div %t3, %c2 : index")
    e("      %nmo_i = index.rem %t4, %nmo : index")
    e("      %t5 = index.div %t4, %nmo : index")
    e("      %eo = index.rem %t5, %c2 : index")
    e("      %col = index.div %t5, %c2 : index")
    # m_base = ((((nmo*2 + eo)*2 + d4)*m_blk + mb) * 16)
    e("      %nmo2 = index.mul %nmo_i, %c2 : index")
    e("      %me = index.add %nmo2, %eo : index")
    e("      %me2 = index.mul %me, %c2 : index")
    e("      %med = index.add %me2, %d4 : index")
    e("      %medm = index.mul %med, %nmb : index")
    e("      %medmb = index.add %medm, %mb : index")
    e("      %m_base = index.mul %medmb, %c16 : index")
    # n_base = (((col*2 + d3)*half_strips + hs) * 16)
    e("      %col2 = index.mul %col, %c2 : index")
    e("      %cd = index.add %col2, %d3 : index")
    e("      %cdh = index.mul %cd, %nhs : index")
    e("      %cdhh = index.add %cdh, %hs : index")
    e("      %n_base = index.mul %cdhh, %c16 : index")
    # DMA in C tile
    e("      %t_i = index.cast %t : index to i32")
    e("      %coff_i = scalar.muli %t_i, %i_tile : i32")
    e("      %coff_o = index.cast %coff_i : i32 to offset")
    _emit_dma_in(L, "c", "%ich", tile_i32, "%cg", "%coff_o", "%inb")
    e("      low.invoke @transpose_16x16_bf16(%inb, %i_0, %outb, %i_0) : (buffer, i32, buffer, i32)")
    # 16 rows: DMA in acc row, add, DMA out
    e("      scf.if %acc_en_b {")
    e("        scf.for %rr = [%c0 to %c16 step %c1] {")
    e("          %rr_i = index.cast %rr : index to i32")
    e("          %m_row = index.add %m_base, %rr : index")
    e("          %m_row_i = index.cast %m_row : index to i32")
    e("          %row_lin = scalar.muli %m_row_i, %dst_stride : i32")
    e("          %n_base_i = index.cast %n_base : index to i32")
    e("          %lin = scalar.addi %row_lin, %n_base_i : i32")
    e("          %lin_x = index.cast %lin : i32 to index")
    e("          %lin_32a = index.div %lin_x, %c16 : index")
    e("          %lin_32 = index.assume %lin_32a [range(%lin_32a, 0, 4194304)] : index")
    e("          %doff_o = index.scale %lin_32, %c32_off : index, offset -> offset")
    _emit_dma_in(L, "a", "%ach", row_i32, "%ag", "%doff_o", "%accb", indent=10)
    e("        }")
    e("        func.call @add_512_bf16(%outb, %accb, %outb) : (buffer, buffer, buffer)")
    e("      }")
    e("      scf.for %rr = [%c0 to %c16 step %c1] {")
    e("        %rr_i = index.cast %rr : index to i32")
    e("        %m_row = index.add %m_base, %rr : index")
    e("        %m_row_i = index.cast %m_row : index to i32")
    e("        %row_lin = scalar.muli %m_row_i, %dst_stride : i32")
    e("        %n_base_i = index.cast %n_base : index to i32")
    e("        %lin = scalar.addi %row_lin, %n_base_i : i32")
    e("        %lin_x = index.cast %lin : i32 to index")
    e("        %lin_32a = index.div %lin_x, %c16 : index")
    e("        %lin_32 = index.assume %lin_32a [range(%lin_32a, 0, 4194304)] : index")
    e("        %doff_o = index.scale %lin_32, %c32_off : index, offset -> offset")
    _emit_dma_out(L, "o", "%och", row_i32, "%og", "%doff_o", indent=8)
    e("      }")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"



# ---------------------------------------------------------------------------
# Gap 4a: hcwr_bfp8 interleaved [S_new, x_norm] -> A-Share Dense-A BFP16EBS8
# ---------------------------------------------------------------------------
def generate_hcwr_to_dense_a(M: int, K: int, m_blk: int, k_blk: int,
                             kernel_name: str, row_stride: int = 21888,
                             row_offset: int = 18432) -> str:
    """Extract x_norm (or linear-row BFP16EBS8) and repack into A-Share Dense-A.

    Source: [M, row_stride B] with K/8*9 B at +row_offset.
    Dest  : [4_row, n_mo, n_k, m_blk, ks, 2_rh, 8_r, 9] BFP16EBS8.
    """
    assert K % k_blk == 0 and k_blk % 8 == 0
    assert M % (64 * m_blk) == 0
    n_mo = M // (64 * m_blk)
    n_k = K // k_blk
    ks = k_blk // 8
    row_bytes = ks * 9
    tile_bytes = ks * 144
    n_tiles = 4 * n_mo * n_k * m_blk
    row_i32 = row_bytes // 4
    tile_i32 = tile_bytes // 4
    assert 2 * tile_bytes + row_bytes <= 49152
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU hcwr_bfp8 -> A-Share Dense-A (M={M}, K={K}, m_blk={m_blk}, k_blk={k_blk})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%src_in: buffer, %dst_out: buffer) {{")
    e("  %su, %du = buffer.assume.noalias %src_in, %dst_out : buffer, buffer")
    e("  %sg, %dg = buffer.assume.alignment %su, %du {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_row = index.constant {row_bytes} : offset")
    e(f"  %sz_meta = index.constant 64 : offset")
    e(f"  %sz_tile = index.constant {tile_bytes} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %inb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_row : buffer")
    e("  %srcb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e("  %dstb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tile : buffer")
    e(f"  %iv = buffer.view %inb[%o] : buffer -> view<1x{row_i32}xi32>")
    e(f"  %ich = channel.bind<fifo> %iv, %cap1 : view<1x{row_i32}xi32>, index -> channel<tile<{row_i32}xi32>>")
    e(f"  %dv = buffer.view %dstb[%o] : buffer -> view<1x{tile_i32}xi32>")
    e(f"  %dch = channel.bind<fifo> %dv, %cap1 : view<1x{tile_i32}xi32>, index -> channel<tile<{tile_i32}xi32>>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c4 = index.constant 4 : index")
    e("    %c16 = index.constant 16 : index")
    e(f"    %nt = index.constant {n_tiles} : index")
    e(f"    %nmb = index.constant {m_blk} : index")
    e(f"    %nk = index.constant {n_k} : index")
    e(f"    %nmo = index.constant {n_mo} : index")
    e(f"    %ksn = index.constant {ks} : index")
    e(f"    %i_row_stride = scalar.constant {row_stride} : i32")
    e(f"    %i_row_off = scalar.constant {row_offset} : i32")
    e(f"    %i_row_bytes = scalar.constant {row_bytes} : i32")
    e(f"    %i_row_words = scalar.constant {row_i32} : i32")
    e(f"    %i_tile_bytes = scalar.constant {tile_bytes} : i32")
    e("    %i_9 = scalar.constant 9 : i32")
    e("    %i_144 = scalar.constant 144 : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    e("    scf.for %t = [%c0 to %nt step %c1] {")
    e("      %mb = index.rem %t, %nmb : index")
    e("      %t1 = index.div %t, %nmb : index")
    e("      %nki = index.rem %t1, %nk : index")
    e("      %t2 = index.div %t1, %nk : index")
    e("      %nmoi = index.rem %t2, %nmo : index")
    e("      %row4 = index.div %t2, %nmo : index")
    e("      %nmo4 = index.mul %nmoi, %c4 : index")
    e("      %nmo4r = index.add %nmo4, %row4 : index")
    e("      %nmo4rmb = index.mul %nmo4r, %nmb : index")
    e("      %rowg = index.add %nmo4rmb, %mb : index")
    e("      %row0 = index.mul %rowg, %c16 : index")
    e("      %row0_i = index.cast %row0 : index to i32")
    e("      %src_base0 = scalar.muli %row0_i, %i_row_stride : i32")
    e("      %src_base1 = scalar.addi %src_base0, %i_row_off : i32")
    e("      %nki_i = index.cast %nki : index to i32")
    e("      %nki_off = scalar.muli %nki_i, %i_row_bytes : i32")
    e("      %src_base = scalar.addi %src_base1, %nki_off : i32")
    e("      scf.for %rr = [%c0 to %c16 step %c1] {")
    e("        %rr_i = index.cast %rr : index to i32")
    e("        %rr_off = scalar.muli %rr_i, %i_row_stride : i32")
    e("        %src_off = scalar.addi %src_base, %rr_off : i32")
    e("        %src_off_o = index.cast %src_off : i32 to offset")
    _emit_dma_in(L, "r", "%ich", row_i32, "%sg", "%src_off_o", "%inb")
    e("        %dst_r = scalar.muli %rr_i, %i_row_bytes : i32")
    e("        low.invoke @copy_nw(%inb, %i_0, %srcb, %dst_r, %i_row_words) : (buffer, i32, buffer, i32, i32)")
    e("      }")
    e("      scf.for %ksi = [%c0 to %ksn step %c1] {")
    e("        %ksi_i = index.cast %ksi : index to i32")
    e("        %so_ks = scalar.muli %ksi_i, %i_9 : i32")
    e("        %do_ks = scalar.muli %ksi_i, %i_144 : i32")
    e("        scf.for %rr = [%c0 to %c16 step %c1] {")
    e("          %rr_i = index.cast %rr : index to i32")
    e("          %so_r = scalar.muli %rr_i, %i_row_bytes : i32")
    e("          %so = scalar.addi %so_r, %so_ks : i32")
    e("          %do_r = scalar.muli %rr_i, %i_9 : i32")
    e("          %do = scalar.addi %do_ks, %do_r : i32")
    e("          low.invoke @copy_nb(%srcb, %so, %dstb, %do, %i_9) : (buffer, i32, buffer, i32, i32)")
    e("        }")
    e("      }")
    e("      %t_i = index.cast %t : index to i32")
    e("      %dst_off_i = scalar.muli %t_i, %i_tile_bytes : i32")
    e("      %dst_off_o = index.cast %dst_off_i : i32 to offset")
    _emit_dma_out(L, "o", "%dch", tile_i32, "%dg", "%dst_off_o")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Gap 4b: GDP in_proj BF16 -> Strike 7 BFP16EBS8 raw_in + 2 header pkts/head
# ---------------------------------------------------------------------------
def generate_gdp_in_adapt_bfp8(seq_len: int, kernel_name: str) -> str:
    """GDP in_proj [L, 24, 800] BF16 -> Strike 7 BFP16EBS8 raw_in.

    Output: [8 cols, 3 heads, (2 + L/4) packets, 3,584 B]:
      - packets 0..2: header packet 0 for heads 0..2 (3,584 B each)
      - packets 3..5: header packet 1 for heads 0..2
      - packets 6..: for each 4-token group g, for each head r: 4 x 896 B token pkts
    """
    assert seq_len % 4 == 0
    n_tok_grps = seq_len // 4
    pkts_per_col = 3 * (2 + n_tok_grps)
    pkt_bytes = 3584
    pkt_i32 = pkt_bytes // 4
    tok_bytes = 896
    tok_i32 = tok_bytes // 4
    in_tok_bytes = 1600
    in_tok_i32 = in_tok_bytes // 4
    hdr_head_bytes = 7168
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU GDP in_proj BF16 -> Strike 7 BFP16EBS8 raw_in + headers (L={seq_len})")
    _emit_common_helpers(L, include_bfp8=True)
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%proj_in: buffer, %hdr_in: buffer, %meta_in: buffer, %raw_out: buffer) {{")
    e("  %pu, %hu, %mu, %ou = buffer.assume.noalias %proj_in, %hdr_in, %meta_in, %raw_out : buffer, buffer, buffer, buffer")
    e("  %pg, %hg, %mg, %og = buffer.assume.alignment %pu, %hu, %mu, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_pkt = index.constant {pkt_bytes} : offset")
    e(f"  %sz_tok = index.constant {in_tok_bytes} : offset")
    e(f"  %sz_pad = index.constant 2048 : offset")
    e(f"  %sz_q = index.constant 1152 : offset")
    e(f"  %sz_meta = index.constant 64 : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %pktb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_pkt : buffer")
    e("  %tokb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_tok : buffer")
    e("  %padb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_pad : buffer")
    e("  %qb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_q : buffer")
    e("  %hdrb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_pkt : buffer")
    e("  %metab = buffer.alloca<workgroup> pool(%pool) align(64) %sz_meta : buffer")
    e(f"  %pv = buffer.view %pktb[%o] : buffer -> view<1x{pkt_i32}xi32>")
    e(f"  %pch = channel.bind<fifo> %pv, %cap1 : view<1x{pkt_i32}xi32>, index -> channel<tile<{pkt_i32}xi32>>")
    e(f"  %tv = buffer.view %tokb[%o] : buffer -> view<1x{in_tok_i32}xi32>")
    e(f"  %tch = channel.bind<fifo> %tv, %cap1 : view<1x{in_tok_i32}xi32>, index -> channel<tile<{in_tok_i32}xi32>>")
    e(f"  %hv = buffer.view %hdrb[%o] : buffer -> view<1x{pkt_i32}xi32>")
    e(f"  %hch = channel.bind<fifo> %hv, %cap1 : view<1x{pkt_i32}xi32>, index -> channel<tile<{pkt_i32}xi32>>")
    e(f"  %mv0 = buffer.view %metab[%o] : buffer -> view<1x16xi32>")
    e(f"  %mch = channel.bind<fifo> %mv0, %cap1 : view<1x16xi32>, index -> channel<tile<16xi32>>")
    e(f"  %mv = buffer.view %metab[%o] : buffer -> view<16xi32>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c2 = index.constant 2 : index")
    e("    %c3 = index.constant 3 : index")
    e("    %c4 = index.constant 4 : index")
    e("    %c6 = index.constant 6 : index")
    e("    %c8 = index.constant 8 : index")
    e("    %c24 = index.constant 24 : index")
    e(f"    %ng = index.constant {n_tok_grps} : index")
    e(f"    %ppc = index.constant {pkts_per_col} : index")
    e(f"    %i_pkt = scalar.constant {pkt_bytes} : i32")
    e(f"    %i_tok = scalar.constant {in_tok_bytes} : i32")
    e(f"    %i_hdr = scalar.constant {hdr_head_bytes} : i32")
    e(f"    %i_pkt_words = scalar.constant {pkt_i32} : i32")
    e(f"    %i_tok_words = scalar.constant {in_tok_i32} : i32")
    e(f"    %i_896 = scalar.constant {tok_bytes} : i32")
    e(f"    %i_864 = scalar.constant 864 : i32")
    e(f"    %i_1536 = scalar.constant 1536 : i32")
    e(f"    %i_1024 = scalar.constant 1024 : i32")
    e(f"    %i_576 = scalar.constant 576 : i32")
    e(f"    %i_2048 = scalar.constant 2048 : i32")
    e("    %i_0 = scalar.constant 0 : i32")
    e("    %i_1 = scalar.constant 1 : i32")
    e("    %i_2 = scalar.constant 2 : i32")
    e("    %i_3 = scalar.constant 3 : i32")
    e("    %i_4 = scalar.constant 4 : i32")
    e("    %i_8 = scalar.constant 8 : i32")
    e("    %i_24 = scalar.constant 24 : i32")
    e("    %i_800 = scalar.constant 800 : i32")
    e("    %i_1600 = scalar.constant 1600 : i32")
    e("    %i_3584 = scalar.constant 3584 : i32")
    e("    %i_7168 = scalar.constant 7168 : i32")
    e("    %i_768 = scalar.constant 768 : i32")
    e("    %i_16 = scalar.constant 16 : i32")
    e("    %i_880 = scalar.constant 880 : i32")
    e("    %i_216 = scalar.constant 216 : i32")
    e("    %i_128 = scalar.constant 128 : i32")
    e("    %i_224 = scalar.constant 224 : i32")
    e("    %i_neg1000 = scalar.constant -1000.0 : f32")
    e("    %m0_o = index.constant 0 : offset")
    _emit_dma_in(L, "m", "%mch", 16, "%mg", "%m0_o", "%metab", indent=4)
    e("    %l_real = view.load %mv[%c0] : view<16xi32> -> i32")
    # 1. Copy header packets for all 8 cols x 3 heads
    e("    scf.for %col = [%c0 to %c8 step %c1] {")
    e("      scf.for %r = [%c0 to %c3 step %c1] {")
    e("        %col_i = index.cast %col : index to i32")
    e("        %r_i = index.cast %r : index to i32")
    e("        %h3 = scalar.muli %col_i, %i_3 : i32")
    e("        %head = scalar.addi %h3, %r_i : i32")
    e("        %hdr_off = scalar.muli %head, %i_7168 : i32")
    e("        %hdr_off_o = index.cast %hdr_off : i32 to offset")
    _emit_dma_in(L, "h0", "%hch", pkt_i32, "%hg", "%hdr_off_o", "%hdrb", indent=8)
    e("        low.invoke @copy_nw(%hdrb, %i_0, %pktb, %i_0, %i_pkt_words) : (buffer, i32, buffer, i32, i32)")
    e("        %col_ppc = index.mul %col, %ppc : index")
    e("        %p0 = index.add %col_ppc, %r : index")
    e("        %p0_i = index.cast %p0 : index to i32")
    e("        %p0_off = scalar.muli %p0_i, %i_pkt : i32")
    e("        %p0_off_o = index.cast %p0_off : i32 to offset")
    _emit_dma_out(L, "h0", "%pch", pkt_i32, "%og", "%p0_off_o", indent=8)
    e("        %hdr_off1 = scalar.addi %hdr_off, %i_3584 : i32")
    e("        %hdr_off1_o = index.cast %hdr_off1 : i32 to offset")
    _emit_dma_in(L, "h1", "%hch", pkt_i32, "%hg", "%hdr_off1_o", "%hdrb", indent=8)
    e("        low.invoke @copy_nw(%hdrb, %i_0, %pktb, %i_0, %i_pkt_words) : (buffer, i32, buffer, i32, i32)")
    e("        %p1 = index.add %p0, %c3 : index")
    e("        %p1_i = index.cast %p1 : index to i32")
    e("        %p1_off = scalar.muli %p1_i, %i_pkt : i32")
    e("        %p1_off_o = index.cast %p1_off : i32 to offset")
    _emit_dma_out(L, "h1", "%pch", pkt_i32, "%og", "%p1_off_o", indent=8)
    e("      }")
    e("    }")
    # 2. Token packets: for g in 0..ng-1, col in 0..7, r in 0..2
    e("    scf.for %g = [%c0 to %ng step %c1] {")
    e("      scf.for %col = [%c0 to %c8 step %c1] {")
    e("        scf.for %r = [%c0 to %c3 step %c1] {")
    e("          %col_i = index.cast %col : index to i32")
    e("          %r_i = index.cast %r : index to i32")
    e("          %h3 = scalar.muli %col_i, %i_3 : i32")
    e("          %head = scalar.addi %h3, %r_i : i32")
    e("          scf.for %ti = [%c0 to %c4 step %c1] {")
    e("            %ti_i = index.cast %ti : index to i32")
    e("            %g4 = index.mul %g, %c4 : index")
    e("            %tok = index.add %g4, %ti : index")
    e("            %tok_i = index.cast %tok : index to i32")
    e("            %tok24 = scalar.muli %tok_i, %i_24 : i32")
    e("            %th = scalar.addi %tok24, %head : i32")
    e("            %in_off = scalar.muli %th, %i_1600 : i32")
    e("            %in_off_o = index.cast %in_off : i32 to offset")
    e("            %ti896 = scalar.muli %ti_i, %i_896 : i32")
    e("            %valid = scalar.cmpi slt, %tok_i, %l_real : i32")
    e("            scf.if %valid {")
    _emit_dma_in(L, "t", "%tch", in_tok_i32, "%pg", "%in_off_o", "%tokb", indent=14)
    e("              low.invoke @copy_nw(%tokb, %i_0, %padb, %i_0, %i_768) : (buffer, i32, buffer, i32, i32)")
    e("              low.invoke @zero_nw(%padb, %i_1536, %i_128) : (buffer, i32, i32)")
    e("              low.invoke @pack_8blks_bf16_to_bfp8(%padb, %i_0, %qb, %i_0) : (buffer, i32, buffer, i32)")
    e("              low.invoke @pack_8blks_bf16_to_bfp8(%padb, %i_1024, %qb, %i_576) : (buffer, i32, buffer, i32)")
    e("              low.invoke @copy_nw(%qb, %i_0, %pktb, %ti896, %i_216) : (buffer, i32, buffer, i32, i32)")
    e("              %meta_off = scalar.addi %ti896, %i_864 : i32")
    e("              %meta_off_o = index.cast %meta_off : i32 to offset")
    e("              %tok_meta_o = index.cast %i_1536 : i32 to offset")
    e("              %mv2 = buffer.view %tokb[%tok_meta_o] : buffer -> view<4xbf16>")
    e("              %ov = buffer.view %pktb[%meta_off_o] : buffer -> view<4xf32>")
    for k in range(4):
        e(f"              %ci_{k} = index.constant {k} : index")
        e(f"              %mb_{k} = view.load %mv2[%ci_{k}] : view<4xbf16> -> bf16")
        e(f"              %mf_{k} = scalar.extf %mb_{k} : bf16 to f32")
        e(f"              view.store %mf_{k}, %ov[%ci_{k}] : f32, view<4xf32>")
    e("              %pad_off = scalar.addi %ti896, %i_880 : i32")
    e("              low.invoke @zero_nw(%pktb, %pad_off, %i_4) : (buffer, i32, i32)")
    e("            } else {")
    e("              low.invoke @zero_nw(%pktb, %ti896, %i_224) : (buffer, i32, i32)")
    e("              %meta_off = scalar.addi %ti896, %i_864 : i32")
    e("              %meta_off_o = index.cast %meta_off : i32 to offset")
    e("              %ov = buffer.view %pktb[%meta_off_o] : buffer -> view<4xf32>")
    for k in range(4):
        e(f"              %ci_{k} = index.constant {k} : index")
        e(f"              view.store %i_neg1000, %ov[%ci_{k}] : f32, view<4xf32>")
    e("            }")
    e("          }")
    # DMA out 3584 B packet
    e("          %col_ppc = index.mul %col, %ppc : index")
    e("          %g3 = index.mul %g, %c3 : index")
    e("          %pkt_idx = index.add %col_ppc, %g3 : index")
    e("          %pkt_idx2 = index.add %pkt_idx, %r : index")
    e("          %pkt_idx3 = index.add %pkt_idx2, %c6 : index")
    e("          %pkt_i = index.cast %pkt_idx3 : index to i32")
    e("          %pkt_off = scalar.muli %pkt_i, %i_pkt : i32")
    e("          %pkt_off_o = index.cast %pkt_off : i32 to offset")
    _emit_dma_out(L, "t", "%pch", pkt_i32, "%og", "%pkt_off_o", indent=10)
    e("        }")
    e("      }")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"



# ---------------------------------------------------------------------------
# Gap 4c: GDP in_proj [L, 18528] BF16 -> [L, 24, 800] BF16 gather
# ---------------------------------------------------------------------------
def generate_gdp_proj_gather(seq_len: int, kernel_name: str) -> str:
    """Gather [L, 18528] BF16 (gate/v/k/q/beta/decay) -> [L, 24, 800] BF16."""
    row_bytes = 18528 * 2
    row_i32 = row_bytes // 4
    out_bytes = 800 * 2
    out_i32 = out_bytes // 4
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU GDP in_proj gather [L,18528] -> [L,24,800] BF16 (L={seq_len})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%proj_in: buffer, %meta_in: buffer, %out: buffer) {{")
    e("  %pu, %mu, %ou = buffer.assume.noalias %proj_in, %meta_in, %out : buffer, buffer, buffer")
    e("  %pg, %mg, %og = buffer.assume.alignment %pu, %mu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_row = index.constant {row_bytes} : offset")
    e(f"  %sz_out = index.constant {out_bytes} : offset")
    e(f"  %sz_meta = index.constant 64 : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %rowb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_row : buffer")
    e("  %outb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_out : buffer")
    e("  %metab = buffer.alloca<workgroup> pool(%pool) align(64) %sz_meta : buffer")
    e(f"  %rv = buffer.view %rowb[%o] : buffer -> view<1x{row_i32}xi32>")
    e(f"  %rch = channel.bind<fifo> %rv, %cap1 : view<1x{row_i32}xi32>, index -> channel<tile<{row_i32}xi32>>")
    e(f"  %ov = buffer.view %outb[%o] : buffer -> view<1x{out_i32}xi32>")
    e(f"  %och = channel.bind<fifo> %ov, %cap1 : view<1x{out_i32}xi32>, index -> channel<tile<{out_i32}xi32>>")
    e(f"  %mvc = buffer.view %metab[%o] : buffer -> view<1x16xi32>")
    e(f"  %mch = channel.bind<fifo> %mvc, %cap1 : view<1x16xi32>, index -> channel<tile<16xi32>>")
    e(f"  %mv = buffer.view %metab[%o] : buffer -> view<16xi32>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e("    %c24 = index.constant 24 : index")
    e(f"    %nl = index.constant {seq_len} : index")
    e(f"    %i_row = scalar.constant {row_bytes} : i32")
    e(f"    %i_out = scalar.constant {out_bytes} : i32")
    e(f"    %i_128 = scalar.constant 128 : i32")
    e(f"    %i_384 = scalar.constant 384 : i32")
    e(f"    %i_768 = scalar.constant 768 : i32")
    e(f"    %i_256 = scalar.constant 256 : i32")
    e(f"    %i_32 = scalar.constant 32 : i32")
    e(f"    %i_96 = scalar.constant 96 : i32")
    e(f"    %i_192 = scalar.constant 192 : i32")
    e(f"    %i_64 = scalar.constant 64 : i32")
    e(f"    %i_6 = scalar.constant 6 : i32")
    e(f"    %i_2 = scalar.constant 2 : i32")
    e(f"    %i_3 = scalar.constant 3 : i32")
    e(f"    %i_1 = scalar.constant 1 : i32")
    e(f"    %i_14 = scalar.constant 14 : i32")
    e(f"    %i_400 = scalar.constant 400 : i32")
    e(f"    %i_0 = scalar.constant 0 : i32")
    e(f"    %i_3072 = scalar.constant 3072 : i32")
    e(f"    %i_12288 = scalar.constant 12288 : i32")
    e(f"    %i_30720 = scalar.constant 30720 : i32")
    e(f"    %i_36864 = scalar.constant 36864 : i32")
    e(f"    %i_37008 = scalar.constant 37008 : i32")
    e(f"    %i_512 = scalar.constant 512 : i32")
    e(f"    %i_1280 = scalar.constant 1280 : i32")
    e(f"    %i_1536 = scalar.constant 1536 : i32")
    e(f"    %i_1542 = scalar.constant 1542 : i32")
    e(f"    %i_1544 = scalar.constant 1544 : i32")
    e("    %m0_o = index.constant 0 : offset")
    _emit_dma_in(L, "m", "%mch", 16, "%mg", "%m0_o", "%metab", indent=4)
    e("    %l_real = view.load %mv[%c0] : view<16xi32> -> i32")
    e("    scf.for %t = [%c0 to %nl step %c1] {")
    e("      %t_i = index.cast %t : index to i32")
    e("      %valid = scalar.cmpi slt, %t_i, %l_real : i32")
    e("      %row_off = scalar.muli %t_i, %i_row : i32")
    e("      %row_off_o = index.cast %row_off : i32 to offset")
    e("      scf.if %valid {")
    _emit_dma_in(L, "r", "%rch", row_i32, "%pg", "%row_off_o", "%rowb", indent=8)
    e("        scf.for %h = [%c0 to %c24 step %c1] {")
    e("          %h_i = index.cast %h : index to i32")
    e("          %h128 = scalar.muli %h_i, %i_128 : i32")
    e("          low.invoke @copy_nw(%rowb, %h128, %outb, %i_0, %i_32) : (buffer, i32, buffer, i32, i32)")
    e("          %h384 = scalar.muli %h_i, %i_384 : i32")
    e("          %sv = scalar.addi %i_3072, %h384 : i32")
    e("          low.invoke @copy_nw(%rowb, %sv, %outb, %i_128, %i_96) : (buffer, i32, buffer, i32, i32)")
    e("          %h768 = scalar.muli %h_i, %i_768 : i32")
    e("          %sk = scalar.addi %i_12288, %h768 : i32")
    e("          low.invoke @copy_nw(%rowb, %sk, %outb, %i_512, %i_192) : (buffer, i32, buffer, i32, i32)")
    e("          %h256 = scalar.muli %h_i, %i_256 : i32")
    e("          %sq = scalar.addi %i_30720, %h256 : i32")
    e("          low.invoke @copy_nw(%rowb, %sq, %outb, %i_1280, %i_64) : (buffer, i32, buffer, i32, i32)")
    e("          %h6 = scalar.muli %h_i, %i_6 : i32")
    e("          %sb = scalar.addi %i_36864, %h6 : i32")
    e("          low.invoke @copy_nb(%rowb, %sb, %outb, %i_1536, %i_6) : (buffer, i32, buffer, i32, i32)")
    e("          %h2 = scalar.muli %h_i, %i_2 : i32")
    e("          %sd = scalar.addi %i_37008, %h2 : i32")
    e("          low.invoke @copy_nb(%rowb, %sd, %outb, %i_1542, %i_2) : (buffer, i32, buffer, i32, i32)")
    e("          low.invoke @zero_nw(%outb, %i_1544, %i_14) : (buffer, i32, i32)")
    e("          %out_idx = index.mul %t, %c24 : index")
    e("          %out_idx2 = index.add %out_idx, %h : index")
    e("          %out_i = index.cast %out_idx2 : index to i32")
    e("          %out_off = scalar.muli %out_i, %i_out : i32")
    e("          %out_off_o = index.cast %out_off : i32 to offset")
    _emit_dma_out(L, "o", "%och", out_i32, "%og", "%out_off_o", indent=10)
    e("        }")
    e("      } else {")
    e("        scf.for %h = [%c0 to %c24 step %c1] {")
    e("          low.invoke @zero_nw(%outb, %i_0, %i_400) : (buffer, i32, i32)")
    e("          %out_idx = index.mul %t, %c24 : index")
    e("          %out_idx2 = index.add %out_idx, %h : index")
    e("          %out_i = index.cast %out_idx2 : index to i32")
    e("          %out_off = scalar.muli %out_i, %i_out : i32")
    e("          %out_off_o = index.cast %out_off : i32 to offset")
    _emit_dma_out(L, "o", "%och", out_i32, "%og", "%out_off_o", indent=10)
    e("        }")
    e("      }")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"



# ---------------------------------------------------------------------------
# Gap 2/4: DSA QKV split and router gate/down split adapters
# ---------------------------------------------------------------------------
def generate_dsa_qkv_split(seq_len: int, kernel_name: str) -> str:
    """Split [L, 4608] BF16 -> Q [L, 4096] BF16 + KV [L, 512] BF16."""
    row_bytes = 4608 * 2
    q_bytes = 4096 * 2
    kv_bytes = 512 * 2
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU DSA QKV split [L,4608] -> Q[L,4096] + KV[L,512] (L={seq_len})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%qkv_in: buffer, %q_out: buffer, %kv_out: buffer) {{")
    e("  %iu, %qu, %ku = buffer.assume.noalias %qkv_in, %q_out, %kv_out : buffer, buffer, buffer")
    e("  %ig, %qg, %kg = buffer.assume.alignment %iu, %qu, %ku {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_row = index.constant {row_bytes} : offset")
    e(f"  %sz_q = index.constant {q_bytes} : offset")
    e(f"  %sz_kv = index.constant {kv_bytes} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %rowb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_row : buffer")
    e("  %qb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_q : buffer")
    e("  %kvb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_kv : buffer")
    e(f"  %rv = buffer.view %rowb[%o] : buffer -> view<1x{row_bytes // 4}xi32>")
    e(f"  %rch = channel.bind<fifo> %rv, %cap1 : view<1x{row_bytes // 4}xi32>, index -> channel<tile<{row_bytes // 4}xi32>>")
    e(f"  %qv = buffer.view %qb[%o] : buffer -> view<1x{q_bytes // 4}xi32>")
    e(f"  %qch = channel.bind<fifo> %qv, %cap1 : view<1x{q_bytes // 4}xi32>, index -> channel<tile<{q_bytes // 4}xi32>>")
    e(f"  %kv = buffer.view %kvb[%o] : buffer -> view<1x{kv_bytes // 4}xi32>")
    e(f"  %kch = channel.bind<fifo> %kv, %cap1 : view<1x{kv_bytes // 4}xi32>, index -> channel<tile<{kv_bytes // 4}xi32>>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e(f"    %nl = index.constant {seq_len} : index")
    e(f"    %i_row = scalar.constant {row_bytes} : i32")
    e(f"    %i_q = scalar.constant {q_bytes} : i32")
    e(f"    %i_kv = scalar.constant {kv_bytes} : i32")
    e(f"    %i_qw = scalar.constant {q_bytes // 4} : i32")
    e(f"    %i_kvw = scalar.constant {kv_bytes // 4} : i32")
    e(f"    %i_0 = scalar.constant 0 : i32")
    e(f"    %i_qoff = scalar.constant {q_bytes} : i32")
    e("    scf.for %t = [%c0 to %nl step %c1] {")
    e("      %t_i = index.cast %t : index to i32")
    e("      %roff = scalar.muli %t_i, %i_row : i32")
    e("      %roff_o = index.cast %roff : i32 to offset")
    _emit_dma_in(L, "r", "%rch", row_bytes // 4, "%ig", "%roff_o", "%rowb")
    e("      low.invoke @copy_nw(%rowb, %i_0, %qb, %i_0, %i_qw) : (buffer, i32, buffer, i32, i32)")
    e("      low.invoke @copy_nw(%rowb, %i_qoff, %kvb, %i_0, %i_kvw) : (buffer, i32, buffer, i32, i32)")
    e("      %qoff = scalar.muli %t_i, %i_q : i32")
    e("      %qoff_o = index.cast %qoff : i32 to offset")
    _emit_dma_out(L, "q", "%qch", q_bytes // 4, "%qg", "%qoff_o")
    e("      %kvoff = scalar.muli %t_i, %i_kv : i32")
    e("      %kvoff_o = index.cast %kvoff : i32 to offset")
    _emit_dma_out(L, "k", "%kch", kv_bytes // 4, "%kg", "%kvoff_o")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


def generate_router_split(seq_len: int, kernel_name: str) -> str:
    """Split [L, 1280] BF16 -> gate [L, 512] BF16 + down [L, 768] BF16."""
    row_bytes = 1280 * 2
    g_bytes = 512 * 2
    d_bytes = 768 * 2
    L: List[str] = []
    e = L.append
    e(f"// Zero-CPU router gate+down split [L,1280] -> gate[L,512] + down[L,768] (L={seq_len})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_copy_helpers(L)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%in: buffer, %gate_out: buffer, %down_out: buffer) {{")
    e("  %iu, %gu, %du = buffer.assume.noalias %in, %gate_out, %down_out : buffer, buffer, buffer")
    e("  %ig, %gg, %dg = buffer.assume.alignment %iu, %gu, %du {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_row = index.constant {row_bytes} : offset")
    e(f"  %sz_g = index.constant {g_bytes} : offset")
    e(f"  %sz_d = index.constant {d_bytes} : offset")
    e("  %pool = pipeline.memory<workgroup>[0, 2] : pool")
    e("  %rowb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_row : buffer")
    e("  %gb = buffer.alloca<workgroup> pool(%pool) align(64) %sz_g : buffer")
    e("  %db = buffer.alloca<workgroup> pool(%pool) align(64) %sz_d : buffer")
    e(f"  %rv = buffer.view %rowb[%o] : buffer -> view<1x{row_bytes // 4}xi32>")
    e(f"  %rch = channel.bind<fifo> %rv, %cap1 : view<1x{row_bytes // 4}xi32>, index -> channel<tile<{row_bytes // 4}xi32>>")
    e(f"  %gv = buffer.view %gb[%o] : buffer -> view<1x{g_bytes // 4}xi32>")
    e(f"  %gch = channel.bind<fifo> %gv, %cap1 : view<1x{g_bytes // 4}xi32>, index -> channel<tile<{g_bytes // 4}xi32>>")
    e(f"  %dv = buffer.view %db[%o] : buffer -> view<1x{d_bytes // 4}xi32>")
    e(f"  %dch = channel.bind<fifo> %dv, %cap1 : view<1x{d_bytes // 4}xi32>, index -> channel<tile<{d_bytes // 4}xi32>>")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e("    %c0 = index.constant 0 : index")
    e("    %c1 = index.constant 1 : index")
    e(f"    %nl = index.constant {seq_len} : index")
    e(f"    %i_row = scalar.constant {row_bytes} : i32")
    e(f"    %i_g = scalar.constant {g_bytes} : i32")
    e(f"    %i_d = scalar.constant {d_bytes} : i32")
    e(f"    %i_gw = scalar.constant {g_bytes // 4} : i32")
    e(f"    %i_dw = scalar.constant {d_bytes // 4} : i32")
    e(f"    %i_0 = scalar.constant 0 : i32")
    e(f"    %i_goff = scalar.constant {g_bytes} : i32")
    e("    scf.for %t = [%c0 to %nl step %c1] {")
    e("      %t_i = index.cast %t : index to i32")
    e("      %roff = scalar.muli %t_i, %i_row : i32")
    e("      %roff_o = index.cast %roff : i32 to offset")
    _emit_dma_in(L, "r", "%rch", row_bytes // 4, "%ig", "%roff_o", "%rowb")
    e("      low.invoke @copy_nw(%rowb, %i_0, %gb, %i_0, %i_gw) : (buffer, i32, buffer, i32, i32)")
    e("      low.invoke @copy_nw(%rowb, %i_goff, %db, %i_0, %i_dw) : (buffer, i32, buffer, i32, i32)")
    e("      %goff = scalar.muli %t_i, %i_g : i32")
    e("      %goff_o = index.cast %goff : i32 to offset")
    _emit_dma_out(L, "g", "%gch", g_bytes // 4, "%gg", "%goff_o")
    e("      %doff = scalar.muli %t_i, %i_d : i32")
    e("      %doff_o = index.cast %doff : i32 to offset")
    _emit_dma_out(L, "d", "%dch", d_bytes // 4, "%dg", "%doff_o")
    e("    }")
    e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


def build_adapter_specs() -> List[Tuple[str, str, int]]:
    specs: List[Tuple[str, str, int]] = []
    for K, N_half, k_blk in [
        (3072, 512, 512),
        (3072, 384, 512),
        (3072, 256, 512),
        (1536, 512, 512),
        (4096, 384, 512),
        (768, 512, 256),
    ]:
        name = f"nc16_zcpu_wrepack_bshare_k{K}_n{N_half}"
        specs.append((name, generate_weight_repack_bshare(K, N_half, k_blk, name), 2 * (k_blk // 8) * 144))
    specs.append(("nc16_zcpu_huf_pkt_repack_w1", generate_huf_pkt_repack_w1(), 2 * 4608))
    specs.append(("nc16_zcpu_huf_pkt_repack_w2", generate_huf_pkt_repack_w2(), 6912 + 144))
    specs.append(("nc16_zcpu_huf_slab_repack_w1", generate_huf_slab_repack("nc16_zcpu_huf_slab_repack_w1", 10752, 512), 10752 + 512 + 320 + 1024))
    specs.append(("nc16_zcpu_huf_slab_repack_w2", generate_huf_slab_repack("nc16_zcpu_huf_slab_repack_w2", 6144, 1024), 6144 + 1024 + 320 + 1024))
    for M, N_tile, m_blk in [
        (512, 1024, 2), (512, 512, 1), (512, 768, 2),
        (2048, 1024, 2), (2048, 512, 2), (2048, 768, 2),
    ]:
        name = f"nc16_zcpu_dense_c_untile_ashare_m{M}_n{N_tile}"
        specs.append((name, generate_dense_c_untile_ashare(M, N_tile, m_blk, name), 512 + 512 + 32))
    for M, m_blk in [(512, 2), (512, 1), (2048, 2)]:
        name = f"nc16_zcpu_hcwr_to_dense_a_m{M}_mb{m_blk}"
        specs.append((name, generate_hcwr_to_dense_a(M, 3072, m_blk, 512, name), 2 * 9216 + 576))
    for M in (512, 2048):
        for K, k_blk in [(4096, 512), (1536, 512), (768, 256)]:
            name = f"nc16_zcpu_linear_to_ashare_m{M}_k{K}_mb2"
            row_stride = (K // 8) * 9
            specs.append((name, generate_hcwr_to_dense_a(M, K, 2, k_blk, name, row_stride=row_stride, row_offset=0), 2 * (k_blk // 8) * 144 + (k_blk // 8) * 9))
    for L in (512, 2048):
        name = f"nc16_zcpu_gdp_in_adapt_bfp8_{L}"
        specs.append((name, generate_gdp_in_adapt_bfp8(L, name), 3584 + 1600 + 2048 + 1152 + 3584))
        name2 = f"nc16_zcpu_gdp_proj_gather_{L}"
        specs.append((name2, generate_gdp_proj_gather(L, name2), 18528 * 2 + 1600 + 64))
        name3 = f"nc16_zcpu_dsa_qkv_split_{L}"
        specs.append((name3, generate_dsa_qkv_split(L, name3), 4608 * 2 + 4096 * 2 + 512 * 2))
        name4 = f"nc16_zcpu_router_split_{L}"
        specs.append((name4, generate_router_split(L, name4), 1280 * 2 + 512 * 2 + 768 * 2))
    return specs


def parse_compile_report(report_path: pathlib.Path) -> Dict[str, object]:
    data = json.loads(report_path.read_text())
    status = data.get("status", {})
    status_code = int(status.get("code", -1)) if isinstance(status, dict) else -1
    status_name = str(status.get("name", "UNKNOWN")) if isinstance(status, dict) else str(status)
    plans = data.get("pipeline_plans", [])
    plan0 = plans[0] if isinstance(plans, list) and plans else {}
    max_code = int(plan0.get("maximum_worker_code_byte_count", 0) or 0)
    max_sram = int(plan0.get("maximum_tile_local_memory_byte_count", 0) or 0)
    sched = data.get("schedule", {})
    max_hazards = int(sched.get("hazard_gap_count", 0) or 0) if isinstance(sched, dict) else 0
    alloc = data.get("allocation", {})
    max_spills = int(alloc.get("spill_count", 0) or 0) if isinstance(alloc, dict) else 0
    spill_bytes = int(alloc.get("materialized_spill_storage_bytes", 0) or 0) if isinstance(alloc, dict) else 0
    return {
        "status_code": status_code,
        "status_name": status_name,
        "max_code_bytes": max_code,
        "max_sram_bytes": max_sram,
        "max_spills": max_spills,
        "spill_bytes": spill_bytes,
        "max_hazards": max_hazards,
    }


def compile_one(loom_path: pathlib.Path, out_xdna: pathlib.Path, report_path: pathlib.Path) -> Dict[str, object]:
    cmd = [
        str(LOOM_COMPILE_BIN), str(loom_path), f"--target={XDNA_TARGET}",
        "--format=xdna", f"--output={out_xdna}",
        "--compile-report=details", f"--compile-report-output={report_path}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"loom-compile failed for {loom_path.name} (rc={res.returncode}):\n{res.stderr[-2000:] or res.stdout[-2000:]}")
    stats = parse_compile_report(report_path)
    stats["xdna_bytes"] = out_xdna.stat().st_size
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--filter", type=str, default="")
    ap.add_argument("--summary-json", type=pathlib.Path, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_adapter_specs()
    if args.filter:
        specs = [s for s in specs if args.filter in s[0]]
    summary: Dict[str, Dict[str, object]] = {}
    for name, src, est_sram in specs:
        assert est_sram <= 49152, f"{name} est SRAM {est_sram} > 49152"
        loom_p = args.out_dir / f"{name}.loom"
        loom_p.write_text(src)
        entry: Dict[str, object] = {"loom_bytes": len(src), "est_core_sram_bytes": est_sram}
        if args.compile:
            xdna_p = args.out_dir / f"{name}.xdna"
            rep_p = args.out_dir / f"{name}.report.json"
            st = compile_one(loom_p, xdna_p, rep_p)
            entry.update(st)
            print(f"[OK] {name}: xdna={st['xdna_bytes']}B code<={st['max_code_bytes']}B sram={st['max_sram_bytes']}B spills={st['max_spills']} haz={st['max_hazards']}")
            if st["status_code"] != 0 or st["max_hazards"] != 0 or st["max_spills"] != 0 or st["max_code_bytes"] > 16384 or st["max_sram_bytes"] > 49152:
                raise RuntimeError(f"Gate failed for {name}: {st}")
        else:
            print(f"[GEN] {loom_p} ({len(src)} B, est_sram={est_sram} B)")
        summary[name] = entry
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
