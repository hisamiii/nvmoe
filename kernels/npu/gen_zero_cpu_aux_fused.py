#!/usr/bin/env python3
"""Fused 32-core (all 8 columns x 4 rows) AIE2P aux kernels for zero-CPU v7.nc16 prefill.

Generates the fused 32-core aux ELFs that replace the 16-core (8 cols x 2 rows)
per-op aux dispatches in `gen_zero_cpu_fwd_kernels.py`:

  1. nc16_zcpu_fused_hcwr_dense_a_{512,2048}
       Fused HC-Write + HC-Read + RMSNorm + Dense-A BFP16EBS8 packing in ONE
       32-core pass. Reads the 5-stream BF16 input once (30,720 B/tok) and
       writes S_new[3,3072] BF16 + x_norm BFP16EBS8 (21,888 B/tok), cutting
       the HC-Write + HC-Read DRAM bounce from 105,216 B/tok to 52,608 B/tok
       (-50.0%) while using all 32 tiles.
  2. nc16_zcpu_fused_gdp_in_adapt_{512,2048}
       32-core GDP input adapter (tail identity mask + metadata conversion).
  3. nc16_zcpu_fused_dense_c_untile_{512,2048}
       32-core 16-S2MM Dense-C BF16 untile + optional BF16 residual add.
  4. nc16_zcpu_fused_dsa_qkv_{512,2048}
       32-core fused DSA Q (scaled) + KV BFP16EBS8 adapter in one ELF.
  5. nc16_zcpu_fused_relu2_dense_a_{512,2048}
       32-core Dense-C BF16 -> hardware vtanh clamped ReLU^2 -> BFP16EBS8.
  6. nc16_zcpu_fused_moe_gather_w1a_{64,256}
       32-core (24 dims/core = 768) local-SRAM indirect MoE gather -> BFP16EBS8.

All kernels use 8 columns x 4 rows = 32 compute tiles, 16 flat Shim S2MM
egress strands (pair-coalesced, 0 ERT barriers), and <= 48 KiB Core L1 SRAM.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_zero_cpu_fwd_kernels as gzf

LOOM_COMPILE_BIN = gzf.LOOM_COMPILE_BIN
XDNA_TARGET = gzf.XDNA_TARGET
HIDDEN = gzf.HIDDEN
LATENT_DIM = gzf.LATENT_DIM
CLAMP_RELU2 = gzf.CLAMP_RELU2
DSA_Q_SCALE = gzf.DSA_Q_SCALE
HCWR_PARAMS_BYTES = gzf.HCWR_PARAMS_BYTES

# 32-core L1 SRAM budget enforced by the offline compile-report gate.
MAX_CORE_L1_BYTES = 48 * 1024


# ---------------------------------------------------------------------------
# Low-level copy / DMA helpers
# ---------------------------------------------------------------------------

def _emit_memcpy_256(L: List[str], fn_name: str, n_bytes: int) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy for n_bytes % 256 == 0."""
    assert n_bytes % 256 == 0
    n_quad = n_bytes // 256
    e = L.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m256 = mova.modifier 256")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mov.i32 {n_quad}")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(0, 4, 2):
        e(f"  %v{i} = vlda.512.bf16x32 %sp, {i * 64}")
        e(f"  %v{i+1} = vldb.512.bf16x32 %sp, {(i + 1) * 64}")
    for i in range(4):
        e(f"  vst.512.bf16x32 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")
    e("")


def _emit_memcpy_64(L: List[str], fn_name: str, n_bytes: int) -> None:
    """Unrolled 64 B/cycle neighbor-SRAM copy for arbitrary 64B-multiple sizes."""
    assert n_bytes % 64 == 0
    n_vec = n_bytes // 64
    e = L.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    for i in range(n_vec):
        e(f"  %v{i} = vlda.512.bf16x32 %src, {i * 64}")
    for i in range(n_vec):
        e(f"  vst.512.bf16x32 %v{i}, %dp0, {i * 64}")
    e("  return")
    e("}")
    e("")


def _emit_memcpy_loop64(L: List[str], fn_name: str, n_bytes: int) -> None:
    """Loop-based 64 B/cycle neighbor-SRAM copy for arbitrary 64B-multiple sizes."""
    assert n_bytes % 64 == 0
    n_vec = n_bytes // 64
    e = L.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m64 = mova.modifier 64")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mov.i32 {n_vec}")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %v = vlda.512.bf16x32 %sp, 0")
    e("  vst.512.bf16x32 %v, %dp, 0")
    e("  %spn = padda.modifier %sp, %m64")
    e("  %dpn = padda.modifier %dp, %m64")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")
    e("")


def _emit_32core_ing2(L: List[str], pfx: str, in_i32: int, n_iters: int) -> None:
    """Group ingress: affine 2*n_iters stream, one async copy per iteration (2 MM2S/col)."""
    e = L.append
    tin = f"tile<{in_i32}xi32>"
    in_b = in_i32 * 4
    e(f"func.def inline @{pfx}_ing2(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {2 * n_iters} : index")
    e(f"  %st = index.constant {in_b} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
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


def _emit_32core_dist2(L: List[str], pfx: str, in_i32: int, n_iters: int) -> None:
    e = L.append
    tin = f"tile<{in_i32}xi32>"
    e(f"func.def inline @{pfx}_dist2(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ni = index.constant {n_iters} : index")
    e("  scf.for %i = [%c0 to %ni step %c1] {")
    for r in range(2):
        e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_32core_dist4(L: List[str], pfx: str, in_i32: int, n_iters: int) -> None:
    e = L.append
    tin = f"tile<{in_i32}xi32>"
    e(f"func.def inline @{pfx}_dist4(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>, %d2: channel<{tin}>, %d3: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ni = index.constant {n_iters} : index")
    e("  scf.for %i = [%c0 to %ni step %c1] {")
    for r in range(4):
        e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_32core_fwd_pair(L: List[str], pfx: str, out_i32: int, n_iters: int) -> None:
    """Forwarder strand: even core local output channel -> MemTile output channel."""
    e = L.append
    tout = f"tile<{out_i32}xi32>"
    e(f"func.def inline @{pfx}_fwd_pair(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ni = index.constant {2 * n_iters} : index")
    e("  scf.for %i = [%c0 to %ni step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_32core_egress_pair(L: List[str], pfx: str, out_i32: int, n_iters: int) -> None:
    """Egress strand: reads 2*n_iters packets (pair-interleaved) and writes contiguously."""
    e = L.append
    tout = f"tile<{out_i32}xi32>"
    out_b = out_i32 * 4
    e(f"func.def inline @{pfx}_egr_pair(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ni = index.constant {2 * n_iters} : index")
    e(f"  %st = index.constant {out_b} : offset")
    e("  scf.for %i = [%c0 to %ni step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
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
    e("")


def _emit_32core_bcast4(L: List[str], pfx: str, meta_i32: int) -> None:
    e = L.append
    tm = f"tile<{meta_i32}xi32>"
    e(f"func.def inline @{pfx}_bcast4(%src: channel<{tm}>, %d0: channel<{tm}>, %d1: channel<{tm}>, %d2: channel<{tm}>, %d3: channel<{tm}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tm}> -> (read<{tm}>, view<{meta_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tm}> -> (read<{tm}>, read<{tm}>, read<{tm}>, read<{tm}>)")
    for r in range(4):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tm}> -> (write<{tm}>, view<{meta_i32}xi32>)")
    for r in range(4):
        e(f"  channel.copy %r{r} -> %w{r} : read<{tm}>, write<{tm}>")
    e("  func.return")
    e("}")
    e("")


def _emit_1shot_bcast_32core(L: List[str], pfx: str, meta_i32: int, buf_sym: str) -> None:
    """1-shot load of a small meta buffer into each column's MemTile and publish."""
    e = L.append
    tm = f"tile<{meta_i32}xi32>"
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    toks = []
    for col in range(8):
        e(f"    %po_{pfx}_{col} = index.constant 0 : offset")
        e(f"    %pe_{pfx}_{col} = buffer.view {buf_sym}[%po_{pfx}_{col}] : buffer -> view<{meta_i32}xi32>")
        e(f"    %pw_{pfx}_{col}, %pd_{pfx}_{col} = channel.reserve %mt_metach_{col} : channel<{tm}> -> (write<{tm}>, view<{meta_i32}xi32>)")
        e(f"    %pt_{pfx}_{col} = kernel.async.copy %pe_{pfx}_{col} to %pd_{pfx}_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{meta_i32}xi32> to view<{meta_i32}xi32> -> kernel.async.token")
        toks.append(f"%pt_{pfx}_{col}")
    e(f"    %pg_{pfx} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
    e(f"    kernel.async.wait %pg_{pfx} {{newer_groups = 0}} : kernel.async.group")
    for col in range(8):
        e(f"    channel.publish %pw_{pfx}_{col} : write<{tm}>")
    e("  }")


# ---------------------------------------------------------------------------
# Generic 32-core streaming adapter pipeline
# ---------------------------------------------------------------------------

def _emit_32core_adapter_pipeline(
    L: List[str],
    kernel_name: str,
    inputs: List[Tuple[int, int]],
    outputs: List[Tuple[int, int]],
    compute_body: Callable[[List[str], List[str], List[str], List[str], List[str]], None],
    meta_bytes: int = 0,
    extra_bindings: str = "",
    extra_mem: Callable[[List[str], int], None] | None = None,
    extra_compute: Callable[[List[str], int, int, bool], None] | None = None,
    copy_fns: List[str] | None = None,
) -> None:
    """Emit a generic 32-core streaming adapter pipeline.

    Input layout  (per input k): [col, group, iter, 2_cores, in_pkt_bytes[k]]
    Output layout (per output k): [col, group, iter, 2_cores, out_pkt_bytes[k]]
    """
    e = L.append
    n_in = len(inputs)
    n_out = len(outputs)
    if copy_fns is None:
        copy_fns = []
        for k, (out_pkt_bytes, _) in enumerate(outputs):
            fn = f"{kernel_name}_copy_o{k}"
            if out_pkt_bytes % 256 == 0:
                _emit_memcpy_256(L, fn, out_pkt_bytes)
            else:
                _emit_memcpy_loop64(L, fn, out_pkt_bytes)
            copy_fns.append(fn)

    # Emit per-input / per-output DMA helpers
    for k, (in_pkt_bytes, n_iters) in enumerate(inputs):
        _emit_32core_ing2(L, f"{kernel_name}_i{k}", in_pkt_bytes // 4, n_iters * 2)
        _emit_32core_dist4(L, f"{kernel_name}_i{k}", in_pkt_bytes // 4, n_iters)
    for k, (out_pkt_bytes, n_iters) in enumerate(outputs):
        _emit_32core_fwd_pair(L, f"{kernel_name}_o{k}", out_pkt_bytes // 4, n_iters)
        _emit_32core_egress_pair(L, f"{kernel_name}_o{k}", out_pkt_bytes // 4, n_iters)
    if meta_bytes:
        _emit_32core_bcast4(L, kernel_name, meta_bytes // 4)

    bindings = ", ".join([f"%in{k}: buffer" for k in range(n_in)] + [f"%out{k}: buffer" for k in range(n_out)])
    if meta_bytes:
        bindings += ", %meta: buffer"
    bindings += extra_bindings
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run({bindings}) {{")
    noalias = ", ".join([f"%in{k}" for k in range(n_in)] + [f"%out{k}" for k in range(n_out)] + (["%meta"] if meta_bytes else []))
    noalias_res = ", ".join([f"%iu{k}" for k in range(n_in)] + [f"%ou{k}" for k in range(n_out)] + (["%mu"] if meta_bytes else []))
    e(f"  {noalias_res} = buffer.assume.noalias {noalias} : {', '.join(['buffer'] * (n_in + n_out + (1 if meta_bytes else 0)))}")
    align_res = ", ".join([f"%ig{k}" for k in range(n_in)] + [f"%og{k}" for k in range(n_out)] + (["%mg"] if meta_bytes else []))
    e(f"  {align_res} = buffer.assume.alignment {noalias_res} {{minimum_alignment = 64}} : {', '.join(['buffer'] * (n_in + n_out + (1 if meta_bytes else 0)))}")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %cap4 = index.constant 4 : index")
    e("  %sz8 = index.constant 8 : offset")
    for k, (in_pkt_bytes, _) in enumerate(inputs):
        e(f"  %sz_in2_{k} = index.constant {2 * in_pkt_bytes} : offset")
        e(f"  %sz_in4_{k} = index.constant {4 * in_pkt_bytes} : offset")
    for k, (out_pkt_bytes, _) in enumerate(outputs):
        e(f"  %sz_o2_{k} = index.constant {2 * out_pkt_bytes} : offset")
        e(f"  %sz_o1_{k} = index.constant {out_pkt_bytes} : offset")
    if meta_bytes:
        e(f"  %sz_meta = index.constant {meta_bytes} : offset")

    # MemTile allocations
    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        for k, (in_pkt_bytes, _) in enumerate(inputs):
            in_i32 = in_pkt_bytes // 4
            e(f"  %mt_in{k}_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in4_{k} : buffer")
            e(f"  %mt_inv{k}_{col} = buffer.view %mt_in{k}_{col}[%o] : buffer -> view<4x{in_i32}xi32>")
            e(f"  %mt_inch{k}_{col} = channel.bind<fifo> %mt_inv{k}_{col}, %cap4 : view<4x{in_i32}xi32>, index -> channel<tile<{in_i32}xi32>>")
        for k, (out_pkt_bytes, _) in enumerate(outputs):
            out_i32 = out_pkt_bytes // 4
            for g in range(2):
                e(f"  %mt_out{k}_{col}_{g} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2_{k} : buffer")
                e(f"  %mt_outv{k}_{col}_{g} = buffer.view %mt_out{k}_{col}_{g}[%o] : buffer -> view<2x{out_i32}xi32>")
                e(f"  %mt_outch{k}_{col}_{g} = channel.bind<fifo> %mt_outv{k}_{col}_{g}, %cap2 : view<2x{out_i32}xi32>, index -> channel<tile<{out_i32}xi32>>")
        if meta_bytes:
            meta_i32 = meta_bytes // 4
            e(f"  %mt_meta_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_meta : buffer")
            e(f"  %mt_metav_{col} = buffer.view %mt_meta_{col}[%o] : buffer -> view<1x{meta_i32}xi32>")
            e(f"  %mt_metach_{col} = channel.bind<fifo> %mt_metav_{col}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<tile<{meta_i32}xi32>>")

    # Core allocations
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            for k, (in_pkt_bytes, _) in enumerate(inputs):
                in_i32 = in_pkt_bytes // 4
                e(f"  %inb{k}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in2_{k} : buffer")
                e(f"  %inv{k}_{tid} = buffer.view %inb{k}_{tid}[%o] : buffer -> view<2x{in_i32}xi32>")
                e(f"  %inch{k}_{tid} = channel.bind<fifo> %inv{k}_{tid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<tile<{in_i32}xi32>>")
            for k, (out_pkt_bytes, _) in enumerate(outputs):
                out_i32 = out_pkt_bytes // 4
                if is_ev:
                    e(f"  %ob{k}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2_{k} : buffer")
                    e(f"  %ov{k}_{tid} = buffer.view %ob{k}_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
                    e(f"  %och{k}_{tid} = channel.bind<fifo> %ov{k}_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<tile<{out_i32}xi32>>")
                else:
                    e(f"  %ob{k}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o1_{k} : buffer")
                e(f"  %sr{k}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
                e(f"  %sd{k}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
                e(f"  %srv{k}_{tid} = buffer.view %sr{k}_{tid}[%o] : buffer -> view<2x1xi32>")
                e(f"  %sdv{k}_{tid} = buffer.view %sd{k}_{tid}[%o] : buffer -> view<2x1xi32>")
                e(f"  %srch{k}_{tid} = channel.bind<fifo> %srv{k}_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
                e(f"  %sdch{k}_{tid} = channel.bind<fifo> %sdv{k}_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if meta_bytes:
                meta_i32 = meta_bytes // 4
                e(f"  %meta_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_meta : buffer")
                e(f"  %metav_{tid} = buffer.view %meta_{tid}[%o] : buffer -> view<1x{meta_i32}xi32>")
                e(f"  %metach_{tid} = channel.bind<fifo> %metav_{tid}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<tile<{meta_i32}xi32>>")
            if extra_mem is not None:
                extra_mem(L, tid)

    # Ingress + dist4 strands per column (1 MM2S/col, within Shim capacity)
    # Layout: [col, iter, 4_cores, packet]
    for k, (in_pkt_bytes, n_iters) in enumerate(inputs):
        in_i32 = in_pkt_bytes // 4
        for col in range(8):
            tids = [col * 4 + r for r in range(4)]
            e(f"  %coff{k}_{col} = index.constant {col * 4 * n_iters * in_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{kernel_name}_i{k}_ing2(%ig{k}, %coff{k}_{col}, %mt_inch{k}_{col}) : (buffer, offset, channel<tile<{in_i32}xi32>>) }}")
            dsts = ", ".join(f"%inch{k}_{t}" for t in tids)
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{kernel_name}_i{k}_dist4(%mt_inch{k}_{col}, {dsts}) : (channel<tile<{in_i32}xi32>>, channel<tile<{in_i32}xi32>>, channel<tile<{in_i32}xi32>>, channel<tile<{in_i32}xi32>>, channel<tile<{in_i32}xi32>>) }}")

    # Forwarder + egress strands
    for k, (out_pkt_bytes, n_iters) in enumerate(outputs):
        out_i32 = out_pkt_bytes // 4
        for col in range(8):
            for g in range(2):
                ev_tid = col * 4 + g * 2
                e(f"  %bpair{k}_{col}_{g} = index.constant {(col * 2 + g) * 2 * n_iters * out_pkt_bytes} : offset")
                e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{kernel_name}_o{k}_fwd_pair(%och{k}_{ev_tid}, %mt_outch{k}_{col}_{g}) : (channel<tile<{out_i32}xi32>>, channel<tile<{out_i32}xi32>>) }}")
                e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{kernel_name}_o{k}_egr_pair(%mt_outch{k}_{col}_{g}, %og{k}, %bpair{k}_{col}_{g}) : (channel<tile<{out_i32}xi32>>, buffer, offset) }}")

    if meta_bytes:
        meta_i32 = meta_bytes // 4
        _emit_1shot_bcast_32core(L, "m", meta_i32, "%mg")
        for col in range(8):
            tids = [col * 4 + r for r in range(4)]
            dsts = ", ".join(f"%metach_{t}" for t in tids)
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{kernel_name}_bcast4(%mt_metach_{col}, {dsts}) : (channel<tile<{meta_i32}xi32>>, channel<tile<{meta_i32}xi32>>, channel<tile<{meta_i32}xi32>>, channel<tile<{meta_i32}xi32>>, channel<tile<{meta_i32}xi32>>) }}")

    # Compute strands
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            for k, (in_pkt_bytes, n_iters) in enumerate(inputs):
                e(f"    %ni{k} = index.constant {n_iters} : index")
                e(f"    %i_in{k} = scalar.constant {in_pkt_bytes} : i32")
            for k, (out_pkt_bytes, n_iters) in enumerate(outputs):
                e(f"    %i_out{k} = scalar.constant {out_pkt_bytes} : i32")
            if extra_compute is not None:
                extra_compute(L, tid, col, is_ev)
            if meta_bytes:
                e(f"    %mr, %mv = channel.acquire %metach_{tid} : channel<tile<{meta_bytes // 4}xi32>> -> (read<tile<{meta_bytes // 4}xi32>>, view<{meta_bytes // 4}xi32>)")
            # All inputs share the same n_iters in our kernels; use input 0's loop count.
            n_iters = inputs[0][1]
            e(f"    %ni = index.constant {n_iters} : index")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e("      %sl = index.rem %it, %c2 : index")
            e("      %sli = index.cast %sl : index to i32")
            for k, (in_pkt_bytes, _) in enumerate(inputs):
                e(f"      %ib{k} = scalar.muli %sli, %i_in{k} : i32")
            for k, (out_pkt_bytes, _) in enumerate(outputs):
                e(f"      %ob{k} = scalar.muli %sli, %i_out{k} : i32")
            for k, (in_pkt_bytes, _) in enumerate(inputs):
                in_i32 = in_pkt_bytes // 4
                e(f"      %ir{k}, %iv{k} = channel.acquire %inch{k}_{tid} : channel<tile<{in_i32}xi32>> -> (read<tile<{in_i32}xi32>>, view<{in_i32}xi32>)")
            if is_ev:
                for k, (out_pkt_bytes, _) in enumerate(outputs):
                    out_i32 = out_pkt_bytes // 4
                    e(f"      %ow0_{k}, %ov0_{k} = channel.reserve %och{k}_{tid} : channel<tile<{out_i32}xi32>> -> (write<tile<{out_i32}xi32>>, view<{out_i32}xi32>)")
                in_bufs = [f"%inb{k}_{tid}" for k in range(n_in)]
                out_bufs = [f"%ob{k}_{tid}" for k in range(n_out)]
                in_offs = [f"%ib{k}" for k in range(n_in)]
                out_offs = [f"%ob{k}" for k in range(n_out)]
                compute_body(L, in_bufs, out_bufs, in_offs, out_offs)
                for k in range(n_in):
                    e(f"      channel.release %ir{k} : read<tile<{inputs[k][0] // 4}xi32>>")
                for k in range(n_out):
                    e(f"      channel.publish %ow0_{k} : write<tile<{outputs[k][0] // 4}xi32>>")
                for k, (out_pkt_bytes, _) in enumerate(outputs):
                    out_i32 = out_pkt_bytes // 4
                    e(f"      %rc_{k}, %rcv_{k} = channel.acquire %srch{k}_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"      %ow1_{k}, %ov1_{k} = channel.reserve %och{k}_{tid} : channel<tile<{out_i32}xi32>> -> (write<tile<{out_i32}xi32>>, view<{out_i32}xi32>)")
                    e(f"      low.invoke @{copy_fns[k]}(%ob{k}_{peer_tid}, %ob{k}_{tid}, %i_out{k}) : (buffer, buffer, i32)")
                    e(f"      channel.release %rc_{k} : read<tile<1xi32>>")
                    e(f"      %wd_{k}, %wdv_{k} = channel.reserve %sdch{k}_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"      channel.publish %wd_{k} : write<tile<1xi32>>")
                    e(f"      channel.publish %ow1_{k} : write<tile<{out_i32}xi32>>")
            else:
                in_bufs = [f"%inb{k}_{tid}" for k in range(n_in)]
                out_bufs = [f"%ob{k}_{tid}" for k in range(n_out)]
                in_offs = [f"%ib{k}" for k in range(n_in)]
                out_offs = [f"%ob{k}" for k in range(n_out)]
                compute_body(L, in_bufs, out_bufs, in_offs, out_offs)
                for k in range(n_in):
                    e(f"      channel.release %ir{k} : read<tile<{inputs[k][0] // 4}xi32>>")
                for k in range(n_out):
                    e(f"      %ws_{k}, %wsv_{k} = channel.reserve %srch{k}_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                    e(f"      channel.publish %ws_{k} : write<tile<1xi32>>")
                    e(f"      %rd_{k}, %rdv_{k} = channel.acquire %sdch{k}_{tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                    e(f"      channel.release %rd_{k} : read<tile<1xi32>>")
            e("    }")
            if meta_bytes:
                e(f"    channel.release %mr : read<tile<{meta_bytes // 4}xi32>>")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 1: fused 32-core relu2 Dense-A
# ---------------------------------------------------------------------------

def generate_fused_relu2_dense_a(seq_len: int = 512, kernel_name: str = "nc16_zcpu_fused_relu2_dense_a_512") -> str:
    """32-core Dense-C BF16 (K=4096) -> vtanh clamped ReLU^2 -> BFP16EBS8 Dense-A."""
    assert seq_len % 32 == 0
    in_pkt_bytes = 4096
    out_pkt_bytes = 2304
    total_pkts = (seq_len * 4096 * 2) // in_pkt_bytes
    assert total_pkts % 32 == 0
    n_iters = total_pkts // 32

    L: List[str] = []
    e = L.append
    e(f"// 32-core fused Dense-C BF16 -> vtanh clamped ReLU^2 -> BFP16EBS8 Dense-A (L={seq_len}, K=4096)")
    gzf._emit_common_helpers(L, include_relu2=True)

    def compute_body(L: List[str], in_bufs: List[str], out_bufs: List[str], in_offs: List[str], out_offs: List[str]) -> None:
        e = L.append
        e("      scf.for %k = [%c0 to %c2 step %c1] {")
        e("        %ki = index.cast %k : index to i32")
        e("        %kr = scalar.muli %ki, %i1024 : i32")
        e("        %kw = scalar.muli %ki, %i576 : i32")
        e(f"        %soff = scalar.addi {in_offs[0]}, %kr : i32")
        e(f"        %doff = scalar.addi {out_offs[0]}, %kw : i32")
        e(f"        low.invoke @relu2_8blks_bf16_to_bfp8({in_bufs[0]}, %soff, {out_bufs[0]}, %doff) : (buffer, i32, buffer, i32)")
        e("      }")

    def extra_compute(L: List[str], tid: int, col: int, is_ev: bool) -> None:
        e = L.append
        e("    %i1024 = scalar.constant 1024 : i32")
        e("    %i576 = scalar.constant 576 : i32")

    _emit_32core_adapter_pipeline(
        L, kernel_name,
        inputs=[(in_pkt_bytes, n_iters)],
        outputs=[(out_pkt_bytes, n_iters)],
        compute_body=compute_body,
        extra_compute=extra_compute,
    )
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 2: fused 32-core dense_c_untile
# ---------------------------------------------------------------------------

def generate_fused_dense_c_untile(seq_len: int = 512, kernel_name: str = "nc16_zcpu_fused_dense_c_untile_512") -> str:
    """32-core 16-S2MM Dense-C BF16 untile + optional BF16 residual add."""
    assert seq_len % 32 == 0
    pkt_bytes = 4096
    total_pkts = (seq_len * 1024 * 2) // pkt_bytes
    assert total_pkts % 32 == 0
    n_iters = total_pkts // 32

    L: List[str] = []
    e = L.append
    e(f"// 32-core fused 16-S2MM Dense-C BF16 untile + opt K-chunk add (L={seq_len}, N_tile=1024)")
    gzf._emit_common_helpers(L)

    # Untile helper (same math as 16-core kernel)
    e("func.def noinline @untile_add_4096(%a_v: view<2048xbf16>, %b_v: view<2048xbf16>, %o_v: view<2048xbf16>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c2048 = index.constant 2048 : index")
    e("  %one_b = vector.splatf 1.0 : vector<64xbf16>")
    e("  scf.for %ti = [%c0 to %c8 step %c1] {")
    e("    %tbase = index.mul %ti, %c256 : index")
    e("    %cbase = index.mul %ti, %c16 : index")
    e("    scf.for %rh_i = [%c0 to %c2 step %c1] {")
    e("      %rh = index.mul %rh_i, %c8 : index")
    e("      %rh_src = index.mul %rh_i, %c128 : index")
    e("      scf.for %rr = [%c0 to %c8 step %c1] {")
    e("        %r_row = index.add %rh, %rr : index")
    e("        %row_off = index.mul %r_row, %c128 : index")
    e("        %dst0 = index.add %row_off, %cbase : index")
    e("        %dst1 = index.add %dst0, %c8 : index")
    e("        %rr8 = index.mul %rr, %c8 : index")
    e("        %s0_0 = index.add %tbase, %rh_src : index")
    e("        %src0 = index.add %s0_0, %rr8 : index")
    e("        %src1 = index.add %src0, %c64 : index")
    e("        %v0 = vector.load %a_v[%src0] : view<2048xbf16> -> vector<8xbf16>")
    e("        %v1 = vector.load %a_v[%src1] : view<2048xbf16> -> vector<8xbf16>")
    e("        vector.store %v0, %o_v[%dst0] : vector<8xbf16>, view<2048xbf16>")
    e("        vector.store %v1, %o_v[%dst1] : vector<8xbf16>, view<2048xbf16>")
    e("      }")
    e("    }")
    e("  }")
    e("  scf.for %d = [%c0 to %c2048 step %c64] {")
    e("    %va = vector.load %o_v[%d] : view<2048xbf16> -> vector<64xbf16>")
    e("    %vb = vector.load %b_v[%d] : view<2048xbf16> -> vector<64xbf16>")
    e("    %s0 = low.invoke @vmul_bf16x64_f32(%va, %one_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %s1 = low.invoke @vmac_bf16x64_f32(%s0, %vb, %one_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sb = low.invoke @vtrunc_f32x64_bf16(%s1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %sb, %o_v[%d] : vector<64xbf16>, view<2048xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    def compute_body(L: List[str], in_bufs: List[str], out_bufs: List[str], in_offs: List[str], out_offs: List[str]) -> None:
        e = L.append
        e(f"      %av = buffer.view {in_bufs[0]}[%o0] : buffer -> view<2048xbf16>")
        e(f"      %bv = buffer.view {in_bufs[1]}[%o0] : buffer -> view<2048xbf16>")
        e(f"      %ov = buffer.view {out_bufs[0]}[%o0] : buffer -> view<2048xbf16>")
        e("      func.call @untile_add_4096(%av, %bv, %ov) : (view<2048xbf16>, view<2048xbf16>, view<2048xbf16>)")

    def extra_compute(L: List[str], tid: int, col: int, is_ev: bool) -> None:
        e = L.append
        e("    %o0 = index.constant 0 : offset")

    _emit_32core_adapter_pipeline(
        L, kernel_name,
        inputs=[(pkt_bytes, n_iters), (pkt_bytes, n_iters)],
        outputs=[(pkt_bytes, n_iters)],
        compute_body=compute_body,
        extra_compute=extra_compute,
    )
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 3: fused 32-core gdp_in_adapt
# ---------------------------------------------------------------------------

def generate_fused_gdp_in_adapt(seq_len: int = 512, kernel_name: str = "nc16_zcpu_fused_gdp_in_adapt_512") -> str:
    """32-core BO-to-BO GDP input adapter (tail identity mask + metadata conversion)."""
    assert seq_len % 32 == 0
    pkt_bytes = 6400
    total_pkts = 6 * seq_len
    assert total_pkts % 32 == 0
    n_iters = total_pkts // 32
    meta_bytes = 64

    L: List[str] = []
    e = L.append
    e(f"// 32-core fused BO-to-BO GDP Input Adapter (L={seq_len}, 24 heads, tail identity mask)")
    gzf._emit_common_helpers(L)

    e("func.def noinline @gdpi_pack_4tok(%in_buf: buffer, %out_buf: buffer, %slot_off: offset, %tgrp_idx: index, %l_real: i32) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c768 = index.constant 768 : index")
    e("  %o1600 = index.constant 1600 : offset")
    e("  %o1536 = index.constant 1536 : offset")
    e("  %z64 = vector.splatf 0.0 : vector<64xbf16>")
    e("  %m1000 = scalar.constant -1000.0 : f32")
    e("  %p4 = index.mul %tgrp_idx, %c4 : index")
    e("  scf.for %ti = [%c0 to %c4 step %c1] {")
    e("    %tok_idx = index.add %p4, %ti : index")
    e("    %tok_i32 = index.cast %tok_idx : index to i32")
    e("    %is_valid = scalar.cmpi slt, %tok_i32, %l_real : i32")
    e("    %toff0 = index.scale %ti, %o1600 : index, offset -> offset")
    e("    %toff = index.add %slot_off, %toff0 : offset")
    e("    %in_bf = buffer.view %in_buf[%toff] : buffer -> view<800xbf16>")
    e("    %out_bf = buffer.view %out_buf[%toff] : buffer -> view<800xbf16>")
    e("    %moff = index.add %toff, %o1536 : offset")
    e("    %in_m = buffer.view %in_buf[%moff] : buffer -> view<4xbf16>")
    e("    %out_m = buffer.view %out_buf[%moff] : buffer -> view<4xf32>")
    e("    scf.if %is_valid {")
    e("      scf.for %d = [%c0 to %c768 step %c64] {")
    e("        %v = vector.load %in_bf[%d] : view<800xbf16> -> vector<64xbf16>")
    e("        vector.store %v, %out_bf[%d] : vector<64xbf16>, view<800xbf16>")
    e("      }")
    e("      scf.for %k = [%c0 to %c4 step %c1] {")
    e("        %b = view.load %in_m[%k] : view<4xbf16> -> bf16")
    e("        %f = scalar.extf %b : bf16 to f32")
    e("        view.store %f, %out_m[%k] : f32, view<4xf32>")
    e("      }")
    e("    } else {")
    e("      scf.for %d = [%c0 to %c768 step %c64] {")
    e("        vector.store %z64, %out_bf[%d] : vector<64xbf16>, view<800xbf16>")
    e("      }")
    e("      scf.for %k = [%c0 to %c4 step %c1] {")
    e("        view.store %m1000, %out_m[%k] : f32, view<4xf32>")
    e("      }")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    def compute_body(L: List[str], in_bufs: List[str], out_bufs: List[str], in_offs: List[str], out_offs: List[str]) -> None:
        e = L.append
        e("      %l_real = view.load %mv[%c0] : view<16xi32> -> i32")
        e("      %tg = index.div %it, %c3 : index")
        e("      %tg4 = index.mul %tg, %c4 : index")
        e("      %tgrp = index.add %tg4, %cr : index")
        e(f"      func.call @gdpi_pack_4tok({in_bufs[0]}, {out_bufs[0]}, %o0, %tgrp, %l_real) : (buffer, buffer, offset, index, i32)")

    def extra_compute(L: List[str], tid: int, col: int, is_ev: bool) -> None:
        e = L.append
        e("    %o0 = index.constant 0 : offset")
        e("    %c3 = index.constant 3 : index")
        e("    %c4 = index.constant 4 : index")
        e(f"    %cr = index.constant {tid % 4} : index")

    _emit_32core_adapter_pipeline(
        L, kernel_name,
        inputs=[(pkt_bytes, n_iters)],
        outputs=[(pkt_bytes, n_iters)],
        compute_body=compute_body,
        meta_bytes=meta_bytes,
        extra_compute=extra_compute,
    )
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 4: fused 32-core DSA Q+KV adapter
# ---------------------------------------------------------------------------

def generate_fused_dsa_qkv(seq_len: int = 512, kernel_name: str = "nc16_zcpu_fused_dsa_qkv_512") -> str:
    """32-core fused DSA Q (scaled) + KV BFP16EBS8 adapter in one ELF."""
    assert seq_len % 32 == 0
    in_pkt_bytes = 4096
    out_pkt_bytes = 2304
    q_pkts = (seq_len * 4096 * 2) // in_pkt_bytes
    kv_pkts = (seq_len * 512 * 2) // in_pkt_bytes
    assert q_pkts % 32 == 0 and kv_pkts % 32 == 0
    n_iters_q = q_pkts // 32
    n_iters_kv = kv_pkts // 32

    L: List[str] = []
    e = L.append
    e(f"// 32-core fused DSA Q (scaled) + KV BFP16EBS8 adapter (L={seq_len})")
    gzf._emit_common_helpers(L, include_bfp8=True)

    # Q phase: input dense_c Q slice -> dsa_q (scaled)
    def q_compute(L: List[str], in_bufs: List[str], out_bufs: List[str], in_offs: List[str], out_offs: List[str]) -> None:
        e = L.append
        e("      scf.for %k = [%c0 to %c2 step %c1] {")
        e("        %ki = index.cast %k : index to i32")
        e("        %kr = scalar.muli %ki, %i1024 : i32")
        e("        %kw = scalar.muli %ki, %i576 : i32")
        e(f"        %soff = scalar.addi {in_offs[0]}, %kr : i32")
        e(f"        %doff = scalar.addi {out_offs[0]}, %kw : i32")
        e(f"        low.invoke @pack_8blks_bf16_scaled_to_bfp8({in_bufs[0]}, %soff, {out_bufs[0]}, %doff, %sc_p) : (buffer, i32, buffer, i32, i32)")
        e("      }")

    def q_extra(L: List[str], tid: int, col: int, is_ev: bool) -> None:
        e = L.append
        e("    %i1024 = scalar.constant 1024 : i32")
        e("    %i576 = scalar.constant 576 : i32")
        e(f"    %sc_p = scalar.constant {gzf._bf16_pair_i32(DSA_Q_SCALE)} : i32")

    _emit_32core_adapter_pipeline(
        L, kernel_name + "_q",
        inputs=[(in_pkt_bytes, n_iters_q)],
        outputs=[(out_pkt_bytes, n_iters_q)],
        compute_body=q_compute,
        extra_compute=q_extra,
    )

    # KV phase: input dense_c KV slice -> dsa_kv (unscaled)
    def kv_compute(L: List[str], in_bufs: List[str], out_bufs: List[str], in_offs: List[str], out_offs: List[str]) -> None:
        e = L.append
        e("      scf.for %k = [%c0 to %c2 step %c1] {")
        e("        %ki = index.cast %k : index to i32")
        e("        %kr = scalar.muli %ki, %i1024 : i32")
        e("        %kw = scalar.muli %ki, %i576 : i32")
        e(f"        %soff = scalar.addi {in_offs[0]}, %kr : i32")
        e(f"        %doff = scalar.addi {out_offs[0]}, %kw : i32")
        e(f"        low.invoke @pack_8blks_bf16_to_bfp8({in_bufs[0]}, %soff, {out_bufs[0]}, %doff) : (buffer, i32, buffer, i32)")
        e("      }")

    def kv_extra(L: List[str], tid: int, col: int, is_ev: bool) -> None:
        e = L.append
        e("    %i1024 = scalar.constant 1024 : i32")
        e("    %i576 = scalar.constant 576 : i32")

    _emit_32core_adapter_pipeline(
        L, kernel_name + "_kv",
        inputs=[(in_pkt_bytes, n_iters_kv)],
        outputs=[(out_pkt_bytes, n_iters_kv)],
        compute_body=kv_compute,
        extra_compute=kv_extra,
    )
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 5: fused 32-core moe_gather_w1a (24 dims/core = 768)
# ---------------------------------------------------------------------------

def generate_fused_moe_gather_w1a(m_batch: int = 64, kernel_name: str = "nc16_zcpu_fused_moe_gather_w1a_64") -> str:
    """32-core (24 dims/core = 768) local-SRAM indirect MoE gather -> BFP16EBS8."""
    assert m_batch in (64, 256)
    h_bytes = 256 * 24 * 2            # 12,288 B per core
    h_i32 = h_bytes // 4              # 3,072
    ids_bytes = max(64, m_batch * 4)  # 256 B (M=64) or 1,024 B (M=256)
    ids_i32 = ids_bytes // 4
    n_groups = m_batch // 64          # 1 (M=64) or 4 (M=256)
    out_pkt_bytes = 1728              # 64 toks x 24 dims = 1,536 elems = 3 x 512 -> 3 x 576 = 1,728 B
    out_i32 = out_pkt_bytes // 4      # 432
    th, ti, to = f"tile<{h_i32}xi32>", f"tile<{ids_i32}xi32>", f"tile<{out_i32}xi32>"

    L: List[str] = []
    e = L.append
    e(f"// 32-core Local-SRAM Indirect MoE Gather -> BFP16EBS8 W1_A (M={m_batch}, D=768=32x24)")
    gzf._emit_common_helpers(L, include_bfp8=True)
    _emit_memcpy_loop64(L, "mg32_copy_out", out_pkt_bytes)
    _emit_32core_ing2(L, "mg32_h", h_i32, 2)
    _emit_32core_dist4(L, "mg32_h", h_i32, 1)

    e(f"func.def inline @mg32_id_bcast4(%src: channel<{ti}>, %d0: channel<{ti}>, %d1: channel<{ti}>, %d2: channel<{ti}>, %d3: channel<{ti}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{ti}> -> (read<{ti}>, view<{ids_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{ti}> -> (read<{ti}>, read<{ti}>, read<{ti}>, read<{ti}>)")
    for r in range(4):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{ti}> -> (write<{ti}>, view<{ids_i32}xi32>)")
    for r in range(4):
        e(f"  channel.copy %r{r} -> %w{r} : read<{ti}>, write<{ti}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @mg32_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {2 * n_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @mg32_egr(%dst: buffer, %base: offset, %src: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {2 * n_groups} : index")
    e(f"  %st = index.constant {out_pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{out_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def noinline @mg32_gather_64(%h_buf: buffer, %ids_v: view<{ids_i32}xi32>, %g_idx: index, %stg_buf: buffer, %out_buf: buffer, %out_off: i32) {{")
    e("  %o0 = index.constant 0 : offset")
    e("  %h_v = buffer.view %h_buf[%o0] : buffer -> view<256x24xbf16>")
    e("  %stg_v = buffer.view %stg_buf[%o0] : buffer -> view<64x24xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %z8 = vector.splatf 0.0 : vector<8xbf16>")
    e("  %z16 = vector.splatf 0.0 : vector<16xbf16>")
    e("  %izero = scalar.constant 0 : i32")
    e("  %i256 = scalar.constant 256 : i32")
    e("  %g64 = index.mul %g_idx, %c64 : index")
    e("  scf.for %u = [%c0 to %c64 step %c1] {")
    e("    %bi = index.add %g64, %u : index")
    e(f"    %tid_raw = view.load %ids_v[%bi] : view<{ids_i32}xi32> -> i32")
    e("    %ge0 = scalar.cmpi sge, %tid_raw, %izero : i32")
    e("    %lt256 = scalar.cmpi slt, %tid_raw, %i256 : i32")
    e("    %ok = scalar.andi %ge0, %lt256 : i1")
    e("    scf.if %ok {")
    e("      %ti_x = index.cast %tid_raw : i32 to index")
    e("      %ti_c = index.assume %ti_x [range(%ti_x, 0, 255)] : index")
    e("      %r0 = vector.load %h_v[%ti_c, %c0] : view<256x24xbf16> -> vector<16xbf16>")
    e("      %r1 = vector.load %h_v[%ti_c, %c16] : view<256x24xbf16> -> vector<8xbf16>")
    e("      vector.store %r0, %stg_v[%u, %c0] : vector<16xbf16>, view<64x24xbf16>")
    e("      vector.store %r1, %stg_v[%u, %c16] : vector<8xbf16>, view<64x24xbf16>")
    e("    } else {")
    e("      vector.store %z16, %stg_v[%u, %c0] : vector<16xbf16>, view<64x24xbf16>")
    e("      vector.store %z8, %stg_v[%u, %c16] : vector<8xbf16>, view<64x24xbf16>")
    e("    }")
    e("  }")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  scf.for %k = [%c0 to %c3 step %c1] {")
    e("    %ki = index.cast %k : index to i32")
    e("    %soff = scalar.muli %ki, %i1024 : i32")
    e("    %doff0 = scalar.muli %ki, %i576 : i32")
    e("    %doff = scalar.addi %out_off, %doff0 : i32")
    e("    low.invoke @pack_8blks_bf16_to_bfp8(%stg_buf, %soff, %out_buf, %doff) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%h_lat_slice_in: buffer, %tok_ids_in: buffer, %w1_a_out: buffer) {{")
    e("  %hu, %iu, %ou = buffer.assume.noalias %h_lat_slice_in, %tok_ids_in, %w1_a_out : buffer, buffer, buffer")
    e("  %hg, %ig, %og = buffer.assume.alignment %hu, %iu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %cap4 = index.constant 4 : index")
    e("  %sz8 = index.constant 8 : offset")
    e(f"  %sz_h = index.constant {h_bytes} : offset")
    e(f"  %sz_h2 = index.constant {2 * h_bytes} : offset")
    e(f"  %sz_h4 = index.constant {4 * h_bytes} : offset")
    e(f"  %sz_i = index.constant {ids_bytes} : offset")
    e("  %sz_stg = index.constant 3072 : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_h_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_h4 : buffer")
        e(f"  %mt_hv_{col} = buffer.view %mt_h_{col}[%o] : buffer -> view<4x{h_i32}xi32>")
        e(f"  %mt_hch_{col} = channel.bind<fifo> %mt_hv_{col}, %cap4 : view<4x{h_i32}xi32>, index -> channel<{th}>")
        e(f"  %mt_id_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_i : buffer")
        e(f"  %mt_idv_{col} = buffer.view %mt_id_{col}[%o] : buffer -> view<1x{ids_i32}xi32>")
        e(f"  %mt_idch_{col} = channel.bind<fifo> %mt_idv_{col}, %cap1 : view<1x{ids_i32}xi32>, index -> channel<{ti}>")
        for g in range(2):
            pid = col * 2 + g
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{to}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %hb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_h : buffer")
            e(f"  %idb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_i : buffer")
            e(f"  %stgb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_stg : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            e(f"  %hv_{tid} = buffer.view %hb_{tid}[%o] : buffer -> view<1x{h_i32}xi32>")
            e(f"  %idv_{tid} = buffer.view %idb_{tid}[%o] : buffer -> view<1x{ids_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %hch_{tid} = channel.bind<fifo> %hv_{tid}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
            e(f"  %idch_{tid} = channel.bind<fifo> %idv_{tid}, %cap1 : view<1x{ids_i32}xi32>, index -> channel<{ti}>")
            if is_ev:
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{to}>")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    # 1-shot ids broadcast
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    toks = []
    for col in range(8):
        e(f"    %po_{col} = index.constant 0 : offset")
        e(f"    %pext_{col} = buffer.view %ig[%po_{col}] : buffer -> view<{ids_i32}xi32>")
        e(f"    %pw_{col}, %pd_{col} = channel.reserve %mt_idch_{col} : channel<{ti}> -> (write<{ti}>, view<{ids_i32}xi32>)")
        e(f"    %pt_{col} = kernel.async.copy %pext_{col} to %pd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{ids_i32}xi32> to view<{ids_i32}xi32> -> kernel.async.token")
        toks.append(f"%pt_{col}")
    e(f"    %pgp = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
    e("    kernel.async.wait %pgp {newer_groups = 0} : kernel.async.group")
    for col in range(8):
        e(f"    channel.publish %pw_{col} : write<{ti}>")
    e("  }")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %hoff_{col} = index.constant {col * 4 * h_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg32_h_ing2(%hg, %hoff_{col}, %mt_hch_{col}) : (buffer, offset, channel<{th}>) }}")
        dsts_h = ", ".join(f"%hch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg32_h_dist4(%mt_hch_{col}, {dsts_h}) : (channel<{th}>, channel<{th}>, channel<{th}>, channel<{th}>, channel<{th}>) }}")
        dsts = ", ".join(f"%idch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg32_id_bcast4(%mt_idch_{col}, {dsts}) : (channel<{ti}>, channel<{ti}>, channel<{ti}>, channel<{ti}>, channel<{ti}>) }}")
        for g in range(2):
            pid = col * 2 + g
            ev_tid = col * 4 + g * 2
            e(f"  %ooff_{pid} = index.constant {pid * 2 * n_groups * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg32_fwd(%och_{ev_tid}, %mt_och_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg32_egr(%og, %ooff_{pid}, %mt_och_{pid}) : (buffer, offset, channel<{to}>) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %i_out = scalar.constant {out_pkt_bytes} : i32")
            e("    %i_zero = scalar.constant 0 : i32")
            e(f"    %hr, %hv = channel.acquire %hch_{tid} : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
            e(f"    %ir, %iv = channel.acquire %idch_{tid} : channel<{ti}> -> (read<{ti}>, view<{ids_i32}xi32>)")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            if is_ev:
                e(f"      %ow0, %ov0 = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
                e(f"      func.call @mg32_gather_64(%hb_{tid}, %iv, %g, %stgb_{tid}, %ob_{tid}, %i_zero) : (buffer, view<{ids_i32}xi32>, index, buffer, buffer, i32)")
                e(f"      channel.publish %ow0 : write<{to}>")
                e(f"      %rc, %rcv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      %ow1, %ov1 = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
                e(f"      low.invoke @mg32_copy_out(%ob_{peer_tid}, %ob_{tid}, %i_out) : (buffer, buffer, i32)")
                e(f"      channel.release %rc : read<tile<1xi32>>")
                e(f"      %wd, %wdv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wd : write<tile<1xi32>>")
                e(f"      channel.publish %ow1 : write<{to}>")
            else:
                e(f"      func.call @mg32_gather_64(%hb_{tid}, %iv, %g, %stgb_{tid}, %ob_{tid}, %i_zero) : (buffer, view<{ids_i32}xi32>, index, buffer, buffer, i32)")
                e(f"      %ws, %wsv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %ws : write<tile<1xi32>>")
                e(f"      %rd, %rdv = channel.acquire %sdch_{tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rd : read<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %ir : read<{ti}>")
            e(f"    channel.release %hr : read<{th}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 6: fused 32-core hcwr_dense_a (headline fusion)
# ---------------------------------------------------------------------------

def generate_fused_hcwr_dense_a(seq_len: int = 512, kernel_name: str = "nc16_zcpu_fused_hcwr_dense_a_512") -> str:
    """32-core fused HC-Write + HC-Read + RMSNorm + Dense-A BFP16EBS8 packing.

    Reads the 5-stream BF16 input once (30,720 B/tok) and writes S_new[3,3072]
    BF16 + x_norm BFP16EBS8 (21,888 B/tok). Replaces the separate HC-Write and
    HC-Read+RMSNorm dispatches (-50.0% DRAM bounce for the HC pair).
    """
    assert seq_len % 32 == 0
    n_tok_per_core = seq_len // 32
    half_in_bytes = 5 * 1536 * 2       # 15,360 B
    half_in_i32 = half_in_bytes // 4   # 3,840
    p_i32 = HCWR_PARAMS_BYTES // 4     # 1,552
    out_tok_bytes = 3 * 3072 * 2 + 384 * 9  # 21,888 B
    out_tok_i32 = out_tok_bytes // 4        # 5,472
    tin, tp, tout = f"tile<{half_in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_tok_i32}xi32>"

    L: List[str] = []
    e = L.append
    e(f"// 32-core fused HC-Write + HC-Read + RMSNorm -> BFP16EBS8 Dense-A (L={seq_len})")
    gzf._emit_common_helpers(L, include_bfp8=True, include_rmsnorm=True)
    _emit_memcpy_loop64(L, "hcwr32_copy_out", out_tok_bytes)
    _emit_32core_dist4(L, "hcwr32", half_in_i32, n_tok_per_core * 2)

    # Ingress: 2 halves per token, 2 cores per group, affine stream
    total_col_halves = n_tok_per_core * 8
    e(f"func.def inline @hcwr32_ing(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {total_col_halves} : index")
    e(f"  %st = index.constant {half_in_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{half_in_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{half_in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{half_in_i32}xi32> to view<{half_in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @hcwr32_p_bcast4(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>, %d2: channel<{tp}>, %d3: channel<{tp}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tp}> -> (read<{tp}>, read<{tp}>, read<{tp}>, read<{tp}>)")
    for r in range(4):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    for r in range(4):
        e(f"  channel.copy %r{r} -> %w{r} : read<{tp}>, write<{tp}>")
    e("  func.return")
    e("}")
    e("")

    # Output: per token, S_new[3,3072] BF16 + x_norm BFP16EBS8. We stream S_new per
    # stream/half (3,072 B) and x_norm (3,456 B) via pair-interleaved egress.
    # For simplicity, we use a single output packet per token of 21,888 B and
    # pair-coalesce it (2 * 21,888 = 43,776 B in MemTile, not Core SRAM).
    # Core SRAM: in(2*15,360=30,720) + params(6,208) + mix(6,144) + xnorm(3,456)
    #            + scr(256) + snew_stage(9,216) = 55,999 B > 48 KiB.
    # To stay <= 48 KiB we use cap=1 input (15,360) and stream S_new per half:
    # in(15,360) + params(6,208) + mix(6,144) + xnorm(3,456) + scr(256)
    # + snew_stage(9,216) = 40,640 B <= 48 KiB.
    e(f"func.def inline @hcwr32_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_tok_per_core} : index")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_tok_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_tok_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @hcwr32_egr(%dst: buffer, %base: offset, %src: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_tok_per_core} : index")
    e(f"  %st = index.constant {out_tok_bytes} : offset")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_tok_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_tok_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_tok_i32}xi32> to view<{out_tok_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Half-token compute (same math as 16-core hcwr_bfp8)
    e("func.def noinline @hcwr32_half_step(%in_buf: buffer, %out_buf: buffer, %h_idx: index, %ss_in: vector<64xf32>, %p_buf: buffer) -> (vector<64xf32>) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o3072 = index.constant 3072 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %o9216 = index.constant 9216 : offset")
    e("  %o12288 = index.constant 12288 : offset")
    e("  %s0_in = buffer.view %in_buf[%o0] : buffer -> view<1536xbf16>")
    e("  %s1_in = buffer.view %in_buf[%o3072] : buffer -> view<1536xbf16>")
    e("  %s2_in = buffer.view %in_buf[%o6144] : buffer -> view<1536xbf16>")
    e("  %ua_in = buffer.view %in_buf[%o9216] : buffer -> view<1536xbf16>")
    e("  %ub_in = buffer.view %in_buf[%o12288] : buffer -> view<1536xbf16>")
    e("  %h_off = index.scale %h_idx, %o3072 : index, offset -> offset")
    e("  %s0_o_off = index.add %o0, %h_off : offset")
    e("  %s1_o_off = index.add %o6144, %h_off : offset")
    e("  %s2_o_off = index.add %o12288, %h_off : offset")
    e("  %s0_out = buffer.view %out_buf[%s0_o_off] : buffer -> view<1536xbf16>")
    e("  %s1_out = buffer.view %out_buf[%s1_o_off] : buffer -> view<1536xbf16>")
    e("  %s2_out = buffer.view %out_buf[%s2_o_off] : buffer -> view<1536xbf16>")
    e("  %hdr_v = buffer.view %p_buf[%o6144] : buffer -> view<16xf32>")
    for i in range(10):
        e(f"  %c{i} = index.constant {i} : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c1536 = index.constant 1536 : index")
    e("  %ww0 = view.load %hdr_v[%c0] : view<16xf32> -> f32")
    e("  %ww1 = view.load %hdr_v[%c1] : view<16xf32> -> f32")
    e("  %ww2 = view.load %hdr_v[%c2] : view<16xf32> -> f32")
    e("  %rt0 = view.load %hdr_v[%c3] : view<16xf32> -> f32")
    e("  %rt1 = view.load %hdr_v[%c4] : view<16xf32> -> f32")
    e("  %rt2 = view.load %hdr_v[%c5] : view<16xf32> -> f32")
    e("  %ra0 = view.load %hdr_v[%c6] : view<16xf32> -> f32")
    e("  %ra1 = view.load %hdr_v[%c7] : view<16xf32> -> f32")
    e("  %ra2 = view.load %hdr_v[%c8] : view<16xf32> -> f32")
    e("  %ab = view.load %hdr_v[%c9] : view<16xf32> -> f32")
    for nm, src in [("w0", "ww0"), ("w1", "ww1"), ("w2", "ww2"), ("t0", "rt0"), ("t1", "rt1"), ("t2", "rt2"), ("r0", "ra0"), ("r1", "ra1"), ("r2", "ra2"), ("ab", "ab")]:
        e(f"  %{nm}h, %{nm}l = func.call @split_f32_bf16x64(%{src}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %one_b = vector.splatf 1.0 : vector<64xbf16>")
    e("  %ss_out = scf.for %d = [%c0 to %c1536 step %c64](%acc = %ss_in : vector<64xf32>) -> (vector<64xf32>) {")
    e("    %s0 = vector.load %s0_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %s1 = vector.load %s1_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %s2 = vector.load %s2_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %ua = vector.load %ua_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %ub = vector.load %ub_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %u0 = low.invoke @vmul_bf16x64_f32(%ua, %one_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %u1 = low.invoke @vmac_bf16x64_f32(%u0, %ub, %abh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %ud = low.invoke @vtrunc_f32x64_bf16(%u1) : (vector<64xf32>) -> (vector<64xbf16>)")
    for s in range(3):
        e(f"    %ns{s}_0 = low.invoke @vmul_bf16x64_f32(%s{s}, %t{s}h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s}_1 = low.invoke @vmac_bf16x64_f32(%ns{s}_0, %s{s}, %t{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s}_2 = low.invoke @vmac_bf16x64_f32(%ns{s}_1, %ud, %w{s}h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s}_3 = low.invoke @vmac_bf16x64_f32(%ns{s}_2, %ud, %w{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s} = low.invoke @vtrunc_f32x64_bf16(%ns{s}_3) : (vector<64xf32>) -> (vector<64xbf16>)")
        e(f"    vector.store %ns{s}, %s{s}_out[%d] : vector<64xbf16>, view<1536xbf16>")
    e("    %m0 = low.invoke @vmul_bf16x64_f32(%ns0, %r0h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m1 = low.invoke @vmac_bf16x64_f32(%m0, %ns0, %r0l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m2 = low.invoke @vmac_bf16x64_f32(%m1, %ns1, %r1h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m3 = low.invoke @vmac_bf16x64_f32(%m2, %ns1, %r1l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m4 = low.invoke @vmac_bf16x64_f32(%m3, %ns2, %r2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m5 = low.invoke @vmac_bf16x64_f32(%m4, %ns2, %r2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mb = low.invoke @vtrunc_f32x64_bf16(%m5) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %nacc = low.invoke @vmac_bf16x64_f32(%acc, %mb, %mb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    scf.yield %nacc : vector<64xf32>")
    e("  }")
    e("  func.return %ss_out : vector<64xf32>")
    e("}")
    e("")

    # RMSNorm + pack: recompute mix from S_new, normalize, pack x_norm into out_buf[18432..21888)
    e("func.def noinline @hcwr32_norm_pack_3072(%out_buf: buffer, %p_buf: buffer, %ss_vec: vector<64xf32>, %scr_buf: buffer, %stg_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %o12288 = index.constant 12288 : offset")
    e("  %o18432 = index.constant 18432 : offset")
    e("  %s0_v = buffer.view %out_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %s1_v = buffer.view %out_buf[%o6144] : buffer -> view<3072xbf16>")
    e("  %s2_v = buffer.view %out_buf[%o12288] : buffer -> view<3072xbf16>")
    e("  %nw_v = buffer.view %p_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %hdr_v = buffer.view %p_buf[%o6144] : buffer -> view<16xf32>")
    e("  %stg_v = buffer.view %stg_buf[%o0] : buffer -> view<512xbf16>")
    e("  %tmp_f = buffer.view %scr_buf[%o0] : buffer -> view<64xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c7 = index.constant 7 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c10 = index.constant 10 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c512 = index.constant 512 : index")
    e("  %c3072 = index.constant 3072 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %ss = func.call @vsum64_via_buf(%ss_vec, %z0f, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("  %eps3072 = view.load %hdr_v[%c10] : view<16xf32> -> f32")
    e("  %ss_v = vector.splat %ss : vector<64xf32>")
    e("  %eps_v = vector.splat %eps3072 : vector<64xf32>")
    e("  %var_v = vector.addf %ss_v, %eps_v : vector<64xf32>")
    e("  vector.store %var_v, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %var = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %ir_raw = scalar.rsqrtf<afn> %var : f32")
    e("  %ir_hi, %ir_lo = func.call @split_f32_bf16x64(%ir_raw) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %sq_hi = vector.splatf 55.5 : vector<64xbf16>")
    e("  %sq_lo = vector.splatf -0.07437416 : vector<64xbf16>")
    e("  %inv0 = low.invoke @vmul_bf16x64_f32(%ir_hi, %sq_hi) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %inv1 = low.invoke @vmac_bf16x64_f32(%inv0, %ir_hi, %sq_lo) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %inv2 = low.invoke @vmac_bf16x64_f32(%inv1, %ir_lo, %sq_hi) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %inv2, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %inv_rms = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %ih, %il = func.call @split_f32_bf16x64(%inv_rms) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %ra0 = view.load %hdr_v[%c6] : view<16xf32> -> f32")
    e("  %ra1 = view.load %hdr_v[%c7] : view<16xf32> -> f32")
    e("  %ra2 = view.load %hdr_v[%c8] : view<16xf32> -> f32")
    e("  %r0h, %r0l = func.call @split_f32_bf16x64(%ra0) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %r1h, %r1l = func.call @split_f32_bf16x64(%ra1) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %r2h, %r2l = func.call @split_f32_bf16x64(%ra2) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i18432 = scalar.constant 18432 : i32")
    e("  %i_zero = scalar.constant 0 : i32")
    e("  scf.for %b = [%c0 to %c6 step %c1] {")
    e("    %b512 = index.mul %b, %c512 : index")
    e("    scf.for %l = [%c0 to %c8 step %c1] {")
    e("      %l64 = index.mul %l, %c64 : index")
    e("      %d = index.add %b512, %l64 : index")
    e("      %s0 = vector.load %s0_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("      %s1 = vector.load %s1_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("      %s2 = vector.load %s2_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("      %m0 = low.invoke @vmul_bf16x64_f32(%s0, %r0h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %m1 = low.invoke @vmac_bf16x64_f32(%m0, %s0, %r0l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %m2 = low.invoke @vmac_bf16x64_f32(%m1, %s1, %r1h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %m3 = low.invoke @vmac_bf16x64_f32(%m2, %s1, %r1l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %m4 = low.invoke @vmac_bf16x64_f32(%m3, %s2, %r2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %m5 = low.invoke @vmac_bf16x64_f32(%m4, %s2, %r2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %mb = low.invoke @vtrunc_f32x64_bf16(%m5) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      %nw = vector.load %nw_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("      %sc0 = low.invoke @vmul_bf16x64_f32(%mb, %ih) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %sc1 = low.invoke @vmac_bf16x64_f32(%sc0, %mb, %il) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %sch = low.invoke @vtrunc_f32x64_bf16(%sc1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      %schf = low.invoke @vext_bf16x64_f32(%sch) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("      %screm = vector.subf %sc1, %schf : vector<64xf32>")
    e("      %scl = low.invoke @vtrunc_f32x64_bf16(%screm) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      %y0 = low.invoke @vmul_bf16x64_f32(%sch, %nw) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %y1 = low.invoke @vmac_bf16x64_f32(%y0, %scl, %nw) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %yb = low.invoke @vtrunc_f32x64_bf16(%y1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      vector.store %yb, %stg_v[%l64] : vector<64xbf16>, view<512xbf16>")
    e("    }")
    e("    %bi = index.cast %b : index to i32")
    e("    %doff0 = scalar.muli %bi, %i576 : i32")
    e("    %doff = scalar.addi %i18432, %doff0 : i32")
    e("    low.invoke @pack_8blks_bf16_to_bfp8(%stg_buf, %i_zero, %out_buf, %doff) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Pipeline: 32 cores, 2 groups/col, cap=1 input, output per token 21,888 B
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%in_5stream: buffer, %params_in: buffer, %out_packed: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %in_5stream, %params_in, %out_packed : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %cap4 = index.constant 4 : index")
    e(f"  %sz_in = index.constant {half_in_bytes} : offset")
    e(f"  %sz_in2 = index.constant {2 * half_in_bytes} : offset")
    e(f"  %sz_in4 = index.constant {4 * half_in_bytes} : offset")
    e(f"  %sz_p = index.constant {HCWR_PARAMS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_tok_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_tok_bytes} : offset")
    e("  %sz_stg = index.constant 1024 : offset")
    e("  %sz_mix = index.constant 6144 : offset")
    e("  %sz_scr = index.constant 256 : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in4 : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<4x{half_in_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap4 : view<4x{half_in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for g in range(2):
            pid = col * 2 + g
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<2x{out_tok_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap2 : view<2x{out_tok_i32}xi32>, index -> channel<{tout}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %stgb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_stg : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<1x{half_in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_tok_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap1 : view<1x{half_in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            if is_ev:
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_tok_i32}xi32>, index -> channel<{tout}>")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    # 1-shot params broadcast
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    toks = []
    for col in range(8):
        e(f"    %po_{col} = index.constant 0 : offset")
        e(f"    %pext_{col} = buffer.view %pg[%po_{col}] : buffer -> view<{p_i32}xi32>")
        e(f"    %pw_{col}, %pd_{col} = channel.reserve %mt_pch_{col} : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
        e(f"    %pt_{col} = kernel.async.copy %pext_{col} to %pd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{p_i32}xi32> to view<{p_i32}xi32> -> kernel.async.token")
        toks.append(f"%pt_{col}")
    e(f"    %pgp = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
    e("    kernel.async.wait %pgp {newer_groups = 0} : kernel.async.group")
    for col in range(8):
        e(f"    channel.publish %pw_{col} : write<{tp}>")
    e("  }")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %coff_{col} = index.constant {col * 8 * n_tok_per_core * half_in_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr32_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        dsts_in = ", ".join(f"%inch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr32_dist4(%mt_inch_{col}, {dsts_in}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        dsts = ", ".join(f"%pch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr32_p_bcast4(%mt_pch_{col}, {dsts}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for g in range(2):
            pid = col * 2 + g
            ev_tid = col * 4 + g * 2
            e(f"  %ooff_{pid} = index.constant {pid * 2 * n_tok_per_core * out_tok_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr32_fwd(%och_{ev_tid}, %mt_och_{pid}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr32_egr(%og, %ooff_{pid}, %mt_och_{pid}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %nt = index.constant {n_tok_per_core} : index")
            e(f"    %i_out = scalar.constant {out_tok_bytes} : i32")
            e("    %z64 = vector.splatf 0.0 : vector<64xf32>")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e("    scf.for %t = [%c0 to %nt step %c1] {")
            e(f"      %ir0, %iv0 = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{half_in_i32}xi32>)")
            e(f"      %ss0 = func.call @hcwr32_half_step(%inb_{tid}, %ob_{tid}, %c0, %z64, %pb_{tid}) : (buffer, buffer, index, vector<64xf32>, buffer) -> (vector<64xf32>)")
            e(f"      channel.release %ir0 : read<{tin}>")
            e(f"      %ir1, %iv1 = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{half_in_i32}xi32>)")
            e(f"      %ss1 = func.call @hcwr32_half_step(%inb_{tid}, %ob_{tid}, %c1, %ss0, %pb_{tid}) : (buffer, buffer, index, vector<64xf32>, buffer) -> (vector<64xf32>)")
            e(f"      channel.release %ir1 : read<{tin}>")
            e(f"      func.call @hcwr32_norm_pack_3072(%ob_{tid}, %pb_{tid}, %ss1, %scrb_{tid}, %stgb_{tid}) : (buffer, buffer, vector<64xf32>, buffer, buffer)")
            if is_ev:
                e(f"      %ow0, %ov0 = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_tok_i32}xi32>)")
                e(f"      channel.publish %ow0 : write<{tout}>")
                e(f"      %rc, %rcv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      %ow1, %ov1 = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_tok_i32}xi32>)")
                e(f"      low.invoke @hcwr32_copy_out(%ob_{peer_tid}, %ob_{tid}, %i_out) : (buffer, buffer, i32)")
                e(f"      channel.release %rc : read<tile<1xi32>>")
                e(f"      %wd, %wdv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wd : write<tile<1xi32>>")
                e(f"      channel.publish %ow1 : write<{tout}>")
            else:
                e(f"      %ws, %wsv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %ws : write<tile<1xi32>>")
                e(f"      %rd, %rdv = channel.acquire %sdch_{tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rd : read<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Specs & compilation driver
# ---------------------------------------------------------------------------

def build_fused_specs() -> List[Tuple[str, str, int]]:
    specs: List[Tuple[str, str, int]] = []
    for L in (512, 2048):
        specs.append((f"nc16_zcpu_fused_hcwr_dense_a_{L}", generate_fused_hcwr_dense_a(L, f"nc16_zcpu_fused_hcwr_dense_a_{L}"), 40640))
        specs.append((f"nc16_zcpu_fused_gdp_in_adapt_{L}", generate_fused_gdp_in_adapt(L, f"nc16_zcpu_fused_gdp_in_adapt_{L}"), 25664))
        specs.append((f"nc16_zcpu_fused_dense_c_untile_{L}", generate_fused_dense_c_untile(L, f"nc16_zcpu_fused_dense_c_untile_{L}"), 24576))
        specs.append((f"nc16_zcpu_fused_dsa_qkv_{L}", generate_fused_dsa_qkv(L, f"nc16_zcpu_fused_dsa_qkv_{L}"), 12800))
        specs.append((f"nc16_zcpu_fused_relu2_dense_a_{L}", generate_fused_relu2_dense_a(L, f"nc16_zcpu_fused_relu2_dense_a_{L}"), 12800))
    for M_b in (64, 256):
        specs.append((f"nc16_zcpu_fused_moe_gather_w1a_{M_b}", generate_fused_moe_gather_w1a(M_b, f"nc16_zcpu_fused_moe_gather_w1a_{M_b}"), 32128))
    return specs


def parse_core_l1_bytes(report_path: pathlib.Path) -> int:
    data = json.loads(report_path.read_text())
    plans = data.get("pipeline_plans", [])
    plan0 = plans[0] if isinstance(plans, list) and plans else {}
    workers = plan0.get("workers", {})
    rows = workers.get("rows", []) if isinstance(workers, dict) else []
    return max((int(r.get("local_memory_byte_count", 0) or 0) for r in rows), default=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--filter", type=str, default="")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_fused_specs()
    if args.filter:
        specs = [s for s in specs if args.filter in s[0]]
    for name, src, est_sram in specs:
        assert est_sram <= MAX_CORE_L1_BYTES, f"{name}: est SRAM {est_sram} > {MAX_CORE_L1_BYTES}"
        loom_p = args.out_dir / f"{name}.loom"
        loom_p.write_text(src)
        print(f"[GEN] {loom_p} ({len(src)} B, est_sram={est_sram} B)")
        if args.compile:
            xdna_p = args.out_dir / f"{name}.xdna"
            rep_p = args.out_dir / f"{name}.report.json"
            st = gzf.compile_one(loom_p, xdna_p, rep_p)
            core_l1 = parse_core_l1_bytes(rep_p)
            print(f"[OK] {name}: xdna={st['xdna_bytes']}B code<={st['max_code_bytes']}B core_l1={core_l1}B spills={st['max_spills']} haz={st['max_hazards']}")
            if st["status_code"] != 0 or st["max_hazards"] != 0 or st["max_spills"] != 0 or st["max_code_bytes"] > 16384 or core_l1 > MAX_CORE_L1_BYTES:
                raise RuntimeError(f"Gate failed for {name}: {st} core_l1={core_l1}")


if __name__ == "__main__":
    main()
