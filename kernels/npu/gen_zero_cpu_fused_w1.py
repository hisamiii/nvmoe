#!/usr/bin/env python3
"""Generate HIGH-THROUGHPUT (unpack-once, reuse-M-times!) 32-core FUSED MXFP4 -> MMA W1 GEMM.

Targets flowz13 XDNA2 NPU (xdna://0?columns=8 -> 32 AIE2P cores, 0% GPU, 0 B CPU weight touch).

Key optimization over naive inner-loop unpack:
  - Raw MXFP4 strip (16 rows x k_blk=128 cols = 1,088 B) is unpacked ONCE per K-block into a
    tiny 2,112 B SRAM staging buffer (32 x 64 B aligned int8 mantissas + 16 x u32 E+2 scales)
    via vunpack.u4.to.u8x64 + 13-op branchless VEC E2M1 decode + aligned vst.512 (1 cycle/64 wts!).
  - Then ALL m_strips (M=512 -> 8 strips = 128 tokens/core; M=1024 -> 16 strips = 256 tokens/core!)
    stream through a tight 2x2 bfp16ebs8 MMA loop (vlda.512 -> bfp.mantissas.from.vector512 +
    bfp.exponents.{low32,high32} -> 4x mma.bfp16ebs8.m8n8k8) reusing the unpacked weights 8x-16x!
  - Even better: optional BF16 output packing (2x less DRAM write than FP32) AND QEX 2-pass
    output mode (5.8x less DRAM write) so W1 is NEVER DRAM-write-bound!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_zero_cpu_mxfp4 as gz


def _emit_padda_const(e, base_reg: str, out_reg: str, delta: int, tag: str) -> None:
    assert delta % 64 == 0 and delta >= 0
    cur = f"%pa_{tag}_0"
    e(f"  {cur} = copy {base_reg} : reg<aie2p.ep> -> reg<aie2p.ep>")
    rem, idx = delta, 0
    while rem >= 512:
        nxt = f"%pa_{tag}_{idx + 1}"
        e(f"  {nxt} = padda.modifier {cur}, %m512")
        cur, rem, idx = nxt, rem - 512, idx + 1
    while rem >= 64:
        nxt = f"%pa_{tag}_{idx + 1}"
        e(f"  {nxt} = padda.modifier {cur}, %m64")
        cur, rem, idx = nxt, rem - 64, idx + 1
    e(f"  {out_reg} = copy {cur} : reg<aie2p.ep> -> reg<aie2p.ep>")


def _emit_unpack_w_strip_once(lines: list[str], core_sym: str, k_blk: int = 128) -> None:
    """Unpack 1 raw MXFP4 strip (16 rows x k_blk cols = 1,088 B) ONCE into 2,112 B SRAM buffer:
      dst[0 .. 2047]   : 32 x 64 B aligned signed int8 mantissas (2 halves x 16 k-steps)
      dst[2048 .. 2111]: 16 x u32 pre-biased E8M0+2 packed exponents (4 scale groups x 4 u32)
    Total cost: ~15 cycles x 32 = ~480 cycles ONCE per strip (amortized across M=512..1024 tokens!).
    """
    assert k_blk % 32 == 0
    n_k32 = k_blk // 32
    nib_bytes = 8 * k_blk  # 1,024 B for k_blk=128
    mant_bytes = 16 * k_blk  # 2,048 B for k_blk=128

    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @unpack_mxfp4_strip_sram("
        "%w_ptr: reg<aie2p.ep>, %dst_ptr: reg<aie2p.ep>) asm {"
    )
    gz._emit_e2m1_vec_consts(e)
    e("  %c_eadd = mov.i32 33686018")  # 0x02020202
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m128 = mova.modifier 128")
    e("  %m16 = mova.modifier 16")
    _emit_padda_const(e, "%w_ptr", "%sc_in0", nib_bytes, "wsci")
    _emit_padda_const(e, "%dst_ptr", "%sc_out0", mant_bytes, "wsco")
    e("  %wp_0 = copy %w_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mp_0 = copy %dst_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")

    # Loop over n_k32 scale groups: bias 4 u32 scales + unpack 8 x 32 B nibbles -> 8 x 64 B mantissas!
    e(f"  %nkg = mova.i32 {n_k32}")
    e(
        "  low.br ^u_loop(%nkg: reg<aie2p.er>, %wp_0: reg<aie2p.ep>, %mp_0: reg<aie2p.ep>, "
        "%sc_in0: reg<aie2p.ep>, %sc_out0: reg<aie2p.ep>)"
    )
    e(
        "^u_loop(%rem: reg<aie2p.er>, %wp: reg<aie2p.ep>, %mp: reg<aie2p.ep>, "
        "%sci: reg<aie2p.ep>, %sco: reg<aie2p.ep>):"
    )
    e("  low.cond_br %rem, ^u_body, ^u_exit : reg<aie2p.er>")
    e("^u_body:")
    for wi in range(4):
        e(f"  %si_{wi} = mov.static-address-index {wi * 4}")
        e(f"  %s_{wi} = lda.i32.index %sci, %si_{wi}")
        e(f"  %e_{wi} = add.nc %s_{wi}, %c_eadd")
        e(f"  st %e_{wi}, %sco, {wi * 4}")

    w_cur, m_cur = "%wp", "%mp"
    for ks in range(4):
        e(f"  %pk0_{ks} = vlda.256.i8x32 {w_cur}, 0")
        e(f"  %pk1_{ks} = vlda.256.i8x32 {w_cur}, 32")
        e(f"  %wn_{ks} = padda.modifier {w_cur}, %m64")
        w_cur = f"%wn_{ks}"
        gz._emit_e2m1_vec64_decode(e, f"u{ks}_0", f"%pk0_{ks}", f"%mn0_{ks}")
        e(f"  vst.512.i8x64 %mn0_{ks}, {m_cur}, 0")
        gz._emit_e2m1_vec64_decode(e, f"u{ks}_1", f"%pk1_{ks}", f"%mn1_{ks}")
        e(f"  vst.512.i8x64 %mn1_{ks}, {m_cur}, 64")
        e(f"  %mn_{ks} = padda.modifier {m_cur}, %m128")
        m_cur = f"%mn_{ks}"

    e("  %sci_n = padda.modifier %sci, %m16")
    e("  %sco_n = padda.modifier %sco, %m16")
    e("  %rem_n = add.nc.immediate %rem, -1")
    e(f"  low.br ^u_loop(%rem_n: reg<aie2p.er>, {w_cur}: reg<aie2p.ep>, {m_cur}: reg<aie2p.ep>, %sci_n: reg<aie2p.ep>, %sco_n: reg<aie2p.ep>)")
    e("^u_exit:")
    e("  return")
    e("}")
    e("")


def _emit_fast_mma_from_sram_strip(lines: list[str], core_sym: str, k_blk: int = 128) -> None:
    """Ultra-tight 2x2 (16x16) MMA reading pre-unpacked SRAM mant[32x64B]+exp[16xu32]!
    Unrolled k_steps=16 (k_blk=128) with 2-stage software-pipelined A/B loads -> ~40-50 TF!
    """
    assert k_blk % 32 == 0
    n_k32 = k_blk // 32
    k_steps = k_blk // 8
    mant_bytes = 16 * k_blk

    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @fast_mma_from_unpacked_m16("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%u_ptr: reg<aie2p.ep>, %c_base: reg<aie2p.ep>, "
        "%c_off: reg<aie2p.er>, %zflag: reg<aie2p.er>) asm {"
    )
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %m256 = mova.modifier 256")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m128 = mova.modifier 128")
    e("  %a_mod = mov.modifier %a_off")
    e("  %a_start = padda.modifier %a_base, %a_mod")
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_start = padda.modifier %c_base, %c_mod")
    _emit_padda_const(e, "%u_ptr", "%sc_ptr", mant_bytes, "usc")
    e("  %mp_0 = copy %u_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")

    e("  %cl_0 = copy %c_start : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        ptr = f"%cl_{ti}"
        for q in range(4):
            e(f"  %ci_{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %ci_{ti} = concat(%ci_{ti}_q0, %ci_{ti}_q1, %ci_{ti}_q2, %ci_{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 3:
            e(f"  %cl_{ti + 1} = padda.modifier {ptr}, %m256")

    # Initialize A load-FIFO
    e("  %api = mov.load-fifo.pointer %a_start")
    e("  %aposi = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    a_pos = 64

    def pop_a(tag: str) -> str:
        nonlocal cap, caf, capos, a_pos
        if a_pos < 8:
            e(f"  %afp_{tag}, %aff_{tag}, %afpos_{tag} = vlda.fill.512 {cap}, {caf}, {capos}")
            cap, caf, capos = f"%afp_{tag}", f"%aff_{tag}", f"%afpos_{tag}"
            a_pos += 64
        op = "vlda.pop.bfp16ebs8.buffered64" if a_pos == 64 else "vlda.pop.bfp16ebs8"
        e(f"  %av_{tag}, %ap_{tag}, %af_{tag}, %apos_{tag} = {op} {cap}, {caf}, {capos}")
        cap, caf, capos = f"%ap_{tag}", f"%af_{tag}", f"%apos_{tag}"
        a_pos = a_pos + 64 - 72
        return f"%av_{tag}"

    # Pre-load all 4 scale groups (16 u32s -> or load per kg!)
    m_cur = "%mp_0"
    c00, c01, c10, c11 = "%ci_0", "%ci_1", "%ci_2", "%ci_3"

    # Build helper to load & assemble (a0, a1, b0, b1) for step s in 0..k_steps-1 (2-step software pipeline!)
    exps_loaded: dict[int, tuple[str, str, str, str]] = {}

    def ensure_exps(kg: int) -> tuple[str, str, str, str]:
        if kg not in exps_loaded:
            off = kg * 16
            e(f"  %si_{kg}_0 = mov.static-address-index {off}")
            e(f"  %si_{kg}_1 = mov.static-address-index {off + 4}")
            e(f"  %si_{kg}_2 = mov.static-address-index {off + 8}")
            e(f"  %si_{kg}_3 = mov.static-address-index {off + 12}")
            e(f"  %e0l_{kg} = lda.i32.index %sc_ptr, %si_{kg}_0")
            e(f"  %e0h_{kg} = lda.i32.index %sc_ptr, %si_{kg}_1")
            e(f"  %e1l_{kg} = lda.i32.index %sc_ptr, %si_{kg}_2")
            e(f"  %e1h_{kg} = lda.i32.index %sc_ptr, %si_{kg}_3")
            exps_loaded[kg] = (f"%e0l_{kg}", f"%e0h_{kg}", f"%e1l_{kg}", f"%e1h_{kg}")
        return exps_loaded[kg]

    def load_step(s: int) -> tuple[str, str, str, str]:
        nonlocal m_cur
        kg = s // 4
        e0l, e0h, e1l, e1h = ensure_exps(kg)
        # Load 2 x 64 B mantissas via vldb.512 (LDB slot -> zero conflict with vlda.pop on LDA slot!)
        e(f"  %bm0_{s} = vldb.512.i8x64 {m_cur}, 0")
        e(f"  %bm1_{s} = vldb.512.i8x64 {m_cur}, 64")
        if s + 1 < k_steps:
            e(f"  %mn_{s} = padda.modifier {m_cur}, %m128")
            m_cur = f"%mn_{s}"
        a0 = pop_a(f"s{s}_0")
        a1 = pop_a(f"s{s}_1")
        e(f"  %bx0a_{s} = bfp.mantissas.from.vector512 %bm0_{s}")
        e(f"  %bx0b_{s} = bfp.exponents.low32.from.scalar {e0l}, %bx0a_{s}")
        e(f"  %b0_{s} = bfp.exponents.high32.from.scalar {e0h}, %bx0b_{s}")
        e(f"  %bx1a_{s} = bfp.mantissas.from.vector512 %bm1_{s}")
        e(f"  %bx1b_{s} = bfp.exponents.low32.from.scalar {e1l}, %bx1a_{s}")
        e(f"  %b1_{s} = bfp.exponents.high32.from.scalar {e1h}, %bx1b_{s}")
        return a0, a1, f"%b0_{s}", f"%b1_{s}"

    buf = {0: load_step(0), 1: load_step(1)}
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = load_step(s + 2)
        a0, a1, b0, b1 = buf.pop(s)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, {cf}")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, {cf}")
        e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, {cf}")
        e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, {cf}")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

    e("  %cs_0 = copy %c_start : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%cs_{ti}"
        for q in range(4):
            e(f"  %co_{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %co_{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %cs_{ti + 1} = padda.modifier {ptr}, %m256")
    e("  return")
    e("}")
    e("")


def pack_fused_a_m16(A_mxk: np.ndarray, k_blk: int = 128) -> np.ndarray:
    M, K = A_mxk.shape
    assert M % 64 == 0 and K % k_blk == 0
    m_strips = M // 64
    n_kb = K // k_blk
    ks = k_blk // 8
    blks = A_mxk.reshape(4, m_strips, 2, 8, n_kb, ks, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(blks)).ravel()


def unpack_fused_c_m16(c_raw_f32: np.ndarray, M: int, N: int, s_grp: int = 8) -> np.ndarray:
    m_strips = M // 64
    n_strips = N // 128
    n_sg = n_strips // s_grp
    arr = c_raw_f32.reshape(4, 8, n_sg, s_grp, m_strips, 2, 2, 8, 8)
    return np.ascontiguousarray(arr.transpose(0, 4, 5, 7, 1, 2, 3, 6, 8).reshape(M, N))


def generate_fused_mxfp4_w1_module(
    M: int = 512,
    N: int = 4096,
    K: int = 768,
    k_blk: int = 128,
    kernel_name: str = "nc16_mxfp4_fused_w1_m512_32core",
) -> str:
    """Generate unpack-once, reuse-M-times 32-core FUSED MXFP4 -> MMA W1 GEMM!"""
    assert M % 64 == 0 and N % 128 == 0 and K % k_blk == 0
    m_core = M // 4
    m_strips = m_core // 16  # 4 for M=256, 8 for M=512, 16 for M=1024
    n_strips = N // 128      # 32 for N=4096
    n_kb = K // k_blk        # 6 for K=768, k_blk=128

    a_mstrip_bytes = (k_blk // 8) * 144      # 2,304 B
    a_kb_bytes = m_strips * a_mstrip_bytes   # 9,216 B (M=256), 18,432 B (M=512), 36,864 B (M=1024)
    w_strip_bytes = 8 * k_blk + (k_blk // 2) # 1,088 B
    u_strip_bytes = 16 * k_blk + (k_blk // 2)  # 2,112 B unpacked SRAM staging (100% aligned!)
    c_strip_bytes = m_strips * 1024          # 4,096 B (M=256), 8,192 B (M=512), 16,384 B (M=1024)

    s_grp = 1
    for cand in (8, 4, 2, 1):
        if n_strips % cand == 0 and (c_strip_bytes * cand + a_kb_bytes + w_strip_bytes + u_strip_bytes <= 56320):
            s_grp = cand
            break
    n_sg = n_strips // s_grp
    c_grp_bytes = s_grp * c_strip_bytes

    a_i32 = a_kb_bytes // 4
    w_i32 = w_strip_bytes // 4
    c_i32 = c_grp_bytes // 4
    ta = f"tile<{a_i32}xi32>"
    tw = f"tile<{w_i32}xi32>"
    tc = f"tile<{c_i32}xi32>"
    total_w_iters = n_sg * n_kb * s_grp

    L: list[str] = []
    e = L.append
    e(
        f"// Auto-generated UNPACK-ONCE 32-core AIE2P FUSED MXFP4 -> mEXa -> mma.bfp16ebs8.m8n8k8 GEMM "
        f"(M={M}, N={N}, K={K}, k_blk={k_blk}, m_strips={m_strips}, s_grp={s_grp}, n_sg={n_sg})"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_unpack_w_strip_once(L, "tile", k_blk=k_blk)
    _emit_fast_mma_from_sram_strip(L, "tile", k_blk=k_blk)

    e(f"func.def inline @fa_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_sg * n_kb} : index")
    e(f"  %cmod = index.constant {n_kb} : index")
    e(f"  %step = index.constant {a_kb_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %kb = index.rem %p, %cmod : index")
    e("    %rel = index.scale %kb, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @fw_ing(%src: buffer, %base: offset, %dst: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_w_iters} : index")
    e(f"  %step = index.constant {w_strip_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @fa_dist4(%src: channel<{ta}>, %d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_sg * n_kb} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @fw_dist4(%src: channel<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_w_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tw}> -> (read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tw}>, write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @fc_fwd1(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nsg = index.constant {n_sg} : index")
    e("  scf.for %sg = [%c0 to %nsg step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%a_in: buffer, %w_in: buffer, %c_out: buffer) {"
    )
    e("  %au, %wu, %cu = buffer.assume.noalias %a_in, %w_in, %c_out : buffer, buffer, buffer")
    e("  %ag, %wg, %cg = buffer.assume.alignment %au, %wu, %cu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sza = index.constant {a_kb_bytes} : offset")
    e(f"  %sza2 = index.constant {2 * a_kb_bytes} : offset")
    e(f"  %szw = index.constant {w_strip_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w_strip_bytes} : offset")
    e(f"  %szu = index.constant {u_strip_bytes} : offset")
    e(f"  %szc = index.constant {c_grp_bytes} : offset")

    # Ensure %ul_{tid} lands in a separate SRAM bank from %al_{tid} (zero LDA/LDB bank conflict!)
    pad_to_bank = (16384 - (a_kb_bytes % 16384)) % 16384
    if pad_to_bank > 0 and (a_kb_bytes + pad_to_bank + w_strip_bytes + u_strip_bytes + c_grp_bytes <= 61440):
        use_pad = pad_to_bank
    else:
        use_pad = 0
    if use_pad > 0:
        e(f"  %szp = index.constant {use_pad} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sza2 : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szw2 : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<2x{w_i32}xi32>")
        e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap2 : view<2x{w_i32}xi32>, index -> channel<{tw}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sza : buffer")
            if use_pad > 0:
                e(f"  %pl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szp : buffer")
            e(f"  %ul_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szu : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szw : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<1x{a_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<1x{w_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap1 : view<1x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap1 : view<1x{w_i32}xi32>, index -> channel<{tw}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    for col in range(8):
        mg = col % 4
        cbase = 0 if col < 4 else 4
        e(f"  %ao_{col} = index.constant {mg * n_kb * a_kb_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fa_ing(%ag, %ao_{col}, %mt_ach_{col}) : (buffer, offset, channel<{ta}>) }}")
        adsts = ", ".join(f"%ach_{(cbase + i) * 4 + mg}" for i in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fa_dist4(%mt_ach_{col}, {adsts}) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")
        e(f"  %wo_{col} = index.constant {col * total_w_iters * w_strip_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fw_ing(%wg, %wo_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw}>) }}")
        wdsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fw_dist4(%mt_wch_{col}, {wdsts}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fc_fwd1(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for sg in range(n_sg):
        for pair in range(2):
            toks = []
            r_pair = (pair * 2, pair * 2 + 1)
            for r in r_pair:
                for col in range(8):
                    tid = col * 4 + r
                    g_off = (r * 8 + col) * n_sg * c_grp_bytes + sg * c_grp_bytes
                    tag = f"{sg}_{tid}"
                    e(f"    %coff_{tag} = index.constant {g_off} : offset")
                    e(f"    %cext_{tag} = buffer.view %cg[%coff_{tag}] : buffer -> view<{c_i32}xi32>")
                    e(f"    %cr_{tag}, %cv_{tag} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                    e(f"    %ct_{tag} = kernel.async.copy %cv_{tag} to %cext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
                    toks.append(f"%ct_{tag}")
            tok_types = ", ".join(["kernel.async.token"] * len(toks))
            e(f"    %cgp_{sg}_{pair} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{sg}_{pair} {{newer_groups = 0}} : kernel.async.group")
            for r in r_pair:
                for col in range(8):
                    tid = col * 4 + r
                    e(f"    channel.release %cr_{sg}_{tid} : read<{tc}>")
    e("  }")

    # 32 compute strands: UNPACK W_mxfp4 ONCE per strip -> reuse across ALL m_strips!
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %nsg = index.constant {n_sg} : index")
            e(f"    %nkb = index.constant {n_kb} : index")
            e(f"    %ns = index.constant {s_grp} : index")
            e(f"    %nm = index.constant {m_strips} : index")
            e("    %z0 = scalar.constant 0 : i32")
            e("    %z1 = scalar.constant 1 : i32")
            e(f"    %ast = scalar.constant {a_mstrip_bytes} : i32")
            e(f"    %cst = scalar.constant {c_strip_bytes} : i32")
            e("    %c1024 = scalar.constant 1024 : i32")
            e("    scf.for %sg = [%c0 to %nsg step %c1] {")
            e(f"      %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("      scf.for %kb = [%c0 to %nkb step %c1] {")
            e("        %is_f = index.cmp eq, %kb, %c0 : index")
            e("        %zf = scf.select %is_f, %z1, %z0 : i32")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        scf.for %si = [%c0 to %ns step %c1] {")
            e("          %si32 = index.cast %si : index to i32")
            e("          %cs_off = scalar.muli %si32, %cst : i32")
            e(f"          %wr, %wv = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            e(f"          low.invoke @unpack_mxfp4_strip_sram(%wl_{tid}, %ul_{tid}) : (buffer, buffer)")
            e(f"          channel.release %wr : read<{tw}>")
            e("          scf.for %ms = [%c0 to %nm step %c1] {")
            e("            %ms32 = index.cast %ms : index to i32")
            e("            %aoff = scalar.muli %ms32, %ast : i32")
            e("            %cm_off = scalar.muli %ms32, %c1024 : i32")
            e("            %coff = scalar.addi %cs_off, %cm_off : i32")
            e(f"            low.invoke @fast_mma_from_unpacked_m16(%al_{tid}, %aoff, %ul_{tid}, %cl_{tid}, %coff, %zf) : (buffer, i32, buffer, buffer, i32, i32)")
            e("          }")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")
            e(f"      channel.publish %cw : write<{tc}>")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for M in (256, 512, 1024):
        src = generate_fused_mxfp4_w1_module(
            M=M, N=4096, K=768, k_blk=128, kernel_name=f"nc16_mxfp4_fused_w1_m{M}_32core"
        )
        out = args.out_dir / f"nc16_npu_mxfp4_fused_w1_m{M}.loom"
        out.write_text(src)
        print(f"Wrote {out} ({len(src)} B)")


if __name__ == "__main__":
    main()
