#!/usr/bin/env python3
"""Strike 6 Megakernel C: Fused Dense W1 (N=768, K=3072) + ReLU^2 + BFP16EBS8 Epilogue Pack.

Fuses `ReLU^2(C) = max(0, C)^2` + hardware `vst.push.bfp16ebs8.from.fp32` directly into the
final K-step (`k == n_k - 1`) of Strike 5's high-utilization `N=768, m_blk=3, k_blk=384`
A-Share Dense GEMM (`0` spills, `0` hazards!):
  - Cuts W1 output DRAM by **-43.75%** (`288 B` BFP16EBS8 vs `512 B` BF16 per 16x16 tile:
    `-33.03 MB` per `M=49152` dispatch, `-12.92 GB` across all 32 MLP/MoE W1 layers @ B=32768!).
  - Eliminates 100% of standalone `ReLU^2` activation launches between W1 and W2!
  - Shrinks Core `C` egress buffer from `9,216 B` to `5,184 B` (and MemTile egress by 43.75%).
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_4k_dense_sparse as gds
import gen_4k_hcwr_mega as gmega


def _emit_dense_w1_relu2_bfp8_uk(
    lines: list[str],
    core_sym: str,
    fn_name: str,
    k_steps: int,
    m_blk: int,
    strip_bytes: int,
    c_m_row_stride: int,
    o_m_row_stride: int,
) -> None:
    """Final K-step accumulate + ReLU^2 + direct hardware BFP16EBS8 store (0 spills!)."""
    assert k_steps % 4 == 0 and k_steps >= 4
    cont_a_fifo = (strip_bytes % 64 == 0)
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_base: reg<aie2p.ep>, %a_slot_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_slot_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>, "
        "%o_base: reg<aie2p.ep>, %o_st_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_slot_off")
    e("  %ap_cur0 = padda.modifier %a_base, %am")
    e("  %bm = mov.modifier %b_slot_off")
    e("  %b_ptr = padda.modifier %b_base, %bm")
    e("  %cm = mov.modifier %c_st_off")
    e("  %cp_0 = padda.modifier %c_base, %cm")
    e("  %om = mov.modifier %o_st_off")
    e("  %op_0 = padda.modifier %o_base, %om")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl60 = mova.i32 60")
    e("  %rz0 = mova.i32 0")
    e("  %vz0 = vbcst.32 %rz0")
    if not cont_a_fifo:
        e(f"  %r_sb = mov.i32 {strip_bytes}")
        e("  %m_sb = mov.modifier %r_sb")
    e(f"  %rc_m = mov.i32 {c_m_row_stride}")
    e("  %mc_m = mov.modifier %rc_m")
    e(f"  %ro_m = mov.i32 {o_m_row_stride}")
    e("  %mo_m = mov.modifier %ro_m")

    cap = caf = capos = ""
    if cont_a_fifo:
        e("  %ap_i = mov.load-fifo.pointer %ap_cur0")
        e("  %apos_i = mova.fifo.position 0")
        e("  %ap_g, %af_g, %apos_g = vlda.fill.512.empty %ap_i, %apos_i")
        cap, caf, capos = "%ap_g", "%af_g", "%apos_g"

    for m in range(m_blk):
        if not cont_a_fifo:
            e(f"  %a_u{m} = copy %ap_cur{m} : reg<aie2p.ep> -> reg<aie2p.ep>")
            e(f"  %ap_i{m} = mov.load-fifo.pointer %a_u{m}")
            e(f"  %apos_i{m} = mova.fifo.position 0")
            e(f"  %ap_{m}_0, %af_{m}_0, %apos_{m}_0 = vlda.fill.512.empty %ap_i{m}, %apos_i{m}")
            cap, caf, capos = f"%ap_{m}_0", f"%af_{m}_0", f"%apos_{m}_0"
        e(f"  %b_u{m} = copy %b_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %bp_i{m} = mov.load-fifo.pointer %b_u{m}")
        e(f"  %bpos_i{m} = mova.fifo.position 0")
        e(f"  %bp_{m}_0, %bf_{m}_0, %bpos_{m}_0 = vldb.fill.512.empty %bp_i{m}, %bpos_i{m}")
        for ti in range(4):
            o0 = ti * 128
            e(f"  %cb_{m}_{ti}_lo = vlda.512.bf16x32 %cp_{m}, {o0}")
            e(f"  %cb_{m}_{ti}_hi = vldb.512.bf16x32 %cp_{m}, {o0 + 64}")
            e(f"  %cf_{m}_{ti}_lo = vconv.fp32.bf16 %cb_{m}_{ti}_lo")
            e(f"  %cf_{m}_{ti}_hi = vconv.fp32.bf16 %cb_{m}_{ti}_hi")
            e(f"  %c_{m}_{ti}_init = concat(%cf_{m}_{ti}_lo, %cf_{m}_{ti}_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")

        cbp, cbf, cbpos = f"%bp_{m}_0", f"%bf_{m}_0", f"%bpos_{m}_0"

        def pop_s(s: int):
            nonlocal cap, caf, capos, cbp, cbf, cbpos
            t = f"{m}_{s}"
            aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
            bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
            e(f"  %a0_{t}, %ap0_{t}, %af0_{t}, %apos0_{t} = {aop0} {cap}, {caf}, {capos}")
            e(f"  %b0_{t}, %bp0_{t}, %bf0_{t}, %bpos0_{t} = {bop0} {cbp}, {cbf}, {cbpos}")
            e(f"  %a1_{t}, %ap1_{t}, %af1_{t}, %apos1_{t} = vlda.pop.bfp16ebs8 %ap0_{t}, %af0_{t}, %apos0_{t}")
            e(f"  %b1_{t}, %bp1_{t}, %bf1_{t}, %bpos1_{t} = vldb.pop.bfp16ebs8 %bp0_{t}, %bf0_{t}, %bpos0_{t}")
            cap, caf, capos = f"%ap1_{t}", f"%af1_{t}", f"%apos1_{t}"
            cbp, cbf, cbpos = f"%bp1_{t}", f"%bf1_{t}", f"%bpos1_{t}"
            if s % 4 == 3:
                if s + 1 < k_steps or (cont_a_fifo and m + 1 < m_blk):
                    e(f"  %afp_{t}, %aff_{t}, %afpos_{t} = vlda.fill.512 {cap}, {caf}, {capos}")
                    cap, caf, capos = f"%afp_{t}", f"%aff_{t}", f"%afpos_{t}"
                if s + 1 < k_steps:
                    e(f"  %bfp_{t}, %bff_{t}, %bfpos_{t} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
                    cbp, cbf, cbpos = f"%bfp_{t}", f"%bff_{t}", f"%bfpos_{t}"
            return f"%a0_{t}", f"%a1_{t}", f"%b0_{t}", f"%b1_{t}"

        buf = {0: pop_s(0), 1: pop_s(1)}
        c00, c01, c10, c11 = f"%c_{m}_0_init", f"%c_{m}_1_init", f"%c_{m}_2_init", f"%c_{m}_3_init"
        for s in range(k_steps):
            if s + 2 < k_steps:
                buf[s + 2] = pop_s(s + 2)
            a0, a1, b0, b1 = buf.pop(s)
            e(f"  %c00_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, %ctrl")
            e(f"  %c01_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, %ctrl")
            e(f"  %c10_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, %ctrl")
            e(f"  %c11_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, %ctrl")
            c00, c01, c10, c11 = f"%c00_{m}_{s}", f"%c01_{m}_{s}", f"%c10_{m}_{s}", f"%c11_{m}_{s}"

        # Fused ReLU^2 + direct BFP16EBS8 pack (4 blocks x 72 B = 288 B -> 320 B 64B-aligned slot!)
        e(f"  %pst_{m}_init = mov.store-fifo.pointer %op_{m}")
        e(f"  %ppos_{m}_init = mova.fifo.store.position 0")
        fp, pp, posp = None, f"%pst_{m}_init", f"%ppos_{m}_init"
        for ti, cv in enumerate([c00, c01, c10, c11]):
            e(f"  %co_{m}_{ti}_lo = slice {cv}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %co_{m}_{ti}_hi = slice {cv}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bo_{m}_{ti}_lo = vconv.bf16.fp32 %co_{m}_{ti}_lo")
            e(f"  %bo_{m}_{ti}_hi = vconv.bf16.fp32 %co_{m}_{ti}_hi")
            e(f"  %rl_{m}_{ti}_lo, %lt_{m}_{ti}_lo = vmax_lt.s16x32 %bo_{m}_{ti}_lo, %vz0")
            e(f"  %rl_{m}_{ti}_hi, %lt_{m}_{ti}_hi = vmax_lt.s16x32 %bo_{m}_{ti}_hi, %vz0")
            e(f"  %rl_{m}_{ti} = concat(%rl_{m}_{ti}_lo, %rl_{m}_{ti}_hi) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %sq_{m}_{ti} = mmul.bf16bf16.m8n8k1 %rl_{m}_{ti}, %rl_{m}_{ti}, %ctrl60")
            if ti == 0:
                e(f"  %pf_{m}_{ti}, %pp_{m}_{ti}, %ppos_{m}_{ti} = vst.push.bfp16ebs8.from.fp32.empty %sq_{m}_{ti}, {pp}, {posp}")
            else:
                e(f"  %pf_{m}_{ti}, %pp_{m}_{ti}, %ppos_{m}_{ti} = vst.push.bfp16ebs8.from.fp32 {fp}, %sq_{m}_{ti}, {pp}, {posp}")
            fp, pp, posp = f"%pf_{m}_{ti}", f"%pp_{m}_{ti}", f"%ppos_{m}_{ti}"
        e(f"  %ff_{m}, %ppf_{m}, %pposf_{m} = vst.flush.512 {fp}, {pp}, {posp}")

        if m + 1 < m_blk:
            if not cont_a_fifo:
                e(f"  %ap_cur{m+1} = padda.modifier %ap_cur{m}, %m_sb")
            e(f"  %cp_{m+1} = padda.modifier %cp_{m}, %mc_m")
            e(f"  %op_{m+1} = padda.modifier %op_{m}, %mo_m")
    e("  return")
    e("}")
    e("")


def unpack_w1_relu2_bfp8_c(raw_u8: np.ndarray, M: int, N: int = 1024, m_blk: int = 2) -> np.ndarray:
    """Unpack 16-S2MM coalesced pair BFP16EBS8 ReLU^2 output -> [M, N] f32.

    In-place safe layout: [8_col, 2_pair, n_mo, 2_eo, half_strips, 2_mhalf, m_blk, 320 B].
    Each 16x16 tile is stored in a 320 B (5 x 64 B) slot where [0..288) holds 4x8x9 BFP16EBS8.
    """
    M_tile = 4 * m_blk * 16
    n_mo = M // M_tile
    n_strips = N // 128
    half_strips = n_strips // 2
    arr = raw_u8.reshape(8, 2, n_mo, 2, half_strips, 2, m_blk, 320)
    b4 = arr[..., :288].reshape(8, 2, n_mo, 2, half_strips, 2, m_blk, 2, 2, 8, 9)
    dq = gmega._dequant_bfp8(b4).reshape(8, 2, n_mo, 2, half_strips, 2, m_blk, 2, 2, 8, 8)
    return np.ascontiguousarray(dq.transpose(2, 1, 5, 6, 7, 9, 0, 3, 4, 8, 10).reshape(M, N))


def generate_4k_w1_relu2_bfp8_mega(
    M: int = 49152,
    N: int = 1024,
    K: int = 3072,
    m_blk: int = 2,
    k_blk: int = 512,
    kernel_name: str = "nc16_4k_w1_relu2_mega_m49152_n1024_k3072",
) -> str:
    """Strike 6 Megakernel C v3: Exact Strike-4 k_blk=512 N=1024 A-Share + In-Place Fused ReLU^2 + BFP16EBS8 Egress."""
    assert N in (768, 1024) and K % k_blk == 0
    M_tile = 4 * m_blk * 16  # 128 (m_blk=2)
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // k_blk         # 6 (k_blk=512!)
    k_steps = k_blk // 8     # 64
    n_strips = N // 128      # 8 (N=1024)
    half_strips = n_strips // 2  # 4
    a_strip = k_steps * 144      # 9,216 B
    a_pkt = m_blk * a_strip      # 18,432 B
    b_pkt = k_steps * 144        # 9,216 B
    c_mhalf_stride = m_blk * 512         # 1,024 B (2 m_blk x 512 B)
    c_gi_stride = 2 * c_mhalf_stride     # 2,048 B per gi
    c_core = half_strips * c_gi_stride   # 8,192 B (also holds in-place 5,120 B O!)
    o_tile_stride = 320
    o_mhalf_stride = m_blk * o_tile_stride  # 640 B
    o_gi_stride = 2 * o_mhalf_stride        # 1,280 B
    o_core = half_strips * o_gi_stride      # 5,120 B (-37.5% vs 8,192 B!)
    a_i32, b_i32, o_i32 = a_pkt // 4, b_pkt // 4, o_core // 4
    ta, tb, to = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{o_i32}xi32>"

    total_a_iters = n_mo * n_k
    total_b_recs = n_k * half_strips  # 24 <= 48!
    assert total_b_recs <= 48
    mt_b_bytes = total_b_recs * b_pkt # 221,184 B per half -> 442,368 B total!
    mt_o_cap = 2 if (2 * n_mo <= 512) else 4
    assert 2 * n_mo <= mt_o_cap * 256
    mt_tot = 2 * mt_b_bytes + 2 * a_pkt + 2 * mt_o_cap * o_core
    assert mt_tot <= 524288, f"W1 Mega MemTile overflow: {mt_tot}"
    # In-place O inside cl_{tid}: ev Core SRAM = 2*18432 + 2*9216 + 8192 = 63,488 B <= 64,768 B (IDENTICAL to Strike 4!)
    a_core_cap = 2
    assert 2 * a_pkt + 2 * b_pkt + c_core <= 64768

    L: list[str] = []
    e = L.append
    e(f"// Strike 6 Megakernel C v3: k_blk={k_blk} m_blk={m_blk} N={N} In-Place ReLU^2+BFP8 (M={M}, O={o_core}B vs {c_core}B, MT={mt_tot}B)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    gds._emit_unrolled_dense_uk(L, "tile", "uk_mmul", k_steps, m_blk, a_strip, 512, is_mmul=True)
    gds._emit_unrolled_dense_uk(L, "tile", "uk_acc", k_steps, m_blk, a_strip, 512, is_mmul=False)
    _emit_dense_w1_relu2_bfp8_uk(L, "tile", "uk_last_relu2", k_steps, m_blk, a_strip, 512, o_tile_stride)

    # Copy helper for o_core (5,760 B = 22*256 + 2*64)
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @copy_o_pair(%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {")
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m256 = mova.modifier 256")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mova.i32 {o_core // 256}")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(4):
        op = "vlda.512.bf16x32" if (i & 1) == 0 else "vldb.512.bf16x32"
        e(f"  %v{i} = {op} %sp, {i * 64}")
    for i in range(4):
        e(f"  vst.512.bf16x32 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    for i in range((o_core % 256) // 64):
        op = "vlda.512.bf16x32" if (i & 1) == 0 else "vldb.512.bf16x32"
        e(f"  %tv{i} = {op} %spn, {i * 64}")
    for i in range((o_core % 256) // 64):
        e(f"  vst.512.bf16x32 %tv{i}, %dpn, {i * 64}")
    e("  return")
    e("}")
    e("")

    e(f"func.def inline @w1_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {a_pkt} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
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

    dst8 = ", ".join(f"%d{i}: channel<{ta}>" for i in range(8))
    e(f"func.def inline @w1_a_dist8(%src: channel<{ta}>, {dst8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    fo = ", ".join(f"%r{i}" for i in range(8))
    ft = ", ".join([f"read<{ta}>"] * 8)
    e(f"    {fo} = channel.fanout %r : read<{ta}> -> ({ft})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @w1_b_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_b_recs} : index")
    e(f"  %step = index.constant {b_pkt} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @w1_b_ing_seq(%s0: buffer, %b0: offset, %d0: channel<{tb}>, %s1: buffer, %b1: offset, %d1: channel<{tb}>) {{")
    e(f"  func.call @w1_b_ing(%s0, %b0, %d0) : (buffer, offset, channel<{tb}>)")
    e(f"  func.call @w1_b_ing(%s1, %b1, %d1) : (buffer, offset, channel<{tb}>)")
    e("  func.return")
    e("}")

    e(f"func.def inline @w1_b_bcast2_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @w1_b_replay_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_mo} : index")
    for ri in range(total_b_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(total_b_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(total_b_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(total_b_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(total_b_recs):
        e(f"    %nx_{ri} = func.call @w1_b_bcast2_keep(%h_{ri}, %d0, %d1) : (read<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    e(f"    scf.yield {', '.join(f'%nx_{ri}' for ri in range(total_b_recs))} : {ret_types}")
    e("  }")
    for ri in range(total_b_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @w1_o_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @w1_o_egr(%src: channel<{to}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e(f"  %step = index.constant {o_core} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{o_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{o_i32}xi32> to view<{o_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%a_in: buffer, %bev_in: buffer, %bod_in: buffer, %o_out: buffer) {"
    )
    e("  %au, %beu, %bou, %ou = buffer.assume.noalias %a_in, %bev_in, %bod_in, %o_out : buffer, buffer, buffer, buffer")
    e("  %ag, %beg, %bog, %og = buffer.assume.alignment %au, %beu, %bou, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtb = index.constant {total_b_recs} : index")
    e(f"  %cap_mto = index.constant {mt_o_cap} : index")
    e(f"  %sz_a2 = index.constant {2 * a_pkt} : offset")
    e(f"  %sz_mtb = index.constant {mt_b_bytes} : offset")
    e(f"  %sz_b2 = index.constant {2 * b_pkt} : offset")
    e(f"  %sz_c = index.constant {c_core} : offset")
    e(f"  %sz_o1 = index.constant {o_core} : offset")
    e(f"  %sz_o2 = index.constant {2 * o_core} : offset")
    e(f"  %sz_mto = index.constant {mt_o_cap * o_core} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if 2 <= col <= 5:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_a2 : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
        for eo in (0, 1):
            e(f"  %mt_b_{col}_{eo} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtb : buffer")
            e(f"  %mt_bv_{col}_{eo} = buffer.view %mt_b_{col}_{eo}[%o] : buffer -> view<{total_b_recs}x{b_i32}xi32>")
            e(f"  %mt_bch_{col}_{eo} = channel.bind<fifo> %mt_bv_{col}_{eo}, %cap_mtb : view<{total_b_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mto : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<{mt_o_cap}x{o_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap_mto : view<{mt_o_cap}x{o_i32}xi32>, index -> channel<{to}>")

        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_a2 : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_c : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
            if is_ev:
                e(f"  %ov_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{o_i32}xi32>, index -> channel<{to}>")
            for sn in ("ar", "ad", "or", "od"):
                e(f"  %{sn}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
                e(f"  %{sn}v_{tid} = buffer.view %{sn}_{tid}[%o] : buffer -> view<2x1xi32>")
                e(f"  %{sn}ch_{tid} = channel.bind<fifo> %{sn}v_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    # Insert %sz_a1_core right after %sz_a2
    idx_sza2 = next(i for i, ln in enumerate(L) if "%sz_a2 =" in ln)
    L.insert(idx_sza2 + 1, f"  %sz_a1_core = index.constant {a_pkt} : offset")

    a_row_stride = total_a_iters * a_pkt
    for r in range(4):
        ing_c = 2 + r
        e(f"  %aoff_{r} = index.constant {r * a_row_stride} : offset")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @w1_a_ing(%ag, %aoff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        dsts = ", ".join(f"%ach_{c * 4 + r}" for c in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @w1_a_dist8(%mt_ach_{ing_c}, {dsts}) : (channel<{ta}>, {', '.join([f'channel<{ta}>']*8)}) }}")

    b_col_bytes = total_b_recs * b_pkt
    pair_out_bytes = 2 * n_mo * o_core
    for col in range(8):
        e(f"  %boff_{col} = index.constant {col * b_col_bytes} : offset")
        if col in (0, 1, 6, 7):
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_b_ing(%beg, %boff_{col}, %mt_bch_{col}_0) : (buffer, offset, channel<{tb}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_b_ing(%bog, %boff_{col}, %mt_bch_{col}_1) : (buffer, offset, channel<{tb}>) }}")
        else:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_b_ing_seq(%beg, %boff_{col}, %mt_bch_{col}_0, %bog, %boff_{col}, %mt_bch_{col}_1) : (buffer, offset, channel<{tb}>, buffer, offset, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_b_replay_dist2(%mt_bch_{col}_0, %bch_{col*4+0}, %bch_{col*4+2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_b_replay_dist2(%mt_bch_{col}_1, %bch_{col*4+1}, %bch_{col*4+3}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_o_fwd(%och_{ev_tid}, %mt_och_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_o_egr(%mt_och_{pid}, %og, %poff_{pid}) : (channel<{to}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nk_last = index.constant {n_k - 1} : index")
            e(f"    %nhs = index.constant {half_strips} : index")
            e(f"    %i_apkt = scalar.constant {a_pkt} : i32")
            e(f"    %i_bpkt = scalar.constant {b_pkt} : i32")
            e("    %i_0 = scalar.constant 0 : i32")
            e("    %i_1 = scalar.constant 1 : i32")
            # Bank-disjoint A-Share + peeled ki==0 and ki==n_k-1 + unrolled hs + IN-PLACE O in cl_{tid}!
            def _emit_ki_w1(ind: str, tag: str, ac_in: str, bc_in: str, kind: str) -> tuple[str, str]:
                e(f"{ind}%ar_{tag}, %av_{tag} = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
                e(f"{ind}%aoff_{tag} = scalar.muli {ac_in}, %i_apkt : i32")
                e(f"{ind}%ac_nx_{tag} = scalar.xori {ac_in}, %i_1 : i32")
                e(f"{ind}%war_{tag}, %warv_{tag} = channel.reserve %arch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e(f"{ind}channel.publish %war_{tag} : write<tile<1xi32>>")
                e(f"{ind}%rpa_{tag}, %rpav_{tag} = channel.acquire %arch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                bc_cur = bc_in
                for gi in range(half_strips):
                    gt = f"{tag}_g{gi}"
                    e(f"{ind}%br_{gt}, %bv_{gt} = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                    if half_strips % 2 == 0:
                        e(f"{ind}%boff_{gt} = scalar.constant {(gi % 2) * b_pkt} : i32")
                        bc_nxt = bc_cur
                    else:
                        e(f"{ind}%boff_{gt} = scalar.muli {bc_cur}, %i_bpkt : i32")
                        bc_nxt = f"%bc_{gt}"
                        e(f"{ind}{bc_nxt} = scalar.xori {bc_cur}, %i_1 : i32")
                    e(f"{ind}%c_m0_{gt} = scalar.constant {gi * c_gi_stride} : i32")
                    e(f"{ind}%c_m1_{gt} = scalar.constant {gi * c_gi_stride + c_mhalf_stride} : i32")
                    if kind == "last":
                        # In-place safe: m0 MUST precede m1 so O[gi] never overwrites unread C[gi]!
                        e(f"{ind}%o_m0_{gt} = scalar.constant {gi * o_gi_stride} : i32")
                        e(f"{ind}%o_m1_{gt} = scalar.constant {gi * o_gi_stride + o_mhalf_stride} : i32")
                        a_m0 = f"%al_{tid}" if is_ev else f"%al_{peer}"
                        a_m1 = f"%al_{peer}" if is_ev else f"%al_{tid}"
                        e(f"{ind}low.invoke @uk_last_relu2({a_m0}, %aoff_{tag}, %bl_{tid}, %boff_{gt}, %cl_{tid}, %c_m0_{gt}, %cl_{tid}, %o_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32, buffer, i32)")
                        e(f"{ind}low.invoke @uk_last_relu2({a_m1}, %aoff_{tag}, %bl_{tid}, %boff_{gt}, %cl_{tid}, %c_m1_{gt}, %cl_{tid}, %o_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32, buffer, i32)")
                    else:
                        uk = "@uk_mmul" if kind == "first" else "@uk_acc"
                        if is_ev:
                            e(f"{ind}low.invoke {uk}(%al_{tid}, %aoff_{tag}, %bl_{tid}, %boff_{gt}, %cl_{tid}, %c_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                            e(f"{ind}low.invoke {uk}(%al_{peer}, %aoff_{tag}, %bl_{tid}, %boff_{gt}, %cl_{tid}, %c_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                        else:
                            e(f"{ind}low.invoke {uk}(%al_{tid}, %aoff_{tag}, %bl_{tid}, %boff_{gt}, %cl_{tid}, %c_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                            e(f"{ind}low.invoke {uk}(%al_{peer}, %aoff_{tag}, %bl_{tid}, %boff_{gt}, %cl_{tid}, %c_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                    e(f"{ind}channel.release %br_{gt} : read<{tb}>")
                    bc_cur = bc_nxt
                e(f"{ind}channel.release %rpa_{tag} : read<tile<1xi32>>")
                e(f"{ind}%wad_{tag}, %wadv_{tag} = channel.reserve %adch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e(f"{ind}channel.publish %wad_{tag} : write<tile<1xi32>>")
                e(f"{ind}%rad_{tag}, %radv_{tag} = channel.acquire %adch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"{ind}channel.release %rad_{tag} : read<tile<1xi32>>")
                e(f"{ind}channel.release %ar_{tag} : read<{ta}>")
                return f"%ac_nx_{tag}", bc_cur

            e("    %a_fin, %b_fin = scf.for %mo = [%c0 to %nmo step %c1](%ac_mo = %i_0 : i32, %bc_mo = %i_0 : i32) -> (i32, i32) {")
            if is_ev:
                e(f"      %ow0, %ov0 = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
            ac1, bc1 = _emit_ki_w1("      ", "k0", "%ac_mo", "%bc_mo", "first")
            e(f"      %ac_mid, %bc_mid = scf.for %ki = [%c1 to %nk_last step %c1](%ac_k = {ac1} : i32, %bc_k = {bc1} : i32) -> (i32, i32) {{")
            ac_m, bc_m = _emit_ki_w1("        ", "km", "%ac_k", "%bc_k", "mid")
            e(f"        scf.yield {ac_m}, {bc_m} : i32, i32")
            e("      }")
            ac_end, bc_end = _emit_ki_w1("      ", "kl", "%ac_mid", "%bc_mid", "last")
            if is_ev:
                e(f"      channel.publish %ow0 : write<{to}>")
                e(f"      %ow1, %ov1 = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"      %ro, %rov = channel.acquire %orch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      low.invoke @copy_o_pair(%cl_{peer}, %cl_{tid}, %i_0) : (buffer, buffer, i32)")
                e("      channel.release %ro : read<tile<1xi32>>")
                e(f"      %wod, %wodv = channel.reserve %odch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wod : write<tile<1xi32>>")
                e(f"      channel.publish %ow1 : write<{to}>")
            else:
                e(f"      %woc, %wocv = channel.reserve %orch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %woc : write<tile<1xi32>>")
                e(f"      %rod, %rodv = channel.acquire %odch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rod : read<tile<1xi32>>")
            e(f"      scf.yield {ac_end}, {bc_end} : i32, i32")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = "nc16_4k_w1_relu2_mega_m49152_n1024_k3072"
    src = generate_4k_w1_relu2_bfp8_mega(49152, 1024, 3072, 2, 512, name)
    p = args.out_dir / f"{name}.loom"
    p.write_text(src)
    print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
