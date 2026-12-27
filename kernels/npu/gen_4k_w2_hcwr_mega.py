#!/usr/bin/env python3
"""Strike 6 Megakernel B: Fused 2-Pass 2:4 Sparse W2 + HC-Write + HC-(Dual-)Read-RMSNorm -> BFP16EBS8.

Eliminates 100% of Phase F1 Unfused HC Aux (`766 ms`, `57.17 GB` DRAM, 512 dispatches @ B=32768!)
by fusing the 32 remaining W2 sublayers (4L Dense MLP W2 + 28L MoE Shared W2) directly with
their 3-stream HC-Write + HC-Read (WR) or Dual-Read (W2R) + RMSNorm -> BFP16EBS8 epilogue!

Architecture (Pair-Split ev=W_EY, od=S_old, 0 ERT, 16 flat Shim S2MM egress):
  - `N=768` (`n_strips=6`), `M_BLK=2` (`M_tile=128`), `K_BLK=512`, `K_p1=3584`, `K_p2=256`.
  - Uses Strike 5's stall-fixed fused Pass-1 + Pass-2 `EY_QEX` microkernel (`0` spills, `0` hazards!).
  - Epilogue transposes `[8_n, 8_m]` sparse `C` on-the-fly in 2 hardware `vshuffle` 52/53 ops
    and runs the shared BFP16EBS8-S HCWR / HCW2R epilogue (`gen_4k_hcwr_mega.py`), keeping `S`
    in 100% uniform `[8_r, 8_c]` BFP16EBS8 format across ALL 72 layers!
  - Core SRAM (`ev` W2R): A(22.5 KB) + B(17.4 KB) + C(6.1 KB) + out(6.3 KB) + aux(7.7 KB) = 60.0 KB <= 64 KB!
  - MemTile L2 / col: W_EY retained (42 x 8,704 = 357 KB) + A(22.5 KB) + S(6.9 KB) + O(25.1 KB) = 411.5 KB <= 512 KB!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_4k_dense_sparse as gds
import gen_4k_w2_2pass_fast as gw2
import gen_4k_hcwr_mega as gmega

W2_MEGA_M_BLK = 2
W2_MEGA_K_BLK = 512
W2_MEGA_N = 768
W2_MEGA_N_STRIPS = W2_MEGA_N // 128               # 6
W2_MEGA_QEX_STRIP = (W2_MEGA_K_BLK // 16) * 176   # 5,632 B
W2_MEGA_A_PKT = W2_MEGA_M_BLK * W2_MEGA_QEX_STRIP # 11,264 B
W2_MEGA_EY_REC = (W2_MEGA_K_BLK // 16) * 16 * 17  # 8,704 B (exact 64B multiple!)


def pack_w2_mega_ey(W_nxk: np.ndarray, k_p1: int = 3584) -> tuple[np.ndarray, np.ndarray]:
    """Pack W2 [768, k_p1] into [8_col, n_k1, 6_strips, 32_ks, 4_q4, 4_r, 17] uint8 + dequant."""
    N, K = W_nxk.shape
    assert N == W2_MEGA_N and K == k_p1 and k_p1 % W2_MEGA_K_BLK == 0
    n_k1 = k_p1 // W2_MEGA_K_BLK
    ks = W2_MEGA_K_BLK // 16
    x = W_nxk.astype(np.float32).reshape(N, K // 16, 16)
    x_clean = np.where(np.abs(x) < np.float32(2.0**-126), np.float32(0.0), x)
    amax = np.max(np.abs(x_clean), axis=-1, keepdims=True)
    nz = amax > 0.0
    e = np.where(nz, np.floor(np.log2(np.where(nz, amax, 1.0))), 0.0).astype(np.int32)
    step = np.ldexp(np.ones_like(amax, dtype=np.float32), e - 6)
    q = np.rint(x_clean / np.where(nz, step, 1.0))
    ov = np.any(q >= 128.0, axis=-1, keepdims=True)
    e = np.where(ov, e + 1, e)
    step = np.where(ov, step * 2.0, step)
    q = np.rint(x_clean / np.where(nz, step, 1.0))
    E_u8 = np.where(nz, e + 127, 0).astype(np.uint8)
    m_i8 = np.where(nz, np.clip(q, -128.0, 127.0), 0.0).astype(np.int8)
    dq = np.where(
        nz,
        m_i8.astype(np.float32) * np.ldexp(np.ones_like(amax, dtype=np.float32), E_u8.astype(np.int32) - 133),
        0.0,
    ).reshape(N, K)
    blk17 = np.empty((N, K // 16, 17), dtype=np.uint8)
    blk17[:, :, 0] = E_u8[:, :, 0]
    blk17[:, :, 1:] = m_i8.view(np.uint8)
    # [8_col, 6_strips, 4_q4, 4_r, n_k1, ks, 17] -> [8_col, n_k1, 6_strips, ks, 4_q4, 4_r, 17]
    b = blk17.reshape(8, W2_MEGA_N_STRIPS, 4, 4, n_k1, ks, 17).transpose(0, 4, 1, 5, 2, 3, 6)
    return np.ascontiguousarray(b).ravel(), dq


def generate_pair_w2_hcwr_mega(
    M: int = 4096,
    K: int = 4096,
    k_p1: int = 3584,
    k_p2: int = 256,
    dual_read: bool = False,
    kernel_name: str = "nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256",
) -> str:
    """Generate Fused 2-Pass Sparse W2 + BFP16EBS8-S HC-WR (or HC-W2R) Megakernel."""
    assert K == 4096 and k_p1 % W2_MEGA_K_BLK == 0 and k_p2 == 256
    M_tile = 4 * W2_MEGA_M_BLK * 16  # 128
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k1 = k_p1 // W2_MEGA_K_BLK     # 7
    n_k_a = n_k1 + 1                 # 8 (7 Pass-1 + 1 Pass-2 packet per mo!)
    k1_steps = W2_MEGA_K_BLK // 16   # 32
    k2_steps = k_p2 // 16            # 16
    n_strips = W2_MEGA_N_STRIPS      # 6
    n_b_recs = n_k1 * n_strips       # 42
    c_bf16_bytes = W2_MEGA_M_BLK * n_strips * 512  # 6,144 B
    ep_chunks = (W2_MEGA_M_BLK * n_strips * 4) // 8  # 6

    out_pkt_bytes = gmega.MEGA_OUT_W2R_BYTES if dual_read else gmega.MEGA_OUT_WR_BYTES
    aux_bytes = 7680 if dual_read else 5632

    a_i32 = W2_MEGA_A_PKT // 4
    b_i32 = W2_MEGA_EY_REC // 4
    s_i32 = gmega.MEGA_S_REC_BYTES // 4
    o_i32 = out_pkt_bytes // 4
    ta, tb, ts, to = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{s_i32}xi32>", f"tile<{o_i32}xi32>"
    total_a_iters = n_mo * n_k_a
    total_s_col = 6 + n_mo * ep_chunks * 4
    total_o_pair = n_mo * ep_chunks * 2

    mt_b_bytes = n_b_recs * W2_MEGA_EY_REC  # 365,568 B
    mt_s_cap = 4
    mt_o_cap = 4
    assert total_o_pair <= mt_o_cap * 256, f"total_o_pair={total_o_pair} > {mt_o_cap * 256}"
    mt_tot = mt_b_bytes + 2 * W2_MEGA_A_PKT + mt_s_cap * gmega.MEGA_S_REC_BYTES + 2 * mt_o_cap * out_pkt_bytes
    assert mt_tot <= 524288, f"W2 Mega MemTile overflow: {mt_tot}"

    L: list[str] = []
    e = L.append
    tag = "W2-HCW2R (28L MoE)" if dual_read else "W2-HCWR (4L MLP)"
    e(f"// Strike 6 Megakernel B: Fused 2-Pass Sparse {tag} (M={M}, N=768, Kp1={k_p1}, Kp2={k_p2}, MT={mt_tot}B)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    c_row_stride = n_strips * 512
    q2_strip = (k_p2 // 16) * 176  # 2,816 B
    # Reuse Strike 5's 0-spill stall-fixed 2-pass sparse microkernels!
    gw2._emit_sparse_mmul_p2_fused(
        L, "tile", "w2m_uk_mmul_p2", k1_steps, k2_steps, W2_MEGA_M_BLK,
        W2_MEGA_QEX_STRIP, q2_strip, c_row_stride,
    )
    gds._emit_unrolled_sparse_w2_uk(
        L, "tile", "w2m_uk_acc", k1_steps, W2_MEGA_M_BLK,
        W2_MEGA_QEX_STRIP, c_row_stride, is_mmul=False,
    )
    # Shared BFP16EBS8-S HCWR / HCW2R epilogue with on-the-fly 8x8 transpose (vshuffle 52/53)!
    gmega.emit_mega_bfp8s_epilogue_ops(L, "tile", n_strips, dual_read=dual_read, transpose_c=True)

    e(f"func.def inline @p_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {W2_MEGA_A_PKT} : offset")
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
    e(f"func.def inline @p_a_dist8(%src: channel<{ta}>, {dst8}) {{")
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

    e(f"func.def inline @p_b_ing(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_recs} : index")
    e(f"  %step = index.constant {W2_MEGA_EY_REC} : offset")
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

    e(f"func.def inline @p_s_ing(%src: buffer, %base: offset, %dst: channel<{ts}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col} : index")
    e(f"  %step = index.constant {gmega.MEGA_S_REC_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{s_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{ts}> -> (write<{ts}>, view<{s_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{s_i32}xi32> to view<{s_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ts}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_bs_ing_seq(%bsrc: buffer, %bbase: offset, %bdst: channel<{tb}>, %ssrc: buffer, %sbase: offset, %sdst: channel<{ts}>) {{")
    e(f"  func.call @p_b_ing(%bsrc, %bbase, %bdst) : (buffer, offset, channel<{tb}>)")
    e(f"  func.call @p_s_ing(%ssrc, %sbase, %sdst) : (buffer, offset, channel<{ts}>)")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_b_bcast2_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @p_b_replay_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_mo} : index")
    for ri in range(n_b_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_b_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(n_b_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(n_b_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_b_recs):
        e(f"    %nx_{ri} = func.call @p_b_bcast2_keep(%h_{ri}, %d0, %d1) : (read<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    e(f"    scf.yield {', '.join(f'%nx_{ri}' for ri in range(n_b_recs))} : {ret_types}")
    e("  }")
    for ri in range(n_b_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_s_dist2(%src: channel<{ts}>, %d0: channel<{ts}>, %d1: channel<{ts}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_s_col // 2} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    for p in range(2):
        e(f"    %r{p}, %sv{p} = channel.acquire %src : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
        e(f"    %w{p}, %dv{p} = channel.reserve %d{p} : channel<{ts}> -> (write<{ts}>, view<{s_i32}xi32>)")
        e(f"    channel.copy %r{p} -> %w{p} : read<{ts}>, write<{ts}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{o_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @p_o_egr(%src: channel<{to}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_o_pair} : index")
    e(f"  %step = index.constant {out_pkt_bytes} : offset")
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
        "run(%a_in: buffer, %b_in: buffer, %s_in: buffer, %out_g: buffer) {"
    )
    e("  %au, %bu, %su, %ou = buffer.assume.noalias %a_in, %b_in, %s_in, %out_g : buffer, buffer, buffer, buffer")
    e("  %ag, %bg, %sg, %og = buffer.assume.alignment %au, %bu, %su, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtb = index.constant {n_b_recs} : index")
    e(f"  %cap_mts = index.constant {mt_s_cap} : index")
    e(f"  %cap_mto = index.constant {mt_o_cap} : index")
    e(f"  %sz_a2 = index.constant {2 * W2_MEGA_A_PKT} : offset")
    e(f"  %sz_mtb = index.constant {mt_b_bytes} : offset")
    e(f"  %sz_b2 = index.constant {2 * W2_MEGA_EY_REC} : offset")
    e(f"  %sz_mts = index.constant {mt_s_cap * gmega.MEGA_S_REC_BYTES} : offset")
    e(f"  %sz_s2 = index.constant {2 * gmega.MEGA_S_REC_BYTES} : offset")
    e(f"  %sz_c = index.constant {c_bf16_bytes} : offset")
    e(f"  %sz_o1 = index.constant {out_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")
    e(f"  %sz_mto = index.constant {mt_o_cap * out_pkt_bytes} : offset")
    e(f"  %sz_aux = index.constant {aux_bytes} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if col < 4:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_a2 : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtb : buffer")
        e(f"  %mt_bv_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<{n_b_recs}x{b_i32}xi32>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bv_{col}, %cap_mtb : view<{n_b_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        e(f"  %mt_s_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mts : buffer")
        e(f"  %mt_sv_{col} = buffer.view %mt_s_{col}[%o] : buffer -> view<{mt_s_cap}x{s_i32}xi32>")
        e(f"  %mt_sch_{col} = channel.bind<fifo> %mt_sv_{col}, %cap_mts : view<{mt_s_cap}x{s_i32}xi32>, index -> channel<{ts}>")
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
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_c : buffer")
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {'%sz_o2' if is_ev else '%sz_o1'} : buffer")
            e(f"  %auxl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_aux : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            if is_ev:
                e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
                e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
                e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
                e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<2x{o_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{o_i32}xi32>, index -> channel<{to}>")
            else:
                e(f"  %sl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_s2 : buffer")
                e(f"  %sv_{tid} = buffer.view %sl_{tid}[%o] : buffer -> view<2x{s_i32}xi32>")
                e(f"  %sch_{tid} = channel.bind<fifo> %sv_{tid}, %cap2 : view<2x{s_i32}xi32>, index -> channel<{ts}>")
            for sn in ("br", "bd", "sr", "sd", "or", "od"):
                e(f"  %{sn}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
                e(f"  %{sn}v_{tid} = buffer.view %{sn}_{tid}[%o] : buffer -> view<2x1xi32>")
                e(f"  %{sn}ch_{tid} = channel.bind<fifo> %{sn}v_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    a_row_stride = total_a_iters * W2_MEGA_A_PKT
    for r in range(4):
        e(f"  %aoff_{r} = index.constant {r * a_row_stride} : offset")
        e(f"  pipeline.strand workers([{r}, 2], [1, 1], [1, 1]) {{ func.call @p_a_ing(%ag, %aoff_{r}, %mt_ach_{r}) : (buffer, offset, channel<{ta}>) }}")
        dsts = ", ".join(f"%ach_{c * 4 + r}" for c in range(8))
        e(f"  pipeline.strand workers([{r}, 2], [1, 1], [1, 1]) {{ func.call @p_a_dist8(%mt_ach_{r}, {dsts}) : (channel<{ta}>, {', '.join([f'channel<{ta}>']*8)}) }}")

    b_col_bytes = n_b_recs * W2_MEGA_EY_REC
    s_col_bytes = total_s_col * gmega.MEGA_S_REC_BYTES
    pair_out_bytes = total_o_pair * out_pkt_bytes
    for col in range(8):
        e(f"  %boff_{col} = index.constant {col * b_col_bytes} : offset")
        e(f"  %soff_{col} = index.constant {col * s_col_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_bs_ing_seq(%bg, %boff_{col}, %mt_bch_{col}, %sg, %soff_{col}, %mt_sch_{col}) : (buffer, offset, channel<{tb}>, buffer, offset, channel<{ts}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_b_replay_dist2(%mt_bch_{col}, %bch_{col*4+0}, %bch_{col*4+2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_s_dist2(%mt_sch_{col}, %sch_{col*4+1}, %sch_{col*4+3}) : (channel<{ts}>, channel<{ts}>, channel<{ts}>) }}")
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_fwd(%och_{ev_tid}, %mt_och_{pid}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @p_o_egr(%mt_och_{pid}, %og, %poff_{pid}) : (channel<{to}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            b_buf = f"%bl_{tid}" if is_ev else f"%bl_{peer}"
            s_buf = f"%sl_{peer}" if is_ev else f"%sl_{tid}"
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c18 = index.constant 18 : index")
            e("    %c32 = index.constant 32 : index")
            e("    %c256 = index.constant 256 : index")
            e("    %c384 = index.constant 384 : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk1 = index.constant {n_k1} : index")
            e(f"    %nka = index.constant {n_k_a} : index")
            e(f"    %nst = index.constant {n_strips} : index")
            e(f"    %nepc = index.constant {ep_chunks} : index")
            e(f"    %i_apkt = scalar.constant {W2_MEGA_A_PKT} : i32")
            e(f"    %i_bpkt = scalar.constant {W2_MEGA_EY_REC} : i32")
            e(f"    %i_spkt = scalar.constant {gmega.MEGA_S_REC_BYTES} : i32")
            e(f"    %i_opkt = scalar.constant {out_pkt_bytes} : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %i_z = scalar.constant 0 : i32")
            e("    %o0 = index.constant 0 : offset")
            e("    %o1536 = index.constant 1536 : offset")
            e("    %o3072 = index.constant 3072 : offset")
            e("    %o3200 = index.constant 3200 : offset")
            e("    %o3328 = index.constant 3328 : offset")
            e("    %o3456 = index.constant 3456 : offset")
            e("    %o3584 = index.constant 3584 : offset")
            if dual_read:
                e("    %o5632 = index.constant 5632 : offset")
            e(f"    %o_h1 = index.constant {gmega.MEGA_S_REC_BYTES} : offset")
            e(f"    %o_h0_r0 = index.constant {1536} : offset")
            e(f"    %o_h1_r1 = index.constant {gmega.MEGA_S_REC_BYTES + 1536} : offset")
            e(f"    %o_h2_sc = index.constant {128} : offset")

            # Load 3-pkt header from s_buf (exact same protocol as Megakernel A!)
            if not is_ev:
                e(f"    %hr0, %hv0 = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %hr1, %hv1 = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %ws0, %wsv0 = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %ws0 : write<tile<1xi32>>")
            else:
                e(f"    %rs0, %rsv0 = channel.acquire %srch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"    %g0_src = buffer.view {s_buf}[%o0] : buffer -> view<384xi32>")
            e(f"    %g0_dst = buffer.view %auxl_{tid}[%o0] : buffer -> view<384xi32>")
            e("    scf.for %gi = [%c0 to %c384 step %c1] {")
            e("      %v = view.load %g0_src[%gi] : view<384xi32> -> i32")
            e("      view.store %v, %g0_dst[%gi] : i32, view<384xi32>")
            e("    }")
            e(f"    %g1_src = buffer.view {s_buf}[%o_h1] : buffer -> view<384xi32>")
            e(f"    %g1_dst = buffer.view %auxl_{tid}[%o1536] : buffer -> view<384xi32>")
            e("    scf.for %gi = [%c0 to %c384 step %c1] {")
            e("      %v = view.load %g1_src[%gi] : view<384xi32> -> i32")
            e("      view.store %v, %g1_dst[%gi] : i32, view<384xi32>")
            e("    }")
            e(f"    %r0_src = buffer.view {s_buf}[%o_h0_r0] : buffer -> view<18xi32>")
            e(f"    %r0_dst = buffer.view %auxl_{tid}[%o3200] : buffer -> view<18xi32>")
            e("    scf.for %ri = [%c0 to %c18 step %c1] {")
            e("      %v = view.load %r0_src[%ri] : view<18xi32> -> i32")
            e("      view.store %v, %r0_dst[%ri] : i32, view<18xi32>")
            e("    }")
            e(f"    %r1_src = buffer.view {s_buf}[%o_h1_r1] : buffer -> view<18xi32>")
            e(f"    %r1_dst = buffer.view %auxl_{tid}[%o3328] : buffer -> view<18xi32>")
            e("    scf.for %ri = [%c0 to %c18 step %c1] {")
            e("      %v = view.load %r1_src[%ri] : view<18xi32> -> i32")
            e("      view.store %v, %r1_dst[%ri] : i32, view<18xi32>")
            e("    }")
            if is_ev:
                e("    channel.release %rs0 : read<tile<1xi32>>")
                e(f"    %wd0, %wdv0 = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %wd0 : write<tile<1xi32>>")
            else:
                e(f"    %rd0, %rdv0 = channel.acquire %sdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rd0 : read<tile<1xi32>>")
                e(f"    channel.release %hr0 : read<{ts}>")
                e(f"    channel.release %hr1 : read<{ts}>")
                e(f"    %hr2, %hv2 = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"    %ws2, %wsv2 = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %ws2 : write<tile<1xi32>>")
            if is_ev:
                e(f"    %rs2, %rsv2 = channel.acquire %srch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"    %r2_src = buffer.view {s_buf}[%o0] : buffer -> view<18xi32>")
            e(f"    %r2_dst = buffer.view %auxl_{tid}[%o3456] : buffer -> view<18xi32>")
            e("    scf.for %ri = [%c0 to %c18 step %c1] {")
            e("      %v = view.load %r2_src[%ri] : view<18xi32> -> i32")
            e("      view.store %v, %r2_dst[%ri] : i32, view<18xi32>")
            e("    }")
            e(f"    %sc_src = buffer.view {s_buf}[%o_h2_sc] : buffer -> view<32xi32>")
            e(f"    %sc_dst = buffer.view %auxl_{tid}[%o3072] : buffer -> view<32xi32>")
            e("    scf.for %si = [%c0 to %c32 step %c1] {")
            e("      %v = view.load %sc_src[%si] : view<32xi32> -> i32")
            e("      view.store %v, %sc_dst[%si] : i32, view<32xi32>")
            e("    }")
            if is_ev:
                e("    channel.release %rs2 : read<tile<1xi32>>")
                e(f"    %wd2, %wdv2 = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("    channel.publish %wd2 : write<tile<1xi32>>")
            else:
                e(f"    %rd2, %rdv2 = channel.acquire %sdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("    channel.release %rd2 : read<tile<1xi32>>")
                e(f"    channel.release %hr2 : read<{ts}>")

            # Main M-tile loop
            e("    %z_f16 = vector.splatf 0.0 : vector<16xf32>")
            e(f"    %sqa_clr = buffer.view %auxl_{tid}[%o3584] : buffer -> view<256xf32>")
            if dual_read:
                e(f"    %sqb_clr = buffer.view %auxl_{tid}[%o5632] : buffer -> view<256xf32>")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            # 1a. ki == 0: Fused Pass-1 (k=0..511) + Pass-2 (k=0..255) in ONE accumulator lifetime!
            #     Acquire BOTH A_p1[0] (slot 0) and A_p2 (slot 1) since n_k_a=8 is even!
            e(f"      %ar0, %av0 = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e(f"      %arp2, %avp2 = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("      scf.for %st = [%c0 to %nst step %c1] {")
            e("        %bsl0 = index.rem %st, %c2 : index")
            e("        %bsl0_i = index.cast %bsl0 : index to i32")
            e("        %boff0 = scalar.muli %bsl0_i, %i_bpkt : i32")
            e("        %st_i = index.cast %st : index to i32")
            e("        %coff0 = scalar.muli %st_i, %i_512 : i32")
            if is_ev:
                e(f"        %br0, %bv0 = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"        %wbr0, %wbrv0 = channel.reserve %brch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbr0 : write<tile<1xi32>>")
            else:
                e(f"        %rbr0, %rbrv0 = channel.acquire %brch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"        low.invoke @w2m_uk_mmul_p2({b_buf}, %boff0, %al_{tid}, %i_z, %i_apkt, %cl_{tid}, %coff0) : (buffer, i32, buffer, i32, i32, buffer, i32)")
            if is_ev:
                e(f"        %rbd0, %rbdv0 = channel.acquire %bdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rbd0 : read<tile<1xi32>>")
                e(f"        channel.release %br0 : read<{tb}>")
            else:
                e("        channel.release %rbr0 : read<tile<1xi32>>")
                e(f"        %wbd0, %wbdv0 = channel.reserve %bdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wbd0 : write<tile<1xi32>>")
            e("      }")
            e(f"      channel.release %ar0 : read<{ta}>")
            e(f"      channel.release %arp2 : read<{ta}>")

            # 1b. ki = 1..n_k1-1: Pass-1 accumulate (slots alternate 0,1,0,1,0,1)
            e("      scf.for %ki = [%c1 to %nk1 step %c1] {")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %asl_raw = index.sub %ki, %c1 : index")
            e("        %asl = index.rem %asl_raw, %c2 : index")
            e("        %asl_i = index.cast %asl : index to i32")
            e("        %aoff_i = scalar.muli %asl_i, %i_apkt : i32")
            e("        scf.for %st = [%c0 to %nst step %c1] {")
            e("          %bsl = index.rem %st, %c2 : index")
            e("          %bsl_i = index.cast %bsl : index to i32")
            e("          %boff = scalar.muli %bsl_i, %i_bpkt : i32")
            e("          %st_i = index.cast %st : index to i32")
            e("          %coff = scalar.muli %st_i, %i_512 : i32")
            if is_ev:
                e(f"          %br, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                e(f"          %wbr, %wbrv = channel.reserve %brch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbr : write<tile<1xi32>>")
            else:
                e(f"          %rbr, %rbrv = channel.acquire %brch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e(f"          low.invoke @w2m_uk_acc({b_buf}, %boff, %al_{tid}, %aoff_i, %cl_{tid}, %coff) : (buffer, i32, buffer, i32, buffer, i32)")
            if is_ev:
                e(f"          %rbd, %rbdv = channel.acquire %bdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("          channel.release %rbd : read<tile<1xi32>>")
                e(f"          channel.release %br : read<{tb}>")
            else:
                e("          channel.release %rbr : read<tile<1xi32>>")
                e(f"          %wbd, %wbdv = channel.reserve %bdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("          channel.publish %wbd : write<tile<1xi32>>")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")

            # 2. Zero sq_acc + Fused BFP16EBS8-S HC-WR / HC-W2R Epilogue!
            e("      scf.for %zi = [%c0 to %c256 step %c16] {")
            e("        vector.store %z_f16, %sqa_clr[%zi] : vector<16xf32>, view<256xf32>")
            if dual_read:
                e("        vector.store %z_f16, %sqb_clr[%zi] : vector<16xf32>, view<256xf32>")
            e("      }")
            e("      scf.for %chk = [%c0 to %nepc step %c1] {")
            if is_ev:
                e(f"        %rs_ev, %rsv_ev = channel.acquire %srch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        %ow0, %ov0 = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        func.call @hcwr_mega_epilogue_chunk(%cl_{tid}, {s_buf}, %i_spkt, %ol_{tid}, %i_z, %auxl_{tid}, %chk) : (buffer, buffer, i32, buffer, i32, buffer, index)")
                e("        channel.release %rs_ev : read<tile<1xi32>>")
                e(f"        %wd_ev, %wdv_ev = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wd_ev : write<tile<1xi32>>")
                e(f"        channel.publish %ow0 : write<{to}>")
                e(f"        %ow1, %ov1 = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{o_i32}xi32>)")
                e(f"        %ro, %rov = channel.acquire %orch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"        low.invoke @hcw_copy_out(%ol_{peer}, %ol_{tid}, %i_opkt) : (buffer, buffer, i32)")
                e("        channel.release %ro : read<tile<1xi32>>")
                e(f"        %wod, %wodv = channel.reserve %odch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %wod : write<tile<1xi32>>")
                e(f"        channel.publish %ow1 : write<{to}>")
            else:
                e(f"        %sr_ev, %sv_ev = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"        %ws_ev, %wsv_ev = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %ws_ev : write<tile<1xi32>>")
                e(f"        %sr_od, %sv_od = channel.acquire %sch_{tid} : channel<{ts}> -> (read<{ts}>, view<{s_i32}xi32>)")
                e(f"        func.call @hcwr_mega_epilogue_chunk(%cl_{tid}, {s_buf}, %i_z, %ol_{tid}, %i_z, %auxl_{tid}, %chk) : (buffer, buffer, i32, buffer, i32, buffer, index)")
                e(f"        %woc, %wocv = channel.reserve %orch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("        channel.publish %woc : write<tile<1xi32>>")
                e(f"        %rd_ev, %rdv_ev = channel.acquire %sdch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rd_ev : read<tile<1xi32>>")
                e(f"        channel.release %sr_ev : read<{ts}>")
                e(f"        channel.release %sr_od : read<{ts}>")
                e(f"        %rod, %rodv = channel.acquire %odch_{peer} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("        channel.release %rod : read<tile<1xi32>>")
            e("      }")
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
    specs = [
        (4096, False, "nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256"),
        (4096, True, "nc16_4k_w2_hcw2r_mega_m4096_n768_k3584_p256"),
    ]
    for M, dual, name in specs:
        src = generate_pair_w2_hcwr_mega(M, 4096, 3584, 256, dual_read=dual, kernel_name=name)
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
