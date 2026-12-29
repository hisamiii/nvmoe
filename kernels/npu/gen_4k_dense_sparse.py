#!/usr/bin/env python3
"""Stage-2 High-TF 32-Core AIE2P Dense & Bit-Exact 2-Pass 2:4 Sparse W2 GEMMs.

Key architectural breakthroughs over #950 (6a8252d: 25.0 TF dense / 34.5 TF sparse):
  1. Vertical-Neighbor Weight Sharing ([c,2]<->[c,3] and [c,4]<->[c,5] mutually visible
     at 64 B/cycle via local/neighbor SRAM) -> 2x effective W/B AXI-Stream bandwidth (8 B/cycle)
     and 2x W/B SRAM capacity per tile!
  2. Large k_blk=256 + fully unrolled m_blk low-IR microkernels with dedicated k==0 mmul
     (0 C load!) and k>0 mma -> jumps microkernel utilization from 45.4% (141 pkts/64 MMAs)
     to 76.4%-78% (666-670 pkts/512 MMAs)!
  3. Zero-ERT 16-S2MM Flat Coalesced C Egress: vertical neighbor pairs share a single
     1-slot pair MemTile channel (32 KiB total vs 64 KiB!), freeing 32+ KiB/MemTile so
     mt_a_cap=2 (eliminates Shim/MemTile ping-pong!) AND replacing 64 ERT barriers with
     16 flat asynchronous Shim S2MM scf.for strands!
  4. Full double-buffering (a_cap=2, b_cap=2, mt_a_cap=2) inside 62.5 KiB Core SRAM!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_zero_cpu_w1_w2_fast as gzf


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def pack_vshare_dense_a(A_mxk: np.ndarray, m_blk: int, k_blk: int) -> np.ndarray:
    """Pack A [M, K] -> [4_row, n_mo, n_k, m_blk, k_blk/8, 2_rh, 8_r, 9] bfp16ebs8."""
    M, K = A_mxk.shape
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0 and K % k_blk == 0
    n_mo, n_k, ks = M // M_tile, K // k_blk, k_blk // 8
    blks = A_mxk.reshape(n_mo, 4, m_blk, 2, 8, n_k, ks, 8).transpose(1, 0, 5, 2, 6, 3, 4, 7)
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(blks)).ravel()


def pack_vshare_dense_b(W_nxk: np.ndarray, k_blk: int, spr: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Pack W [N, K] into two halves (W_ev for rows 2,4; W_od for rows 3,5):
    Layout per half: [8_col, n_k, n_grp, spr, k_blk/8, 2_nh, 8_n, 9] bfp16ebs8.
    """
    N, K = W_nxk.shape
    assert N % 256 == 0 and K % k_blk == 0
    n_strips = N // 128
    half_strips = n_strips // 2
    assert half_strips % spr == 0
    n_grp = half_strips // spr
    n_k, ks = K // k_blk, k_blk // 8
    # W [8_col, 2_eo, n_grp, spr, 2_nh, 8_n, n_k, ks, 8_k]
    blks = W_nxk.reshape(8, 2, n_grp, spr, 2, 8, n_k, ks, 8)
    bev = blks[:, 0].transpose(0, 5, 1, 2, 6, 3, 4, 7)
    bod = blks[:, 1].transpose(0, 5, 1, 2, 6, 3, 4, 7)
    return (
        np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(bev)).ravel(),
        np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(bod)).ravel(),
    )


def pack_vshare_sparse_ey(W_nxk: np.ndarray, k_blk: int, spr: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack W [N, K] into two bfp16ebs16 (EY) halves (W_ev, W_od) + exact FP32 dequant.
    Layout per half: [8_col, n_k, n_grp, spr, k_blk/16, 4_q4, 4_r, 17].
    """
    N, K = W_nxk.shape
    assert N % 256 == 0 and K % k_blk == 0 and k_blk % 16 == 0
    n_strips = N // 128
    half_strips = n_strips // 2
    assert half_strips % spr == 0
    n_grp = half_strips // spr
    n_k, ks = K // k_blk, k_blk // 16
    # Quantize all [N, K//16, 16] blocks to bfp16ebs16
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
    dq = np.where(nz, m_i8.astype(np.float32) * np.ldexp(np.ones_like(amax, dtype=np.float32), E_u8.astype(np.int32) - 133), 0.0).reshape(N, K)
    blk17 = np.empty((N, K // 16, 17), dtype=np.uint8)
    blk17[:, :, 0] = E_u8[:, :, 0]
    blk17[:, :, 1:] = m_i8.view(np.uint8)
    # Reshape [8_col, 2_eo, n_grp, spr, 4_q4, 4_r, n_k, ks, 17]
    b = blk17.reshape(8, 2, n_grp, spr, 4, 4, n_k, ks, 17)
    wev = b[:, 0].transpose(0, 5, 1, 2, 6, 3, 4, 7)
    wod = b[:, 1].transpose(0, 5, 1, 2, 6, 3, 4, 7)
    return np.ascontiguousarray(wev).ravel(), np.ascontiguousarray(wod).ravel(), dq


def unpack_coalesced_pair_c(
    c_raw_u16: np.ndarray,
    M: int,
    N: int,
    m_blk: int,
    tile_transposed: bool = False,
    share_a: bool = True,
) -> np.ndarray:
    """Unpack 16-S2MM flat coalesced pair output from A-Share (or legacy V-Share)."""
    M_tile = 4 * m_blk * 16
    n_mo, n_strips = M // M_tile, N // 128
    half_strips = n_strips // 2
    if share_a:
        # A-Share: eo=0 is N-half 0 (ev), eo=1 is N-half 1 (od); each holds [2_mhalf, m_blk, half_strips, 2, 2, 8, 8]
        arr = c_raw_u16.reshape(8, 2, n_mo, 2, 2, m_blk, half_strips, 2, 2, 8, 8)
        f32 = bf16_u16_to_f32(arr)
        if not tile_transposed:
            return np.ascontiguousarray(f32.transpose(2, 1, 4, 5, 7, 9, 0, 3, 6, 8, 10).reshape(M, N))
        return np.ascontiguousarray(f32.transpose(2, 1, 4, 5, 8, 10, 0, 3, 6, 7, 9).reshape(M, N))
    arr = c_raw_u16.reshape(8, 2, n_mo, 2, m_blk, n_strips, 2, 2, 8, 8)
    f32 = bf16_u16_to_f32(arr)
    if not tile_transposed:
        return np.ascontiguousarray(f32.transpose(2, 1, 3, 4, 6, 8, 0, 5, 7, 9).reshape(M, N))
    return np.ascontiguousarray(f32.transpose(2, 1, 3, 4, 7, 9, 0, 5, 6, 8).reshape(M, N))


def _emit_memcpy_512(lines: list[str], core_sym: str, fn_name: str, n_bytes: int) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy (dst_off supports c_core_cap=2 slot 1!)."""
    assert n_bytes % 256 == 0
    n_quad = n_bytes // 256
    e = lines.append
    e(f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}(%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {{")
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


def _emit_unrolled_dense_uk(
    lines: list[str],
    core_sym: str,
    fn_name: str,
    k_steps: int,
    m_blk: int,
    strip_bytes: int,
    c_m_row_stride: int,
    is_mmul: bool,
) -> None:
    """Unrolled m_blk x 1-B-strip dense microkernel (continuous A FIFO + split VLDA/VLDB C loads).

    Uses inline padda for C pointer progression across m=0..m_blk-1 so m_blk=3,4 stays 0-spill!
    """
    assert k_steps % 4 == 0 and k_steps >= 4
    cont_a_fifo = (strip_bytes % 64 == 0)
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_base: reg<aie2p.ep>, %a_slot_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_slot_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_slot_off")
    e("  %ap_cur0 = padda.modifier %a_base, %am")
    e("  %bm = mov.modifier %b_slot_off")
    e("  %b_ptr = padda.modifier %b_base, %bm")
    e("  %cm = mov.modifier %c_st_off")
    e("  %cp_0 = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 780")
    if not cont_a_fifo:
        e(f"  %r_sb = mov.i32 {strip_bytes}")
        e("  %m_sb = mov.modifier %r_sb")
    e(f"  %rc_m = mov.i32 {c_m_row_stride}")
    e("  %mc_m = mov.modifier %rc_m")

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
        if not is_mmul:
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
        c00, c01, c10, c11 = (f"%c_{m}_0_init", f"%c_{m}_1_init", f"%c_{m}_2_init", f"%c_{m}_3_init") if not is_mmul else ("", "", "", "")
        for s in range(k_steps):
            if s + 2 < k_steps:
                buf[s + 2] = pop_s(s + 2)
            a0, a1, b0, b1 = buf.pop(s)
            if is_mmul and s == 0:
                e(f"  %c00_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b0}, %ctrl")
                e(f"  %c01_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b1}, %ctrl")
                e(f"  %c10_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b0}, %ctrl")
                e(f"  %c11_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b1}, %ctrl")
            else:
                e(f"  %c00_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, %ctrl")
                e(f"  %c01_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, %ctrl")
                e(f"  %c10_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, %ctrl")
                e(f"  %c11_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, %ctrl")
            c00, c01, c10, c11 = f"%c00_{m}_{s}", f"%c01_{m}_{s}", f"%c10_{m}_{s}", f"%c11_{m}_{s}"
        for ti, cv in enumerate([c00, c01, c10, c11]):
            o0 = ti * 128
            e(f"  %co_{m}_{ti}_lo = slice {cv}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %co_{m}_{ti}_hi = slice {cv}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bo_{m}_{ti}_lo = vconv.bf16.fp32 %co_{m}_{ti}_lo")
            e(f"  %bo_{m}_{ti}_hi = vconv.bf16.fp32 %co_{m}_{ti}_hi")
            e(f"  vst.512.bf16x32 %bo_{m}_{ti}_lo, %cp_{m}, {o0}")
            e(f"  vst.512.bf16x32 %bo_{m}_{ti}_hi, %cp_{m}, {o0 + 64}")
        if m + 1 < m_blk:
            if not cont_a_fifo:
                e(f"  %ap_cur{m+1} = padda.modifier %ap_cur{m}, %m_sb")
            e(f"  %cp_{m+1} = padda.modifier %cp_{m}, %mc_m")
    e("  return")
    e("}")
    e("")


def _emit_unrolled_sparse_w2_uk(
    lines: list[str],
    core_sym: str,
    fn_name: str,
    k_steps: int,
    m_blk: int,
    qex_strip_bytes: int,
    c_m_row_stride: int,
    is_mmul: bool,
) -> None:
    """Unrolled m_blk x 1-EY-strip 2:4 sparse EY_QEX microkernel (1,024 MACs/cyc/core, 0 loop branches!)."""
    assert k_steps % 4 == 0 and k_steps >= 4
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%ey_base: reg<aie2p.ep>, %ey_slot_off: reg<aie2p.er>, "
        "%qex_base: reg<aie2p.ep>, %qex_slot_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %em = mov.modifier %ey_slot_off")
    e("  %ey_ptr = padda.modifier %ey_base, %em")
    e("  %qm = mov.modifier %qex_slot_off")
    e("  %qp_sv0 = padda.modifier %qex_base, %qm")
    e("  %cm = mov.modifier %c_st_off")
    e("  %cp_sv0 = padda.modifier %c_base, %cm")
    e(f"  %ctrl = mova.i32 940")
    e(f"  %ctrl0 = mova.i32 {941 if is_mmul else 940}")
    e(f"  %rq_s = mov.i32 {qex_strip_bytes}")
    e("  %mq_s = mov.modifier %rq_s")
    e(f"  %rc_m = mov.i32 {c_m_row_stride}")
    e("  %mc_m = mov.modifier %rc_m")

    total_ey = k_steps * 2
    total_qex = k_steps * 2
    ey_depth, b_depth = 2, 4

    for m in range(m_blk):
        e(f"  %a_u{m} = copy %ey_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %b_u{m} = copy %qp_sv{m} : reg<aie2p.ep> -> reg<aie2p.ep>")
        if not is_mmul:
            for ti in range(4):
                o0 = ti * 128
                e(f"  %cb_{m}_{ti}_lo = vlda.512.bf16x32 %cp_sv{m}, {o0}")
                e(f"  %cb_{m}_{ti}_hi = vldb.512.bf16x32 %cp_sv{m}, {o0 + 64}")
                e(f"  %cf_{m}_{ti}_lo = vconv.fp32.bf16 %cb_{m}_{ti}_lo")
                e(f"  %cf_{m}_{ti}_hi = vconv.fp32.bf16 %cb_{m}_{ti}_hi")
                e(f"  %c_{m}_{ti}_init = concat(%cf_{m}_{ti}_lo, %cf_{m}_{ti}_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")

        cap = caf = capos = cbp = cbf = cbpos = ""
        a_pos = b_pos = 0

        def pop_ey(idx: int) -> str:
            nonlocal cap, caf, capos, a_pos
            tag = f"m{m}_a{idx}"
            if idx == 0:
                e(f"  %apr_i_{m} = mov.load-fifo.pointer %a_u{m}")
                e(f"  %aposr_i_{m} = mova.fifo.position 0")
                e(f"  %apr_{m}_0, %afr_{m}_0, %aposr_{m}_0 = vlda.fill.512.empty %apr_i_{m}, %aposr_i_{m}")
                cap, caf, capos = f"%apr_{m}_0", f"%afr_{m}_0", f"%aposr_{m}_0"
                a_pos = 64
            regs = []
            for qi in range(2):
                if a_pos < 4:
                    e(f"  %afp_{tag}_{qi}, %aff_{tag}_{qi}, %afpos_{tag}_{qi} = vlda.fill.512 {cap}, {caf}, {capos}")
                    cap, caf, capos = f"%afp_{tag}_{qi}", f"%aff_{tag}_{qi}", f"%afpos_{tag}_{qi}"
                    a_pos += 64
                aop = "vlda.pop.bfp16ebs16.buffered64" if (idx == 0 and qi == 0) else "vlda.pop.bfp16ebs16"
                e(f"  %av_{tag}_{qi}, %ap_{tag}_{qi}, %af_{tag}_{qi}, %apos_{tag}_{qi} = {aop} {cap}, {caf}, {capos}")
                cap, caf, capos = f"%ap_{tag}_{qi}", f"%af_{tag}_{qi}", f"%apos_{tag}_{qi}"
                a_pos = a_pos + 64 - 68
                regs.append(f"%av_{tag}_{qi}")
            e(f"  %ey_{tag} = concat({regs[0]}, {regs[1]}) : (reg<aie2p.mexa>, reg<aie2p.mexa>) -> reg<aie2p.mexa x2>")
            return f"%ey_{tag}"

        def pop_qex(idx: int) -> str:
            nonlocal cbp, cbf, cbpos, b_pos
            tag = f"m{m}_b{idx}"
            if idx == 0:
                e(f"  %bpr_i_{m} = mov.load-fifo.pointer %b_u{m}")
                e(f"  %bposr_i_{m} = mova.fifo.position 0")
                e(f"  %bpr_{m}_0, %bfr_{m}_0, %bposr_{m}_0 = vldb.fill.512.empty %bpr_i_{m}, %bposr_i_{m}")
                cbp, cbf, cbpos = f"%bpr_{m}_0", f"%bfr_{m}_0", f"%bposr_{m}_0"
                b_pos = 64
            if b_pos < 24:
                e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
                cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
                b_pos += 64
            bop = "vldb.pop.bfp16ebs8.sparse.buffered64" if idx == 0 else "vldb.pop.bfp16ebs8.sparse"
            e(f"  %bv_{tag}, %bp_{tag}, %bf_{tag}, %bpos_{tag} = {bop} {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"
            b_pos = b_pos + 64 - 88
            return f"%bv_{tag}"

        b_buf = {i: pop_qex(i) for i in range(b_depth)}
        ey_buf = {i: pop_ey(i) for i in range(ey_depth)}
        c00, c01, c10, c11 = (f"%c_{m}_0_init", f"%c_{m}_1_init", f"%c_{m}_2_init", f"%c_{m}_3_init") if not is_mmul else ("", "", "", "")
        for s in range(k_steps):
            ey0, ey1 = ey_buf.pop(2 * s), ey_buf.pop(2 * s + 1)
            b0, b1 = b_buf.pop(2 * s), b_buf.pop(2 * s + 1)
            if is_mmul and s == 0:
                e(f"  %c00_{m}_{s} = mmul.bfp16ebs8.sparse.ey_qex {ey0}, {b0}, %ctrl0")
                e(f"  %c10_{m}_{s} = mmul.bfp16ebs8.sparse.ey_qex {ey1}, {b0}, %ctrl0")
                if 2 * s + b_depth < total_qex:
                    b_buf[2 * s + b_depth] = pop_qex(2 * s + b_depth)
                e(f"  %c01_{m}_{s} = mmul.bfp16ebs8.sparse.ey_qex {ey0}, {b1}, %ctrl0")
                if 2 * s + ey_depth < total_ey:
                    ey_buf[2 * s + ey_depth] = pop_ey(2 * s + ey_depth)
                e(f"  %c11_{m}_{s} = mmul.bfp16ebs8.sparse.ey_qex {ey1}, {b1}, %ctrl0")
            else:
                e(f"  %c00_{m}_{s} = mma.bfp16ebs8.sparse.ey_qex {c00}, {ey0}, {b0}, %ctrl")
                e(f"  %c10_{m}_{s} = mma.bfp16ebs8.sparse.ey_qex {c10}, {ey1}, {b0}, %ctrl")
                if 2 * s + b_depth < total_qex:
                    b_buf[2 * s + b_depth] = pop_qex(2 * s + b_depth)
                e(f"  %c01_{m}_{s} = mma.bfp16ebs8.sparse.ey_qex {c01}, {ey0}, {b1}, %ctrl")
                if 2 * s + ey_depth < total_ey:
                    ey_buf[2 * s + ey_depth] = pop_ey(2 * s + ey_depth)
                e(f"  %c11_{m}_{s} = mma.bfp16ebs8.sparse.ey_qex {c11}, {ey1}, {b1}, %ctrl")
            if 2 * s + 1 + b_depth < total_qex:
                b_buf[2 * s + 1 + b_depth] = pop_qex(2 * s + 1 + b_depth)
            if 2 * s + 1 + ey_depth < total_ey:
                ey_buf[2 * s + 1 + ey_depth] = pop_ey(2 * s + 1 + ey_depth)
            c00, c01, c10, c11 = f"%c00_{m}_{s}", f"%c01_{m}_{s}", f"%c10_{m}_{s}", f"%c11_{m}_{s}"

        for ti, cv in enumerate([c00, c01, c10, c11]):
            o0 = ti * 128
            e(f"  %co_{m}_{ti}_lo = slice {cv}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %co_{m}_{ti}_hi = slice {cv}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bo_{m}_{ti}_lo = vconv.bf16.fp32 %co_{m}_{ti}_lo")
            e(f"  %bo_{m}_{ti}_hi = vconv.bf16.fp32 %co_{m}_{ti}_hi")
            e(f"  vst.512.bf16x32 %bo_{m}_{ti}_lo, %cp_sv{m}, {o0}")
            e(f"  vst.512.bf16x32 %bo_{m}_{ti}_hi, %cp_sv{m}, {o0 + 64}")
        if m + 1 < m_blk:
            e(f"  %qp_sv{m+1} = padda.modifier %qp_sv{m}, %mq_s")
            e(f"  %cp_sv{m+1} = padda.modifier %cp_sv{m}, %mc_m")
    e("  return")
    e("}")
    e("")


def _generate_vshare_gemm_common(
    mode: str,
    M: int,
    N: int,
    K: int,
    m_blk: int,
    k_blk: int,
    kernel_name: str,
    core_cap_limit: int = 64768,
) -> str:
    """Unified high-TF vertical-neighbor-shared MemTile-retained GEMM generator for BOTH
    Dense bfp16ebs8 (`mode='dense'`) and 2:4 Sparse EY_QEX (`mode='sparse'`).
    Uses:
      - spr=1 vertical-neighbor shared B/W (n_b_half = n_k * half_strips <= 48)
      - Full double-buffering of A/QEX (cap=2) AND B/W (cap=2) in Core SRAM (<= 63.5 KiB)
      - mt_a_cap=2 on ingress cols 2..5 (0 B mt_a on cols 0,1,6,7!)
      - 2-channel pair MemTile C (2 * c_bf16 = 32 KiB) + 16 flat non-ERT Shim S2MM egress strands!
    """
    assert mode in ("dense", "sparse")
    assert N % 256 == 0 and K % k_blk == 0
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // k_blk
    n_strips = N // 128
    half_strips = n_strips // 2
    n_b_half_recs = n_k * half_strips
    assert n_b_half_recs <= 48, f"n_b_half_recs={n_b_half_recs} > 48"

    if mode == "dense":
        assert k_blk % 32 == 0
        k_steps = k_blk // 8
        a_strip_bytes = k_steps * 144
        b_rec_bytes = k_steps * 144
    else:
        assert k_blk % 64 == 0
        k_steps = k_blk // 16
        a_strip_bytes = k_steps * 176   # QEX
        b_rec_bytes = k_steps * 272     # EY

    a_pkt_bytes = m_blk * a_strip_bytes
    c_bf16_bytes = m_blk * n_strips * 512
    mt_b_half_bytes = n_b_half_recs * b_rec_bytes
    mt_b_bytes = 2 * mt_b_half_bytes

    # Allow up to 64,768 B Core SRAM (AIE2P core data memory = 65,536 B; leaves >= 768 B for stack/sync)
    # so m_blk=3, k_blk=384, N=768 (64,512 B: a=2, b=2, c=1, 100% bank-disjoint bl in Bank 3!) compiles!
    # Callers may pass a tighter cap (e.g. 49152 for <=48 KiB L1 variants).
    a_core_cap = 2 if (2 * a_pkt_bytes + 2 * b_rec_bytes + c_bf16_bytes <= core_cap_limit) else 1
    b_core_cap = 2 if (a_core_cap * a_pkt_bytes + 2 * b_rec_bytes + c_bf16_bytes <= core_cap_limit) else 1
    c_core_cap = 2 if (a_core_cap * a_pkt_bytes + b_core_cap * b_rec_bytes + 2 * c_bf16_bytes <= core_cap_limit) else 1
    core_tot = a_core_cap * a_pkt_bytes + b_core_cap * b_rec_bytes + c_core_cap * c_bf16_bytes
    assert core_tot <= core_cap_limit, f"Core overflow: {core_tot}"

    # Only cols 2..5 hold mt_a; all 8 cols hold 2 pair C channels
    mt_c_cap = 2 if (mt_b_bytes + 2 * a_pkt_bytes + 4 * c_bf16_bytes <= 524288) else 1
    mt_a_cap = 2 if (mt_b_bytes + 2 * a_pkt_bytes + 2 * mt_c_cap * c_bf16_bytes <= 524288) else 1
    mt_tot = mt_b_bytes + mt_a_cap * a_pkt_bytes + 2 * mt_c_cap * c_bf16_bytes
    assert mt_tot <= 524288, f"MT overflow: {mt_tot} (mt_b={mt_b_bytes}, mt_a={mt_a_cap*a_pkt_bytes}, mt_c={2*mt_c_cap*c_bf16_bytes})"

    a_i32, b_i32, c_i32 = a_pkt_bytes // 4, b_rec_bytes // 4, c_bf16_bytes // 4
    ta, tb, tc = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{c_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(
        f"// 32-core 4K-Fuse VShare {mode.upper()}: M={M} (m_blk={m_blk}x{n_mo}) N={N} K={K} (k_blk={k_blk}x{n_k}) "
        f"n_b_half={n_b_half_recs} Core={core_tot}B (a={a_core_cap},b={b_core_cap},c={c_core_cap}) "
        f"MT={mt_tot}B (mta={mt_a_cap},mtc_pair={mt_c_cap})"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    _emit_memcpy_512(L, "tile", "v3_copy_c", c_bf16_bytes)
    # A-Share layout: each core owns half_strips N-cols x 2*m_blk M-rows (m_blk local + m_blk neighbor),
    # keeping B/W 100% local and cutting vertical neighbor lock barriers by half_strips (3-4x)!
    c_row_stride_ashare = half_strips * 512
    if mode == "dense":
        _emit_unrolled_dense_uk(L, "tile", "v3_uk_mmul", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=True)
        _emit_unrolled_dense_uk(L, "tile", "v3_uk_acc", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=False)
    else:
        _emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_mmul", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=True)
        _emit_unrolled_sparse_w2_uk(L, "tile", "v3_uk_acc", k_steps, m_blk, a_strip_bytes, c_row_stride_ashare, is_mmul=False)

    total_a_iters = n_mo * n_k
    e(f"func.def inline @v3_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {a_pkt_bytes} : offset")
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
    e(f"func.def inline @v3_a_dist8(%src: channel<{ta}>, {dst8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    rs = ", ".join(f"%r{i}" for i in range(8))
    rts = ", ".join(f"read<{ta}>" for _ in range(8))
    e(f"    {rs} = channel.fanout %r : read<{ta}> -> ({rts})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_b_bcast2_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @v3_b_replay_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_mo} : index")
    for ri in range(n_b_half_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_b_half_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(n_b_half_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(n_b_half_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_b_half_recs):
        e(f"    %nx_{ri} = func.call @v3_b_bcast2_keep(%h_{ri}, %d0, %d1) : (read<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_b_half_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_b_half_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    # Fast B ingress helper for cols 0,1,6,7 (8 flat scf.for Shim MM2S strands, 0 ERT!)
    e(f"func.def inline @v3_b_ing_flat(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_half_recs} : index")
    e(f"  %step = index.constant {b_rec_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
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

    # 16 flat non-ERT pair C forward + Shim S2MM egress strands (2 * n_mo items each!)
    e(f"func.def inline @v3_c_pair_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_c_pair_egress(%src: channel<{tc}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e(f"  %step = index.constant {c_bf16_bytes} : offset")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{c_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Binding order: (%a_in, %bev_in, %bod_in, %c_out)
    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %bev_in: buffer, %bod_in: buffer, %c_out: buffer) {{")
    e("  %au, %beu, %bou, %cu = buffer.assume.noalias %a_in, %bev_in, %bod_in, %c_out : buffer, buffer, buffer, buffer")
    e("  %ag, %beg, %bog, %cg = buffer.assume.alignment %au, %beu, %bou, %cu {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mta = index.constant {mt_a_cap} : index")
    e(f"  %cap_mtbh = index.constant {n_b_half_recs} : index")
    e(f"  %cap_mtc = index.constant {mt_c_cap} : index")
    e(f"  %cap_ca = index.constant {a_core_cap} : index")
    e(f"  %cap_cb = index.constant {b_core_cap} : index")
    e(f"  %cap_cc = index.constant {c_core_cap} : index")
    e(f"  %sz_mta = index.constant {mt_a_cap * a_pkt_bytes} : offset")
    e(f"  %sz_mtbh = index.constant {mt_b_half_bytes} : offset")
    e(f"  %sz_mtc = index.constant {mt_c_cap * c_bf16_bytes} : offset")
    e(f"  %sz_ca = index.constant {a_core_cap * a_pkt_bytes} : offset")
    e(f"  %sz_cb = index.constant {b_core_cap * b_rec_bytes} : offset")
    e(f"  %sz_cc_ev = index.constant {c_core_cap * c_bf16_bytes} : offset")
    e(f"  %sz_cc_od = index.constant {c_bf16_bytes} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if 2 <= col <= 5:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mta : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<{mt_a_cap}x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap_mta : view<{mt_a_cap}x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_bev_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtbh : buffer")
        e(f"  %mt_bod_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtbh : buffer")
        e(f"  %mt_bevv_{col} = buffer.view %mt_bev_{col}[%o] : buffer -> view<{n_b_half_recs}x{b_i32}xi32>")
        e(f"  %mt_bodv_{col} = buffer.view %mt_bod_{col}[%o] : buffer -> view<{n_b_half_recs}x{b_i32}xi32>")
        e(f"  %mt_bevch_{col} = channel.bind<fifo> %mt_bevv_{col}, %cap_mtbh : view<{n_b_half_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        e(f"  %mt_bodch_{col} = channel.bind<fifo> %mt_bodv_{col}, %cap_mtbh : view<{n_b_half_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_cp_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtc : buffer")
            e(f"  %mt_cpv_{pid} = buffer.view %mt_cp_{pid}[%o] : buffer -> view<{mt_c_cap}x{c_i32}xi32>")
            e(f"  %mt_cpch_{pid} = channel.bind<fifo> %mt_cpv_{pid}, %cap_mtc : view<{mt_c_cap}x{c_i32}xi32>, index -> channel<{tc}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            # Bank-aligned layout: al, cl, bl (disjoint 16 KiB banks for vlda+vldb!)
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_ca : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {'%sz_cc_ev' if is_ev else '%sz_cc_od'} : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cb : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<{a_core_cap}x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<{b_core_cap}x{b_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap_ca : view<{a_core_cap}x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap_cb : view<{b_core_cap}x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if is_ev:
                e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<{c_core_cap}x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap_cc : view<{c_core_cap}x{c_i32}xi32>, index -> channel<{tc}>")

    a_row_stride = total_a_iters * a_pkt_bytes
    ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @v3_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @v3_a_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch8_tys}) }}")

    for col in range(8):
        t0, t1, t2, t3 = col * 4 + 0, col * 4 + 1, col * 4 + 2, col * 4 + 3
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_replay_dist2(%mt_bevch_{col}, %bch_{t0}, %bch_{t2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_replay_dist2(%mt_bodch_{col}, %bch_{t1}, %bch_{t3}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")

    # 16 flat non-ERT pair C forward + egress strands!
    pair_out_bytes = 2 * n_mo * c_bf16_bytes
    for col in range(8):
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %c_poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_c_pair_fwd(%cch_{ev_tid}, %mt_cpch_{pid}) : (channel<{tc}>, channel<{tc}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_c_pair_egress(%mt_cpch_{pid}, %cg, %c_poff_{pid}) : (channel<{tc}>, buffer, offset) }}")

    # Fast B Startup:
    #   - Cols 0,1,6,7: 8 flat scf.for Shim MM2S strands (2/2 MM2S/col, 0 ERT!)
    #   - Cols 2,3,4,5: 1 combined ev+od group per ri (ONLY n_b_half_recs waits instead of 2x, 8 tokens/wait!)
    for col in (0, 1, 6, 7):
        e(f"  %b_off_{col} = index.constant {col * mt_b_half_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_ing_flat(%beg, %b_off_{col}, %mt_bevch_{col}) : (buffer, offset, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_ing_flat(%bog, %b_off_{col}, %mt_bodch_{col}) : (buffer, offset, channel<{tb}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for ri in range(n_b_half_recs):
        toks, wrs = [], []
        for half_tag, gbuf, ch_pref in [("ev", "%beg", "%mt_bevch"), ("od", "%bog", "%mt_bodch")]:
            for col in (2, 3, 4, 5):
                g_off = col * mt_b_half_bytes + ri * b_rec_bytes
                tag = f"b_{half_tag}_{ri}_{col}"
                e(f"    %boff_{tag} = index.constant {g_off} : offset")
                e(f"    %bext_{tag} = buffer.view {gbuf}[%boff_{tag}] : buffer -> view<{b_i32}xi32>")
                e(f"    %bw_{tag}, %bv_{tag} = channel.reserve {ch_pref}_{col} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
                e(f"    %bt_{tag} = kernel.async.copy %bext_{tag} to %bv_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
                toks.append(f"%bt_{tag}")
                wrs.append(f"%bw_{tag}")
        tok_types = ", ".join(["kernel.async.token"] * len(toks))
        e(f"    %bgp_{ri} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
        e(f"    kernel.async.wait %bgp_{ri} {{newer_groups = 0}} : kernel.async.group")
        for w in wrs:
            e(f"    channel.publish {w} : write<{tb}>")
    e("  }")

    # 32 compute workers (A-Share: B/W 100% local, A shared once per ki -> 3-4x fewer vertical locks!)
    c_mhalf_off = m_blk * half_strips * 512
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            ev_tid = col * 4 + (r & ~1)
            od_tid = col * 4 + (r | 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nh = index.constant {half_strips} : index")
            e(f"    %i_apkt = scalar.constant {a_pkt_bytes} : i32")
            e(f"    %i_bpkt = scalar.constant {b_rec_bytes} : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e(f"    %i_cmh = scalar.constant {c_mhalf_off} : i32")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            e("      %a_base_idx = index.mul %mo, %nk : index")

            def _emit_ki_body(ind: str, tag: str, ki_expr: str, is_k0_static: bool) -> None:
                uk = "@v3_uk_mmul" if is_k0_static else "@v3_uk_acc"
                e(f"{ind}%ar_{tag}, %av_{tag} = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
                e(f"{ind}%a_tot_{tag} = index.add %a_base_idx, {ki_expr} : index")
                if a_core_cap == 2:
                    e(f"{ind}%a_sl_{tag} = index.rem %a_tot_{tag}, %c2 : index")
                    e(f"{ind}%a_sl_i_{tag} = index.cast %a_sl_{tag} : index to i32")
                    e(f"{ind}%a_slot_off_{tag} = scalar.muli %a_sl_i_{tag}, %i_apkt : i32")
                else:
                    e(f"{ind}%a_slot_off_{tag} = scalar.constant 0 : i32")
                e(f"{ind}%ws_{tag}, %wsv_{tag} = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e(f"{ind}channel.publish %ws_{tag} : write<tile<1xi32>>")
                e(f"{ind}%rs_{tag}, %rsv_{tag} = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                if is_k0_static and is_ev:
                    e(f"{ind}%cw0, %cv0 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e(f"{ind}%b_k_base_{tag} = index.mul %a_tot_{tag}, %nh : index")
                for gi in range(half_strips):
                    gt = f"{tag}_g{gi}"
                    e(f"{ind}%br_{gt}, %bv_{gt} = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
                    if b_core_cap == 2:
                        if half_strips % 2 == 0:
                            e(f"{ind}%b_slot_off_{gt} = scalar.constant {(gi % 2) * b_rec_bytes} : i32")
                        else:
                            e(f"{ind}%gi_c_{gt} = index.constant {gi} : index")
                            e(f"{ind}%b_tot_{gt} = index.add %b_k_base_{tag}, %gi_c_{gt} : index")
                            e(f"{ind}%b_sl_{gt} = index.rem %b_tot_{gt}, %c2 : index")
                            e(f"{ind}%b_sl_i_{gt} = index.cast %b_sl_{gt} : index to i32")
                            e(f"{ind}%b_slot_off_{gt} = scalar.muli %b_sl_i_{gt}, %i_bpkt : i32")
                    else:
                        e(f"{ind}%b_slot_off_{gt} = scalar.constant 0 : i32")
                    e(f"{ind}%c_m0_{gt} = scalar.constant {gi * 512} : i32")
                    e(f"{ind}%c_m1_{gt} = scalar.constant {gi * 512 + c_mhalf_off} : i32")
                    if mode == "dense":
                        if is_ev:
                            e(f"{ind}low.invoke {uk}(%al_{ev_tid}, %a_slot_off_{tag}, %bl_{tid}, %b_slot_off_{gt}, %cl_{tid}, %c_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                            e(f"{ind}low.invoke {uk}(%al_{od_tid}, %a_slot_off_{tag}, %bl_{tid}, %b_slot_off_{gt}, %cl_{tid}, %c_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                        else:
                            e(f"{ind}low.invoke {uk}(%al_{od_tid}, %a_slot_off_{tag}, %bl_{tid}, %b_slot_off_{gt}, %cl_{tid}, %c_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                            e(f"{ind}low.invoke {uk}(%al_{ev_tid}, %a_slot_off_{tag}, %bl_{tid}, %b_slot_off_{gt}, %cl_{tid}, %c_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                    else:
                        if is_ev:
                            e(f"{ind}low.invoke {uk}(%bl_{tid}, %b_slot_off_{gt}, %al_{ev_tid}, %a_slot_off_{tag}, %cl_{tid}, %c_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                            e(f"{ind}low.invoke {uk}(%bl_{tid}, %b_slot_off_{gt}, %al_{od_tid}, %a_slot_off_{tag}, %cl_{tid}, %c_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                        else:
                            e(f"{ind}low.invoke {uk}(%bl_{tid}, %b_slot_off_{gt}, %al_{od_tid}, %a_slot_off_{tag}, %cl_{tid}, %c_m1_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                            e(f"{ind}low.invoke {uk}(%bl_{tid}, %b_slot_off_{gt}, %al_{ev_tid}, %a_slot_off_{tag}, %cl_{tid}, %c_m0_{gt}) : (buffer, i32, buffer, i32, buffer, i32)")
                    e(f"{ind}channel.release %br_{gt} : read<{tb}>")
                e(f"{ind}channel.release %rs_{tag} : read<tile<1xi32>>")
                e(f"{ind}%wd_{tag}, %wdv_{tag} = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e(f"{ind}channel.publish %wd_{tag} : write<tile<1xi32>>")
                e(f"{ind}%rd_{tag}, %rdv_{tag} = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"{ind}channel.release %rd_{tag} : read<tile<1xi32>>")
                e(f"{ind}channel.release %ar_{tag} : read<{ta}>")

            # Peel ki == 0 to eliminate scf.if %is_k0 inside the inner gi loop!
            _emit_ki_body("      ", "k0", "%c0", True)
            if n_k > 1:
                e("      scf.for %ki = [%c1 to %nk step %c1] {")
                _emit_ki_body("        ", "kn", "%ki", False)
                e("      }")
            # Coalesced pair C egress: with c_core_cap=2, slot 0 = C_ev, slot 1 = C_od (0 stall before copy!)
            if is_ev:
                e(f"      %i_c_copy_off = scalar.constant {c_bf16_bytes if c_core_cap == 2 else 0} : i32")
                e(f"      channel.publish %cw0 : write<{tc}>")
                e(f"      %cw1, %cv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e(f"      %rc_od, %rc_odv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      low.invoke @v3_copy_c(%cl_{peer_tid}, %cl_{tid}, %i_c_copy_off) : (buffer, buffer, i32)")
                e("      channel.release %rc_od : read<tile<1xi32>>")
                e(f"      %wd_c, %wd_cv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wd_c : write<tile<1xi32>>")
                e(f"      channel.publish %cw1 : write<{tc}>")
            else:
                e(f"      %ws_c, %ws_cv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %ws_c : write<tile<1xi32>>")
                e(f"      %rd_c, %rd_cv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rd_c : read<tile<1xi32>>")
            e("    }")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)


def generate_4k_dense_vshare(
    M: int = 8192,
    N: int = 1024,
    K: int = 3072,
    m_blk: int = 4,
    k_blk: int = 256,
    kernel_name: str = "nc16_4k_dense_v3_m8192_n1024_k3072",
    core_cap_limit: int = 64768,
) -> str:
    return _generate_vshare_gemm_common(
        "dense", M, N, K, m_blk, k_blk, kernel_name, core_cap_limit=core_cap_limit
    )


def generate_4k_sparse_w2_vshare(
    M: int = 7680,
    N: int = 768,
    K: int = 4096,
    m_blk: int = 6,
    k_blk: int = 256,
    kernel_name: str = "nc16_4k_w2_v3_m7680_n768_k4096",
) -> str:
    return _generate_vshare_gemm_common("sparse", M, N, K, m_blk, k_blk, kernel_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        # Strike 5 high-utilization dense N=768 (m_blk=3, k_blk=384 -> B/MMA=6.00 vs 9.00, a=2, b=2, Bank-3 disjoint!)
        # Exact multiples of M_tile=192 for both 72L prefill AND #1085 grouped multi-expert slabs (M=1920..49152)!
        ("nc16_4k_dense_m1920_n768_k3072", generate_4k_dense_vshare(1920, 768, 3072, 3, 384, "nc16_4k_dense_m1920_n768_k3072")),
        ("nc16_4k_dense_m3840_n768_k3072", generate_4k_dense_vshare(3840, 768, 3072, 3, 384, "nc16_4k_dense_m3840_n768_k3072")),
        ("nc16_4k_dense_m15360_n768_k3072", generate_4k_dense_vshare(15360, 768, 3072, 3, 384, "nc16_4k_dense_m15360_n768_k3072")),
        ("nc16_4k_dense_m30720_n768_k3072", generate_4k_dense_vshare(30720, 768, 3072, 3, 384, "nc16_4k_dense_m30720_n768_k3072")),
        ("nc16_4k_dense_m49152_n768_k3072", generate_4k_dense_vshare(49152, 768, 3072, 3, 384, "nc16_4k_dense_m49152_n768_k3072")),
        # Legacy N=1024 shapes retained for clean A/B comparison
        ("nc16_4k_dense_m4096_n1024_k3072", generate_4k_dense_vshare(4096, 1024, 3072, 2, 512, "nc16_4k_dense_m4096_n1024_k3072")),
        ("nc16_4k_dense_m16384_n1024_k3072", generate_4k_dense_vshare(16384, 1024, 3072, 2, 512, "nc16_4k_dense_m16384_n1024_k3072")),
        ("nc16_4k_dense_m32768_n1024_k3072", generate_4k_dense_vshare(32768, 1024, 3072, 2, 512, "nc16_4k_dense_m32768_n1024_k3072")),
        ("nc16_4k_dense_m49152_n1024_k3072", generate_4k_dense_vshare(49152, 1024, 3072, 2, 512, "nc16_4k_dense_m49152_n1024_k3072")),
        ("nc16_4k_w2_m3840_n768_k4096", generate_4k_sparse_w2_vshare(3840, 768, 4096, 3, 512, "nc16_4k_w2_m3840_n768_k4096")),
        ("nc16_4k_w2_m15360_n768_k4096", generate_4k_sparse_w2_vshare(15360, 768, 4096, 3, 512, "nc16_4k_w2_m15360_n768_k4096")),
        ("nc16_4k_w2_m30720_n768_k4096", generate_4k_sparse_w2_vshare(30720, 768, 4096, 3, 512, "nc16_4k_w2_m30720_n768_k4096")),
        ("nc16_4k_w2_m61440_n768_k4096", generate_4k_sparse_w2_vshare(61440, 768, 4096, 3, 512, "nc16_4k_w2_m61440_n768_k4096")),
    ]
    for name, src in specs:
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
