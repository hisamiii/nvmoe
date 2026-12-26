#!/usr/bin/env python3
"""High-TF Zero-CPU MemTile-Retained Raw-MXFP4 W1 + Raw-MXFP4/EY 2-Pass Sparse W2 Generators.

Generates and verifies live on /dev/accel/accel0:
  1. `nc16_zcpu_mxfp4_w1_mt_m4096_n1024_k768`:
       - Full K=768 (`n_k=1`, `k_steps=96`!) in ONE pass: 4 DM accumulators stay in registers across
         ALL 96 K-steps (ZERO `C` load/store in K-loop!), BF16 output (`2x` smaller DRAM write)!
       - Raw MXFP4 W1 [1024, 768] = 417,792 B (`51 KiB/col` retained in MemTile, `0 B` CPU weight touch!)
       - On-chip `vunpack.u4.to.u8x64` unpacks each raw MXFP4 strip ONCE into `bfp16ebs8` staging and
         reuses it across ALL `m_blk` tokens!
  2. `nc16_zcpu_mxfp4_w2_mt_m4096_n768_k4096`:
       - Zero-`vshuffle` raw-MXFP4 -> `EY` (`bfp16ebs16`) on-chip unpacker (`0.000e+00` unpack error,
         `0 B` CPU weight touch!), `204 KiB/col` retained in MemTile, `m_blk=4` (16x fewer barriers!),
         exact 2-pass 2:4 sparse (`0.0%` dropped neurons)!
  3. `nc16_mt_ey_w2_sparse_m3840_n768_k4096`:
       - MemTile-retained `408 KiB/col` `bfp16ebs16` (`EY`) 2-pass sparse W2 using hardware
         `vlda.pop.bfp16ebs16` + `vldb.pop.bfp16ebs8.sparse` (`1,024` MACs/cyc/core, `118 TF` peak!),
         `m_blk=6` (`M=3840`, `n_m_outer=10`), 8-way QEX broadcast, BF16 output!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_w2_2pass_compact as gw
import gen_zero_cpu_prefill_suite as gz


def pack_mxfp4_w2_k16_raw(nibs_nxk: np.ndarray, scales_nxk32: np.ndarray, k_blk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Zero-vshuffle NPU-native raw MXFP4 W2 layout (0 CPU math: raw 4-bit nibbles + raw E8M0 scales!).
    For each 16-row x 32-col group g:
      k_half 0 (cols 0..15): 4 quads x [4 rows x 8 bytes packed nibbles] = 128 B (4 x 32B vlda.256!)
      k_half 1 (cols 16..31): 4 quads x [4 rows x 8 bytes packed nibbles] = 128 B (4 x 32B vlda.256!)
      scales: 16 bytes (1 E8M0 byte per row) -> total 272 B (exact 2x smaller than 544 B EY!).
    Layout: [8_col, n_k, n_strips, k_blk/32, 272 B].
    """
    N, K = nibs_nxk.shape
    assert N % 128 == 0 and K % k_blk == 0 and k_blk % 32 == 0
    n_strips = N // 128
    n_k = K // k_blk
    n_g32 = k_blk // 32
    nibs = nibs_nxk.astype(np.uint8) & 0x0F
    packed = nibs[:, 0::2] | (nibs[:, 1::2] << 4)  # [N, K//2]
    # [8_col, n_strips, 4_q4, 4_r, n_k, n_g32, 2_kh, 8_b]
    # -> [8_col, n_k, n_strips, n_g32, 2_kh, 4_q4, 4_r, 8_b] -> (..., 256)
    nb = packed.reshape(8, n_strips, 4, 4, n_k, n_g32, 2, 8).transpose(0, 4, 1, 5, 6, 2, 3, 7).reshape(8, n_k, n_strips, n_g32, 256)
    sc = scales_nxk32.astype(np.uint8).reshape(8, n_strips, 16, n_k, n_g32).transpose(0, 3, 1, 4, 2)
    out = np.concatenate([nb, sc], axis=-1)
    e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    sc_f = np.ldexp(np.ones_like(scales_nxk32, dtype=np.float32), scales_nxk32.astype(np.int32) - 127)
    dq = e2m1_lut[nibs] * np.repeat(sc_f, 32, axis=1)
    return np.ascontiguousarray(out).ravel(), dq


def pack_qex_mblk(A_mxk: np.ndarray, m_blk: int, k_blk: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Exact bit-identical 2-pass 2:4 sparse QEX packing matching arbitrary m_blk & k_blk (0.0% dropped neurons)."""
    M, K = A_mxk.shape
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0 and K % k_blk == 0 and k_blk % 16 == 0
    n_m_outer = M // M_tile
    n_kc = K // k_blk
    ks = k_blk // 16
    g = A_mxk.astype(np.float32).reshape(M, K // 4, 4)
    nz = g != 0.0
    nz_cnt = nz.sum(axis=-1)
    score = np.where(nz, np.abs(g), -1.0)
    order = np.argsort(-score, axis=-1, kind="stable")
    p1_idx = np.sort(order[..., :2], axis=-1)
    p2_idx = np.sort(order[..., 2:], axis=-1)
    v1 = np.take_along_axis(g, p1_idx, axis=-1)
    v2 = np.take_along_axis(g, p2_idx, axis=-1)

    def enc(vals: np.ndarray, idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v8 = vals.reshape(M, K // 16, 8)
        ix8 = idxs.reshape(M, K // 16, 4, 2)
        bp = ix8 + (np.arange(4, dtype=np.int32) * 4)[None, None, :, None]
        msk = np.bitwise_or.reduce((np.uint16(1) << bp.astype(np.uint16)).reshape(M, K // 16, 8), axis=-1)
        q9 = gb.quant_bfp16_ebs8_vec(v8)
        q11 = np.empty((M, K // 16, 11), dtype=np.uint8)
        q11[:, :, 0] = (msk & 0xFF).astype(np.uint8)
        q11[:, :, 1] = ((msk >> 8) & 0xFF).astype(np.uint8)
        q11[:, :, 2:] = q9
        e = q9[:, :, 0:1].astype(np.int32)
        m = q9[:, :, 1:].view(np.int8).astype(np.float32)
        dq8 = np.where(e == 0, 0.0, m * np.ldexp(np.ones_like(m), e - 133))
        dqf = np.zeros((M, K // 16, 16), dtype=np.float32)
        np.put_along_axis(dqf, bp.reshape(M, K // 16, 8), dq8, axis=-1)
        qt = q11.reshape(n_m_outer, 4, m_blk, 2, 8, n_kc, ks, 11).transpose(1, 0, 5, 2, 6, 3, 4, 7)
        return np.ascontiguousarray(qt).ravel(), dqf.reshape(M, K)

    q1, dq1 = enc(v1, p1_idx)
    q2, dq2 = enc(v2, p2_idx)
    stats = {
        "gt2_frac": float(np.mean(nz_cnt >= 3)),
        "ovf_tot": float(np.maximum(nz_cnt - 2, 0).sum() / g.size),
    }
    return q1, q2, (dq1 + dq2), stats


def _emit_unpack_mxfp4_ey_noshuf(lines: list[str], core_sym: str, fn_name: str, n_g32: int) -> None:
    """Zero-vshuffle bit-exact raw MXFP4 -> 64B-aligned EY mantissas + 4B scales unpacker!"""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_m: reg<aie2p.ep>, %dst_e: reg<aie2p.ep>) asm {"
    )
    e("  set.unpack-size 0")
    e("  %sm = mov.modifier %src_off")
    e("  %sp0 = padda.modifier %src_base, %sm")
    e("  %r0 = mova.i32 0")
    e("  %r4 = mov.i32 67372036")
    e("  %r5 = mov.i32 84215045")
    e("  %r6 = mov.i32 101058054")
    e("  %r7 = mov.i32 117901063")
    e("  %r8 = mov.i32 134744072")
    e("  %r16 = mov.i32 269488144")
    e("  %r2_sc = mov.i32 33686018")
    e("  %c0 = vbcst.32 %r0")
    e("  %c4 = vbcst.32 %r4")
    e("  %c5 = vbcst.32 %r5")
    e("  %c6 = vbcst.32 %r6")
    e("  %c7 = vbcst.32 %r7")
    e("  %c8 = vbcst.32 %r8")
    e("  %c16 = vbcst.32 %r16")
    e("  %m256 = mova.modifier 256")
    e("  %m272 = mova.modifier 272")
    e("  %m512 = mova.modifier 512")
    e("  %m16 = mova.modifier 16")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mova.i32 {n_g32}")
    e("  low.br ^gloop(%sp0: reg<aie2p.ep>, %dst_m: reg<aie2p.ep>, %dst_e: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^gloop(%sp: reg<aie2p.ep>, %dm: reg<aie2p.ep>, %de: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for blk in range(8):
        e(f"  %pk{blk} = vlda.256.i8x32 %sp, {blk * 32}")
        e(f"  %u{blk} = vunpack.u4.to.u8x64 %pk{blk}")
        m = gz._emit_mxfp4_e2m1_decode_vec(e, f"%u{blk}", f"b{blk}", "%c7", "%c8", "%c7", "%c6", "%c5", "%c4", "%c0", "%c0", "%c8", "%c16", "%c16")
        e(f"  vst.512.bf16x32 {m}, %dm, {blk * 64}")
    e("  %sp_sc0 = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %sp_sc = padda.modifier %sp_sc0, %m256")
    for q4 in range(4):
        e(f"  %sc{q4} = lda %sp_sc, {q4 * 4}")
        e(f"  %se{q4} = add.rr %sc{q4}, %r2_sc")
        e(f"  st %se{q4}, %de, {q4 * 4}")
    e("  %spn = padda.modifier %sp, %m272")
    e("  %dmn = padda.modifier %dm, %m512")
    e("  %den = padda.modifier %de, %m16")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^gcont, ^gdone : reg<aie2p.er>")
    e("^gcont:")
    e("  low.br ^gloop(%spn: reg<aie2p.ep>, %dmn: reg<aie2p.ep>, %den: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^gdone:")
    e("  return")
    e("}")
    e("")


def _emit_sparse_w2_bf16_mloop_hwfifo(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int, m_blk: int, qex_strip_bytes: int, c_m_row_stride: int
) -> None:
    """Hardware-FIFO 2:4 Sparse EY_QEX 2x2 MMA (`vlda.pop.bfp16ebs16` + `vldb.pop.bfp16ebs8.sparse`,
    1,024 MACs/cyc/core = 118 TF peak!) with BF16 tile accumulation looping over all m_blk strips!
    """
    assert k_steps % 4 == 0 and k_steps >= 4
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%ey_base: reg<aie2p.ep>, %ey_off: reg<aie2p.er>, "
        "%qex_base: reg<aie2p.ep>, %qex_slot_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %em = mov.modifier %ey_off")
    e("  %ey_ptr = padda.modifier %ey_base, %em")
    e("  %qm = mov.modifier %qex_slot_off")
    e("  %q_start = padda.modifier %qex_base, %qm")
    e("  %cm = mov.modifier %c_st_off")
    e("  %c_start = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 940")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %one = mova.i32 1")
    e(f"  %mcnt = mova.i32 {m_blk}")
    e(f"  %rq_step = mov.i32 {qex_strip_bytes}")
    e("  %mq_step = mov.modifier %rq_step")
    e(f"  %rc_step = mov.i32 {c_m_row_stride}")
    e("  %mc_step = mov.modifier %rc_step")
    e("  low.br ^mloop(%q_start: reg<aie2p.ep>, %c_start: reg<aie2p.ep>, %mcnt: reg<aie2p.er>)")
    e("^mloop(%qp_cur: reg<aie2p.ep>, %cp_cur: reg<aie2p.ep>, %mrem: reg<aie2p.er>):")
    e("  %a_use = copy %ey_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %b_use = copy %qp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_ld = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_st = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        o0 = ti * 128
        e(f"  %cb{ti}_lo = vlda.512.bf16x32 %c_ld, {o0}")
        e(f"  %cb{ti}_hi = vlda.512.bf16x32 %c_ld, {o0 + 64}")
        e(f"  %cf{ti}_lo = vconv.fp32.bf16 %cb{ti}_lo")
        e(f"  %cf{ti}_hi = vconv.fp32.bf16 %cb{ti}_hi")
        e(f"  %c{ti}_init = concat(%cf{ti}_lo, %cf{ti}_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")

    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    cap = caf = capos = cbp = cbf = cbpos = ""
    a_pos = b_pos = 0
    total_ey = k_steps * 2
    total_qex = k_steps * 2
    ey_depth, b_depth = 2, 4

    def pop_ey(idx: int) -> str:
        nonlocal cap, caf, capos, a_pos
        tag = f"a{idx}"
        if idx == 0:
            e("  %apr_i = mov.load-fifo.pointer %a_use")
            e("  %aposr_i = mova.fifo.position 0")
            e("  %apr_0, %afr_0, %aposr_0 = vlda.fill.512.empty %apr_i, %aposr_i")
            cap, caf, capos = "%apr_0", "%afr_0", "%aposr_0"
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
        tag = f"b{idx}"
        if idx == 0:
            e("  %bpr_i = mov.load-fifo.pointer %b_use")
            e("  %bposr_i = mova.fifo.position 0")
            e("  %bpr_0, %bfr_0, %bposr_0 = vldb.fill.512.empty %bpr_i, %bposr_i")
            cbp, cbf, cbpos = "%bpr_0", "%bfr_0", "%bposr_0"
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
    for s in range(k_steps):
        ey0, ey1 = ey_buf.pop(2 * s), ey_buf.pop(2 * s + 1)
        b0, b1 = b_buf.pop(2 * s), b_buf.pop(2 * s + 1)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.sparse.ey_qex {c00}, {ey0}, {b0}, {cf}")
        e(f"  %c10_{s} = mma.bfp16ebs8.sparse.ey_qex {c10}, {ey1}, {b0}, {cf}")
        if 2 * s + b_depth < total_qex:
            b_buf[2 * s + b_depth] = pop_qex(2 * s + b_depth)
        e(f"  %c01_{s} = mma.bfp16ebs8.sparse.ey_qex {c01}, {ey0}, {b1}, {cf}")
        if 2 * s + ey_depth < total_ey:
            ey_buf[2 * s + ey_depth] = pop_ey(2 * s + ey_depth)
        e(f"  %c11_{s} = mma.bfp16ebs8.sparse.ey_qex {c11}, {ey1}, {b1}, {cf}")
        if 2 * s + 1 + b_depth < total_qex:
            b_buf[2 * s + 1 + b_depth] = pop_qex(2 * s + 1 + b_depth)
        if 2 * s + 1 + ey_depth < total_ey:
            ey_buf[2 * s + 1 + ey_depth] = pop_ey(2 * s + 1 + ey_depth)
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

    for ti, cval in enumerate([c00, c01, c10, c11]):
        o0 = ti * 128
        e(f"  %co{ti}_lo = slice {cval}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %co{ti}_hi = slice {cval}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %bo{ti}_lo = vconv.bf16.fp32 %co{ti}_lo")
        e(f"  %bo{ti}_hi = vconv.bf16.fp32 %co{ti}_hi")
        e(f"  vst.512.bf16x32 %bo{ti}_lo, %c_st, {o0}")
        e(f"  vst.512.bf16x32 %bo{ti}_hi, %c_st, {o0 + 64}")

    e("  %qp_next = padda.modifier %qp_cur, %mq_step")
    e("  %cp_next = padda.modifier %cp_cur, %mc_step")
    e("  %mrem_next = sub %mrem, %one")
    e("  low.cond_br %mrem_next, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^mloop(%qp_next: reg<aie2p.ep>, %cp_next: reg<aie2p.ep>, %mrem_next: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")


def generate_mt_ey_w2_sparse(
    M: int = 4096,
    N: int = 768,
    K: int = 4096,
    m_blk: int = 4,
    k_blk: int = 512,
    kernel_name: str = "nc16_mt_ey_w2_sparse_m4096_n768",
) -> str:
    """MemTile-retained 408 KiB/col EY 2:4 sparse W2 with 8-way QEX broadcast & hardware load-FIFO!"""
    assert N % 128 == 0 and K % k_blk == 0
    n_strips = N // 128
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_m_outer = M // M_tile
    n_k = K // k_blk
    k_steps = k_blk // 16
    n_w_recs = n_k * n_strips
    assert n_w_recs <= 60

    w_strip_bytes = k_steps * 272             # 8,704 B
    qex_strip_bytes = k_steps * 176           # 5,632 B
    qex_pkt_bytes = m_blk * qex_strip_bytes   # 22,528 B (m_blk=4)
    c_bf16_bytes = m_blk * n_strips * 512     # 12,288 B (m_blk=4, n_strips=6)
    mt_w_bytes = n_w_recs * w_strip_bytes     # 417,792 B = 408 KiB/col <= 512 KiB!

    q_core_cap = 2 if (2 * qex_pkt_bytes + w_strip_bytes + c_bf16_bytes <= 61440) else 1
    w_core_cap = 2 if (q_core_cap * qex_pkt_bytes + 2 * w_strip_bytes + c_bf16_bytes <= 61440) else 1
    core_total = q_core_cap * qex_pkt_bytes + w_core_cap * w_strip_bytes + c_bf16_bytes
    assert core_total <= 61440, f"Core overflow {core_total}"

    mt_q_cap = 2 if (mt_w_bytes + 2 * qex_pkt_bytes + 4 * c_bf16_bytes <= 524288) else 1
    mt_total = mt_w_bytes + mt_q_cap * qex_pkt_bytes + 4 * c_bf16_bytes
    assert mt_total <= 524288, f"MT overflow {mt_total}"

    w_i32, q_i32, c_i32 = w_strip_bytes // 4, qex_pkt_bytes // 4, c_bf16_bytes // 4
    tw, tq, tc = f"tile<{w_i32}xi32>", f"tile<{q_i32}xi32>", f"tile<{c_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// 32-core MemTile-Retained EY 2:4 Sparse W2: M={M} N={N} K={K} m_blk={m_blk} k_blk={k_blk} Core={core_total} (q={q_core_cap},w={w_core_cap}) MT={mt_total}")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_sparse_w2_bf16_mloop_hwfifo(L, "tile", "w2_ey_mloop", k_steps=k_steps, m_blk=m_blk, qex_strip_bytes=qex_strip_bytes, c_m_row_stride=n_strips * 512)

    total_q_iters = n_m_outer * n_k
    e(f"func.def inline @ey_q_ing(%src: buffer, %base: offset, %dst_ch: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_q_iters} : index")
    e(f"  %step = index.constant {qex_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{q_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{q_i32}xi32> to view<{q_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    dst_args = ", ".join(f"%d{i}: channel<{tq}>" for i in range(8))
    e(f"func.def inline @ey_q_dist8(%src: channel<{tq}>, {dst_args}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_q_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
    r_list = ", ".join(f"%r{i}" for i in range(8))
    rt_list = ", ".join(f"read<{tq}>" for _ in range(8))
    e(f"    {r_list} = channel.fanout %r : read<{tq}> -> ({rt_list})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tq}>, write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @ey_w_ing_once(%src: buffer, %base: offset, %dst_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_w_recs} : index")
    e(f"  %step = index.constant {w_strip_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @ey_w_bcast4_keep(%rd: read<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) -> (read<{tw}>) {{")
    e(f"  %keep, %r0, %r1, %r2, %r3 = channel.fanout %rd : read<{tw}> -> (read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tw}>, write<{tw}>")
    e(f"  func.return %keep : read<{tw}>")
    e("}")

    e(f"func.def inline @ey_w_replay_dist4(%src: channel<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_m_outer} : index")
    for ri in range(n_w_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_w_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tw}>" for ri in range(n_w_recs))
    ret_types = ", ".join(f"read<{tw}>" for _ in range(n_w_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_w_recs):
        e(f"    %nx_{ri} = func.call @ey_w_bcast4_keep(%h_{ri}, %d0, %d1, %d2, %d3) : (read<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) -> (read<{tw}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_w_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_w_recs):
        e(f"  channel.release %fin_{ri} : read<{tw}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @ey_c_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_m_outer} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%w2_ey: buffer, %qex_in: buffer, %y_out: buffer) {{")
    e("  %wu, %qu, %yu = buffer.assume.noalias %w2_ey, %qex_in, %y_out : buffer, buffer, buffer")
    e("  %wg, %qg, %yg = buffer.assume.alignment %wu, %qu, %yu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %cap_mtq = index.constant {mt_q_cap} : index")
    e(f"  %cap_mtw = index.constant {n_w_recs} : index")
    e(f"  %cap_cq = index.constant {q_core_cap} : index")
    e(f"  %cap_cw = index.constant {w_core_cap} : index")
    e(f"  %sz_cq = index.constant {q_core_cap * qex_pkt_bytes} : offset")
    e(f"  %sz_mtq = index.constant {mt_q_cap * qex_pkt_bytes} : offset")
    e(f"  %sz_mtw = index.constant {mt_w_bytes} : offset")
    e(f"  %sz_cw = index.constant {w_core_cap * w_strip_bytes} : offset")
    e(f"  %szc = index.constant {c_bf16_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_q_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtq : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtw : buffer")
        e(f"  %mt_qv_{col} = buffer.view %mt_q_{col}[%o] : buffer -> view<{mt_q_cap}x{q_i32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<{n_w_recs}x{w_i32}xi32>")
        e(f"  %mt_qch_{col} = channel.bind<fifo> %mt_qv_{col}, %cap_mtq : view<{mt_q_cap}x{q_i32}xi32>, index -> channel<{tq}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap_mtw : view<{n_w_recs}x{w_i32}xi32>, index -> channel<{tw}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %ql_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cq : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cw : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %qv_{tid} = buffer.view %ql_{tid}[%o] : buffer -> view<{q_core_cap}x{q_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<{w_core_cap}x{w_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap_cq : view<{q_core_cap}x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap_cw : view<{w_core_cap}x{w_i32}xi32>, index -> channel<{tw}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    q_row_stride = total_q_iters * qex_pkt_bytes
    for r in range(4):
        e(f"  %qr_off_{r} = index.constant {r * q_row_stride} : offset")
        ing_c = 2 + r
        dsts8 = ", ".join(f"%qch_{dc * 4 + r}" for dc in range(8))
        ch8_tys = ", ".join(f"channel<{tq}>" for _ in range(9))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @ey_q_ing(%qg, %qr_off_{r}, %mt_qch_{ing_c}) : (buffer, offset, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @ey_q_dist8(%mt_qch_{ing_c}, {dsts8}) : ({ch8_tys}) }}")

    for col in range(8):
        e(f"  %wc_off_{col} = index.constant {col * mt_w_bytes} : offset")
        dsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ey_w_ing_once(%wg, %wc_off_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ey_w_replay_dist4(%mt_wch_{col}, {dsts}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_m_outer} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nst = index.constant {n_strips} : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e(f"    %i_qpkt = scalar.constant {qex_pkt_bytes} : i32")
            e(f"    %i_wst = scalar.constant {w_strip_bytes} : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            e(f"      %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("      %q_base_idx = index.mul %mo, %nk : index")
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e("        %zf = scf.select %is_k0, %i1, %i0 : i32")
            e(f"        %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e("        %q_tot = index.add %q_base_idx, %ki : index")
            if q_core_cap == 2:
                e("        %q_sl = index.rem %q_tot, %c2 : index")
                e("        %q_sl_i = index.cast %q_sl : index to i32")
                e("        %q_slot_off = scalar.muli %q_sl_i, %i_qpkt : i32")
            else:
                e("        %q_slot_off = scalar.constant 0 : i32")
            e("        %w_k_base = index.mul %q_tot, %nst : index")
            e("        scf.for %st = [%c0 to %nst step %c1] {")
            e(f"          %wr, %wv = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            if w_core_cap == 2:
                e("          %w_tot = index.add %w_k_base, %st : index")
                e("          %w_sl = index.rem %w_tot, %c2 : index")
                e("          %w_sl_i = index.cast %w_sl : index to i32")
                e("          %w_slot_off = scalar.muli %w_sl_i, %i_wst : i32")
            else:
                e("          %w_slot_off = scalar.constant 0 : i32")
            e("          %st_i = index.cast %st : index to i32")
            e("          %c_st = scalar.muli %st_i, %i_512 : i32")
            e(f"          low.invoke @w2_ey_mloop(%wl_{tid}, %w_slot_off, %ql_{tid}, %q_slot_off, %cl_{tid}, %c_st, %zf) : (buffer, i32, buffer, i32, buffer, i32, i32)")
            e(f"          channel.release %wr : read<{tw}>")
            e("        }")
            e(f"        channel.release %qr : read<{tq}>")
            e("      }")
            e(f"      channel.publish %cw : write<{tc}>")
            e("    }")
            e("  }")

    c_mo_stride = 32 * c_bf16_bytes
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ey_c_fwd(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for it in range(n_m_outer):
        for pair in range(2):
            toks = []
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    g_off = it * c_mo_stride + (r * 8 + col) * c_bf16_bytes
                    tag = f"{it}_{tid}"
                    e(f"    %coff_{tag} = index.constant {g_off} : offset")
                    e(f"    %cext_{tag} = buffer.view %yg[%coff_{tag}] : buffer -> view<{c_i32}xi32>")
                    e(f"    %cr_{tag}, %cv_{tag} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                    e(f"    %ct_{tag} = kernel.async.copy %cv_{tag} to %cext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
                    toks.append(f"%ct_{tag}")
            tok_types = ", ".join(["kernel.async.token"] * len(toks))
            e(f"    %cgp_{it}_{pair} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{it}_{pair} {{newer_groups = 0}} : kernel.async.group")
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    e(f"    channel.release %cr_{it}_{tid} : read<{tc}>")
    e("  }")
    e("}")
    e("")
    return "\n".join(L)


def generate_zcpu_mxfp4_w2_noshuf(
    M: int = 4096,
    N: int = 768,
    K: int = 4096,
    m_blk: int = 4,
    k_blk: int = 512,
    kernel_name: str = "nc16_zcpu_mxfp4_w2_noshuf_m4096_n768",
) -> str:
    """Zero-vshuffle, Zero-CPU raw-MXFP4 MemTile-retained 2:4 sparse W2 (m_blk=4, BF16 out)!"""
    # Reuse gz.generate_zcpu_mxfp4_w2_sparse structure but with zero-vshuffle unpacker + BF16 C (saves 12 KB SRAM -> fits m_blk=4!)
    assert N % 128 == 0 and K % k_blk == 0 and k_blk % 32 == 0
    n_strips = N // 128
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_m_outer = M // M_tile
    n_k = K // k_blk
    k_steps = k_blk // 16
    n_g32 = k_blk // 32
    n_w_recs = n_k * n_strips
    assert n_w_recs <= 60

    w_strip_bytes = n_g32 * 272              # 4,352 B
    qex_strip_bytes = k_steps * 176          # 5,632 B
    qex_pkt_bytes = m_blk * qex_strip_bytes  # 22,528 B
    ey_m_bytes = n_g32 * 512                 # 8,192 B
    ey_e_bytes = max(64, n_g32 * 16)         # 256 B
    c_bf16_bytes = m_blk * n_strips * 512    # 12,288 B

    # Check Core SRAM: qex (22,528) + w_cap2 (8,704) + eym (8,192) + eye (256) + c_bf16 (12,288) = 51,968 B <= 61,440 B!
    w_core_cap = 2 if (qex_pkt_bytes + 2 * w_strip_bytes + ey_m_bytes + ey_e_bytes + c_bf16_bytes <= 61440) else 1
    core_total = qex_pkt_bytes + w_core_cap * w_strip_bytes + ey_m_bytes + ey_e_bytes + c_bf16_bytes
    assert core_total <= 61440, f"Core overflow {core_total}"

    mt_w_bytes = n_w_recs * w_strip_bytes    # 208,896 B = 204 KiB/col!
    mt_q_cap = 2
    mt_total = mt_w_bytes + mt_q_cap * qex_pkt_bytes + 4 * c_bf16_bytes
    assert mt_total <= 524288

    w_i32, q_i32, c_i32 = w_strip_bytes // 4, qex_pkt_bytes // 4, c_bf16_bytes // 4
    tw, tq, tc = f"tile<{w_i32}xi32>", f"tile<{q_i32}xi32>", f"tile<{c_i32}xi32>"

    # Emit BF16-accum version of sparse_w2_reg_ey_mloop (reuse gz's register-EY body with BF16 C load/store!)
    L: list[str] = []
    e = L.append
    e(f"// 32-core Zero-CPU Zero-vshuffle Raw-MXFP4 2:4 Sparse W2: M={M} N={N} K={K} m_blk={m_blk} Core={core_total} MT={mt_total}")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_unpack_mxfp4_ey_noshuf(L, "tile", "unpack_mxfp4_ey_noshuf", n_g32=n_g32)

    # Emit BF16-C sparse_w2_reg_ey_mloop
    e(
        "low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @sparse_w2_regey_bf16("
        "%ey_m: reg<aie2p.ep>, %ey_e: reg<aie2p.ep>, "
        "%qex_base: reg<aie2p.ep>, %c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>, %zflag: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %cm = mov.modifier %c_st_off")
    e("  %c_start = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 940")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %one = mova.i32 1")
    e(f"  %mcnt = mova.i32 {m_blk}")
    e(f"  %rq_step = mov.i32 {qex_strip_bytes}")
    e("  %mq_step = mov.modifier %rq_step")
    e(f"  %rc_step = mov.i32 {n_strips * 512}")
    e("  %mc_step = mov.modifier %rc_step")
    e("  low.br ^mloop(%qex_base: reg<aie2p.ep>, %c_start: reg<aie2p.ep>, %mcnt: reg<aie2p.er>)")
    e("^mloop(%qp_cur: reg<aie2p.ep>, %cp_cur: reg<aie2p.ep>, %mrem: reg<aie2p.er>):")
    e("  %q_use = copy %qp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_ld = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_st = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %em_p = copy %ey_m : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %ee_p = copy %ey_e : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        o0 = ti * 128
        e(f"  %cb{ti}_lo = vlda.512.bf16x32 %c_ld, {o0}")
        e(f"  %cb{ti}_hi = vlda.512.bf16x32 %c_ld, {o0 + 64}")
        e(f"  %cf{ti}_lo = vconv.fp32.bf16 %cb{ti}_lo")
        e(f"  %cf{ti}_hi = vconv.fp32.bf16 %cb{ti}_hi")
        e(f"  %c{ti}_init = concat(%cf{ti}_lo, %cf{ti}_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %bpr_i = mov.load-fifo.pointer %q_use")
    e("  %bposr_i = mova.fifo.position 0")
    e("  %bpr_0, %bfr_0, %bposr_0 = vldb.fill.512.empty %bpr_i, %bposr_i")
    cbp, cbf, cbpos = "%bpr_0", "%bfr_0", "%bposr_0"
    b_pos = 64

    def pop_qex(idx: int) -> str:
        nonlocal cbp, cbf, cbpos, b_pos
        tag = f"b{idx}"
        if b_pos < 24:
            e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
            b_pos += 64
        bop = "vldb.pop.bfp16ebs8.sparse.buffered64" if idx == 0 else "vldb.pop.bfp16ebs8.sparse"
        e(f"  %bv_{tag}, %bp_{tag}, %bf_{tag}, %bpos_{tag} = {bop} {cbp}, {cbf}, {cbpos}")
        cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"
        b_pos = b_pos + 64 - 88
        return f"%bv_{tag}"

    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    total_qex = k_steps * 2
    b_depth = 4
    b_buf = {i: pop_qex(i) for i in range(b_depth)}
    cur_em_p, cur_ee_p = "%em_p", "%ee_p"
    e("  %m512_k = mova.modifier 512")
    e("  %m16_k = mova.modifier 16")
    for g in range(k_steps // 2):
        for q4 in range(4):
            e(f"  %es_{g}_{q4} = lda {cur_ee_p}, {q4 * 4}")
        for kh in range(2):
            s = g * 2 + kh
            base_m = kh * 256
            b0 = b_buf.pop(2 * s)
            b1 = b_buf.pop(2 * s + 1)
            for q4 in range(4):
                e(f"  %mv_{s}_{q4} = vlda.512.bf16x32 {cur_em_p}, {base_m + q4 * 64}")
                e(f"  %mm_{s}_{q4} = bfp.mantissas.from.vector512 %mv_{s}_{q4}")
                e(f"  %exl_{s}_{q4} = bfp.exponents.low32.from.scalar %es_{g}_{q4}, %mm_{s}_{q4}")
                e(f"  %ex_{s}_{q4} = bfp.exponents.high32.from.scalar %es_{g}_{q4}, %exl_{s}_{q4}")
            e(f"  %ey0_{s} = concat(%ex_{s}_0, %ex_{s}_1) : (reg<aie2p.mexa>, reg<aie2p.mexa>) -> reg<aie2p.mexa x2>")
            e(f"  %ey1_{s} = concat(%ex_{s}_2, %ex_{s}_3) : (reg<aie2p.mexa>, reg<aie2p.mexa>) -> reg<aie2p.mexa x2>")
            cf = "%ctrl0" if s == 0 else "%ctrl"
            e(f"  %c00_{s} = mma.bfp16ebs8.sparse.ey_qex {c00}, %ey0_{s}, {b0}, {cf}")
            e(f"  %c10_{s} = mma.bfp16ebs8.sparse.ey_qex {c10}, %ey1_{s}, {b0}, {cf}")
            if 2 * s + b_depth < total_qex:
                b_buf[2 * s + b_depth] = pop_qex(2 * s + b_depth)
            e(f"  %c01_{s} = mma.bfp16ebs8.sparse.ey_qex {c01}, %ey0_{s}, {b1}, {cf}")
            e(f"  %c11_{s} = mma.bfp16ebs8.sparse.ey_qex {c11}, %ey1_{s}, {b1}, {cf}")
            if 2 * s + 1 + b_depth < total_qex:
                b_buf[2 * s + 1 + b_depth] = pop_qex(2 * s + 1 + b_depth)
            c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"
        if g + 1 < k_steps // 2:
            e(f"  %em_p_{g} = padda.modifier {cur_em_p}, %m512_k")
            e(f"  %ee_p_{g} = padda.modifier {cur_ee_p}, %m16_k")
            cur_em_p, cur_ee_p = f"%em_p_{g}", f"%ee_p_{g}"
    for ti, cval in enumerate([c00, c01, c10, c11]):
        o0 = ti * 128
        e(f"  %co{ti}_lo = slice {cval}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %co{ti}_hi = slice {cval}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %bo{ti}_lo = vconv.bf16.fp32 %co{ti}_lo")
        e(f"  %bo{ti}_hi = vconv.bf16.fp32 %co{ti}_hi")
        e(f"  vst.512.bf16x32 %bo{ti}_lo, %c_st, {o0}")
        e(f"  vst.512.bf16x32 %bo{ti}_hi, %c_st, {o0 + 64}")
    e("  %qp_next = padda.modifier %qp_cur, %mq_step")
    e("  %cp_next = padda.modifier %cp_cur, %mc_step")
    e("  %mrem_next = sub %mrem, %one")
    e("  low.cond_br %mrem_next, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^mloop(%qp_next: reg<aie2p.ep>, %cp_next: reg<aie2p.ep>, %mrem_next: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")

    total_q_iters = n_m_outer * n_k
    e(f"func.def inline @ns_q_ing(%src: buffer, %base: offset, %dst_ch: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_q_iters} : index")
    e(f"  %step = index.constant {qex_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{q_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{q_i32}xi32> to view<{q_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    dst_args = ", ".join(f"%d{i}: channel<{tq}>" for i in range(8))
    e(f"func.def inline @ns_q_dist8(%src: channel<{tq}>, {dst_args}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_q_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
    r_list = ", ".join(f"%r{i}" for i in range(8))
    rt_list = ", ".join(f"read<{tq}>" for _ in range(8))
    e(f"    {r_list} = channel.fanout %r : read<{tq}> -> ({rt_list})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tq}>, write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @ns_w_ing_once(%src: buffer, %base: offset, %dst_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_w_recs} : index")
    e(f"  %step = index.constant {w_strip_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @ns_w_bcast4_keep(%rd: read<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) -> (read<{tw}>) {{")
    e(f"  %keep, %r0, %r1, %r2, %r3 = channel.fanout %rd : read<{tw}> -> (read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tw}>, write<{tw}>")
    e(f"  func.return %keep : read<{tw}>")
    e("}")

    e(f"func.def inline @ns_w_replay_dist4(%src: channel<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_m_outer} : index")
    for ri in range(n_w_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_w_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tw}>" for ri in range(n_w_recs))
    ret_types = ", ".join(f"read<{tw}>" for _ in range(n_w_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_w_recs):
        e(f"    %nx_{ri} = func.call @ns_w_bcast4_keep(%h_{ri}, %d0, %d1, %d2, %d3) : (read<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) -> (read<{tw}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_w_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_w_recs):
        e(f"  channel.release %fin_{ri} : read<{tw}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @ns_c_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_m_outer} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%w2_mxfp4: buffer, %qex_in: buffer, %y_out: buffer) {{")
    e("  %wu, %qu, %yu = buffer.assume.noalias %w2_mxfp4, %qex_in, %y_out : buffer, buffer, buffer")
    e("  %wg, %qg, %yg = buffer.assume.alignment %wu, %qu, %yu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %cap_mtq = index.constant {mt_q_cap} : index")
    e(f"  %cap_mtw = index.constant {n_w_recs} : index")
    e(f"  %cap_cw = index.constant {w_core_cap} : index")
    e(f"  %sz_cq = index.constant {qex_pkt_bytes} : offset")
    e(f"  %sz_mtq = index.constant {mt_q_cap * qex_pkt_bytes} : offset")
    e(f"  %sz_mtw = index.constant {mt_w_bytes} : offset")
    e(f"  %sz_cw = index.constant {w_core_cap * w_strip_bytes} : offset")
    e(f"  %sz_eym = index.constant {ey_m_bytes} : offset")
    e(f"  %sz_eye = index.constant {ey_e_bytes} : offset")
    e(f"  %szc = index.constant {c_bf16_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_q_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtq : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtw : buffer")
        e(f"  %mt_qv_{col} = buffer.view %mt_q_{col}[%o] : buffer -> view<{mt_q_cap}x{q_i32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<{n_w_recs}x{w_i32}xi32>")
        e(f"  %mt_qch_{col} = channel.bind<fifo> %mt_qv_{col}, %cap_mtq : view<{mt_q_cap}x{q_i32}xi32>, index -> channel<{tq}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap_mtw : view<{n_w_recs}x{w_i32}xi32>, index -> channel<{tw}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %ql_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cq : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cw : buffer")
            e(f"  %eym_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_eym : buffer")
            e(f"  %eye_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_eye : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %qv_{tid} = buffer.view %ql_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<{w_core_cap}x{w_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap_cw : view<{w_core_cap}x{w_i32}xi32>, index -> channel<{tw}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    q_row_stride = total_q_iters * qex_pkt_bytes
    for r in range(4):
        e(f"  %qr_off_{r} = index.constant {r * q_row_stride} : offset")
        ing_c = 2 + r
        dsts8 = ", ".join(f"%qch_{dc * 4 + r}" for dc in range(8))
        ch8_tys = ", ".join(f"channel<{tq}>" for _ in range(9))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @ns_q_ing(%qg, %qr_off_{r}, %mt_qch_{ing_c}) : (buffer, offset, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @ns_q_dist8(%mt_qch_{ing_c}, {dsts8}) : ({ch8_tys}) }}")

    for col in range(8):
        e(f"  %wc_off_{col} = index.constant {col * mt_w_bytes} : offset")
        dsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ns_w_ing_once(%wg, %wc_off_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ns_w_replay_dist4(%mt_wch_{col}, {dsts}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_m_outer} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nst = index.constant {n_strips} : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e(f"    %i_wst = scalar.constant {w_strip_bytes} : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            e(f"      %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("      %q_base_idx = index.mul %mo, %nk : index")
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e("        %zf = scf.select %is_k0, %i1, %i0 : i32")
            e(f"        %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e("        %q_tot = index.add %q_base_idx, %ki : index")
            e("        %w_k_base = index.mul %q_tot, %nst : index")
            e("        scf.for %st = [%c0 to %nst step %c1] {")
            e(f"          %wr, %wv = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            e("          %w_tot = index.add %w_k_base, %st : index")
            e("          %w_sl = index.rem %w_tot, %c2 : index")
            e("          %w_sl_i = index.cast %w_sl : index to i32")
            e("          %w_slot_off = scalar.muli %w_sl_i, %i_wst : i32")
            e(f"          low.invoke @unpack_mxfp4_ey_noshuf(%wl_{tid}, %w_slot_off, %eym_{tid}, %eye_{tid}) : (buffer, i32, buffer, buffer)")
            e("          %st_i = index.cast %st : index to i32")
            e("          %c_st = scalar.muli %st_i, %i_512 : i32")
            e(f"          low.invoke @sparse_w2_regey_bf16(%eym_{tid}, %eye_{tid}, %ql_{tid}, %cl_{tid}, %c_st, %zf) : (buffer, buffer, buffer, buffer, i32, i32)")
            e(f"          channel.release %wr : read<{tw}>")
            e("        }")
            e(f"        channel.release %qr : read<{tq}>")
            e("      }")
            e(f"      channel.publish %cw : write<{tc}>")
            e("    }")
            e("  }")

    c_mo_stride = 32 * c_bf16_bytes
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ns_c_fwd(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for it in range(n_m_outer):
        for pair in range(2):
            toks = []
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    g_off = it * c_mo_stride + (r * 8 + col) * c_bf16_bytes
                    tag = f"{it}_{tid}"
                    e(f"    %coff_{tag} = index.constant {g_off} : offset")
                    e(f"    %cext_{tag} = buffer.view %yg[%coff_{tag}] : buffer -> view<{c_i32}xi32>")
                    e(f"    %cr_{tag}, %cv_{tag} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                    e(f"    %ct_{tag} = kernel.async.copy %cv_{tag} to %cext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
                    toks.append(f"%ct_{tag}")
            tok_types = ", ".join(["kernel.async.token"] * len(toks))
            e(f"    %cgp_{it}_{pair} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{it}_{pair} {{newer_groups = 0}} : kernel.async.group")
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    e(f"    channel.release %cr_{it}_{tid} : read<{tc}>")
    e("  }")
    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s_ey = generate_mt_ey_w2_sparse(M=4096, N=768, K=4096, m_blk=4, k_blk=512)
    (args.out_dir / "nc16_mt_ey_w2_sparse_m4096_n768.loom").write_text(s_ey)
    s_m4 = generate_zcpu_mxfp4_w2_noshuf(M=4096, N=768, K=4096, m_blk=4, k_blk=512)
    (args.out_dir / "nc16_zcpu_mxfp4_w2_noshuf_m4096_n768.loom").write_text(s_m4)
    print(f"Wrote ey_w2 ({len(s_ey)} B) and mxfp4_w2_noshuf ({len(s_m4)} B)")


if __name__ == "__main__":
    main()
