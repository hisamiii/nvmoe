#!/usr/bin/env python3
"""Generate 32-core AIE2P dense bfp16ebs8 and 2:4 sparse bfp16ebs16xbfp16ebs8 Loom kernels.

Targets flowz13 XDNA2 NPU (xdna://0?columns=8 -> 8 cols x 4 compute rows = 32 AIE2P tiles, 0W GPU).

Hardware-verified AIE2P sparse BFP16 format (probed on live /dev/accel/accel0):
  - Instruction: mma.bfp16ebs8.sparse.ey_qex (VMAC_f_vmac_bfp_vmul_bfp_core_EY_QEX)
  - Control word: 940 (0x3ac) accumulate, 941 (0x3ad) zero_acc
  - Shape: M=8, K=16, N=8 -> 1,024 MACs/cycle = 2,048 FLOPs/cycle (2.0x dense 8x8x8!)
  - LHS (s1 = EY = concat(ex_lo, ex_hi), 136B via 2x vlda.pop.bfp16ebs16):
      Dense 8x16 in bfp16ebs16: 8 rows x [1B shared E, 16B int8 mantissas] = 136B.
      Note: NemoChonk MXFP4 weights (block size 32) convert to bfp16ebs16 with 0.000e+00 error!
  - RHS (s2 = QEX, 88B via 1x vldb.pop.bfp16ebs8.sparse):
      2:4 sparse 8x16 in QEX: 8 cols x [u16 2:4 mask, u8 shared E, i8[8] nonzero mantissas] = 88B.
  - Accumulator (dst = DM, 64x FP32 = 8x8 row-major).

Dense baseline:
  - Instruction: mma.bfp16ebs8.m8n8k8 (VMAC_f_vmac_bfp_vmul_bfp_core_EX_EX)
  - Control word: 780 (0x30c) accumulate, 781 (0x30d) zero_acc
  - Shape: M=8, K=8, N=8 -> 512 MACs/cycle = 1,024 FLOPs/cycle.
"""
from __future__ import annotations

import argparse
import pathlib
import numpy as np


# ---------------------------------------------------------------------------
# Exact AIE2P bfp16ebs8 / bfp16ebs16 / 2:4-sparse QEX quantization helpers
# ---------------------------------------------------------------------------

def quant_bfp16_block(vals: np.ndarray) -> tuple[int, np.ndarray]:
    """Exact AIE2P BFP16 quantize for 8 or 16 float32 values -> (uint8 E, int8[n] m)."""
    x = vals.astype(np.float32).copy()
    x[np.abs(x) < 2.0**-126] = 0.0
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        return 0, np.zeros(len(x), dtype=np.int8)
    e = int(np.floor(np.log2(amax)))
    step = float(np.ldexp(1.0, e - 6))
    q = np.rint(x / step)
    if np.any(q >= 128.0):
        e += 1
        step *= 2.0
        q = np.rint(x / step)
    return e + 127, np.clip(q, -128.0, 127.0).astype(np.int8)


def dequant_bfp16_block(E: int, m: np.ndarray) -> np.ndarray:
    if E == 0 and np.all(m == 0):
        return np.zeros(len(m), dtype=np.float32)
    return m.astype(np.float32) * np.float32(np.ldexp(1.0, E - 133))


def pack_dense_16xk_ebs8(mat_16xk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack dense [16, K] (K%8==0) for 2x2 dense mma.bfp16ebs8.m8n8k8.
    Per K-step s (8 cols): 2 blocks of 72B (rows 0..7, then rows 8..15) = 144B/step.
    Returns (uint8 bytes, float32 exact dequant [16, K]).
    """
    M, K = mat_16xk.shape
    assert M == 16 and K % 8 == 0
    k_steps = K // 8
    out = np.zeros(k_steps * 144, dtype=np.uint8)
    dq = np.zeros((16, K), dtype=np.float32)
    pos = 0
    for s in range(k_steps):
        for half in range(2):
            for r in range(8):
                row = half * 8 + r
                E, m = quant_bfp16_block(mat_16xk[row, s * 8 : (s + 1) * 8])
                dq[row, s * 8 : (s + 1) * 8] = dequant_bfp16_block(E, m)
                out[pos] = E
                out[pos + 1 : pos + 9] = m.view(np.uint8)
                pos += 9
    return out, dq


def pack_dense_16xk_ebs16(mat_16xk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack dense [16, K] (K%16==0) for 2 EY (bfp16ebs16) per K=16 step.
    Per K-step s (16 cols): 4 blocks of 68B (rows 0..3, 4..7, 8..11, 12..15) = 272B/step.
    Returns (uint8 bytes, float32 exact dequant [16, K]).
    """
    M, K = mat_16xk.shape
    assert M == 16 and K % 16 == 0
    k_steps = K // 16
    out = np.zeros(k_steps * 272, dtype=np.uint8)
    dq = np.zeros((16, K), dtype=np.float32)
    pos = 0
    for s in range(k_steps):
        for q4 in range(4):
            for r in range(4):
                row = q4 * 4 + r
                E, m = quant_bfp16_block(mat_16xk[row, s * 16 : (s + 1) * 16])
                dq[row, s * 16 : (s + 1) * 16] = dequant_bfp16_block(E, m)
                out[pos] = E
                out[pos + 1 : pos + 17] = m.view(np.uint8)
                pos += 17
    return out, dq


def pack_sparse_16xk_qex(mat_16xk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack 2:4 sparse [16, K] (K%16==0) into 2 QEX per K=16 step (176B/step).
    For every 4 consecutive K elements, keeps top-2 by magnitude (exact if already <=2 nonzeros).
    Per K-step s: 2 QEX blocks (cols 0..7, then cols 8..15), each 8 x 11B = 88B.
    Returns (uint8 bytes, float32 exact dequant [16, K]).
    """
    N, K = mat_16xk.shape
    assert N == 16 and K % 16 == 0
    k_steps = K // 16
    out = np.zeros(k_steps * 176, dtype=np.uint8)
    dq = np.zeros((16, K), dtype=np.float32)
    pos = 0
    for s in range(k_steps):
        for half in range(2):
            for n in range(8):
                col = half * 8 + n
                seg = mat_16xk[col, s * 16 : (s + 1) * 16]
                mask = 0
                nz_vals = np.zeros(8, dtype=np.float32)
                nz_ks = []
                for g in range(4):
                    grp = seg[g * 4 : (g + 1) * 4]
                    top2 = sorted(np.argsort(-np.abs(grp), kind="stable")[:2].tolist())
                    for p in top2:
                        k = g * 4 + p
                        mask |= 1 << k
                        nz_vals[len(nz_ks)] = grp[p]
                        nz_ks.append(k)
                E, m = quant_bfp16_block(nz_vals)
                vd = dequant_bfp16_block(E, m)
                for j, k in enumerate(nz_ks):
                    dq[col, s * 16 + k] = vd[j]
                out[pos] = mask & 0xFF
                out[pos + 1] = (mask >> 8) & 0xFF
                out[pos + 2] = E
                out[pos + 3 : pos + 11] = m.view(np.uint8)
                pos += 11
    return out, dq


# ---------------------------------------------------------------------------
# Low-IR microkernel emitters (dense 8x8x8 and 2:4 sparse EY_QEX 8x16x8)
# ---------------------------------------------------------------------------

def emit_dense_2x2_microkernel(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int, n_inner: int = 1
) -> None:
    """Emit 2x2 dense bfp16ebs8 (16x16 output, K = k_steps*8 * n_inner) microkernel.
    Accumulates into 4 DM tiles at c_ptr (1024B = 4 x 256B FP32) when zflag=0,
    or overwrites (hardware zero_acc ctrl=781) when zflag=1.
    Keeps all 4 DM accumulators resident in registers across n_inner passes.
    k_steps must be a multiple of 4 (so 2*k_steps*72 is a multiple of 64B).
    """
    assert k_steps % 4 == 0 and k_steps >= 4 and n_inner >= 1
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_ptr: reg<aie2p.ep>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %m256 = mova.modifier 256")
    e("  %c_ld0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        ptr = f"%c_ld{ti}"
        for q in range(4):
            e(f"  %c{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %c{ti}_init = concat(%c{ti}_q0, %c{ti}_q1, %c{ti}_q2, %c{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 3:
            e(f"  %c_ld{ti + 1} = padda.modifier {ptr}, %m256")

    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    cap = caf = capos = cbp = cbf = cbpos = ""

    def start_fifos(tag: str) -> None:
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        e(f"  %ap_i_{tag} = mov.load-fifo.pointer %a_ptr")
        e(f"  %apos_i_{tag} = mova.fifo.position 0")
        e(f"  %ap_{tag}, %af_{tag}, %apos_{tag} = vlda.fill.512.empty %ap_i_{tag}, %apos_i_{tag}")
        e(f"  %bp_i_{tag} = mov.load-fifo.pointer %b_ptr")
        e(f"  %bpos_i_{tag} = mova.fifo.position 0")
        e(f"  %bp_{tag}, %bf_{tag}, %bpos_{tag} = vldb.fill.512.empty %bp_i_{tag}, %bpos_i_{tag}")
        cap, caf, capos = f"%ap_{tag}", f"%af_{tag}", f"%apos_{tag}"
        cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"

    total_steps = n_inner * k_steps
    start_fifos("p0")

    def pop_step(step_idx: int) -> tuple[str, str, str, str]:
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        pi, s = divmod(step_idx, k_steps)
        tag = f"p{pi}_{s}"
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{tag}, %ap0_{tag}, %af0_{tag}, %apos0_{tag} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{tag}, %bp0_{tag}, %bf0_{tag}, %bpos0_{tag} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %a1_{tag}, %ap1_{tag}, %af1_{tag}, %apos1_{tag} = vlda.pop.bfp16ebs8 %ap0_{tag}, %af0_{tag}, %apos0_{tag}")
        e(f"  %b1_{tag}, %bp1_{tag}, %bf1_{tag}, %bpos1_{tag} = vldb.pop.bfp16ebs8 %bp0_{tag}, %bf0_{tag}, %bpos0_{tag}")
        cap, caf, capos = f"%ap1_{tag}", f"%af1_{tag}", f"%apos1_{tag}"
        cbp, cbf, cbpos = f"%bp1_{tag}", f"%bf1_{tag}", f"%bpos1_{tag}"
        if s % 4 == 3 and step_idx + 1 < total_steps:
            if s == k_steps - 1:
                start_fifos(f"p{pi + 1}")
            else:
                e(f"  %afp_{tag}, %aff_{tag}, %afpos_{tag} = vlda.fill.512 {cap}, {caf}, {capos}")
                e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
                cap, caf, capos = f"%afp_{tag}", f"%aff_{tag}", f"%afpos_{tag}"
                cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
        return f"%a0_{tag}", f"%a1_{tag}", f"%b0_{tag}", f"%b1_{tag}"

    buf = {0: pop_step(0), 1: pop_step(1)}
    for step_idx in range(total_steps):
        if step_idx + 2 < total_steps:
            buf[step_idx + 2] = pop_step(step_idx + 2)
        a0, a1, b0, b1 = buf.pop(step_idx)
        cf = "%ctrl0" if step_idx == 0 else "%ctrl"
        e(f"  %c00_{step_idx} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, {cf}")
        e(f"  %c01_{step_idx} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, {cf}")
        e(f"  %c10_{step_idx} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, {cf}")
        e(f"  %c11_{step_idx} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, {cf}")
        c00, c01, c10, c11 = f"%c00_{step_idx}", f"%c01_{step_idx}", f"%c10_{step_idx}", f"%c11_{step_idx}"

    e("  %c_st0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")
    e("  return")
    e("}")
    e("")


def emit_sparse_2x2_microkernel(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int, n_inner: int = 1
) -> None:
    """Emit 2x2 2:4 sparse bfp16 (16x16 output, K = k_steps*16 * n_inner) microkernel using EY_QEX.
    LHS (vlda): 4x vlda.pop.bfp16ebs16 (272B/step = 4.25 x 64B -> 94.1% of 118 TFLOPS peak!)
    RHS (vldb): 2x vldb.pop.bfp16ebs8.sparse (176B/step = 2.75 x 64B, hidden!)
    Accumulates into 4 DM tiles at c_ptr (1024B FP32) when zflag=0, or zeros when zflag=1 (ctrl=940+zflag).
    Keeps all 4 DM accumulators resident in registers across n_inner passes.
    k_steps must be a multiple of 4 (so 272*k_steps and 176*k_steps are exact multiples of 64B).
    """
    assert k_steps % 4 == 0 and k_steps >= 4 and n_inner >= 1
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_ptr: reg<aie2p.ep>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  %ctrl = mova.i32 940")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %m256 = mova.modifier 256")
    e("  %c_ld0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        ptr = f"%c_ld{ti}"
        for q in range(4):
            e(f"  %c{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %c{ti}_init = concat(%c{ti}_q0, %c{ti}_q1, %c{ti}_q2, %c{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 3:
            e(f"  %c_ld{ti + 1} = padda.modifier {ptr}, %m256")

    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    cap = caf = capos = cbp = cbf = cbpos = ""
    a_pos = 0
    b_pos = 0

    def start_fifos(tag: str) -> None:
        nonlocal cap, caf, capos, cbp, cbf, cbpos, a_pos, b_pos
        e(f"  %ap_i_{tag} = mov.load-fifo.pointer %a_ptr")
        e(f"  %apos_i_{tag} = mova.fifo.position 0")
        e(f"  %ap_{tag}, %af_{tag}, %apos_{tag} = vlda.fill.512.empty %ap_i_{tag}, %apos_i_{tag}")
        e(f"  %bp_i_{tag} = mov.load-fifo.pointer %b_ptr")
        e(f"  %bpos_i_{tag} = mova.fifo.position 0")
        e(f"  %bp_{tag}, %bf_{tag}, %bpos_{tag} = vldb.fill.512.empty %bp_i_{tag}, %bpos_i_{tag}")
        cap, caf, capos = f"%ap_{tag}", f"%af_{tag}", f"%apos_{tag}"
        cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"
        a_pos = 64
        b_pos = 64

    # B-first QEX-locked pipeline (b_depth=4 QEX, ey_depth=2 EY):
    # Popping 4 QEX first locks qex0..qex3 (aliasing ex0..ex3), keeping all EY pairs
    # in disjoint ey2..ey5 and driving steady-state schedule to 4.25 cycles/4 MMAs
    # (~94.7-95.5 TFLOPS sustained across 32 tiles on xdna://0?columns=8).
    total_steps = n_inner * k_steps
    total_ey = total_steps * 2
    total_qex = total_steps * 2
    ey_per_pass = k_steps * 2
    ey_depth, b_depth = 2, 4

    def reset_a(tag: str) -> None:
        nonlocal cap, caf, capos, a_pos
        e(f"  %apr_i_{tag} = mov.load-fifo.pointer %a_ptr")
        e(f"  %aposr_i_{tag} = mova.fifo.position 0")
        e(f"  %apr_{tag}, %afr_{tag}, %aposr_{tag} = vlda.fill.512.empty %apr_i_{tag}, %aposr_i_{tag}")
        cap, caf, capos = f"%apr_{tag}", f"%afr_{tag}", f"%aposr_{tag}"
        a_pos = 64

    def reset_b(tag: str) -> None:
        nonlocal cbp, cbf, cbpos, b_pos
        e(f"  %bpr_i_{tag} = mov.load-fifo.pointer %b_ptr")
        e(f"  %bposr_i_{tag} = mova.fifo.position 0")
        e(f"  %bpr_{tag}, %bfr_{tag}, %bposr_{tag} = vldb.fill.512.empty %bpr_i_{tag}, %bposr_i_{tag}")
        cbp, cbf, cbpos = f"%bpr_{tag}", f"%bfr_{tag}", f"%bposr_{tag}"
        b_pos = 64

    def pop_ey_idx(idx: int) -> str:
        nonlocal cap, caf, capos, a_pos
        tag = f"a{idx}"
        if idx % ey_per_pass == 0:
            reset_a(tag)
        regs = []
        for qi in range(2):
            if a_pos < 4:
                e(f"  %afp_{tag}_{qi}, %aff_{tag}_{qi}, %afpos_{tag}_{qi} = vlda.fill.512 {cap}, {caf}, {capos}")
                cap, caf, capos = f"%afp_{tag}_{qi}", f"%aff_{tag}_{qi}", f"%afpos_{tag}_{qi}"
                a_pos += 64
            aop = "vlda.pop.bfp16ebs16.buffered64" if (idx % ey_per_pass == 0 and qi == 0) else "vlda.pop.bfp16ebs16"
            e(f"  %av_{tag}_{qi}, %ap_{tag}_{qi}, %af_{tag}_{qi}, %apos_{tag}_{qi} = {aop} {cap}, {caf}, {capos}")
            cap, caf, capos = f"%ap_{tag}_{qi}", f"%af_{tag}_{qi}", f"%apos_{tag}_{qi}"
            a_pos = a_pos + 64 - 68
            regs.append(f"%av_{tag}_{qi}")
        e(f"  %ey_{tag} = concat({regs[0]}, {regs[1]}) : (reg<aie2p.mexa>, reg<aie2p.mexa>) -> reg<aie2p.mexa x2>")
        return f"%ey_{tag}"

    def pop_qex_idx(idx: int) -> str:
        nonlocal cbp, cbf, cbpos, b_pos
        tag = f"b{idx}"
        if idx % ey_per_pass == 0:
            reset_b(tag)
        if b_pos < 24:
            e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
            b_pos += 64
        bop = "vldb.pop.bfp16ebs8.sparse.buffered64" if (idx % ey_per_pass == 0) else "vldb.pop.bfp16ebs8.sparse"
        e(f"  %bv_{tag}, %bp_{tag}, %bf_{tag}, %bpos_{tag} = {bop} {cbp}, {cbf}, {cbpos}")
        cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"
        b_pos = b_pos + 64 - 88
        return f"%bv_{tag}"

    b_buf: dict[int, str] = {}
    ey_buf: dict[int, str] = {}
    for i in range(min(b_depth, total_qex)):
        b_buf[i] = pop_qex_idx(i)
    for i in range(min(ey_depth, total_ey)):
        ey_buf[i] = pop_ey_idx(i)

    for step_idx in range(total_steps):
        ey0, ey1 = ey_buf.pop(2 * step_idx), ey_buf.pop(2 * step_idx + 1)
        b0, b1 = b_buf.pop(2 * step_idx), b_buf.pop(2 * step_idx + 1)
        cf = "%ctrl0" if step_idx == 0 else "%ctrl"
        e(f"  %c00_{step_idx} = mma.bfp16ebs8.sparse.ey_qex {c00}, {ey0}, {b0}, {cf}")
        e(f"  %c10_{step_idx} = mma.bfp16ebs8.sparse.ey_qex {c10}, {ey1}, {b0}, {cf}")
        if 2 * step_idx + b_depth < total_qex:
            b_buf[2 * step_idx + b_depth] = pop_qex_idx(2 * step_idx + b_depth)
        e(f"  %c01_{step_idx} = mma.bfp16ebs8.sparse.ey_qex {c01}, {ey0}, {b1}, {cf}")
        if 2 * step_idx + ey_depth < total_ey:
            ey_buf[2 * step_idx + ey_depth] = pop_ey_idx(2 * step_idx + ey_depth)
        e(f"  %c11_{step_idx} = mma.bfp16ebs8.sparse.ey_qex {c11}, {ey1}, {b1}, {cf}")
        if 2 * step_idx + 1 + b_depth < total_qex:
            b_buf[2 * step_idx + 1 + b_depth] = pop_qex_idx(2 * step_idx + 1 + b_depth)
        if 2 * step_idx + 1 + ey_depth < total_ey:
            ey_buf[2 * step_idx + 1 + ey_depth] = pop_ey_idx(2 * step_idx + 1 + ey_depth)
        c00, c01, c10, c11 = f"%c00_{step_idx}", f"%c01_{step_idx}", f"%c10_{step_idx}", f"%c11_{step_idx}"

    e("  %c_st0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")
    e("  return")
    e("}")
    e("")


def generate_32core_bench_module(
    mode: str,
    k_tile: int,
    n_iters: int,
    kernel_name: str,
    n_inner: int = 4,
) -> str:
    """Generate a 32-core (8 cols x 4 rows) xdna://0?columns=8 sustained compute + parity kernel.

    n_iters must be divisible by n_inner; each outer loop iteration invokes n_inner register-resident
    passes over k_tile so DM accumulator reload/store overhead is <1.5%.
    """
    assert mode in ("dense", "sparse")
    assert n_iters % n_inner == 0
    n_outer = n_iters // n_inner
    if mode == "dense":
        assert k_tile % 32 == 0
        k_steps = k_tile // 8
        a_bytes = k_steps * 144  # 16x(k_tile) dense bfp16ebs8
        b_bytes = k_steps * 144
    else:
        assert k_tile % 64 == 0
        k_steps = k_tile // 16
        a_bytes = k_steps * 272  # 16x(k_tile) dense bfp16ebs16
        b_bytes = k_steps * 176  # 16x(k_tile) 2:4 sparse QEX
    assert a_bytes % 64 == 0 and b_bytes % 64 == 0
    a_i32 = a_bytes // 4
    b_i32 = b_bytes // 4
    c_bytes = 1024  # 16x16 FP32 = 4 x 256B
    c_i32 = c_bytes // 4
    # Size cl_{tid} to fill the remainder of Bank 0 (16 KB) so bl_{tid} lands in Bank 1
    # (disjoint 16 KB banks eliminate A/B SRAM bank conflicts during co-issued vlda+vldb!).
    assert a_bytes + c_bytes <= 16384, f"A+C={a_bytes + c_bytes} exceeds 16KB bank!"
    c_alloc_bytes = 16384 - a_bytes
    assert a_bytes + c_alloc_bytes + b_bytes <= 65536

    L: list[str] = []
    e = L.append
    e(f"// Auto-generated 32-core AIE2P {mode} BFP16 kernel (k_tile={k_tile}, n_iters={n_iters}, n_inner={n_inner})")
    e(f"// Total FLOPs per dispatch = 32 * {n_iters} * 2 * 16 * 16 * {k_tile} = {32 * n_iters * 2 * 16 * 16 * k_tile / 1e9:.6f} GFLOPs")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    if mode == "dense":
        emit_dense_2x2_microkernel(L, "tile", "mma_2x2_core", k_steps, n_inner=n_inner)
    else:
        emit_sparse_2x2_microkernel(L, "tile", "mma_2x2_core", k_steps, n_inner=n_inner)

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%a_in: buffer, %b_in: buffer, %c_out: buffer) {"
    )
    e("  %ag, %bg, %cg = buffer.assume.alignment %a_in, %b_in, %c_out {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %sza = index.constant " + str(a_bytes) + " : offset")
    e("  %szb = index.constant " + str(b_bytes) + " : offset")
    e("  %szc = index.constant " + str(c_bytes) + " : offset")
    e("  %szca = index.constant " + str(c_alloc_bytes) + " : offset")

    # Each column c in 0..7 has MemTile [c, 1] that receives A and B once from Shim and multicasts to its 4 compute rows [c, 2..5],
    # and collects the 4 x 1024B C outputs back to global memory at unique offsets per tile!
    for col in range(8):
        e(f"  %mt_pool_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mt_pool_{col}) align(64) %sza : buffer")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mt_pool_{col}) align(64) %szb : buffer")
        e(f"  %mt_as_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<1x{a_i32}xi32>")
        e(f"  %mt_bs_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<1x{b_i32}xi32>")
        e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_as_{col}, %cap1 : view<1x{a_i32}xi32>, index -> channel<tile<{a_i32}xi32>>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bs_{col}, %cap1 : view<1x{b_i32}xi32>, index -> channel<tile<{b_i32}xi32>>")
        for r in range(4):
            row = 2 + r
            tid = col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_pool_{col}) align(64) %szc : buffer")
            e(f"  %mt_cs_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cs_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<tile<{c_i32}xi32>>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sza : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szca : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szb : buffer")
            e(f"  %as_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<1x{a_i32}xi32>")
            e(f"  %bs_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<1x{b_i32}xi32>")
            e(f"  %cs_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %as_{tid}, %cap1 : view<1x{a_i32}xi32>, index -> channel<tile<{a_i32}xi32>>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bs_{tid}, %cap1 : view<1x{b_i32}xi32>, index -> channel<tile<{b_i32}xi32>>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cs_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<tile<{c_i32}xi32>>")

    # 1) Single ERT configuration strand: all 8-col Shim->MemTile ingress, then all 32-core egress!
    ta = f"tile<{a_i32}xi32>"
    tb = f"tile<{b_i32}xi32>"
    tc = f"tile<{c_i32}xi32>"
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    e(f"    %a_ext = buffer.view %ag[%o] : buffer -> view<{a_i32}xi32>")
    e(f"    %b_ext = buffer.view %bg[%o] : buffer -> view<{b_i32}xi32>")
    for col in range(8):
        e(f"    %aw_{col}, %ad_{col} = channel.reserve %mt_ach_{col} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"    %at_{col} = kernel.async.copy %a_ext to %ad_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e(f"    %agp_{col} = kernel.async.group %at_{col} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %agp_{col} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %aw_{col} : write<{ta}>")
        e(f"    %bw_{col}, %bd_{col} = channel.reserve %mt_bch_{col} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
        e(f"    %bt_{col} = kernel.async.copy %b_ext to %bd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
        e(f"    %bgp_{col} = kernel.async.group %bt_{col} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %bgp_{col} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %bw_{col} : write<{tb}>")
    for tid in range(32):
        e(f"    %coff_{tid} = index.constant {tid * c_bytes} : offset")
        e(f"    %cext_{tid} = buffer.view %cg[%coff_{tid}] : buffer -> view<{c_i32}xi32>")
        e(f"    %cr_{tid}, %cv_{tid} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
        e(f"    %ct_{tid} = kernel.async.copy %cv_{tid} to %cext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
        e(f"    %cgp_{tid} = kernel.async.group %ct_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %cgp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.release %cr_{tid} : read<{tc}>")
    e("  }")

    # 2) Pure DISTRIBUTION strands (MemTile -> 4 compute rows per column, and Core -> MemTile egress)
    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        for tid in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e(f"    %cr, %cv = channel.acquire %cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
            e(f"    %cw, %cd = channel.reserve %mt_cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e(f"    channel.copy %cr -> %cw : read<{tc}>, write<{tc}>")
            e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e(f"    %ar, %av = channel.acquire %mt_ach_{col} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
        e(
            f"    %ar_0, %ar_1, %ar_2, %ar_3 = channel.fanout %ar : read<{ta}> -> "
            f"(read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)"
        )
        for i, tid in enumerate(tids):
            e(f"    %aw_{i}, %ad_{i} = channel.reserve %ach_{tid} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        for i in range(4):
            e(f"    channel.copy %ar_{i} -> %aw_{i} : read<{ta}>, write<{ta}>")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e(f"    %br, %bv = channel.acquire %mt_bch_{col} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
        e(
            f"    %br_0, %br_1, %br_2, %br_3 = channel.fanout %br : read<{tb}> -> "
            f"(read<{tb}>, read<{tb}>, read<{tb}>, read<{tb}>)"
        )
        for i, tid in enumerate(tids):
            e(f"    %bw_{i}, %bd_{i} = channel.reserve %bch_{tid} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
        for i in range(4):
            e(f"    channel.copy %br_{i} -> %bw_{i} : read<{tb}>, write<{tb}>")
        e("  }")

    # 32 compute strands!
    for col in range(8):
        for r in range(4):
            row = 2 + r
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %ar, %av = channel.acquire %ach_{tid} : channel<tile<{a_i32}xi32>> -> (read<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
            e(f"    %br, %bv = channel.acquire %bch_{tid} : channel<tile<{b_i32}xi32>> -> (read<tile<{b_i32}xi32>>, view<{b_i32}xi32>)")
            e(f"    %cw, %cv = channel.reserve %cch_{tid} : channel<tile<{c_i32}xi32>> -> (write<tile<{c_i32}xi32>>, view<{c_i32}xi32>)")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %n_it = index.constant {n_outer} : index")
            e("    %z0 = scalar.constant 0 : i32")
            e("    %z1 = scalar.constant 1 : i32")
            e("    scf.for %it = [%c0 to %n_it step %c1] {")
            e("      %is_f = index.cmp eq, %it, %c0 : index")
            e("      %zf = scf.select %is_f, %z1, %z0 : i32")
            e(f"      low.invoke @mma_2x2_core(%al_{tid}, %bl_{tid}, %cl_{tid}, %zf) : (buffer, buffer, buffer, i32)")
            e("    }")
            e(f"    channel.release %ar : read<tile<{a_i32}xi32>>")
            e(f"    channel.release %br : read<tile<{b_i32}xi32>>")
            e(f"    channel.publish %cw : write<tile<{c_i32}xi32>>")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--dense-k-tile", type=int, default=512)
    ap.add_argument("--dense-n-iters", type=int, default=48000)
    ap.add_argument("--dense-n-inner", type=int, default=6)
    ap.add_argument("--sparse-k-tile", type=int, default=768)
    ap.add_argument("--sparse-n-iters", type=int, default=48000)
    ap.add_argument("--sparse-n-inner", type=int, default=8)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dense_src = generate_32core_bench_module(
        "dense", args.dense_k_tile, args.dense_n_iters, "nc16_dense_bfp16_32core", n_inner=args.dense_n_inner
    )
    sparse_src = generate_32core_bench_module(
        "sparse", args.sparse_k_tile, args.sparse_n_iters, "nc16_sparse_w2_32core", n_inner=args.sparse_n_inner
    )
    (args.out_dir / "nc16_npu_dense_bfp16.loom").write_text(dense_src)
    (args.out_dir / "nc16_npu_sparse_w2.loom").write_text(sparse_src)
    print(f"Wrote {args.out_dir / 'nc16_npu_dense_bfp16.loom'} ({len(dense_src)} B)")
    print(f"Wrote {args.out_dir / 'nc16_npu_sparse_w2.loom'} ({len(sparse_src)} B)")


if __name__ == "__main__":
    main()
