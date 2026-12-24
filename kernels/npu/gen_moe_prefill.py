#!/usr/bin/env python3
"""Generate 32-core AIE2P end-to-end 1-pass BFP16 MoE expert prefill kernels (768 -> 4096 -> 768).

Targets flowz13 XDNA2 NPU (xdna://0?columns=8 -> 8 cols x 4 compute rows = 32 AIE2P tiles, 0W GPU).

Real NemoChonk-Nano-95B MoE expert dimensions:
  - D_in = 768, D_mid = 4096, D_out = 768, CLAMP = 16.0
  - M = 64 tokens per dispatch (4 M-groups of 16 tokens x 8 weight slices = 32 cores, 100% active):
      row r in 0..3   : M-group r (tokens r*16 .. r*16 + 15)
      col c in 0..7   : weight slice c of 8 (512 hidden neurons/col in W1; 96 out rows/col in W2)
  - 100% static hardware 4-way MemTile multicast (6/6 S2MM+MM2S per MemTile, zero demux):
      W1 / W2 : column col streams 1 weight slice -> 4-way vertical fanout to rows 0..3 (4x weight reuse!)
      H / QEX : MemTile [r, 1] -> 4-way horizontal fanout to cols 0..3 row r;
                MemTile [4+r, 1] -> 4-way horizontal fanout to cols 4..7 row r (4x activation reuse!)

Two chained zero-host-repack 32-core kernels in nc16_npu_moe_prefill.loom:
  1. @nc16_moe_w1_act_pack_32core(%h_in, %w1_in, %qex_out)
       - Dense bfp16ebs8 W1 GEMM: z = H[64, 768] @ W1[4096, 768]^T (mma.bfp16ebs8.m8n8k8, ctrl=781)
       - On-tile hardware vector clamped_relu2(z) = relu(bf16(16 * tanh(bf16(z) / 16)))^2
         using native AIE2P vtanh.bf16x16 + vmul.bf16x32
       - On-tile bit-exact 2:4 sparse QEX packing (top-2 per 4-tuple + exact IEEE-754 shared E +
         round-to-nearest-even int8 mantissas) -> 180,224 B ready-to-consume QEX buffer!
  2. @nc16_moe_w2_sparse_32core(%w2_in, %qex_in, %y_out)
       - 2:4 sparse W2 GEMM: Y[64, 768] = A_qex[64, 4096] @ W2[768, 4096]^T
         using mma.bfp16ebs8.sparse.ey_qex (ctrl=940/941), dense MXFP4-exact bfp16ebs16 W2 on EY,
         and Stage 1's QEX output directly on QEX (zero host repacking or transpose!).
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_npu_kernels import (
    pack_dense_16xk_ebs8,
    pack_dense_16xk_ebs16,
)

D_IN = 768
D_MID = 4096
D_OUT = 768
M_TOKENS = 64
CLAMP = 16.0


# ---------------------------------------------------------------------------
# Reference packing / unpacking / math for 64-token MoE 768 -> 4096 -> 768
# ---------------------------------------------------------------------------

def _round_bf16_np(x: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest-even FP32 -> BF16 -> FP32 (matching AIE2P fptrunc<daz>)."""
    f = x.astype(np.float32)
    u = f.view(np.uint32).copy()
    u[(u & 0x7F800000) == 0] = 0
    lsb = (u >> 16) & 1
    u = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def clamped_relu2_np(z: np.ndarray, clamp: float = CLAMP) -> np.ndarray:
    """Exact NemoChonk clamped_relu2 matching nemochonk_ref.py (BF16-rounded tanh)."""
    zp = np.maximum(z.astype(np.float32), 0.0)
    cl = _round_bf16_np(clamp * np.tanh(zp / clamp))
    return (cl * cl).astype(np.float32)


def pack_moe_h(H_64x768: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack H [64, 768] into 4 M-groups of [16, 768] dense bfp16ebs8 (4 * 13,824 = 55,296 B)."""
    assert H_64x768.shape == (M_TOKENS, D_IN)
    bs, ds = [], []
    for mg in range(4):
        b, d = pack_dense_16xk_ebs8(H_64x768[mg * 16 : (mg + 1) * 16])
        bs.append(b)
        ds.append(d)
    return np.concatenate(bs), np.vstack(ds)


def pack_moe_w1(W1_4096x768: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack W1 [4096, 768] into [8 cols, 32 strips, 13,824 B] dense bfp16ebs8 (3,538,944 B)."""
    assert W1_4096x768.shape == (D_MID, D_IN)
    chunks = []
    dq = np.zeros_like(W1_4096x768, dtype=np.float32)
    for col in range(8):
        for st in range(32):
            r0 = col * 512 + st * 16
            b, d = pack_dense_16xk_ebs8(W1_4096x768[r0 : r0 + 16])
            chunks.append(b)
            dq[r0 : r0 + 16] = d
    return np.concatenate(chunks), dq


def pack_moe_w2(W2_768x4096: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack W2 [768, 4096] into [8 cols, 8 k_chunks, 6 row_strips, 8,704 B] dense bfp16ebs16.
    Col c in 0..7 owns rows [c*96 .. c*96 + 95] (6 strips of 16 rows).
    K-chunk kc in 0..7 owns cols [kc*512 .. kc*512 + 511].
    Total: 8 * 8 * 6 * 8,704 = 3,342,336 B.
    """
    assert W2_768x4096.shape == (D_OUT, D_MID)
    chunks = []
    dq = np.zeros_like(W2_768x4096, dtype=np.float32)
    for col in range(8):
        for kc in range(8):
            c0 = kc * 512
            for rs in range(6):
                r0 = col * 96 + rs * 16
                b, d = pack_dense_16xk_ebs16(W2_768x4096[r0 : r0 + 16, c0 : c0 + 512])
                chunks.append(b)
                dq[r0 : r0 + 16, c0 : c0 + 512] = d
    return np.concatenate(chunks), dq


def unpack_moe_y(y_raw_f32: np.ndarray) -> np.ndarray:
    """Unpack Stage 2 output [4 M-groups, 8 cols, 6 row_strips, 4 DM tiles, 8x8] -> Y [64, 768]."""
    arr = y_raw_f32.reshape(4, 8, 6, 4, 8, 8)
    Y = np.zeros((M_TOKENS, D_OUT), dtype=np.float32)
    for mg in range(4):
        t0 = mg * 16
        for col in range(8):
            for rs in range(6):
                r0 = col * 96 + rs * 16
                tile = np.zeros((16, 16), dtype=np.float32)
                tile[0:8, 0:8] = arr[mg, col, rs, 0]
                tile[0:8, 8:16] = arr[mg, col, rs, 1]
                tile[8:16, 0:8] = arr[mg, col, rs, 2]
                tile[8:16, 8:16] = arr[mg, col, rs, 3]
                Y[t0 : t0 + 16, r0 : r0 + 16] = tile.T
    return Y


# ---------------------------------------------------------------------------
# Low-IR MMA microkernels & on-tile clamped_relu2 + 2:4 sparse QEX packer
# ---------------------------------------------------------------------------

def _emit_w1_dense_mma(lines: list[str], core_sym: str, k_steps: int = 96) -> None:
    """Dense 2x2 bfp16ebs8 MMA (16x768 @ 16x768 -> 16x16 FP32, hardware zero-acc ctrl=781)."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @w1_dense_mma_2x2("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_ptr: reg<aie2p.ep>) asm {"
    )
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = mova.i32 781")
    e("  %m256 = mova.modifier 256")
    e("  %ap_i = mov.load-fifo.pointer %a_ptr")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %ap_i, %apos_i")
    e("  %bp_i = mov.load-fifo.pointer %b_ptr")
    e("  %bpos_i = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bp_i, %bpos_i")

    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"

    def pop_step(s: int) -> tuple[str, str, str, str]:
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        if s % 4 == 3 and s + 1 < k_steps:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%a0_{s}", f"%a1_{s}", f"%b0_{s}", f"%b1_{s}"

    buf = {0: pop_step(0), 1: pop_step(1)}
    c00 = c01 = c10 = c11 = ""
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_step(s + 2)
        a0, a1, b0, b1 = buf.pop(s)
        if s == 0:
            e(f"  %c00_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b0}, %ctrl0")
            e(f"  %c01_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b1}, %ctrl0")
            e(f"  %c10_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b0}, %ctrl0")
            e(f"  %c11_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b1}, %ctrl0")
        else:
            e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, %ctrl")
            e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, %ctrl")
            e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, %ctrl")
            e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, %ctrl")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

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


def _emit_w2_sparse_mma(lines: list[str], core_sym: str, k_steps: int = 32) -> None:
    """2:4 sparse EY_QEX 2x2 MMA (16x512 @ 16x512 -> 16x16 FP32 at c_base + c_off, ctrl=940+zflag)."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @w2_sparse_mma_2x2("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_base: reg<aie2p.ep>, "
        "%c_off: reg<aie2p.er>, %zflag: reg<aie2p.er>) asm {"
    )
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_ptr = padda.modifier %c_base, %c_mod")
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
    a_pos = b_pos = 0
    total_ey = k_steps * 2
    total_qex = k_steps * 2
    ey_depth, b_depth = 2, 4

    def pop_ey_idx(idx: int) -> str:
        nonlocal cap, caf, capos, a_pos
        tag = f"a{idx}"
        if idx == 0:
            e("  %apr_i = mov.load-fifo.pointer %a_ptr")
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

    def pop_qex_idx(idx: int) -> str:
        nonlocal cbp, cbf, cbpos, b_pos
        tag = f"b{idx}"
        if idx == 0:
            e("  %bpr_i = mov.load-fifo.pointer %b_ptr")
            e("  %bposr_i = mova.fifo.position 0")
            e("  %bpr_0, %bfr_0, %bposr_0 = vldb.fill.512.empty %bpr_i, %bposr_i")
            cbp, cbf, cbpos = "%bpr_0", "%bfr_0", "%bposr_0"
            b_pos = 64
        if b_pos < 24:
            e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
            b_pos += 64
        bop = "vldb.pop.bfp16ebs8.sparse.buffered64" if (idx == 0) else "vldb.pop.bfp16ebs8.sparse"
        e(f"  %bv_{tag}, %bp_{tag}, %bf_{tag}, %bpos_{tag} = {bop} {cbp}, {cbf}, {cbpos}")
        cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"
        b_pos = b_pos + 64 - 88
        return f"%bv_{tag}"

    b_buf = {i: pop_qex_idx(i) for i in range(b_depth)}
    ey_buf = {i: pop_ey_idx(i) for i in range(ey_depth)}

    for s in range(k_steps):
        ey0, ey1 = ey_buf.pop(2 * s), ey_buf.pop(2 * s + 1)
        b0, b1 = b_buf.pop(2 * s), b_buf.pop(2 * s + 1)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.sparse.ey_qex {c00}, {ey0}, {b0}, {cf}")
        e(f"  %c10_{s} = mma.bfp16ebs8.sparse.ey_qex {c10}, {ey1}, {b0}, {cf}")
        if 2 * s + b_depth < total_qex:
            b_buf[2 * s + b_depth] = pop_qex_idx(2 * s + b_depth)
        e(f"  %c01_{s} = mma.bfp16ebs8.sparse.ey_qex {c01}, {ey0}, {b1}, {cf}")
        if 2 * s + ey_depth < total_ey:
            ey_buf[2 * s + ey_depth] = pop_ey_idx(2 * s + ey_depth)
        e(f"  %c11_{s} = mma.bfp16ebs8.sparse.ey_qex {c11}, {ey1}, {b1}, {cf}")
        if 2 * s + 1 + b_depth < total_qex:
            b_buf[2 * s + 1 + b_depth] = pop_qex_idx(2 * s + 1 + b_depth)
        if 2 * s + 1 + ey_depth < total_ey:
            ey_buf[2 * s + 1 + ey_depth] = pop_ey_idx(2 * s + 1 + ey_depth)
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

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


def _emit_clamped_relu2_and_qex_pack(lines: list[str], core_sym: str, qex_total_bytes: int = 5632) -> None:
    """Emit on-tile hardware vtanh clamped_relu2 + exact 2:4 sparse QEX packer for one 16x16 strip."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmul_bf16x64_f32("
        "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %a_lo = slice %a[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %b_lo = slice %b[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %p_lo4 = vmul.bf16x32 %a_lo, %b_lo, %ctrl")
    e("  %r_lo = slice %p_lo4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %a_hi = slice %a[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %b_hi = slice %b[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %p_hi4 = vmul.bf16x32 %a_hi, %b_hi, %ctrl")
    e("  %r_hi = slice %p_hi4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %r = concat(%r_lo, %r_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  return %r")
    e("}")
    e("")

    e("func.def inline @quant_pos_u32_to_i32(%u: i32, %E: i32) -> (i32) {")
    e("  %c0 = scalar.constant 0 : i32")
    e("  %c1 = scalar.constant 1 : i32")
    e("  %c17 = scalar.constant 17 : i32")
    e("  %c23 = scalar.constant 23 : i32")
    e("  %c25 = scalar.constant 25 : i32")
    e("  %cmask = scalar.constant 8388607 : i32")
    e("  %cimp = scalar.constant 8388608 : i32")
    e("  %ej = scalar.shrui %u, %c23 : i32")
    e("  %de = scalar.subi %E, %ej : i32")
    e("  %sh = scalar.addi %de, %c17 : i32")
    e("  %nz_e = scalar.cmpi sgt, %ej, %c0 : i32")
    e("  %in_rng = scalar.cmpi slt, %sh, %c25 : i32")
    e("  %ok = scalar.andi %nz_e, %in_rng : i1")
    e("  %res = scf.if %ok -> (i32) {")
    e("    %frac = scalar.andi %u, %cmask : i32")
    e("    %sig = scalar.ori %frac, %cimp : i32")
    e("    %base = scalar.shrui %sig, %sh : i32")
    e("    %shm1 = scalar.subi %sh, %c1 : i32")
    e("    %half = scalar.shli %c1, %shm1 : i32")
    e("    %full = scalar.shli %c1, %sh : i32")
    e("    %rmask = scalar.subi %full, %c1 : i32")
    e("    %rem = scalar.andi %sig, %rmask : i32")
    e("    %gt_h = scalar.cmpi sgt, %rem, %half : i32")
    e("    %eq_h = scalar.cmpi eq, %rem, %half : i32")
    e("    %odd = scalar.andi %base, %c1 : i32")
    e("    %is_odd = scalar.cmpi ne, %odd, %c0 : i32")
    e("    %tie_up = scalar.andi %eq_h, %is_odd : i1")
    e("    %rup = scalar.ori %gt_h, %tie_up : i1")
    e("    %bp1 = scalar.addi %base, %c1 : i32")
    e("    %q = scf.select %rup, %bp1, %base : i32")
    e("    scf.yield %q : i32")
    e("  } else {")
    e("    scf.yield %c0 : i32")
    e("  }")
    e("  func.return %res : i32")
    e("}")
    e("")

    e(
        f"func.def @clamped_relu2_and_pack_qex("
        f"%c_f32: view<256xf32>, %qex_i8: view<{qex_total_bytes}xi8>, %st: index) {{"
    )
    e("  %c_i32 = view.bitcast %c_f32 : view<256xf32> -> view<256xi32>")
    e("  %idx0 = index.constant 0 : index")
    e("  %idx1 = index.constant 1 : index")
    e("  %idx8 = index.constant 8 : index")
    e("  %idx11 = index.constant 11 : index")
    e("  %idx16 = index.constant 16 : index")
    e("  %idx64 = index.constant 64 : index")
    e("  %idx128 = index.constant 128 : index")
    e("  %idx176 = index.constant 176 : index")
    e("  %idx256 = index.constant 256 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i2 = scalar.constant 2 : i32")
    e("  %i3 = scalar.constant 3 : i32")
    e("  %i8 = scalar.constant 8 : i32")
    e("  %i23 = scalar.constant 23 : i32")
    e("  %i128 = scalar.constant 128 : i32")
    e("  %i255 = scalar.constant 255 : i32")
    e("  %ineg1 = scalar.constant -1 : i32")
    e("  %isub = scalar.constant 8388608 : i32")

    # 1) Exact ReLU on C_z[0..255] before hardware vtanh
    e("  scf.for %ii = [%idx0 to %idx256 step %idx1] {")
    e("    %zi = view.load %c_i32[%ii] : view<256xi32> -> i32")
    e("    %pos = scalar.cmpi sgt, %zi, %i0 : i32")
    e("    %zp = scf.select %pos, %zi, %i0 : i32")
    e("    view.store %zp, %c_i32[%ii] : i32, view<256xi32>")
    e("  }")

    # 2) Hardware vector clamped_relu2: (bf16(16.0 * vtanh(bf16(z) * 0.0625)))^2
    e("  %inv16_b = vector.splatf 0.0625 : vector<64xbf16>")
    e("  %c16_b = vector.splatf 16.0 : vector<64xbf16>")
    e("  scf.for %vo = [%idx0 to %idx256 step %idx64] {")
    e("    %vz = vector.load %c_f32[%vo] : view<256xf32> -> vector<64xf32>")
    e("    %vz_b = vector.fptrunc<daz> %vz : vector<64xf32> to vector<64xbf16>")
    e("    %vu = low.invoke @vmul_bf16x64_f32(%vz_b, %inv16_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vth = vector.tanhf<afn> %vu : vector<64xf32>")
    e("    %vth_b = vector.fptrunc<daz> %vth : vector<64xf32> to vector<64xbf16>")
    e("    %vcl = low.invoke @vmul_bf16x64_f32(%vth_b, %c16_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vcl_b = vector.fptrunc<daz> %vcl : vector<64xf32> to vector<64xbf16>")
    e("    %vsq = low.invoke @vmul_bf16x64_f32(%vcl_b, %vcl_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    vector.store %vsq, %c_f32[%vo] : vector<64xf32>, view<256xf32>")
    e("  }")

    # 3) On-tile 2:4 sparse QEX packing for 16 tokens -> 176 B at st*176
    e("  %st_off = index.mul %st, %idx176 : index")
    e("  scf.for %tok = [%idx0 to %idx16 step %idx1] {")
    e("    %half = index.div %tok, %idx8 : index")
    e("    %r = index.rem %tok, %idx8 : index")
    e("    %h128 = index.mul %half, %idx128 : index")
    e("    %r8 = index.mul %r, %idx8 : index")
    e("    %b0 = index.add %h128, %r8 : index")
    e("    %b1 = index.add %b0, %idx64 : index")
    e("    %tok_off = index.madd %tok, %idx11, %st_off : index")

    nz_vars = []
    mask_var = "%i0"
    for g in range(4):
        base = "%b0" if g < 2 else "%b1"
        sub = (g % 2) * 4
        vs = []
        for k in range(4):
            e(f"    %ix_{g}_{k} = index.constant {sub + k} : index")
            e(f"    %ad_{g}_{k} = index.add {base}, %ix_{g}_{k} : index")
            e(f"    %raw_{g}_{k} = view.load %c_i32[%ad_{g}_{k}] : view<256xi32> -> i32")
            e(f"    %ok_{g}_{k} = scalar.cmpi sge, %raw_{g}_{k}, %isub : i32")
            e(f"    %v_{g}_{k} = scf.select %ok_{g}_{k}, %raw_{g}_{k}, %i0 : i32")
            vs.append(f"%v_{g}_{k}")
        e(f"    %gt1_{g} = scalar.cmpi sgt, {vs[1]}, {vs[0]} : i32")
        e(f"    %mv1_{g} = scf.select %gt1_{g}, {vs[1]}, {vs[0]} : i32")
        e(f"    %mi1_{g} = scf.select %gt1_{g}, %i1, %i0 : i32")
        e(f"    %gt2_{g} = scalar.cmpi sgt, {vs[2]}, %mv1_{g} : i32")
        e(f"    %mv2_{g} = scf.select %gt2_{g}, {vs[2]}, %mv1_{g} : i32")
        e(f"    %mi2_{g} = scf.select %gt2_{g}, %i2, %mi1_{g} : i32")
        e(f"    %gt3_{g} = scalar.cmpi sgt, {vs[3]}, %mv2_{g} : i32")
        e(f"    %val1_{g} = scf.select %gt3_{g}, {vs[3]}, %mv2_{g} : i32")
        e(f"    %m1_{g} = scf.select %gt3_{g}, %i3, %mi2_{g} : i32")
        ws = []
        for k in range(4):
            ci = f"%i{k}"
            e(f"    %eqm_{g}_{k} = scalar.cmpi eq, %m1_{g}, {ci} : i32")
            e(f"    %w_{g}_{k} = scf.select %eqm_{g}_{k}, %ineg1, {vs[k]} : i32")
            ws.append(f"%w_{g}_{k}")
        e(f"    %sgt1_{g} = scalar.cmpi sgt, {ws[1]}, {ws[0]} : i32")
        e(f"    %smv1_{g} = scf.select %sgt1_{g}, {ws[1]}, {ws[0]} : i32")
        e(f"    %smi1_{g} = scf.select %sgt1_{g}, %i1, %i0 : i32")
        e(f"    %sgt2_{g} = scalar.cmpi sgt, {ws[2]}, %smv1_{g} : i32")
        e(f"    %smv2_{g} = scf.select %sgt2_{g}, {ws[2]}, %smv1_{g} : i32")
        e(f"    %smi2_{g} = scf.select %sgt2_{g}, %i2, %smi1_{g} : i32")
        e(f"    %sgt3_{g} = scalar.cmpi sgt, {ws[3]}, %smv2_{g} : i32")
        e(f"    %val2_{g} = scf.select %sgt3_{g}, {ws[3]}, %smv2_{g} : i32")
        e(f"    %m2_{g} = scf.select %sgt3_{g}, %i3, %smi2_{g} : i32")
        e(f"    %ord_{g} = scalar.cmpi slt, %m1_{g}, %m2_{g} : i32")
        e(f"    %pa_{g} = scf.select %ord_{g}, %m1_{g}, %m2_{g} : i32")
        e(f"    %pb_{g} = scf.select %ord_{g}, %m2_{g}, %m1_{g} : i32")
        e(f"    %va_{g} = scf.select %ord_{g}, %val1_{g}, %val2_{g} : i32")
        e(f"    %vb_{g} = scf.select %ord_{g}, %val2_{g}, %val1_{g} : i32")
        nz_vars.extend([f"%va_{g}", f"%vb_{g}"])
        e(f"    %gsh_{g} = scalar.constant {g * 4} : i32")
        e(f"    %ka_{g} = scalar.addi %pa_{g}, %gsh_{g} : i32")
        e(f"    %kb_{g} = scalar.addi %pb_{g}, %gsh_{g} : i32")
        e(f"    %ba_{g} = scalar.shli %i1, %ka_{g} : i32")
        e(f"    %bb_{g} = scalar.shli %i1, %kb_{g} : i32")
        e(f"    %bm_{g} = scalar.ori %ba_{g}, %bb_{g} : i32")
        e(f"    %mk_{g} = scalar.ori {mask_var}, %bm_{g} : i32")
        mask_var = f"%mk_{g}"

    cur_max = nz_vars[0]
    for j in range(1, 8):
        e(f"    %mgt_{j} = scalar.cmpi sgt, {nz_vars[j]}, {cur_max} : i32")
        e(f"    %mx_{j} = scf.select %mgt_{j}, {nz_vars[j]}, {cur_max} : i32")
        cur_max = f"%mx_{j}"
    e(f"    %e0 = scalar.shrui {cur_max}, %i23 : i32")

    q0s = []
    ov = None
    for j in range(8):
        e(f"    %q0_{j} = func.call @quant_pos_u32_to_i32({nz_vars[j]}, %e0) : (i32, i32) -> (i32)")
        q0s.append(f"%q0_{j}")
        e(f"    %ov_{j} = scalar.cmpi sge, %q0_{j}, %i128 : i32")
        if ov is None:
            ov = f"%ov_{j}"
        else:
            e(f"    %ovc_{j} = scalar.ori {ov}, %ov_{j} : i1")
            ov = f"%ovc_{j}"

    e(f"    %ep1 = scalar.addi %e0, %i1 : i32")
    e(f"    %e_fin = scf.select {ov}, %ep1, %e0 : i32")
    qfs = []
    for j in range(8):
        e(f"    %qf_{j} = scf.if {ov} -> (i32) {{")
        e(f"      %qr = func.call @quant_pos_u32_to_i32({nz_vars[j]}, %ep1) : (i32, i32) -> (i32)")
        e("      scf.yield %qr : i32")
        e("    } else {")
        e(f"      scf.yield {q0s[j]} : i32")
        e("    }")
        qfs.append(f"%qf_{j}")

    e(f"    %mlo_i = scalar.andi {mask_var}, %i255 : i32")
    e(f"    %mhi_i = scalar.shrui {mask_var}, %i8 : i32")
    e("    %mlo = scalar.trunci %mlo_i : i32 to i8")
    e("    %mhi = scalar.trunci %mhi_i : i32 to i8")
    e("    %eb = scalar.trunci %e_fin : i32 to i8")
    e(f"    view.store %mlo, %qex_i8[%tok_off] : i8, view<{qex_total_bytes}xi8>")
    e("    %o1 = index.add %tok_off, %idx1 : index")
    e(f"    view.store %mhi, %qex_i8[%o1] : i8, view<{qex_total_bytes}xi8>")
    e("    %idx2 = index.constant 2 : index")
    e("    %o2 = index.add %tok_off, %idx2 : index")
    e(f"    view.store %eb, %qex_i8[%o2] : i8, view<{qex_total_bytes}xi8>")
    for j in range(8):
        e(f"    %idx_m{j} = index.constant {3 + j} : index")
        e(f"    %om_{j} = index.add %tok_off, %idx_m{j} : index")
        e(f"    %mb_{j} = scalar.trunci {qfs[j]} : i32 to i8")
        e(f"    view.store %mb_{j}, %qex_i8[%om_{j}] : i8, view<{qex_total_bytes}xi8>")

    e("  }")
    e("  func.return")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# 32-core pipeline generators (100% static 4-way MemTile multicast, M=64)
# ---------------------------------------------------------------------------

def generate_moe_prefill_module() -> str:
    """Generate complete 32-core MoE 768->4096->768 prefill Loom module (Stage 1 + Stage 2)."""
    L: list[str] = []
    e = L.append
    e("// Auto-generated 32-core AIE2P 1-pass BFP16 MoE expert prefill (M=64 tokens, 768 -> 4096 -> 768)")
    e("// Stage 1: dense bfp16ebs8 W1 + on-tile hardware vtanh clamped_relu2 + on-tile 2:4 sparse QEX pack")
    e("// Stage 2: 2:4 sparse EY_QEX W2 consuming Stage 1 QEX directly (zero host repacking)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    _emit_w1_dense_mma(L, "tile", k_steps=96)
    _emit_clamped_relu2_and_qex_pack(L, "tile", qex_total_bytes=5632)
    _emit_w2_sparse_mma(L, "tile", k_steps=32)

    # =========================================================================
    # Kernel 1: @nc16_moe_w1_act_pack_32core(%h_in, %w1_in, %qex_out)
    # =========================================================================
    h_bytes = 96 * 144              # 13,824 B (16 x 768 dense bfp16ebs8)
    w1_strip_bytes = 96 * 144       # 13,824 B (16 x 768 dense bfp16ebs8)
    c1_alloc_bytes = 16384 - h_bytes  # 2,560 B -> fills Bank 0 so wl lands in Bank 1!
    qex_core_bytes = 32 * 176       # 5,632 B (32 strips x 176 B QEX = 16 x 512 packed = 1 K-chunk of Stage 2!)
    h_i32 = h_bytes // 4
    w1_i32 = w1_strip_bytes // 4
    q_i32 = qex_core_bytes // 4
    th = f"tile<{h_i32}xi32>"
    tw1 = f"tile<{w1_i32}xi32>"
    tq = f"tile<{q_i32}xi32>"

    # Helper functions for pure-DMA ingress & 4-way fanout (recognized as pure DMA by XDNA2 compiler!)
    e(f"func.def inline @w1_h_ingress(%src: buffer, %base: offset, %dst_ch: channel<{th}>) {{")
    e(f"  %ext = buffer.view %src[%base] : buffer -> view<{h_i32}xi32>")
    e(f"  %w, %d = channel.reserve %dst_ch : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
    e(f"  %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{h_i32}xi32> to view<{h_i32}xi32> -> kernel.async.token")
    e("  %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("  kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"  channel.publish %w : write<{th}>")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_w_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tw1}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c32 = index.constant 32 : index")
    e(f"  %step = index.constant {w1_strip_bytes} : offset")
    e("  scf.for %st = [%c0 to %c32 step %c1] {")
    e("    %rel = index.scale %st, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w1_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw1}> -> (write<{tw1}>, view<{w1_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w1_i32}xi32> to view<{w1_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw1}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_h_dist4(%src: channel<{th}>, %d0: channel<{th}>, %d1: channel<{th}>, %d2: channel<{th}>, %d3: channel<{th}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{th}> -> (read<{th}>, read<{th}>, read<{th}>, read<{th}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{th}>, write<{th}>")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_w_dist4(%src: channel<{tw1}>, %d0: channel<{tw1}>, %d1: channel<{tw1}>, %d2: channel<{tw1}>, %d3: channel<{tw1}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c32 = index.constant 32 : index")
    e("  scf.for %st = [%c0 to %c32 step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tw1}> -> (read<{tw1}>, view<{w1_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tw1}> -> (read<{tw1}>, read<{tw1}>, read<{tw1}>, read<{tw1}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw1}> -> (write<{tw1}>, view<{w1_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tw1}>, write<{tw1}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w1_q_fwd1(%src: channel<{tq}>, %dst: channel<{tq}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
    e(f"  %w, %d = channel.reserve %dst : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    e(f"  channel.copy %r -> %w : read<{tq}>, write<{tq}>")
    e("  func.return")
    e("}")
    e("")

    e(
        "pipeline.def<kernel> public retain target(@array_8col) @nc16_moe_w1_act_pack_32core() "
        "run(%h_in: buffer, %w1_in: buffer, %qex_out: buffer) {"
    )
    e("  %hu, %wu, %qu = buffer.assume.noalias %h_in, %w1_in, %qex_out : buffer, buffer, buffer")
    e("  %hg, %wg, %qg = buffer.assume.alignment %hu, %wu, %qu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %szh = index.constant {h_bytes} : offset")
    e(f"  %szw = index.constant {w1_strip_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w1_strip_bytes} : offset")
    e(f"  %szca = index.constant {c1_alloc_bytes} : offset")
    e(f"  %szq = index.constant {qex_core_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_h_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szh : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szw2 : buffer")
        e(f"  %mt_hv_{col} = buffer.view %mt_h_{col}[%o] : buffer -> view<1x{h_i32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<2x{w1_i32}xi32>")
        e(f"  %mt_hch_{col} = channel.bind<fifo> %mt_hv_{col}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap2 : view<2x{w1_i32}xi32>, index -> channel<{tw1}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_q_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szq : buffer")
            e(f"  %mt_qv_{tid} = buffer.view %mt_q_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %mt_qch_{tid} = channel.bind<fifo> %mt_qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %hl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szh : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szca : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szw : buffer")
            e(f"  %ql_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szq : buffer")
            e(f"  %hv_{tid} = buffer.view %hl_{tid}[%o] : buffer -> view<1x{h_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<1x{w1_i32}xi32>")
            e(f"  %qv_{tid} = buffer.view %ql_{tid}[%o] : buffer -> view<1x{q_i32}xi32>")
            e(f"  %hch_{tid} = channel.bind<fifo> %hv_{tid}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap1 : view<1x{w1_i32}xi32>, index -> channel<{tw1}>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap1 : view<1x{q_i32}xi32>, index -> channel<{tq}>")

    # Pure-DMA per-column W1 repeating ingress + 4-way static fanout; H ingress & QEX egress in single ERT strand
    for col in range(8):
        mg = col % 4
        cbase = 0 if col < 4 else 4
        dsts = ", ".join(f"%hch_{(cbase + i) * 4 + mg}" for i in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_h_dist4(%mt_hch_{col}, {dsts}) : (channel<{th}>, channel<{th}>, channel<{th}>, channel<{th}>, channel<{th}>) }}")
        e(f"  %wo_{col} = index.constant {col * 32 * w1_strip_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_w_ingress(%wg, %wo_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw1}>) }}")
        wdsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_w_dist4(%mt_wch_{col}, {wdsts}) : (channel<{tw1}>, channel<{tw1}>, channel<{tw1}>, channel<{tw1}>, channel<{tw1}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w1_q_fwd1(%qch_{tid}, %mt_qch_{tid}) : (channel<{tq}>, channel<{tq}>) }}")

    # Single ERT configuration strand: one-shot H ingress (8 cols) + QEX egress (32 cores)
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for col in range(8):
        mg = col % 4
        e(f"    %ho_{col} = index.constant {mg * h_bytes} : offset")
        e(f"    %hext_{col} = buffer.view %hg[%ho_{col}] : buffer -> view<{h_i32}xi32>")
        e(f"    %hw_{col}, %hd_{col} = channel.reserve %mt_hch_{col} : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
        e(f"    %ht_{col} = kernel.async.copy %hext_{col} to %hd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{h_i32}xi32> to view<{h_i32}xi32> -> kernel.async.token")
        e(f"    %hgp_{col} = kernel.async.group %ht_{col} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %hgp_{col} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %hw_{col} : write<{th}>")
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            g_off = r * (8 * qex_core_bytes) + col * qex_core_bytes
            e(f"    %qoff_{tid} = index.constant {g_off} : offset")
            e(f"    %qext_{tid} = buffer.view %qg[%qoff_{tid}] : buffer -> view<{q_i32}xi32>")
            e(f"    %qr_{tid}, %qv_{tid} = channel.acquire %mt_qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e(f"    %qt_{tid} = kernel.async.copy %qv_{tid} to %qext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{q_i32}xi32> to view<{q_i32}xi32> -> kernel.async.token")
            e(f"    %qgp_{tid} = kernel.async.group %qt_{tid} : kernel.async.token -> kernel.async.group")
            e(f"    kernel.async.wait %qgp_{tid} {{newer_groups = 0}} : kernel.async.group")
            e(f"    channel.release %qr_{tid} : read<{tq}>")
    e("  }")

    # 32 compute strands
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %hr, %hv = channel.acquire %hch_{tid} : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
            e(f"    %qw, %qv = channel.reserve %qch_{tid} : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
            e(f"    %cf32 = buffer.view %cl_{tid}[%o] : buffer -> view<256xf32>")
            e(f"    %qi8 = view.bitcast %qv : view<{q_i32}xi32> -> view<{qex_core_bytes}xi8>")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c32 = index.constant 32 : index")
            e("    scf.for %st = [%c0 to %c32 step %c1] {")
            e(f"      %wr, %wv = channel.acquire %wch_{tid} : channel<{tw1}> -> (read<{tw1}>, view<{w1_i32}xi32>)")
            e(f"      low.invoke @w1_dense_mma_2x2(%hl_{tid}, %wl_{tid}, %cl_{tid}) : (buffer, buffer, buffer)")
            e(f"      channel.release %wr : read<{tw1}>")
            e(f"      func.call @clamped_relu2_and_pack_qex(%cf32, %qi8, %st) : (view<256xf32>, view<{qex_core_bytes}xi8>, index)")
            e("    }")
            e(f"    channel.release %hr : read<{th}>")
            e(f"    channel.publish %qw : write<{tq}>")
            e("  }")
    e("}")
    e("")

    # =========================================================================
    # Kernel 2: @nc16_moe_w2_sparse_32core(%w2_in, %qex_in, %y_out)
    # =========================================================================
    w2_strip_bytes = 32 * 272        # 8,704 B (16 x 512 dense bfp16ebs16)
    qex_chunk_bytes = 32 * 176       # 5,632 B (16 x 512 2:4 sparse QEX)
    y_core_bytes = 6 * 1024          # 6,144 B (6 x 16x16 FP32 = 96 x 16 FP32)
    c2_alloc_bytes = 16384 - w2_strip_bytes  # 7,680 B (>= 6,144 B) -> fills Bank 0 so bl lands in Bank 1!
    w2_i32 = w2_strip_bytes // 4
    b2_i32 = qex_chunk_bytes // 4
    y2_i32 = y_core_bytes // 4
    tw2 = f"tile<{w2_i32}xi32>"
    tb2 = f"tile<{b2_i32}xi32>"
    ty2 = f"tile<{y2_i32}xi32>"

    e(f"func.def inline @w2_b_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tb2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e(f"  %step = index.constant {qex_chunk_bytes} : offset")
    e("  scf.for %kc = [%c0 to %c8 step %c1] {")
    e("    %rel = index.scale %kc, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b2_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tb2}> -> (write<{tb2}>, view<{b2_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b2_i32}xi32> to view<{b2_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb2}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w2_w_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tw2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c48 = index.constant 48 : index")
    e(f"  %step = index.constant {w2_strip_bytes} : offset")
    e("  scf.for %it = [%c0 to %c48 step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w2_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw2}> -> (write<{tw2}>, view<{w2_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w2_i32}xi32> to view<{w2_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw2}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w2_b_dist4(%src: channel<{tb2}>, %d0: channel<{tb2}>, %d1: channel<{tb2}>, %d2: channel<{tb2}>, %d3: channel<{tb2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  scf.for %kc = [%c0 to %c8 step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tb2}> -> (read<{tb2}>, view<{b2_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tb2}> -> (read<{tb2}>, read<{tb2}>, read<{tb2}>, read<{tb2}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tb2}> -> (write<{tb2}>, view<{b2_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tb2}>, write<{tb2}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w2_w_dist4(%src: channel<{tw2}>, %d0: channel<{tw2}>, %d1: channel<{tw2}>, %d2: channel<{tw2}>, %d3: channel<{tw2}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c48 = index.constant 48 : index")
    e("  scf.for %it = [%c0 to %c48 step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tw2}> -> (read<{tw2}>, view<{w2_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tw2}> -> (read<{tw2}>, read<{tw2}>, read<{tw2}>, read<{tw2}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw2}> -> (write<{tw2}>, view<{w2_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tw2}>, write<{tw2}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @w2_y_fwd1(%src: channel<{ty2}>, %dst: channel<{ty2}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{ty2}> -> (read<{ty2}>, view<{y2_i32}xi32>)")
    e(f"  %w, %d = channel.reserve %dst : channel<{ty2}> -> (write<{ty2}>, view<{y2_i32}xi32>)")
    e(f"  channel.copy %r -> %w : read<{ty2}>, write<{ty2}>")
    e("  func.return")
    e("}")
    e("")

    e(
        "pipeline.def<kernel> public retain target(@array_8col) @nc16_moe_w2_sparse_32core() "
        "run(%w2_in: buffer, %qex_in: buffer, %y_out: buffer) {"
    )
    e("  %wu, %bu, %yu = buffer.assume.noalias %w2_in, %qex_in, %y_out : buffer, buffer, buffer")
    e("  %wg, %bg, %yg = buffer.assume.alignment %wu, %bu, %yu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %szw = index.constant {w2_strip_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w2_strip_bytes} : offset")
    e(f"  %szb = index.constant {qex_chunk_bytes} : offset")
    e(f"  %szb2 = index.constant {2 * qex_chunk_bytes} : offset")
    e(f"  %szy = index.constant {y_core_bytes} : offset")
    e(f"  %szca = index.constant {c2_alloc_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szw2 : buffer")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szb2 : buffer")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<2x{w2_i32}xi32>")
        e(f"  %mt_bv_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<2x{b2_i32}xi32>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap2 : view<2x{w2_i32}xi32>, index -> channel<{tw2}>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bv_{col}, %cap2 : view<2x{b2_i32}xi32>, index -> channel<{tb2}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_y_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szy : buffer")
            e(f"  %mt_yv_{tid} = buffer.view %mt_y_{tid}[%o] : buffer -> view<1x{y2_i32}xi32>")
            e(f"  %mt_ych_{tid} = channel.bind<fifo> %mt_yv_{tid}, %cap1 : view<1x{y2_i32}xi32>, index -> channel<{ty2}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szw : buffer")
            e(f"  %yl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szca : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szb : buffer")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<1x{w2_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<1x{b2_i32}xi32>")
            e(f"  %yv_{tid} = buffer.view %yl_{tid}[%o] : buffer -> view<1x{y2_i32}xi32>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap1 : view<1x{w2_i32}xi32>, index -> channel<{tw2}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap1 : view<1x{b2_i32}xi32>, index -> channel<{tb2}>")
            e(f"  %ych_{tid} = channel.bind<fifo> %yv_{tid}, %cap1 : view<1x{y2_i32}xi32>, index -> channel<{ty2}>")

    # Pure-DMA per-column QEX & W2 ingress + 4-way static fanout!
    for col in range(8):
        mg = col % 4
        e(f"  %bo_{col} = index.constant {mg * 8 * qex_chunk_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_b_ingress(%bg, %bo_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb2}>) }}")
        cbase = 0 if col < 4 else 4
        bdsts = ", ".join(f"%bch_{(cbase + i) * 4 + mg}" for i in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_b_dist4(%mt_bch_{col}, {bdsts}) : (channel<{tb2}>, channel<{tb2}>, channel<{tb2}>, channel<{tb2}>, channel<{tb2}>) }}")
        e(f"  %wo_{col} = index.constant {col * 48 * w2_strip_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_w_ingress(%wg, %wo_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw2}>) }}")
        wdsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_w_dist4(%mt_wch_{col}, {wdsts}) : (channel<{tw2}>, channel<{tw2}>, channel<{tw2}>, channel<{tw2}>, channel<{tw2}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_y_fwd1(%ych_{tid}, %mt_ych_{tid}) : (channel<{ty2}>, channel<{ty2}>) }}")

    # ERT egress strand: writes core (col, r)'s Y at r * 49152 + col * 6144
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            g_off = r * (8 * y_core_bytes) + col * y_core_bytes
            e(f"    %yoff_{tid} = index.constant {g_off} : offset")
            e(f"    %yext_{tid} = buffer.view %yg[%yoff_{tid}] : buffer -> view<{y2_i32}xi32>")
            e(f"    %yr_{tid}, %yv_{tid} = channel.acquire %mt_ych_{tid} : channel<{ty2}> -> (read<{ty2}>, view<{y2_i32}xi32>)")
            e(f"    %yt_{tid} = kernel.async.copy %yv_{tid} to %yext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{y2_i32}xi32> to view<{y2_i32}xi32> -> kernel.async.token")
            e(f"    %ygp_{tid} = kernel.async.group %yt_{tid} : kernel.async.token -> kernel.async.group")
            e(f"    kernel.async.wait %ygp_{tid} {{newer_groups = 0}} : kernel.async.group")
            e(f"    channel.release %yr_{tid} : read<{ty2}>")
    e("  }")

    # 32 compute strands: 8 K-chunks x 6 output row strips using 2:4 sparse EY_QEX!
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %yw, %yv = channel.reserve %ych_{tid} : channel<{ty2}> -> (write<{ty2}>, view<{y2_i32}xi32>)")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %z0 = scalar.constant 0 : i32")
            e("    %z1 = scalar.constant 1 : i32")
            for rs in range(6):
                e(f"    %co{rs} = scalar.constant {rs * 1024} : i32")
            e("    scf.for %kc = [%c0 to %c8 step %c1] {")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e("      %zf = scf.select %is_f, %z1, %z0 : i32")
            e(f"      %br, %bv = channel.acquire %bch_{tid} : channel<{tb2}> -> (read<{tb2}>, view<{b2_i32}xi32>)")
            for rs in range(6):
                e(f"      %wr{rs}, %wv{rs} = channel.acquire %wch_{tid} : channel<{tw2}> -> (read<{tw2}>, view<{w2_i32}xi32>)")
                e(f"      low.invoke @w2_sparse_mma_2x2(%wl_{tid}, %bl_{tid}, %yl_{tid}, %co{rs}, %zf) : (buffer, buffer, buffer, i32, i32)")
                e(f"      channel.release %wr{rs} : read<{tw2}>")
            e(f"      channel.release %br : read<{tb2}>")
            e("    }")
            e(f"    channel.publish %yw : write<{ty2}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = generate_moe_prefill_module()
    out = args.out_dir / "nc16_npu_moe_prefill.loom"
    out.write_text(src)
    print(f"Wrote {out} ({len(src)} B)")


if __name__ == "__main__":
    main()
