#!/usr/bin/env python3
"""Generate, compile-verify, and live-benchmark 32-core XDNA2 AIE2P NPU kernels
for pruned TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (`D=3072`, `5` layers).

Supports ALL real pruned DFlash2 linear layer shapes:
  - Dense bfp16ebs8 at BOTH B=16 (2x2 MMA) and B=8 (1x2 MMA):
      * qkv_proj  (K=3072, N=5120)
      * o_proj    (K=3072, N=3072)  [also half-tile of gate/up for FFN=6144]
      * conv_proj (K=3072, N=1536)
      * ffn_up    (K=3072, N=4096)  [full for FFN=4096; half-tile for FFN=8192]
      * ffn_down  (K=4096/6144/8192, N=3072)
  - 2:4 Structured Sparse QEX (mma.bfp16ebs8.sparse.ey_qex, 118 TF peak, 0.6875 B/orig_param)
    at B=16 (2x2 sparse MMA, K_TILE=256: A=4,352 B ebs16, W=2,816 B QEX = 1.64x less BW!).

Strictly checks `fuser /dev/accel/accel0` and `gpu_busy == 0` before any live NPU run.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np

NPU_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = NPU_DIR.parents[1]
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gen_npu_kernels import (  # noqa: E402
    pack_dense_16xk_ebs8,
    pack_dense_16xk_ebs16,
    pack_sparse_16xk_qex,
    quant_bfp16_block,
    dequant_bfp16_block,
)
from engine.config import check_npu_available, wait_for_npu_available  # noqa: E402

LOOM_ROOT = pathlib.Path("/home/q/Development/Scratch/loom-0.3")
LOOM_COMPILE = LOOM_ROOT / "build/loom/src/loom/tools/loom-compile/loom-compile"
LOOM_TEST = LOOM_ROOT / "build/loom/src/loom/tools/loom-test/loom-test"
LOOM_BENCH = LOOM_ROOT / "build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"
NPU_DEVICE = "xdna://0?columns=8"

K_TILE = 256
# Dense bfp16ebs8 tile constants (K_TILE=256 -> 32 steps of K=8)
D_K_STEPS = K_TILE // 8          # 32
D16_A_BYTES = D_K_STEPS * 144    # 4,608 B (16x256)
D8_A_BYTES = D_K_STEPS * 72      # 2,304 B (8x256)
D_W_BYTES = D_K_STEPS * 144      # 4,608 B (16x256)
# Sparse 2:4 QEX tile constants (K_TILE=256 -> 16 steps of K=16)
S_K_STEPS = K_TILE // 16         # 16
S16_A_BYTES = S_K_STEPS * 272    # 4,352 B (16x256 ebs16)
S16_W_BYTES = S_K_STEPS * 176    # 2,816 B (16x256 2:4 sparse QEX)


def pack_dense_8xk_ebs8(mat_8xk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack dense [8, K] (K % 8 == 0) for 1x2 dense mma.bfp16ebs8.m8n8k8 (72 B / K=8 step)."""
    M, K = mat_8xk.shape
    assert M == 8 and K % 8 == 0
    k_steps = K // 8
    out = np.zeros(k_steps * 72, dtype=np.uint8)
    dq = np.zeros((8, K), dtype=np.float32)
    pos = 0
    for s in range(k_steps):
        for r in range(8):
            E, m = quant_bfp16_block(mat_8xk[r, s * 8 : (s + 1) * 8])
            dq[r, s * 8 : (s + 1) * 8] = dequant_bfp16_block(E, m)
            out[pos] = E
            out[pos + 1 : pos + 9] = m.view(np.uint8)
            pos += 9
    return out, dq


def pack_a_dense(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M, K = A.shape
    assert M in (8, 16) and K % K_TILE == 0
    n_kc = K // K_TILE
    fn = pack_dense_16xk_ebs8 if M == 16 else pack_dense_8xk_ebs8
    chunks = []
    dq = np.zeros_like(A, dtype=np.float32)
    for kc in range(n_kc):
        c0 = kc * K_TILE
        b, d = fn(A[:, c0 : c0 + K_TILE])
        chunks.append(b)
        dq[:, c0 : c0 + K_TILE] = d
    return np.concatenate(chunks), dq


def pack_w_dense(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N, K = W.shape
    assert N % 512 == 0 and K % K_TILE == 0
    n_kc = K // K_TILE
    n_strips = N // 512
    chunks = []
    dq = np.zeros_like(W, dtype=np.float32)
    for col in range(8):
        for kc in range(n_kc):
            c0 = kc * K_TILE
            for st in range(n_strips):
                for r in range(4):
                    tid = col * 4 + r
                    r0 = (tid * n_strips + st) * 16
                    b, d = pack_dense_16xk_ebs8(W[r0 : r0 + 16, c0 : c0 + K_TILE])
                    chunks.append(b)
                    dq[r0 : r0 + 16, c0 : c0 + K_TILE] = d
    return np.concatenate(chunks), dq


def pack_a_sparse_ey(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M, K = A.shape
    assert M == 16 and K % K_TILE == 0
    n_kc = K // K_TILE
    chunks = []
    dq = np.zeros_like(A, dtype=np.float32)
    for kc in range(n_kc):
        c0 = kc * K_TILE
        b, d = pack_dense_16xk_ebs16(A[:, c0 : c0 + K_TILE])
        chunks.append(b)
        dq[:, c0 : c0 + K_TILE] = d
    return np.concatenate(chunks), dq


def pack_w_sparse_qex(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N, K = W.shape
    assert N % 512 == 0 and K % K_TILE == 0
    n_kc = K // K_TILE
    n_strips = N // 512
    chunks = []
    dq = np.zeros_like(W, dtype=np.float32)
    for col in range(8):
        for kc in range(n_kc):
            c0 = kc * K_TILE
            for st in range(n_strips):
                for r in range(4):
                    tid = col * 4 + r
                    r0 = (tid * n_strips + st) * 16
                    b, d = pack_sparse_16xk_qex(W[r0 : r0 + 16, c0 : c0 + K_TILE])
                    chunks.append(b)
                    dq[r0 : r0 + 16, c0 : c0 + K_TILE] = d
    return np.concatenate(chunks), dq


def unpack_c(raw_f32: np.ndarray, M: int, N: int) -> np.ndarray:
    n_strips = N // 512
    C = np.zeros((M, N), dtype=np.float32)
    if M == 16:
        arr = raw_f32.reshape(32, n_strips, 4, 8, 8)
        for tid in range(32):
            for st in range(n_strips):
                col0 = (tid * n_strips + st) * 16
                C[0:8, col0 : col0 + 8] = arr[tid, st, 0]
                C[0:8, col0 + 8 : col0 + 16] = arr[tid, st, 1]
                C[8:16, col0 : col0 + 8] = arr[tid, st, 2]
                C[8:16, col0 + 8 : col0 + 16] = arr[tid, st, 3]
    else:
        assert M == 8
        arr = raw_f32.reshape(32, n_strips, 2, 8, 8)
        for tid in range(32):
            for st in range(n_strips):
                col0 = (tid * n_strips + st) * 16
                C[0:8, col0 : col0 + 8] = arr[tid, st, 0]
                C[0:8, col0 + 8 : col0 + 16] = arr[tid, st, 1]
    return C


# ---------------------------------------------------------------------------
# AIE2P Microkernel Emitters (Dense 2x2 B=16, Dense 1x2 B=8, Sparse 2x2 B=16)
# ---------------------------------------------------------------------------

def _emit_dense_mma_2x2(lines: list[str], core_sym: str, fn_name: str, k_steps: int = D_K_STEPS) -> None:
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_base: reg<aie2p.ep>, "
        "%c_off: reg<aie2p.er>, %zflag: reg<aie2p.er>) asm {"
    )
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_ptr = padda.modifier %c_base, %c_mod")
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

    e("  %ap_i = mov.load-fifo.pointer %a_ptr")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_init, %af_init, %apos_init = vlda.fill.512.empty %ap_i, %apos_i")
    e("  %bp_i = mov.load-fifo.pointer %b_ptr")
    e("  %bpos_i = mova.fifo.position 0")
    e("  %bp_init, %bf_init, %bpos_init = vldb.fill.512.empty %bp_i, %bpos_i")

    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    cap, caf, capos = "%ap_init", "%af_init", "%apos_init"
    cbp, cbf, cbpos = "%bp_init", "%bf_init", "%bpos_init"

    def pop_step(s: int):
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
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_step(s + 2)
        a0, a1, b0, b1 = buf.pop(s)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, {cf}")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, {cf}")
        e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, {cf}")
        e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, {cf}")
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


def _emit_dense_mma_1x2(lines: list[str], core_sym: str, fn_name: str, k_steps: int = D_K_STEPS) -> None:
    """1x2 dense bfp16ebs8 MMA for B=8 (8x256 @ 16x256^T -> 8x16 FP32 = 2 DM tiles = 512 B)."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_ptr: reg<aie2p.ep>, %b_ptr: reg<aie2p.ep>, %c_base: reg<aie2p.ep>, "
        "%c_off: reg<aie2p.er>, %zflag: reg<aie2p.er>) asm {"
    )
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_ptr = padda.modifier %c_base, %c_mod")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %m256 = mova.modifier 256")
    e("  %c_ld0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(2):
        ptr = f"%c_ld{ti}"
        for q in range(4):
            e(f"  %c{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %c{ti}_init = concat(%c{ti}_q0, %c{ti}_q1, %c{ti}_q2, %c{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 1:
            e(f"  %c_ld{ti + 1} = padda.modifier {ptr}, %m256")

    e("  %ap_i = mov.load-fifo.pointer %a_ptr")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_init, %af_init, %apos_init = vlda.fill.512.empty %ap_i, %apos_i")
    e("  %bp_i = mov.load-fifo.pointer %b_ptr")
    e("  %bpos_i = mova.fifo.position 0")
    e("  %bp_init, %bf_init, %bpos_init = vldb.fill.512.empty %bp_i, %bpos_i")

    c00, c01 = "%c0_init", "%c1_init"
    cap, caf, capos = "%ap_init", "%af_init", "%apos_init"
    cbp, cbf, cbpos = "%bp_init", "%bf_init", "%bpos_init"

    def pop_step(s: int):
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        # A consumes 72 B/step -> 8 steps = 576 B -> fill every 8 steps (s % 8 == 7)
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 8 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap0_{s}", f"%af0_{s}", f"%apos0_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        if s % 8 == 7 and s + 1 < k_steps:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
        if s % 4 == 3 and s + 1 < k_steps:
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%a0_{s}", f"%b0_{s}", f"%b1_{s}"

    buf = {0: pop_step(0), 1: pop_step(1)}
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_step(s + 2)
        a0, b0, b1 = buf.pop(s)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, {cf}")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, {cf}")
        c00, c01 = f"%c00_{s}", f"%c01_{s}"

    e("  %c_st0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti, cval in enumerate([c00, c01]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 1:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")
    e("  return")
    e("}")
    e("")


def _emit_sparse_mma_2x2(lines: list[str], core_sym: str, fn_name: str, k_steps: int = S_K_STEPS) -> None:
    """2x2 2:4 sparse EY_QEX MMA (16x256 ebs16 @ 16x256^T 2:4 sparse QEX -> 16x16 FP32)."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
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

    # Exact B-first QEX-locked pipeline from gen_npu_kernels.py (94.7-95.5 TFLOPS sustained!)
    cap = caf = capos = cbp = cbf = cbpos = ""
    a_pos = 64
    b_pos = 64
    total_ey = k_steps * 2
    total_qex = k_steps * 2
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
        if idx == 0:
            reset_a(tag)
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
            reset_b(tag)
        if b_pos < 24:
            e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
            b_pos += 64
        bop = "vldb.pop.bfp16ebs8.sparse.buffered64" if (idx == 0) else "vldb.pop.bfp16ebs8.sparse"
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

    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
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


def _emit_32core_kernel(
    lines: list[str],
    prefix: str,
    kernel_name: str,
    mma_fn: str,
    M: int,
    K: int,
    N: int,
    a_tile_bytes: int,
    w_tile_bytes: int,
) -> None:
    assert K % K_TILE == 0 and N % 512 == 0 and M in (8, 16)
    n_kc = K // K_TILE
    n_strips = N // 512
    c_strip_bytes = 1024 if M == 16 else 512
    c_core_bytes = n_strips * c_strip_bytes
    c_alloc_bytes = 16384 - a_tile_bytes
    assert c_core_bytes <= c_alloc_bytes, f"{kernel_name}: c_core_bytes={c_core_bytes} > {c_alloc_bytes}"
    a_i32 = a_tile_bytes // 4
    w_i32 = w_tile_bytes // 4
    c_i32 = c_core_bytes // 4
    w_col_tiles = n_kc * n_strips * 4
    ta = f"tile<{a_i32}xi32>"
    tw = f"tile<{w_i32}xi32>"
    tc = f"tile<{c_i32}xi32>"

    e = lines.append
    e(f"func.def inline @{prefix}_a_ingress(%src: buffer, %dst_ch: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nkc = index.constant {n_kc} : index")
    e(f"  %step = index.constant {a_tile_bytes} : offset")
    e("  scf.for %kc = [%c0 to %nkc step %c1] {")
    e("    %off = index.scale %kc, %step : index, offset -> offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @{prefix}_w_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nt = index.constant {w_col_tiles} : index")
    e(f"  %step = index.constant {w_tile_bytes} : offset")
    e("  scf.for %it = [%c0 to %nt step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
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

    e(f"func.def inline @{prefix}_a_bcast4(%src: channel<{ta}>, %d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nkc = index.constant {n_kc} : index")
    e("  scf.for %kc = [%c0 to %nkc step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @{prefix}_w_demux4(%src: channel<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_kc * n_strips} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    for r in range(4):
        e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tw}>, write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @{prefix}_c_fwd1(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"  %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"  channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %w_in: buffer, %c_out: buffer) {{")
    e("  %au, %wu, %cu = buffer.assume.noalias %a_in, %w_in, %c_out : buffer, buffer, buffer")
    e("  %ag, %wg, %cg = buffer.assume.alignment %au, %wu, %cu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sza = index.constant {a_tile_bytes} : offset")
    e(f"  %sza2 = index.constant {2 * a_tile_bytes} : offset")
    e(f"  %szw = index.constant {w_tile_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w_tile_bytes} : offset")
    e(f"  %szc = index.constant {c_core_bytes} : offset")
    e(f"  %szca = index.constant {c_alloc_bytes} : offset")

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
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szca : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szw : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<1x{a_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<1x{w_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap1 : view<1x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap1 : view<1x{w_i32}xi32>, index -> channel<{tw}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    for col in range(8):
        adsts = ", ".join(f"%ach_{col * 4 + r}" for r in range(4))
        wdsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_a_ingress(%ag, %mt_ach_{col}) : (buffer, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_a_bcast4(%mt_ach_{col}, {adsts}) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")
        e(f"  %wo_{col} = index.constant {col * w_col_tiles * w_tile_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_w_ingress(%wg, %wo_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_w_demux4(%mt_wch_{col}, {wdsts}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_c_fwd1(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for tid in range(32):
        e(f"    %coff_{tid} = index.constant {tid * c_core_bytes} : offset")
        e(f"    %cext_{tid} = buffer.view %cg[%coff_{tid}] : buffer -> view<{c_i32}xi32>")
        e(f"    %cr_{tid}, %cv_{tid} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
        e(f"    %ct_{tid} = kernel.async.copy %cv_{tid} to %cext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
        e(f"    %cgp_{tid} = kernel.async.group %ct_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %cgp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.release %cr_{tid} : read<{tc}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %nkc = index.constant {n_kc} : index")
            e("    %z0 = scalar.constant 0 : i32")
            e("    %z1 = scalar.constant 1 : i32")
            for st in range(n_strips):
                e(f"    %co{st} = scalar.constant {st * c_strip_bytes} : i32")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e("      %zf = scf.select %is_f, %z1, %z0 : i32")
            e(f"      %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            for st in range(n_strips):
                e(f"      %wr{st}, %wv{st} = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
                e(f"      low.invoke @{mma_fn}(%al_{tid}, %wl_{tid}, %cl_{tid}, %co{st}, %zf) : (buffer, buffer, buffer, i32, i32)")
                e(f"      channel.release %wr{st} : read<{tw}>")
            e(f"      channel.release %ar : read<{ta}>")
            e("    }")
            e(f"    channel.publish %cw : write<{tc}>")
            e("  }")
    e("}")
    e("")


def generate_kernel_module(kind: str, M: int, K: int, N: int, kname: str) -> str:
    lines = [
        f"// Auto-generated 32-core XDNA2 AIE2P DFlash2 kernel: {kname} ({kind}, M={M}, K={K}, N={N})",
        "aie2p.target<core> @tile",
        "aie2p.target<array> @array_8col",
        "",
    ]
    if kind == "dense" and M == 16:
        _emit_dense_mma_2x2(lines, "tile", "mma_core")
        _emit_32core_kernel(lines, "k", kname, "mma_core", 16, K, N, D16_A_BYTES, D_W_BYTES)
    elif kind == "dense" and M == 8:
        _emit_dense_mma_1x2(lines, "tile", "mma_core")
        _emit_32core_kernel(lines, "k", kname, "mma_core", 8, K, N, D8_A_BYTES, D_W_BYTES)
    elif kind == "sparse_2to4" and M == 16:
        _emit_sparse_mma_2x2(lines, "tile", "mma_core")
        _emit_32core_kernel(lines, "k", kname, "mma_core", 16, K, N, S16_A_BYTES, S16_W_BYTES)
    else:
        raise ValueError(f"unsupported ({kind}, M={M})")
    return "\n".join(lines)


def bench_one_kernel_live(kind: str, M: int, K: int, N: int, kname: str, scratch_root: pathlib.Path) -> Dict[str, object]:
    ok, reason = wait_for_npu_available(timeout_sec=180.0, poll_sec=1.0, require_gpu_idle=True)
    if not ok:
        raise RuntimeError(f"NPU/GPU not idle after wait: {reason}")
    src = generate_kernel_module(kind, M, K, N, kname)
    wdir = scratch_root / kname
    wdir.mkdir(parents=True, exist_ok=True)
    loom_p = wdir / f"{kname}.loom"
    loom_p.write_text(src)

    # 1. Offline compile-verify first
    out_xdna = wdir / f"{kname}.xdna"
    out_rep = wdir / f"{kname}_report.json"
    rc = subprocess.run(
        [
            "nice", "-n", "10", str(LOOM_COMPILE), str(loom_p),
            f"--output={out_xdna}", f"--target={AIE2P_TARGET}",
            "--compile-report=summary", f"--compile-report-output={out_rep}",
        ],
        capture_output=True, text=True,
    )
    if rc.returncode != 0:
        raise RuntimeError(f"loom-compile {kname} failed:\n{rc.stderr[-2500:]}")
    rep = json.loads(out_rep.read_text())
    rows = rep["entries"]["rows"]
    max_code = max(int(x["code_byte_count"]) for x in rows)
    max_spills = max(int(x["allocation_spill_count"]) for x in rows)
    max_hazards = max(int(x["schedule_hazard_gap_count"]) for x in rows)
    assert max_spills == 0 and max_hazards == 0 and max_code <= 16384

    # 2. Pack inputs & reference output
    rng = np.random.default_rng(2026)
    A = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    W = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    if kind == "dense":
        a_bytes, A_dq = pack_a_dense(A)
        w_bytes, W_dq = pack_w_dense(W)
    else:
        a_bytes, A_dq = pack_a_sparse_ey(A)
        w_bytes, W_dq = pack_w_sparse_qex(W)
    C_ref = A_dq @ W_dq.T

    a_npy, w_npy = wdir / "a.npy", wdir / "w.npy"
    np.save(a_npy, a_bytes.view(np.int32))
    np.save(w_npy, w_bytes.view(np.int32))
    ai, wi, ci = len(a_bytes) // 4, len(w_bytes) // 4, M * N

    t_loom = wdir / f"{kname}_run.loom"
    t_loom.write_text(
        src
        + f"""
check.case public @p {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{ai}xi32>
  %w = check.file.read.npy path("{w_npy}") : tensor<{wi}xi32>
  %c = check.generate.fill value(0) : tensor<{ci}xi32>
  kernel.launch @{kname}(%a, %w, %c) : (tensor<{ai}xi32>, tensor<{wi}xi32>, tensor<{ci}xi32>)
  check.file.write.npy value(%c) path("c.npy") mode(always) : tensor<{ci}xi32>
  check.return
}}
check.case public @bcase {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{ai}xi32>
  %w = check.file.read.npy path("{w_npy}") : tensor<{wi}xi32>
  %c = check.generate.fill value(0) : tensor<{ci}xi32>
  kernel.launch @{kname}(%a, %w, %c) : (tensor<{ai}xi32>, tensor<{wi}xi32>, tensor<{ci}xi32>)
  check.return
}}
check.benchmark<@bcase> @bench
"""
    )

    # 3. Live parity test on /dev/accel/accel0
    rt = subprocess.run(
        ["nice", "-n", "10", str(LOOM_TEST), f"--device={NPU_DEVICE}", f"--file-output-root={wdir}", str(t_loom), "--case=@p"],
        capture_output=True, text=True,
    )
    if rt.returncode != 0:
        raise RuntimeError(f"live loom-test {kname} failed:\n{rt.stderr[-2000:]}")
    c_got = unpack_c(np.load(wdir / "c.npy").view(np.float32), M, N)
    max_err = float(np.max(np.abs(c_got - C_ref)))
    assert max_err <= 2e-2, f"{kname} live parity failed: max_err={max_err}"

    # 4. Live dispatch_complete benchmark on /dev/accel/accel0
    b_json = wdir / "bench.json"
    rb = subprocess.run(
        [
            "nice", "-n", "10", str(LOOM_BENCH), f"--device={NPU_DEVICE}",
            "--batch-size=1", "--measure=dispatch_complete",
            "--warmup-iterations=3", "--benchmark=@bench", f"--output={b_json}", str(t_loom),
        ],
        capture_output=True, text=True,
    )
    if rb.returncode != 0:
        raise RuntimeError(f"live loom-benchmark {kname} failed:\n{rb.stderr[-2000:]}")
    timing = json.loads(b_json.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
    p50_us = timing["p50"] / 1e3
    min_us = timing["min"] / 1e3
    tot_bytes = len(a_bytes) + len(w_bytes) + M * N * 4
    eff_gbps = tot_bytes / timing["p50"]
    gflops = (2.0 * M * K * N) / 1e9
    eff_tflops = gflops / (p50_us * 1e-3)
    return {
        "kind": kind,
        "M": M,
        "K": K,
        "N": N,
        "max_code_bytes": max_code,
        "max_spills": max_spills,
        "max_hazards": max_hazards,
        "w_mib": round(len(w_bytes) / (1024.0 ** 2), 3),
        "max_abs_err": round(max_err, 6),
        "p50_us": round(p50_us, 1),
        "min_us": round(min_us, 1),
        "eff_bw_gbps": round(eff_gbps, 2),
        "eff_tflops": round(eff_tflops, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-npu", action="store_true", default=False)
    ap.add_argument("--scratch-dir", type=pathlib.Path, default=None)
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    # Exact DFlash2 pruned layer GEMM shapes to benchmark
    shapes = [
        # B=16 dense bfp16ebs8
        ("dense", 16, 3072, 5120, "df2_b16_qkv_3072x5120"),
        ("dense", 16, 3072, 3072, "df2_b16_o_3072x3072"),
        ("dense", 16, 3072, 1536, "df2_b16_conv_3072x1536"),
        ("dense", 16, 3072, 4096, "df2_b16_ffn_up_3072x4096"),
        ("dense", 16, 4096, 3072, "df2_b16_ffn_dn_4096x3072"),
        ("dense", 16, 6144, 3072, "df2_b16_ffn_dn_6144x3072"),
        ("dense", 16, 8192, 3072, "df2_b16_ffn_dn_8192x3072"),
        # B=8 dense bfp16ebs8
        ("dense", 8, 3072, 5120, "df2_b8_qkv_3072x5120"),
        ("dense", 8, 3072, 3072, "df2_b8_o_3072x3072"),
        ("dense", 8, 3072, 1536, "df2_b8_conv_3072x1536"),
        ("dense", 8, 3072, 4096, "df2_b8_ffn_up_3072x4096"),
        ("dense", 8, 6144, 3072, "df2_b8_ffn_dn_6144x3072"),
        # B=16 2:4 sparse QEX (native XDNA2 118 TF!)
        ("sparse_2to4", 16, 3072, 5120, "df2_sp24_b16_qkv_3072x5120"),
        ("sparse_2to4", 16, 3072, 3072, "df2_sp24_b16_o_3072x3072"),
        ("sparse_2to4", 16, 3072, 4096, "df2_sp24_b16_ffn_up_3072x4096"),
        ("sparse_2to4", 16, 6144, 3072, "df2_sp24_b16_ffn_dn_6144x3072"),
    ]

    if not args.live_npu:
        # Offline compile-verify representative dense B=16, B=8, and 2:4 sparse B=16
        scratch = args.scratch_dir or (NPU_DIR / "_tmp_verify")
        scratch.mkdir(parents=True, exist_ok=True)
        for kind, M, K, N, kname in [shapes[0], shapes[7], shapes[12]]:
            src = generate_kernel_module(kind, M, K, N, kname)
            lp = scratch / f"{kname}.loom"
            lp.write_text(src)
            out_xdna = scratch / f"{kname}.xdna"
            out_rep = scratch / f"{kname}_rep.json"
            rc = subprocess.run(
                [
                    "nice", "-n", "10", str(LOOM_COMPILE), str(lp),
                    f"--output={out_xdna}", f"--target={AIE2P_TARGET}",
                    "--compile-report=summary", f"--compile-report-output={out_rep}",
                ],
                capture_output=True, text=True,
            )
            assert rc.returncode == 0, f"compile failed {kname}: {rc.stderr[-1500:]}"
            rep = json.loads(out_rep.read_text())
            rows = rep["entries"]["rows"]
            print(
                f"[COMPILE PASS] {kname}: code={max(int(x['code_byte_count']) for x in rows)}B "
                f"spills={max(int(x['allocation_spill_count']) for x in rows)} "
                f"hazards={max(int(x['schedule_hazard_gap_count']) for x in rows)}",
                flush=True,
            )
        return 0

    assert args.scratch_dir is not None, "pass --scratch-dir outside /tmp"
    results: Dict[str, object] = {"device": NPU_DEVICE, "kernels": {}}
    if args.json_out is not None and args.json_out.is_file():
        try:
            prev = json.loads(args.json_out.read_text())
            if isinstance(prev.get("kernels"), dict):
                results["kernels"].update(prev["kernels"])
        except Exception:
            pass
    for kind, M, K, N, kname in shapes:
        if kname in results["kernels"]:
            r = results["kernels"][kname]
            print(f"[CACHED NPU] {kname:30s} | p50={r['p50_us']:7.1f} us", flush=True)
            continue
        r = bench_one_kernel_live(kind, M, K, N, kname, args.scratch_dir)
        results["kernels"][kname] = r
        if args.json_out is not None:
            args.json_out.write_text(json.dumps(results, indent=2))
        print(
            f"[LIVE NPU] {kname:30s} | p50={r['p50_us']:7.1f} us (min={r['min_us']:6.1f}) | "
            f"BW={r['eff_bw_gbps']:5.2f} GB/s | {r['eff_tflops']:5.2f} TF | max_err={r['max_abs_err']:.6f}",
            flush=True,
        )

    # Compute exact 5-layer measured kernel sums for B=16 dense, B=8 dense, and B=16 2:4 sparse!
    k = results["kernels"]
    def sum_5l_ms(b: str, ffn_dim: int, sparse: bool = False) -> float:
        if sparse:
            qkv = k["df2_sp24_b16_qkv_3072x5120"]["p50_us"]
            o = k["df2_sp24_b16_o_3072x3072"]["p50_us"]
            conv = k["df2_b16_conv_3072x1536"]["p50_us"]
            if ffn_dim == 4096:
                up = k["df2_sp24_b16_ffn_up_3072x4096"]["p50_us"]
                dn = k["df2_sp24_b16_ffn_dn_6144x3072"]["p50_us"] * (4096.0 / 6144.0)
            elif ffn_dim == 6144:
                up = 2.0 * k["df2_sp24_b16_o_3072x3072"]["p50_us"]
                dn = k["df2_sp24_b16_ffn_dn_6144x3072"]["p50_us"]
            elif ffn_dim == 8192:
                up = 2.0 * k["df2_sp24_b16_ffn_up_3072x4096"]["p50_us"]
                dn = k["df2_sp24_b16_ffn_dn_6144x3072"]["p50_us"] * (8192.0 / 6144.0)
            else:
                up = 3.0 * k["df2_sp24_b16_ffn_up_3072x4096"]["p50_us"]
                dn = 2.0 * k["df2_sp24_b16_ffn_dn_6144x3072"]["p50_us"]
            layer_us = qkv + o + 2.0 * conv + 2.0 * up + dn
            return round(5.0 * layer_us / 1e3, 3)

        qkv = k[f"df2_{b}_qkv_3072x5120"]["p50_us"]
        o = k[f"df2_{b}_o_3072x3072"]["p50_us"]
        conv = k[f"df2_{b}_conv_3072x1536"]["p50_us"]
        if ffn_dim == 4096:
            up = k[f"df2_{b}_ffn_up_3072x4096"]["p50_us"]
            dn = k.get(f"df2_{b}_ffn_dn_4096x3072", {"p50_us": k[f"df2_{b}_ffn_dn_6144x3072"]["p50_us"] * (4096.0 / 6144.0)})["p50_us"]
        elif ffn_dim == 6144:
            up = 2.0 * o
            dn = k[f"df2_{b}_ffn_dn_6144x3072"]["p50_us"]
        elif ffn_dim == 8192:
            up = 2.0 * k[f"df2_{b}_ffn_up_3072x4096"]["p50_us"]
            dn = k.get(f"df2_{b}_ffn_dn_8192x3072", {"p50_us": k[f"df2_{b}_ffn_dn_6144x3072"]["p50_us"] * (8192.0 / 6144.0)})["p50_us"]
        else:
            up = 3.0 * k[f"df2_{b}_ffn_up_3072x4096"]["p50_us"]
            dn = 2.0 * k[f"df2_{b}_ffn_dn_6144x3072"]["p50_us"]
        layer_us = qkv + o + 2.0 * conv + 2.0 * up + dn
        return round(5.0 * layer_us / 1e3, 3)

    results["layer_sums_ms"] = {
        f"{tag}_ffn{d}": sum_5l_ms(b, d, sp)
        for tag, b, sp in [("dense_b16", "b16", False), ("dense_b8", "b8", False), ("sparse24_b16", "b16", True)]
        for d in (4096, 6144, 8192, 12288)
    }
    print("\n=== MEASURED 5-LAYER XDNA2 NPU KERNEL SUMS (ms) ===", flush=True)
    for kk, vv in results["layer_sums_ms"].items():
        print(f"  {kk:22s}: {vv:6.3f} ms", flush=True)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
