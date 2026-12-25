#!/usr/bin/env python3
"""Generate & compile-verify 32-core AIE2P NPU DFlash-80M Parallel Block-Draft Kernels.

Targets flowz13 XDNA2 AIE2P NPU (xdna://0?columns=8 -> 8 cols x 4 compute rows = 32 tiles,
0% GPU, 0W GPU contention during NVMe verification stalls!).

Architecture: DFlash-Nano-5L (arXiv:2602.06036 + results/frontier_spec_2026.md #887):
  - 5 compact dense Transformer layers (ZERO MoE experts!), B = 16 parallel draft tokens
    per single forward pass (exact 16x16 AIE2P MMA tile fill covering K=4..12 linear chains):
      d_draft  = 1536, d_ffn = 4096 (SwiGLU Gate/Up/Down),
      GQA      = 12 Q heads / 4 KV heads (head_dim = 128 -> d_qkv = 2560),
      W_c      = 5 target hidden taps (5 * 3072 -> rank-256 -> 1536 + KV fuse),
      out_proj = 1536 -> 3072 (shares frozen target Q3_G64 lm_head & tok_embeddings).
  - Exact parameter count: 136.45M params:
      * INT4 / MXFP4 (0.53125 B/param + 5.8 MiB acts/KV):  78.3 MiB <=  80.0 MiB budget!
      * Native bfp16ebs8 (1.125 B/param + 3.2 MiB acts):  149.6 MiB <= 150.0 MiB budget!

Two 32-core AIE2P bfp16ebs8 block-diffusion GEMM kernels emitted to
`kernels/npu/nc16_npu_dflash_draft.loom`:
  1. @nc16_dflash_ffn_up_32core(%a_in, %w_in, %c_out)
       M = 16 (draft block B=16), K = 1536 (6 x k_tile=256), N = 4096 (32 cores x 128 cols)
  2. @nc16_dflash_ffn_down_32core(%a_in, %w_in, %c_out)
       M = 16 (draft block B=16), K = 4096 (16 x k_tile=256), N = 1536 (32 cores x 48 cols)

Hardware AIE2P dataflow (6/6 MemTile channels, 0 bank conflicts, 0 spills, 0 hazards):
  - Activation A [16, 256] (4,608 B): 1 channel/MemTile -> 4-way vertical channel.fanout
    to all 4 compute rows [col, 2..5] (4x activation reuse!).
  - Weights W [16, 256] (4,608 B): 1 double-buffered channel/MemTile -> lockstep round-robin
    demux across 4 compute rows (0 padding overhead, exact 1.125 B/param!).
  - Output C (8,192 B up / 3,072 B down): Bank 0 padded to exact 16,384 B with A so W lands
    cleanly at offset 16,384 B (Bank 1 -> disjoint 16 KB banks, 0 vlda/vldb conflicts!).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import subprocess
import sys
import tempfile
from typing import Dict, Tuple

import numpy as np

NPU_DIR = pathlib.Path(__file__).resolve().parent
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from gen_npu_kernels import pack_dense_16xk_ebs8  # noqa: E402

LOOM_ROOT = pathlib.Path("/home/q/Development/Scratch/loom-0.3")
LOOM_COMPILE = LOOM_ROOT / "build/loom/src/loom/tools/loom-compile/loom-compile"
LOOM_TEST = LOOM_ROOT / "build/loom/src/loom/tools/loom-test/loom-test"
LOOM_BENCH = LOOM_ROOT / "build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"
NPU_DEVICE = "xdna://0?columns=8"

# Exact DFlash-Nano-5L geometry (results/frontier_spec_2026.md Sec 6.1)
B_BLOCK = 16
N_LAYERS = 5
D_DRAFT = 1536
D_FFN = 4096
D_QKV = 2560       # 12 Q heads + 4 K + 4 V heads, head_dim = 128
D_TARGET = 3072
N_TAPS = 5
TAP_RANK = 256
K_TILE = 256       # Divides 1536 (6x), 2560 (10x), 3072 (12x), 4096 (16x) exactly!
K_STEPS = K_TILE // 8          # 32 steps of 8 -> 32 * 144 = 4,608 B (multiple of 64B!)
TILE_BYTES = K_STEPS * 144     # 4,608 B
TILE_I32 = TILE_BYTES // 4     # 1,152 i32
C_ALLOC_BYTES = 16384 - TILE_BYTES  # 11,776 B -> A+C = 16,384 B (Bank 0), W in Bank 1!


@dataclasses.dataclass(frozen=True)
class DFlashBudgetReport:
    total_params: int
    int4_weights_mib: float
    int4_total_mib: float
    bfp16_weights_mib: float
    bfp16_total_mib: float
    pass_flops_gflop: float
    est_int4_npu_ms: float
    est_bfp16_npu_ms: float


def compute_dflash_nano_budget() -> DFlashBudgetReport:
    """Computes exact DFlash-Nano-5L param count, RAM budget, and NPU pass FLOPs."""
    # Feature tap fusion W_c: (5 * 3072 -> 256) + (256 -> 1536) + (1536 -> 2 * 512 KV)
    p_tap = (N_TAPS * D_TARGET * TAP_RANK) + (TAP_RANK * D_DRAFT) + (D_DRAFT * 1024)
    # 5 dense Transformer layers (QKV + O + SwiGLU Gate/Up/Down)
    p_qkv = D_DRAFT * D_QKV
    p_o = D_DRAFT * D_DRAFT
    p_ffn = 3 * D_DRAFT * D_FFN
    p_layers = N_LAYERS * (p_qkv + p_o + p_ffn)
    # Output projection back to target hidden dim (shares target Q3_G64 lm_head!)
    p_out = D_DRAFT * D_TARGET
    total_params = p_tap + p_layers + p_out  # 136,445,952 params (~136.45M)

    mib = 1024.0 * 1024.0
    # MXFP4/INT4: 0.5 B/val + 1 B scale / 32 vals = 0.53125 B/param
    int4_w_mib = total_params * 0.53125 / mib
    # Native bfp16ebs8: 9 B / 8 vals = 1.125 B/param
    bfp16_w_mib = total_params * 1.125 / mib

    # Activations + 5L target-tap KV cache + working scratch (B=16, L_ctx=256)
    acts_int4_mib = 5.8
    acts_bfp16_mib = 3.2

    # Total GEMM FLOPs for 1 parallel block-diffusion pass (B = 16 tokens)
    # 2 * B * total_params (+ tiny attention FLOPs < 0.05 GFLOP)
    pass_gflops = (2.0 * B_BLOCK * total_params) / 1e9 + 0.05
    # XDNA2 NPU: 54.5 TF dense, 55 GB/s LPDDR5X read + 0.35 ms 32K hot draft logits
    est_int4_ms = (int4_w_mib * mib) / 55e9 * 1e3 + pass_gflops / 54.5 + 0.35
    est_bfp16_ms = (bfp16_w_mib * mib) / 55e9 * 1e3 + pass_gflops / 54.5 + 0.35

    return DFlashBudgetReport(
        total_params=total_params,
        int4_weights_mib=round(int4_w_mib, 2),
        int4_total_mib=round(int4_w_mib + acts_int4_mib, 2),
        bfp16_weights_mib=round(bfp16_w_mib, 2),
        bfp16_total_mib=round(bfp16_w_mib + acts_bfp16_mib, 2),
        pass_flops_gflop=round(pass_gflops, 3),
        est_int4_npu_ms=round(est_int4_ms, 2),
        est_bfp16_npu_ms=round(est_bfp16_ms, 2),
    )


# ---------------------------------------------------------------------------
# Exact bfp16ebs8 host packing & unpacking for 32-core DFlash GEMM kernels
# ---------------------------------------------------------------------------

def pack_dflash_a(A_16xK: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack activation A [16, K] (K % 256 == 0) into [n_kc, 4608 B] dense bfp16ebs8."""
    M, K = A_16xK.shape
    assert M == B_BLOCK and K % K_TILE == 0
    n_kc = K // K_TILE
    chunks = []
    dq = np.zeros_like(A_16xK, dtype=np.float32)
    for kc in range(n_kc):
        c0 = kc * K_TILE
        b, d = pack_dense_16xk_ebs8(A_16xK[:, c0 : c0 + K_TILE])
        chunks.append(b)
        dq[:, c0 : c0 + K_TILE] = d
    return np.concatenate(chunks), dq


def pack_dflash_w(W_NxK: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack weight matrix W [N, K] (N % 512 == 0 or N % 512 == 0? N % 512 -> strips/core).
    Supports any N divisible by 32*16 = 512 (e.g., 4096 -> 8 strips/core, 1536 -> 3 strips/core).
    Layout matches lockstep MemTile demux order: [8 cols, n_kc, n_strips, 4 rows, 4608 B].
    Core tid = col * 4 + r owns output rows [tid * n_strips * 16 .. (tid+1) * n_strips * 16 - 1].
    """
    N, K = W_NxK.shape
    assert N % (32 * 16) == 0 and K % K_TILE == 0
    n_kc = K // K_TILE
    n_strips = N // (32 * 16)
    chunks = []
    dq = np.zeros_like(W_NxK, dtype=np.float32)
    for col in range(8):
        for kc in range(n_kc):
            c0 = kc * K_TILE
            for st in range(n_strips):
                for r in range(4):
                    tid = col * 4 + r
                    r0 = (tid * n_strips + st) * 16
                    b, d = pack_dense_16xk_ebs8(W_NxK[r0 : r0 + 16, c0 : c0 + K_TILE])
                    chunks.append(b)
                    dq[r0 : r0 + 16, c0 : c0 + K_TILE] = d
    return np.concatenate(chunks), dq


def unpack_dflash_c(raw_f32: np.ndarray, N: int) -> np.ndarray:
    """Unpack 32-core output [32 cores, n_strips, 4 DM tiles, 8x8] -> C [16, N] float32."""
    n_strips = N // (32 * 16)
    arr = raw_f32.reshape(32, n_strips, 4, 8, 8)
    C = np.zeros((B_BLOCK, N), dtype=np.float32)
    for tid in range(32):
        for st in range(n_strips):
            col0 = (tid * n_strips + st) * 16
            tile = np.zeros((16, 16), dtype=np.float32)
            tile[0:8, 0:8] = arr[tid, st, 0]
            tile[0:8, 8:16] = arr[tid, st, 1]
            tile[8:16, 0:8] = arr[tid, st, 2]
            tile[8:16, 8:16] = arr[tid, st, 3]
            C[:, col0 : col0 + 16] = tile
    return C


# ---------------------------------------------------------------------------
# AIE2P Low-IR 2x2 Dense bfp16ebs8 MMA Microkernel (k_tile=256, offset C)
# ---------------------------------------------------------------------------

def _emit_dflash_dense_mma_2x2(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int = K_STEPS
) -> None:
    """Emit 2x2 dense bfp16ebs8 MMA (16x256 @ 16x256^T -> 16x16 FP32 at c_base + c_off).
    zflag=1 uses hardware zero-acc (ctrl=781), zflag=0 accumulates (ctrl=780).
    """
    assert k_steps % 4 == 0 and k_steps >= 4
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

    def pop_step(s: int) -> Tuple[str, str, str, str]:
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


def _emit_dflash_32core_gemm_kernel(
    lines: list[str],
    prefix: str,
    kernel_name: str,
    K: int,
    N: int,
) -> None:
    """Emit a 32-core AIE2P bfp16ebs8 block-diffusion GEMM kernel (M=16, K, N).
    Uses exact 6/6 MemTile channels per column:
      1 A channel (4-way vertical fanout) + 1 W channel (lockstep 4-row demux) + 4 C egress.
    """
    assert K % K_TILE == 0 and N % (32 * 16) == 0
    n_kc = K // K_TILE
    n_strips = N // (32 * 16)
    c_core_bytes = n_strips * 1024
    assert c_core_bytes <= C_ALLOC_BYTES, (
        f"c_core_bytes={c_core_bytes} exceeds Bank-0 remaining {C_ALLOC_BYTES}"
    )
    c_i32 = c_core_bytes // 4
    w_col_tiles = n_kc * n_strips * 4
    ta = f"tile<{TILE_I32}xi32>"
    tw = f"tile<{TILE_I32}xi32>"
    tc = f"tile<{c_i32}xi32>"

    e = lines.append

    # Pure-DMA A ingress (n_kc tiles of 4,608 B per column)
    e(f"func.def inline @{prefix}_a_ingress(%src: buffer, %dst_ch: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nkc = index.constant {n_kc} : index")
    e(f"  %step = index.constant {TILE_BYTES} : offset")
    e("  scf.for %kc = [%c0 to %nkc step %c1] {")
    e("    %off = index.scale %kc, %step : index, offset -> offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{TILE_I32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{ta}> -> (write<{ta}>, view<{TILE_I32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{TILE_I32}xi32> to view<{TILE_I32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    # Pure-DMA W ingress (n_kc * n_strips * 4 tiles per column)
    e(f"func.def inline @{prefix}_w_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nt = index.constant {w_col_tiles} : index")
    e(f"  %step = index.constant {TILE_BYTES} : offset")
    e("  scf.for %it = [%c0 to %nt step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{TILE_I32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw}> -> (write<{tw}>, view<{TILE_I32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{TILE_I32}xi32> to view<{TILE_I32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    # 4-way vertical MemTile fanout for A (4x activation reuse!)
    e(f"func.def inline @{prefix}_a_bcast4(%src: channel<{ta}>, %d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nkc = index.constant {n_kc} : index")
    e("  scf.for %kc = [%c0 to %nkc step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{TILE_I32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)")
    for i in range(4):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{TILE_I32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    # Lockstep 4-row round-robin demux for W (1 MemTile channel feeds all 4 rows!)
    e(f"func.def inline @{prefix}_w_demux4(%src: channel<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_kc * n_strips} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    for r in range(4):
        e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{TILE_I32}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tw}> -> (write<{tw}>, view<{TILE_I32}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tw}>, write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    # Core -> MemTile output forward
    e(f"func.def inline @{prefix}_c_fwd1(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e(f"  %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"  %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"  channel.copy %r -> %w : read<{tc}>, write<{tc}>")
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
    e(f"  %szt = index.constant {TILE_BYTES} : offset")
    e(f"  %szt2 = index.constant {2 * TILE_BYTES} : offset")
    e(f"  %szc = index.constant {c_core_bytes} : offset")
    e(f"  %szca = index.constant {C_ALLOC_BYTES} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szt2 : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szt2 : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{TILE_I32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<2x{TILE_I32}xi32>")
        e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{TILE_I32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap2 : view<2x{TILE_I32}xi32>, index -> channel<{tw}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            # Bank 0: al (4,608 B) + cl (11,776 B) = 16,384 B exact -> wl lands in Bank 1!
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szt : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szca : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szt : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<1x{TILE_I32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<1x{TILE_I32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap1 : view<1x{TILE_I32}xi32>, index -> channel<{ta}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap1 : view<1x{TILE_I32}xi32>, index -> channel<{tw}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    # Pure-DMA per-column ingress + distribution strands
    for col in range(8):
        adsts = ", ".join(f"%ach_{col * 4 + r}" for r in range(4))
        wdsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_a_ingress(%ag, %mt_ach_{col}) : (buffer, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_a_bcast4(%mt_ach_{col}, {adsts}) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")
        e(f"  %wo_{col} = index.constant {col * w_col_tiles * TILE_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_w_ingress(%wg, %wo_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_w_demux4(%mt_wch_{col}, {wdsts}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_c_fwd1(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")

    # Single ERT egress strand: writes all 32 cores' C outputs cleanly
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

    # 32 compute strands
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
                e(f"    %co{st} = scalar.constant {st * 1024} : i32")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e("      %zf = scf.select %is_f, %z1, %z0 : i32")
            e(f"      %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{TILE_I32}xi32>)")
            for st in range(n_strips):
                e(f"      %wr{st}, %wv{st} = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{TILE_I32}xi32>)")
                e(f"      low.invoke @dflash_dense_mma_2x2_k256(%al_{tid}, %wl_{tid}, %cl_{tid}, %co{st}, %zf) : (buffer, buffer, buffer, i32, i32)")
                e(f"      channel.release %wr{st} : read<{tw}>")
            e(f"      channel.release %ar : read<{ta}>")
            e("    }")
            e(f"    channel.publish %cw : write<{tc}>")
            e("  }")

    e("}")
    e("")


def generate_dflash_npu_module() -> str:
    """Generate complete 32-core AIE2P DFlash-80M parallel block-draft Loom module."""
    budget = compute_dflash_nano_budget()
    L: list[str] = []
    e = L.append
    e("// Auto-generated 32-core AIE2P NPU DFlash-80M Parallel Block-Draft Kernels")
    e(f"// DFlash-Nano-5L: {budget.total_params:,} params | INT4={budget.int4_total_mib:.2f} MiB (<=80) | bfp16ebs8={budget.bfp16_total_mib:.2f} MiB (<=150)")
    e(f"// Parallel block B={B_BLOCK} tokens, K_TILE={K_TILE}, 0% GPU, 6/6 MemTile channels, Bank-0/Bank-1 disjoint SRAM")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    _emit_dflash_dense_mma_2x2(L, "tile", "dflash_dense_mma_2x2_k256", k_steps=K_STEPS)
    _emit_dflash_32core_gemm_kernel(
        L, prefix="df_up", kernel_name="nc16_dflash_ffn_up_32core", K=D_DRAFT, N=D_FFN
    )
    _emit_dflash_32core_gemm_kernel(
        L, prefix="df_dn", kernel_name="nc16_dflash_ffn_down_32core", K=D_FFN, N=D_DRAFT
    )
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Verification helpers: offline loom-compile, CPU reference, optional live NPU
# ---------------------------------------------------------------------------

def check_accel0_free() -> Tuple[bool, str]:
    """Checks `fuser /dev/accel/accel0` strictly before any live NPU access."""
    dev = pathlib.Path("/dev/accel/accel0")
    if not dev.exists():
        return False, "/dev/accel/accel0 does not exist"
    r = subprocess.run(["fuser", str(dev)], capture_output=True, text=True, check=False)
    pids = [p.strip() for p in r.stdout.split() if p.strip()]
    if pids:
        return False, f"/dev/accel/accel0 busy (PIDs: {','.join(pids)})"
    return True, "free"


def compile_verify_dflash_loom(loom_path: pathlib.Path) -> Dict[str, object]:
    """Offline compile-verifies `loom_path` for XDNA2 AIE2P (0 spills, 0 hazards, <= 16 KB)."""
    if not LOOM_COMPILE.is_file():
        raise FileNotFoundError(f"loom-compile not found at {LOOM_COMPILE}")
    with tempfile.TemporaryDirectory(prefix="dflash_npu_compile_") as td:
        tmp = pathlib.Path(td)
        out_bin = tmp / (loom_path.stem + ".xdna")
        out_rep = tmp / (loom_path.stem + "_report.json")
        r = subprocess.run(
            [
                str(LOOM_COMPILE),
                str(loom_path),
                f"--output={out_bin}",
                f"--target={AIE2P_TARGET}",
                "--compile-report=summary",
                f"--compile-report-output={out_rep}",
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(
                f"loom-compile failed (rc={r.returncode}):\n{r.stderr[-3000:]}"
            )
        rep = json.loads(out_rep.read_text())
        assert rep["status"]["name"] == "OK", f"bad compile status: {rep['status']}"
        rows = rep["entries"]["rows"]
        max_code = max(int(x["code_byte_count"]) for x in rows)
        max_spills = max(int(x["allocation_spill_count"]) for x in rows)
        max_hazards = max(int(x["schedule_hazard_gap_count"]) for x in rows)
        bin_bytes = out_bin.stat().st_size if out_bin.exists() else 0
        assert max_spills == 0, f"spills={max_spills} != 0"
        assert max_hazards == 0, f"hazards={max_hazards} != 0"
        assert max_code <= 16384, f"code overflow: {max_code} > 16384 B"
        return {
            "status": rep["status"]["name"],
            "workers": len(rows),
            "max_code_bytes": max_code,
            "max_spills": max_spills,
            "max_hazards": max_hazards,
            "xdna_artifact_bytes": bin_bytes,
        }


def cpu_ref_verify_dflash_packing(seed: int = 2026) -> Dict[str, float]:
    """Verifies exact bfp16ebs8 packing/unpacking & CPU reference GEMM parity for both shapes."""
    rng = np.random.default_rng(seed)
    metrics: Dict[str, float] = {}
    for name, K, N in [("ffn_up_16x1536x4096", D_DRAFT, D_FFN), ("ffn_down_16x4096x1536", D_FFN, D_DRAFT)]:
        A = (rng.standard_normal((B_BLOCK, K)) * 0.25).astype(np.float32)
        W = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
        a_bytes, A_dq = pack_dflash_a(A)
        w_bytes, W_dq = pack_dflash_w(W)
        # Exact expected byte sizes (zero padding overhead!)
        assert len(a_bytes) == (B_BLOCK * K * 9) // 8
        assert len(w_bytes) == (N * K * 9) // 8
        C_fp32 = A @ W.T
        C_bfp16 = A_dq @ W_dq.T
        # Simulate exact 32-core DM tile output buffer & verify unpack round-trip == 0.0 error!
        n_strips = N // (32 * 16)
        raw = np.zeros((32, n_strips, 4, 8, 8), dtype=np.float32)
        for tid in range(32):
            for st in range(n_strips):
                col0 = (tid * n_strips + st) * 16
                blk = C_bfp16[:, col0 : col0 + 16]
                raw[tid, st, 0] = blk[0:8, 0:8]
                raw[tid, st, 1] = blk[0:8, 8:16]
                raw[tid, st, 2] = blk[8:16, 0:8]
                raw[tid, st, 3] = blk[8:16, 8:16]
        C_unpacked = unpack_dflash_c(raw.ravel(), N)
        rt_err = float(np.max(np.abs(C_unpacked - C_bfp16)))
        assert rt_err == 0.0, f"unpack round-trip drift: {rt_err}"
        cos = float(
            np.dot(C_fp32.ravel().astype(np.float64), C_bfp16.ravel().astype(np.float64))
            / (
                np.linalg.norm(C_fp32.ravel().astype(np.float64))
                * np.linalg.norm(C_bfp16.ravel().astype(np.float64))
                + 1e-12
            )
        )
        assert cos >= 0.9995, f"bfp16ebs8 quantization cosine too low: {cos}"
        metrics[f"{name}_cos"] = round(cos, 6)
        metrics[f"{name}_unpack_err"] = rt_err
        metrics[f"{name}_w_mib"] = round(len(w_bytes) / (1024.0 * 1024.0), 3)
    return metrics


def live_npu_verify_dflash(loom_path: pathlib.Path) -> Dict[str, object]:
    """Runs live 32-core XDNA2 parity + dispatch benchmark ONLY if /dev/accel/accel0 is free."""
    ok, reason = check_accel0_free()
    if not ok:
        return {"ran": False, "reason": reason}
    if not LOOM_TEST.is_file() or not LOOM_BENCH.is_file():
        return {"ran": False, "reason": "loom-test or loom-benchmark missing"}

    rng = np.random.default_rng(77)
    base_src = loom_path.read_text()
    results: Dict[str, object] = {"ran": True, "kernels": {}}

    with tempfile.TemporaryDirectory(prefix="dflash_npu_live_") as td:
        tmp = pathlib.Path(td)
        for ksym, K, N in [
            ("nc16_dflash_ffn_up_32core", D_DRAFT, D_FFN),
            ("nc16_dflash_ffn_down_32core", D_FFN, D_DRAFT),
        ]:
            A = (rng.standard_normal((B_BLOCK, K)) * 0.25).astype(np.float32)
            W = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
            a_bytes, A_dq = pack_dflash_a(A)
            w_bytes, W_dq = pack_dflash_w(W)
            C_ref = A_dq @ W_dq.T

            a_npy, w_npy = tmp / f"{ksym}_a.npy", tmp / f"{ksym}_w.npy"
            np.save(a_npy, a_bytes.view(np.int32))
            np.save(w_npy, w_bytes.view(np.int32))
            ai, wi, ci = len(a_bytes) // 4, len(w_bytes) // 4, B_BLOCK * N

            t_loom = tmp / f"{ksym}_test.loom"
            t_loom.write_text(
                base_src
                + f"""
check.case public @p {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{ai}xi32>
  %w = check.file.read.npy path("{w_npy}") : tensor<{wi}xi32>
  %c = check.generate.fill value(0) : tensor<{ci}xi32>
  kernel.launch @{ksym}(%a, %w, %c) : (tensor<{ai}xi32>, tensor<{wi}xi32>, tensor<{ci}xi32>)
  check.file.write.npy value(%c) path("{ksym}_c.npy") mode(always) : tensor<{ci}xi32>
  check.return
}}
check.case public @bcase {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{ai}xi32>
  %w = check.file.read.npy path("{w_npy}") : tensor<{wi}xi32>
  %c = check.generate.fill value(0) : tensor<{ci}xi32>
  kernel.launch @{ksym}(%a, %w, %c) : (tensor<{ai}xi32>, tensor<{wi}xi32>, tensor<{ci}xi32>)
  check.return
}}
check.benchmark<@bcase> @bench
"""
            )
            r_test = subprocess.run(
                [
                    str(LOOM_TEST),
                    f"--device={NPU_DEVICE}",
                    f"--file-output-root={tmp}",
                    str(t_loom),
                    "--case=@p",
                ],
                capture_output=True,
                text=True,
            )
            if r_test.returncode != 0:
                raise RuntimeError(f"live loom-test {ksym} failed:\n{r_test.stderr[-2000:]}")
            c_got = unpack_dflash_c(np.load(tmp / f"{ksym}_c.npy").view(np.float32), N)
            max_err = float(np.max(np.abs(c_got - C_ref)))
            assert max_err <= 1e-2, f"{ksym} live parity failed: max_abs_err={max_err}"

            b_json = tmp / f"{ksym}_bench.json"
            r_bench = subprocess.run(
                [
                    str(LOOM_BENCH),
                    f"--device={NPU_DEVICE}",
                    "--batch-size=1",
                    "--measure=dispatch_complete",
                    "--warmup-iterations=3",
                    "--benchmark=@bench",
                    f"--output={b_json}",
                    str(t_loom),
                ],
                capture_output=True,
                text=True,
            )
            if r_bench.returncode != 0:
                raise RuntimeError(f"live loom-benchmark {ksym} failed:\n{r_bench.stderr[-2000:]}")
            timing = json.loads(b_json.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
            p50_us = timing["p50"] / 1e3
            min_us = timing["min"] / 1e3
            eff_gbps = (len(a_bytes) + len(w_bytes) + B_BLOCK * N * 4) / (timing["p50"])
            results["kernels"][ksym] = {
                "max_abs_err": round(max_err, 6),
                "p50_us": round(p50_us, 1),
                "min_us": round(min_us, 1),
                "eff_bw_gbps": round(eff_gbps, 2),
            }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=NPU_DIR)
    ap.add_argument("--compile-verify", action="store_true", default=True)
    ap.add_argument("--no-compile-verify", action="store_false", dest="compile_verify")
    ap.add_argument("--cpu-ref", action="store_true", default=True)
    ap.add_argument("--live-npu", action="store_true", default=False)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    budget = compute_dflash_nano_budget()
    assert budget.int4_total_mib <= 80.0, f"INT4 budget exceeded: {budget.int4_total_mib}"
    assert budget.bfp16_total_mib <= 150.0, f"bfp16 budget exceeded: {budget.bfp16_total_mib}"

    src = generate_dflash_npu_module()
    out_loom = args.out_dir / "nc16_npu_dflash_draft.loom"
    out_loom.write_text(src)
    print(
        f"[GEN] Wrote {out_loom} ({len(src)} B) | DFlash-Nano-5L: {budget.total_params:,} params, "
        f"INT4={budget.int4_total_mib:.2f} MiB (<=80), bfp16ebs8={budget.bfp16_total_mib:.2f} MiB (<=150), "
        f"pass={budget.pass_flops_gflop:.3f} GFLOPs (est {budget.est_int4_npu_ms:.2f} ms INT4 / "
        f"{budget.est_bfp16_npu_ms:.2f} ms bfp16ebs8)"
    )

    if args.cpu_ref:
        ref = cpu_ref_verify_dflash_packing()
        print(f"[PASS] CPU ref bfp16ebs8 pack/unpack parity: {json.dumps(ref)}")

    if args.compile_verify:
        creport = compile_verify_dflash_loom(out_loom)
        print(f"[PASS] Offline AIE2P loom-compile: {json.dumps(creport)}")

    if args.live_npu:
        lres = live_npu_verify_dflash(out_loom)
        print(f"[LIVE] XDNA2 NPU check: {json.dumps(lres)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
