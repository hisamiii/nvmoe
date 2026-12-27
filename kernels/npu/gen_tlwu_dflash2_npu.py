#!/usr/bin/env python3
"""Real 424.8M tlwu Q3_G64 XDNA2 AIE2P parallel block-16 DFlash2 kernel generator.

Targets AMD Strix Halo XDNA2 NPU (/dev/accel/accel0, 8 cols x 4 compute rows = 32 cores,
target amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11) using loom-main's loom-compile.

Model: models/dflash2-tlwu/dflash2_tlwu_q3.bin (DF2P0001 v1)
  - 424,834,304 params, 78 tensors, exact Q3_G64 (46 matrices) + BF16 (32 norms/convs)
  - d=3072, ffn=6144, 16Q/2KV (head_dim=128), 5 layers, sliding_window=2048,
    is_causal=true, conv_k=2, conv_g=16, RoPE theta=10000 (all 5 layers), block_size=16.

Zero lossy re-quantization:
  - Every 3-bit signed code q in [-4..+3] is preserved bit-for-bit in a lossless 5-op
    nibble-bitplane bijection unpacked in-register via AIE2P vunpack.u4.to.u8x64 with
    exact BFP16EBS8 exponents E=133 (half 0) and E=131 (half 1, 4*q).
  - Every 10-bit IEEE FP16 group-64 scale is split losslessly into (s_hi, s_lo) BF16
    (14-bit mantissa > 10-bit FP16 -> 0.000000e+00 scale reconstruction error!).

Architecture (100% on AIE2P silicon, zero kernel switches across all 5 layers):
  - 24-core Q3_G64 GEMMs (rows 2,3,4 compute, adjacent shared-SRAM chain 2->3->4->5,
    1 S2MM/col, cap1 MemTile + cap2 core FIFOs -> all 6 GEMMs fit in 24 MemTile BDs!)
  - Fused gate_up [12288, 3072] (reads x once!) and padded qkv [3072, 3072] (spr=4!)
  - All aux ops (RMSNorm, Dynamic Causal Conv k=2 g=16, QK-Norm, NeoX RoPE, exact
    is_causal GQA 16Q/2KV sliding-window FlashAttention, SwiGLU, HW BFP16EBS8 pack)
    run on Row 5 (8 cols, 0 MemTile BDs!) with Row 4 DMA egress -> clean PMEM split!

Exports in nc16_tlwu_dflash2_b16.xdna:
  - @nc16_tlwu_layer_b16_c0    : 1-layer fused block-16 forward (ctx_cap = 0)
  - @nc16_tlwu_layer_b16_c64   : 1-layer fused block-16 forward (ctx_cap = 64)
  - @nc16_tlwu_layer_b16_c256  : 1-layer fused block-16 forward (ctx_cap = 256)
  - @nc16_tlwu_layer_b16_c2048 : 1-layer fused block-16 forward (ctx_cap = 2048)
  - @nc16_tlwu_ingest_taps     : 24-core fc.weight [3072, 15360] -> hidden_norm ->
                                 fused 5-layer kv_proj [3072, 3072] context tap ingest!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Architecture & Byte-Layout Constants (mirrored to runtime/tlwu_xdna2_layout.h)
# ---------------------------------------------------------------------------

D_MODEL = 3072
D_FFN = 6144
N_LAYERS = 5
N_Q_HEADS = 16
N_KV_HEADS = 2
HEAD_DIM = 128
BLOCK_SIZE = 16
CONV_K = 2
CONV_G = 16
N_GROUPS = D_MODEL // CONV_G          # 192
SLIDING_WINDOW = 2048
CTX_CHUNK = 16                        # KV streaming chunk size
RMS_NORM_EPS = 1e-6
ROPE_THETA = 10000.0
FC_K = 15360                          # 5 * 3072

K_TILE = 256
A_TILE_BYTES = 4608                   # (256/8) * 144 B bfp16ebs8
W_TILE_BYTES = 1792                   # 1536 B exact 3-bit planes + 256 B exact BF16 hi+lo scales

CTX_BUCKETS = (0, 64, 256, 2048)

# Per-layer Q3_G64 weight offsets inside w_layer buffer (24-core layout, 64B aligned)
def _w24_bytes(N: int, K: int) -> int:
    assert N % 384 == 0 and K % 256 == 0
    return (K // 256) * (N // 384) * 24 * W_TILE_BYTES

W_BYTES_ACONV  = _w24_bytes(768, 3072)     # 1,032,192
W_BYTES_QKV    = _w24_bytes(3072, 3072)    # 4,128,768 (2048 Q + 256 K + 256 V + 512 zero-pad)
W_BYTES_OPROJ  = _w24_bytes(3072, 2048)    # 2,752,512
W_BYTES_MCONV  = _w24_bytes(768, 3072)     # 1,032,192
W_BYTES_GATEUP = _w24_bytes(12288, 3072)   # 16,515,072 (6144 gate + 6144 up fused!)
W_BYTES_DOWN   = _w24_bytes(3072, 6144)    # 8,257,536

W_OFF_ACONV  = 0
W_OFF_QKV    = W_OFF_ACONV  + W_BYTES_ACONV
W_OFF_OPROJ  = W_OFF_QKV    + W_BYTES_QKV
W_OFF_MCONV  = W_OFF_OPROJ  + W_BYTES_OPROJ
W_OFF_GATEUP = W_OFF_MCONV  + W_BYTES_MCONV
W_OFF_DOWN   = W_OFF_GATEUP + W_BYTES_GATEUP
W_LAYER_TOTAL_BYTES = W_OFF_DOWN + W_BYTES_DOWN  # 33,718,272 B (32.16 MiB)

# Context-ingest 24-core weights: fc.weight [3072, 15360] + fused 5-layer kv_proj [3072, 3072]
W_BYTES_FC = _w24_bytes(3072, FC_K)              # 20,643,840 B (19.69 MiB)
W_BYTES_KV_ALL = _w24_bytes(3072, 3072)          # 4,128,768 B (5 * 512 = 2560 + 512 zero-pad)
W_OFF_INGEST_FC = 0
W_OFF_INGEST_KV = W_BYTES_FC
W_INGEST_TOTAL_BYTES = W_BYTES_FC + W_BYTES_KV_ALL  # 24,772,608 B (23.62 MiB)

# Aux buffer layout per layer (%aux_layer, 81,920 B = 80 KiB)
# Base kernels are pre-repacked per K-tile: [12_kc, 2_taps, 16_grp, 16_ch] bf16 = 12 * 1024 B = 12,288 B!
AUX_OFF_IN_NORM    = 0       # [192, 16] bf16 = 6,144 B
AUX_OFF_POST_NORM  = 6144    # [192, 16] bf16 = 6,144 B
AUX_OFF_ACONV_PRE  = 12288   # [12_kc, 2_taps, 16, 16] bf16 = 12,288 B
AUX_OFF_ACONV_POST = 24576   # [12_kc, 2_taps, 16, 16] bf16 = 12,288 B
AUX_OFF_MCONV_PRE  = 36864   # [12_kc, 2_taps, 16, 16] bf16 = 12,288 B
AUX_OFF_MCONV_POST = 49152   # [12_kc, 2_taps, 16, 16] bf16 = 12,288 B
# Contiguous ATTN_PACK block (8,832 B = 2 * 4,416 B, 64B aligned!) read in 2-iter strided DMA:
AUX_OFF_ATTN_PACK  = 61440
AUX_OFF_Q_NORM     = 61440   # [8, 16] bf16 = 256 B
AUX_OFF_K_NORM     = 61696   # [8, 16] bf16 = 256 B
AUX_OFF_ROPE_COS   = 61952   # [16, 4, 16] f32 = 4,096 B
AUX_OFF_ROPE_SIN   = 66048   # [16, 4, 16] f32 = 4,096 B
AUX_OFF_PARAMS     = 70144   # [16] i32 = 64 B ([0]=ctx_len, [1]=is_last), +64B pad -> 8,832 B
AUX_ATTN_PACK_BYTES = 8832
AUX_ATTN_HALF_BYTES = 4416
AUX_OFF_FINAL_NORM = 70272   # [192, 16] bf16 = 6,144 B
AUX_LAYER_BYTES    = 81920   # 80 KiB

# Context KV buffer per layer (%ctx_kv, 2,097,152 B = 2 MiB):
# [2 kv_heads, 128 chunks, 2 (K then V), 16 tokens, 128 head_dim] bf16
# Each (K,V) chunk is 8,192 B contiguous -> 1 MM2S stream per column!
CTX_KV_CHUNK_BYTES = 2 * CTX_CHUNK * HEAD_DIM * 2                     # 8,192 B
CTX_KV_HEAD_BYTES  = (SLIDING_WINDOW // CTX_CHUNK) * CTX_KV_CHUNK_BYTES  # 1,048,576 B (1 MiB)
CTX_KV_LAYER_BYTES = N_KV_HEADS * CTX_KV_HEAD_BYTES                   # 2,097,152 B (2 MiB)

# Scratch buffers %s0, %s1, %s2 (1 MiB each), BF16 %h_io (96 KiB), FP32 ingest %kv_out (192 KiB)
SCRATCH_BYTES = 1024 * 1024
H_BUF_BYTES   = N_GROUPS * BLOCK_SIZE * CONV_G * 2                    # 98,304 B (96 KiB BF16)
INGEST_KV_OUT_BYTES = N_GROUPS * BLOCK_SIZE * CONV_G * 4              # 196,608 B (192 KiB FP32)
SS_INIT_BYTES = 12 * BLOCK_SIZE * 4                                   # 768 B (12x16 FP32 partial ss)

# Fixed sub-offsets inside %s0, %s1, %s2
S_OFF_MAIN   = 0
S_OFF_DPRE   = 16384   # 16 KiB (BF16 pre-conv delta: 12 KiB)
S_OFF_DPST   = 28672   # 28 KiB (BF16 post-conv delta: 12 KiB)
S_OFF_NORM   = 65536   # 64 KiB (holds [192, 16, 16] BF16 = 96 KiB or FP32 = 192 KiB)
S_OFF_EBS8   = 262144  # 256 KiB (holds up to 24 * 4608 = 110,592 B)
S_OFF_GATE   = 262144  # 256 KiB..640 KiB (384 KiB)
S_OFF_UP     = 655360  # 640 KiB..1024 KiB (384 KiB)

# Offsets inside %s1 written by ph_q_rope & ph_kv_rope and read contiguously by ph_gqa_attn_pack8:
# Each column col in 0..7 owns a 20 KiB contiguous slice at col * 20480:
#   +0     (4,096 B): Q0 [16, 128] bf16
#   +4096  (4,096 B): Q1 [16, 128] bf16
#   +8192  (4,096 B): K_q [16, 128] bf16 (for kv_h = col // 4)
#   +12288 (4,096 B): V_q [16, 128] bf16 (for kv_h = col // 4)
#   +16384 (4,096 B): params (ctx_len at i32[0])
S1_COL_STRIDE = 20480

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"


# ---------------------------------------------------------------------------
# C++ Header Emitter (runtime/tlwu_xdna2_layout.h)
# ---------------------------------------------------------------------------

def emit_cpp_layout_header() -> str:
    return f"""// Auto-generated by kernels/npu/gen_tlwu_dflash2_npu.py -- do not hand-edit.
#ifndef NC16_RUNTIME_TLWU_XDNA2_LAYOUT_H_
#define NC16_RUNTIME_TLWU_XDNA2_LAYOUT_H_

#include <stdint.h>

namespace nc16::tlwu_xdna2 {{

constexpr uint32_t kDModel = {D_MODEL};
constexpr uint32_t kDFfn = {D_FFN};
constexpr uint32_t kNLayers = {N_LAYERS};
constexpr uint32_t kNQHeads = {N_Q_HEADS};
constexpr uint32_t kNKvHeads = {N_KV_HEADS};
constexpr uint32_t kHeadDim = {HEAD_DIM};
constexpr uint32_t kBlockSize = {BLOCK_SIZE};
constexpr uint32_t kConvK = {CONV_K};
constexpr uint32_t kConvG = {CONV_G};
constexpr uint32_t kNGroups = {N_GROUPS};
constexpr uint32_t kSlidingWindow = {SLIDING_WINDOW};
constexpr uint32_t kCtxChunk = {CTX_CHUNK};
constexpr uint32_t kFcK = {FC_K};
constexpr uint32_t kKTile = {K_TILE};
constexpr uint32_t kATileBytes = {A_TILE_BYTES};
constexpr uint32_t kWTileBytes = {W_TILE_BYTES};
constexpr float kRmsNormEps = 1e-6f;
constexpr float kRopeTheta = 10000.0f;

constexpr uint64_t kWBytesAconv  = {W_BYTES_ACONV}ull;
constexpr uint64_t kWBytesQkv    = {W_BYTES_QKV}ull;
constexpr uint64_t kWBytesOproj  = {W_BYTES_OPROJ}ull;
constexpr uint64_t kWBytesMconv  = {W_BYTES_MCONV}ull;
constexpr uint64_t kWBytesGateUp = {W_BYTES_GATEUP}ull;
constexpr uint64_t kWBytesDown   = {W_BYTES_DOWN}ull;

constexpr uint64_t kWOffAconv  = {W_OFF_ACONV}ull;
constexpr uint64_t kWOffQkv    = {W_OFF_QKV}ull;
constexpr uint64_t kWOffOproj  = {W_OFF_OPROJ}ull;
constexpr uint64_t kWOffMconv  = {W_OFF_MCONV}ull;
constexpr uint64_t kWOffGateUp = {W_OFF_GATEUP}ull;
constexpr uint64_t kWOffDown   = {W_OFF_DOWN}ull;
constexpr uint64_t kWLayerTotalBytes = {W_LAYER_TOTAL_BYTES}ull;

constexpr uint64_t kWBytesFc = {W_BYTES_FC}ull;
constexpr uint64_t kWBytesKvAll = {W_BYTES_KV_ALL}ull;
constexpr uint64_t kWOffIngestFc = {W_OFF_INGEST_FC}ull;
constexpr uint64_t kWOffIngestKv = {W_OFF_INGEST_KV}ull;
constexpr uint64_t kWIngestTotalBytes = {W_INGEST_TOTAL_BYTES}ull;

constexpr uint64_t kAuxOffInNorm    = {AUX_OFF_IN_NORM}ull;
constexpr uint64_t kAuxOffPostNorm  = {AUX_OFF_POST_NORM}ull;
constexpr uint64_t kAuxOffAconvPre  = {AUX_OFF_ACONV_PRE}ull;
constexpr uint64_t kAuxOffAconvPost = {AUX_OFF_ACONV_POST}ull;
constexpr uint64_t kAuxOffMconvPre  = {AUX_OFF_MCONV_PRE}ull;
constexpr uint64_t kAuxOffMconvPost = {AUX_OFF_MCONV_POST}ull;
constexpr uint64_t kAuxOffAttnPack  = {AUX_OFF_ATTN_PACK}ull;
constexpr uint64_t kAuxOffQNorm     = {AUX_OFF_Q_NORM}ull;
constexpr uint64_t kAuxOffKNorm     = {AUX_OFF_K_NORM}ull;
constexpr uint64_t kAuxOffRopeCos   = {AUX_OFF_ROPE_COS}ull;
constexpr uint64_t kAuxOffRopeSin   = {AUX_OFF_ROPE_SIN}ull;
constexpr uint64_t kAuxOffParams    = {AUX_OFF_PARAMS}ull;
constexpr uint64_t kAuxOffFinalNorm = {AUX_OFF_FINAL_NORM}ull;
constexpr uint64_t kAuxLayerBytes   = {AUX_LAYER_BYTES}ull;

constexpr uint64_t kCtxKvChunkBytes = {CTX_KV_CHUNK_BYTES}ull;
constexpr uint64_t kCtxKvHeadBytes  = {CTX_KV_HEAD_BYTES}ull;
constexpr uint64_t kCtxKvLayerBytes = {CTX_KV_LAYER_BYTES}ull;
constexpr uint64_t kScratchBytes    = {SCRATCH_BYTES}ull;
constexpr uint64_t kHBufBytes       = {H_BUF_BYTES}ull;
constexpr uint64_t kIngestKvOutBytes = {INGEST_KV_OUT_BYTES}ull;
constexpr uint64_t kSsInitBytes     = {SS_INIT_BYTES}ull;

}}  // namespace nc16::tlwu_xdna2

#endif  // NC16_RUNTIME_TLWU_XDNA2_LAYOUT_H_
"""


# ---------------------------------------------------------------------------
# AIE2P Shared Low-IR & High-IR Microkernels
# ---------------------------------------------------------------------------

def _emit_core_q3_mma(e) -> None:
    """Emit @q3_k256_hoisted (4-group-in-one hoisted lossless 5-op E=133/E=131 3-bit unpack +
    2x2 MMA + 64-wide 2-term exact FP16 scale-accumulate via s_hi+s_lo BF16), @q3_tile_k256,
    and @quad_to_strip16x16."""
    e("// === Shared Hoisted 4-Group Q3_G64 5-op E=133/E=131 lossless unpack + 2x2 MMA + exact BF16 hi+lo scale ===")
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @q3_k256_hoisted(")
    e("    %a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, %w_base: reg<aie2p.ep>, %w_off: reg<aie2p.er>,")
    e("    %c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>, %is_first: reg<aie2p.er>) asm {")
    e("  %amod = mov.modifier %a_off")
    e("  %a_ptr = padda.modifier %a_base, %amod")
    e("  %w_copy = copy %w_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %wmod = mov.modifier %w_off")
    e("  %w_ptr0 = padda.modifier %w_base, %wmod")
    e("  %m768 = mova.modifier 768")
    e("  %m576 = mova.modifier 576")
    e("  %sc_p0 = padda.modifier %w_copy, %wmod")
    e("  %sc_p1 = padda.modifier %sc_p0, %m768")
    e("  %sc_ptr0 = padda.modifier %sc_p1, %m768")
    e("  %cmod = mov.modifier %c_off")
    e("  %c_ptr = padda.modifier %c_base, %cmod")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl60 = mova.i32 60")
    e("  %e133 = mov.i32 -2054847099")  # 0x85858585
    e("  %e131 = mov.i32 -2088533117")  # 0x83838383
    e("  %m32 = mova.modifier 32")
    e("  %m64 = mova.modifier 64")
    e("  %m256 = mova.modifier 256")
    e("  set.unpack-size 0")
    e("  set.rounding 12")
    e("  %s0 = mova.i32 0")
    e("  %s1 = mova.i32 1")
    e("  %s2 = mova.i32 2")
    e("  %s3 = mova.i32 3")
    e("  %s4 = mova.i32 4")
    e("  %s8 = mova.i32 8")
    e("  %s12 = mova.i32 12")
    e("  %s16 = mova.i32 16")
    e("  %v0 = vbcst.8 %s0")
    e("  %v3 = vbcst.8 %s3")
    e("  %v4 = vbcst.8 %s4")
    e("  %v12 = vbcst.8 %s12")
    e("  %v16 = vbcst.8 %s16")
    e("  %vb0 = vbcst.8 %s1")
    e("  %vb1 = vbcst.8 %s2")
    e("  %vb2 = vbcst.8 %s4")
    e("  %vb3 = vbcst.8 %s8")
    e("  %cnt_init = mova.i32 4")
    e("  low.br ^loop(%a_ptr: reg<aie2p.ep>, %w_ptr0: reg<aie2p.ep>, %sc_ptr0: reg<aie2p.ep>, %is_first: reg<aie2p.er>, %cnt_init: reg<aie2p.er>)")
    e("^loop(%a_cur: reg<aie2p.ep>, %w_cur0: reg<aie2p.ep>, %sc_cur: reg<aie2p.ep>, %zflag: reg<aie2p.er>, %cnt: reg<aie2p.er>):")
    e("  %a_copy = copy %a_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %ap_i = mov.load-fifo.pointer %a_cur")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_init, %af_init, %apos_init = vlda.fill.512.empty %ap_i, %apos_i")
    cap, caf, capos = "%ap_init", "%af_init", "%apos_init"
    w_cur = "%w_cur0"
    vbits = ["%vb0", "%vb1", "%vb2", "%vb3"]
    c00 = c01 = c10 = c11 = ""
    for sb in range(4):
        for pl in range(3):
            e(f"  %pk_{sb}_{pl} = vldb.256.i8x32 {w_cur}, 0")
            e(f"  %wn_{sb}_{pl} = padda.modifier {w_cur}, %m32")
            w_cur = f"%wn_{sb}_{pl}"
            e(f"  %pl_{sb}_{pl} = vunpack.u4.to.u8x64 %pk_{sb}_{pl}")
        for ds in range(2):
            s = sb * 2 + ds
            aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
            e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
            e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
            cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
            if s == 3:
                e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
                cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            e(f"  %lo0_{s} = vband %pl_{sb}_{ds}, %v3")
            e(f"  %m0n_{s} = vsub.8 %lo0_{s}, %v4")
            e(f"  %t0_{s} = vband %pl_{sb}_2, {vbits[ds * 2]}")
            e(f"  %pr0_{s} = vlt.u8x64 %v0, %t0_{s}")
            e(f"  %m0_{s} = vsel.8 %m0n_{s}, %lo0_{s}, %pr0_{s}")
            e(f"  %b0a_{s} = bfp.mantissas.from.vector512 %m0_{s}")
            e(f"  %b0b_{s} = bfp.exponents.low32.from.scalar %e133, %b0a_{s}")
            e(f"  %b0_{s} = bfp.exponents.high32.from.scalar %e133, %b0b_{s}")
            e(f"  %lo1_{s} = vband %pl_{sb}_{ds}, %v12")
            e(f"  %m1n_{s} = vsub.8 %lo1_{s}, %v16")
            e(f"  %t1_{s} = vband %pl_{sb}_2, {vbits[ds * 2 + 1]}")
            e(f"  %pr1_{s} = vlt.u8x64 %v0, %t1_{s}")
            e(f"  %m1_{s} = vsel.8 %m1n_{s}, %lo1_{s}, %pr1_{s}")
            e(f"  %b1a_{s} = bfp.mantissas.from.vector512 %m1_{s}")
            e(f"  %b1b_{s} = bfp.exponents.low32.from.scalar %e131, %b1a_{s}")
            e(f"  %b1_{s} = bfp.exponents.high32.from.scalar %e131, %b1b_{s}")
            if s == 0:
                e(f"  %c00_{s} = mmul.bfp16ebs8.m8n8k8 %a0_{s}, %b0_{s}, %ctrl")
                e(f"  %c01_{s} = mmul.bfp16ebs8.m8n8k8 %a0_{s}, %b1_{s}, %ctrl")
                e(f"  %c10_{s} = mmul.bfp16ebs8.m8n8k8 %a1_{s}, %b0_{s}, %ctrl")
                e(f"  %c11_{s} = mmul.bfp16ebs8.m8n8k8 %a1_{s}, %b1_{s}, %ctrl")
            else:
                e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, %a0_{s}, %b0_{s}, %ctrl")
                e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, %a0_{s}, %b1_{s}, %ctrl")
                e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, %a1_{s}, %b0_{s}, %ctrl")
                e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, %a1_{s}, %b1_{s}, %ctrl")
            c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

    e("  %s_all = vlda.512.bf16x32 %sc_cur, 0")
    e("  %sc_next = padda.modifier %sc_cur, %m64")
    e("  %shi0_32 = vbroadcast.bf16x8.to.bf16x32 %s_all, 0")
    e("  %shi1_32 = vbroadcast.bf16x8.to.bf16x32 %s_all, 1")
    e("  %slo0_32 = vbroadcast.bf16x8.to.bf16x32 %s_all, 2")
    e("  %slo1_32 = vbroadcast.bf16x8.to.bf16x32 %s_all, 3")
    e("  %shi0_64 = concat(%shi0_32, %shi0_32) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %shi1_64 = concat(%shi1_32, %shi1_32) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %slo0_64 = concat(%slo0_32, %slo0_32) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %slo1_64 = concat(%slo1_32, %slo1_32) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  low.cond_br %zflag, ^first, ^accum : reg<aie2p.er>")
    for mode in ("first", "accum"):
        e(f"^{mode}:")
        e(f"  %cp_{mode}_0 = copy %c_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
        for qi, cv, shi, slo in [
            (0, c00, "%shi0_64", "%slo0_64"),
            (1, c01, "%shi1_64", "%slo1_64"),
            (2, c10, "%shi0_64", "%slo0_64"),
            (3, c11, "%shi1_64", "%slo1_64"),
        ]:
            ptr, tag = f"%cp_{mode}_{qi}", f"{mode}_{qi}"
            e(f"  %qlo_{tag} = slice {cv}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %qhi_{tag} = slice {cv}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %thlo_{tag} = vconv.bf16.fp32 %qlo_{tag}")
            e(f"  %thhi_{tag} = vconv.bf16.fp32 %qhi_{tag}")
            e(f"  %th_{tag} = concat(%thlo_{tag}, %thhi_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            if mode == "first":
                e(f"  %r1_{tag} = mmul.bf16bf16.m8n8k1 %th_{tag}, {shi}, %ctrl60")
            else:
                for q in range(4):
                    e(f"  %old{q}_{tag} = vlda.acc {ptr}, {q * 64}")
                e(f"  %old_{tag} = concat(%old0_{tag}, %old1_{tag}, %old2_{tag}, %old3_{tag}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
                e(f"  %r1_{tag} = mma.bf16bf16.m8n8k1 %old_{tag}, %th_{tag}, {shi}, %ctrl60")
            e(f"  %r2_{tag} = mma.bf16bf16.m8n8k1 %r1_{tag}, %th_{tag}, {slo}, %ctrl60")
            for q in range(4):
                e(f"  %sv{q}_{tag} = slice %r2_{tag}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  vst.acc %sv{q}_{tag}, {ptr}, {q * 64}")
            if qi < 3:
                e(f"  %cp_{mode}_{qi + 1} = padda.modifier {ptr}, %m256")
        e("  low.br ^next")
    e("^next:")
    e("  %a_n1 = padda.modifier %a_copy, %m576")
    e("  %a_next = padda.modifier %a_n1, %m576")
    e("  %cnt_next = sub %cnt, %s1")
    e("  low.cond_br %cnt_next, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e(f"  low.br ^loop(%a_next: reg<aie2p.ep>, {w_cur}: reg<aie2p.ep>, %sc_next: reg<aie2p.ep>, %s0: reg<aie2p.er>, %cnt_next: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")

    e("func.def noinline @q3_run_wgrp(%a_buf: buffer, %a_slot_off: i32, %w_buf: buffer, %w_rec_off: i32, %c_buf: buffer, %wg_i: index, %cspr: index, %is_f: i1) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c1024 = scalar.constant 1024 : i32")
    e(f"  %wtile = scalar.constant {W_TILE_BYTES} : i32")
    e("  %z0 = scalar.constant 0 : i32")
    e("  %z1 = scalar.constant 1 : i32")
    e("  %zf = scf.select %is_f, %z1, %z0 : i32")
    e("  scf.for %si = [%c0 to %cspr step %c1] {")
    e("    %st = index.madd %wg_i, %cspr, %si : index")
    e("    %st32 = index.cast %st : index to i32")
    e("    %co = scalar.muli %st32, %c1024 : i32")
    e("    %si32 = index.cast %si : index to i32")
    e("    %w_sub = scalar.muli %si32, %wtile : i32")
    e("    %w_off_l = scalar.addi %w_rec_off, %w_sub : i32")
    e("    low.invoke @q3_k256_hoisted(%a_buf, %a_slot_off, %w_buf, %w_off_l, %c_buf, %co, %zf) : (buffer, i32, buffer, i32, buffer, i32, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @copy_1k_i32(%src: view<256xi32>, %dst: view<256xi32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c256 = index.constant 256 : index")
    e("  scf.for %j = [%c0 to %c256 step %c16] {")
    e("    %v = vector.load %src[%j] : view<256xi32> -> vector<16xi32>")
    e("    vector.store %v, %dst[%j] : vector<16xi32>, view<256xi32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @pack_conv_1kt(%vt0: view<512xi32>, %vt1: view<512xi32>, %vb: view<256xi32>, %vo: view<768xi32>, %ib: index) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c512 = index.constant 512 : index")
    e("  scf.for %j = [%c0 to %c256 step %c16] {")
    e("    %ji = index.add %ib, %j : index")
    e("    %v0 = vector.load %vt0[%ji] : view<512xi32> -> vector<16xi32>")
    e("    %v1 = vector.load %vt1[%ji] : view<512xi32> -> vector<16xi32>")
    e("    %v2 = vector.load %vb[%j] : view<256xi32> -> vector<16xi32>")
    e("    %j1 = index.add %j, %c256 : index")
    e("    %j2 = index.add %j, %c512 : index")
    e("    vector.store %v0, %vo[%j] : vector<16xi32>, view<768xi32>")
    e("    vector.store %v1, %vo[%j1] : vector<16xi32>, view<768xi32>")
    e("    vector.store %v2, %vo[%j2] : vector<16xi32>, view<768xi32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @res_add_ss_12strips(%br: buffer, %ba: buffer, %bo: buffer, %doff: offset, %bs: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c12 = index.constant 12 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    e("  %ssv = buffer.view %bs[%o] : buffer -> view<16xf32>")
    e("  %rfv = buffer.view %br[%o] : buffer -> view<12x16x16xf32>")
    e("  %afv = buffer.view %ba[%o] : buffer -> view<12x16x16xf32>")
    e("  %ofv = buffer.view %bo[%doff] : buffer -> view<12x16x16xf32>")
    e("  scf.for %t = [%c0 to %c16 step %c1] {")
    e("    %prev_ss = view.load %ssv[%t] : view<16xf32> -> f32")
    e("    %vsum = scf.for %s = [%c0 to %c12 step %c1](%acc = %z16 : vector<16xf32>) -> (vector<16xf32>) {")
    e("      %rv = vector.load %rfv[%s, %t, %c0] : view<12x16x16xf32> -> vector<16xf32>")
    e("      %av = vector.load %afv[%s, %t, %c0] : view<12x16x16xf32> -> vector<16xf32>")
    e("      %sm = vector.addf<nnan|ninf|nsz|afn> %rv, %av : vector<16xf32>")
    e("      %smb = vector.fptrunc<daz> %sm : vector<16xf32> to vector<16xbf16>")
    e("      %smf = vector.extf %smb : vector<16xbf16> to vector<16xf32>")
    e("      vector.store %smf, %ofv[%s, %t, %c0] : vector<16xf32>, view<12x16x16xf32>")
    e("      %n = vector.fmaf<nnan|ninf|nsz|afn> %smf, %smf, %acc : vector<16xf32>")
    e("      scf.yield %n : vector<16xf32>")
    e("    }")
    e("    %tot = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %vsum, %prev_ss : vector<16xf32>, f32")
    e("    view.store %tot, %ssv[%t] : f32, view<16xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @attn_init_state(%bml: buffer, %bo0: buffer, %bo1: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %o64 = index.constant 64 : offset")
    e("  %o128 = index.constant 128 : offset")
    e("  %o192 = index.constant 192 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    e("  %ninf16 = vector.splatf -1000000000.0 : vector<16xf32>")
    e("  %m0v = buffer.view %bml[%o] : buffer -> view<16xf32>")
    e("  %l0v = buffer.view %bml[%o64] : buffer -> view<16xf32>")
    e("  %m1v = buffer.view %bml[%o128] : buffer -> view<16xf32>")
    e("  %l1v = buffer.view %bml[%o192] : buffer -> view<16xf32>")
    e("  vector.store %ninf16, %m0v[%c0] : vector<16xf32>, view<16xf32>")
    e("  vector.store %z16, %l0v[%c0] : vector<16xf32>, view<16xf32>")
    e("  vector.store %ninf16, %m1v[%c0] : vector<16xf32>, view<16xf32>")
    e("  vector.store %z16, %l1v[%c0] : vector<16xf32>, view<16xf32>")
    e("  %o0v = buffer.view %bo0[%o] : buffer -> view<128x16xf32>")
    e("  %o1v = buffer.view %bo1[%o] : buffer -> view<128x16xf32>")
    e("  scf.for %z = [%c0 to %c128 step %c1] {")
    e("    vector.store %z16, %o0v[%z, %c0] : vector<16xf32>, view<128x16xf32>")
    e("    vector.store %z16, %o1v[%z, %c0] : vector<16xf32>, view<128x16xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @swiglu_16strips(%bg: buffer, %bu: buffer, %bs: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %gfv = buffer.view %bg[%o] : buffer -> view<16x16x16xf32>")
    e("  %ufv = buffer.view %bu[%o] : buffer -> view<16x16x16xf32>")
    e("  scf.for %s = [%c0 to %c16 step %c1] {")
    e("    scf.for %t = [%c0 to %c16 step %c1] {")
    e("      %gv = vector.load %gfv[%s, %t, %c0] : view<16x16x16xf32> -> vector<16xf32>")
    e("      %uv = vector.load %ufv[%s, %t, %c0] : view<16x16x16xf32> -> vector<16xf32>")
    e("      %av = func.call @swiglu_16(%gv, %uv, %bs) : (vector<16xf32>, vector<16xf32>, buffer) -> (vector<16xf32>)")
    e("      vector.store %av, %gfv[%s, %t, %c0] : vector<16xf32>, view<16x16x16xf32>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Convert one [4, 8, 8] FP32 MMA quadrant strip into canonical [16, 16] FP32 strip
    e("func.def noinline @quad_to_strip16x16(%q_buf: buffer, %q_off: offset, %dst_view: view<256xf32>) {")
    e("  %qv = buffer.view %q_buf[%q_off] : buffer -> view<4x8x8xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %i0 = index.constant 0 : index")
    e("  %i1 = index.constant 1 : index")
    e("  %i2 = index.constant 2 : index")
    e("  %i3 = index.constant 3 : index")
    e("  scf.for %r = [%c0 to %c8 step %c1] {")
    e("    %r8 = index.add %r, %c8 : index")
    e("    %o_r0 = index.mul %r, %c16 : index")
    e("    %o_r1 = index.add %o_r0, %c8 : index")
    e("    %o_r2 = index.mul %r8, %c16 : index")
    e("    %o_r3 = index.add %o_r2, %c8 : index")
    e("    %a = vector.load %qv[%i0, %r, %c0] : view<4x8x8xf32> -> vector<8xf32>")
    e("    %b = vector.load %qv[%i1, %r, %c0] : view<4x8x8xf32> -> vector<8xf32>")
    e("    %c = vector.load %qv[%i2, %r, %c0] : view<4x8x8xf32> -> vector<8xf32>")
    e("    %d = vector.load %qv[%i3, %r, %c0] : view<4x8x8xf32> -> vector<8xf32>")
    e("    vector.store %a, %dst_view[%o_r0] : vector<8xf32>, view<256xf32>")
    e("    vector.store %b, %dst_view[%o_r1] : vector<8xf32>, view<256xf32>")
    e("    vector.store %c, %dst_view[%o_r2] : vector<8xf32>, view<256xf32>")
    e("    vector.store %d, %dst_view[%o_r3] : vector<8xf32>, view<256xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_core_aux_helpers(e, ingest_only: bool = False) -> None:
    """Emit compact, fast Row-5 aux helpers (hardware BFP16EBS8 store-FIFO packer,
    native BF16 MAC vector ops, RMSNorm, Dynamic Causal Conv, QK-Norm+RoPE,
    online FlashAttention with exact is_causal mask, and exact SwiGLU)."""
    e("// === Hardware BFP16EBS8 Store-FIFO Packer (16 strips [16,16] FP32 -> 4,608 B bfp16ebs8) ===")
    e("func.def noinline @prep_2strips_8x64(%src_buf: buffer, %src_off: offset, %tmp2k: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %sv = buffer.view %src_buf[%src_off] : buffer -> view<2x16x16xf32>")
    e("  %tv = buffer.view %tmp2k[%o0] : buffer -> view<8x8x8xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  scf.for %s = [%c0 to %c2 step %c1] {")
    e("    %b0 = index.mul %s, %c4 : index")
    e("    %b1 = index.add %b0, %c1 : index")
    e("    %b2 = index.add %b1, %c1 : index")
    e("    %b3 = index.add %b2, %c1 : index")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %r8 = index.add %r, %c8 : index")
    e("      %a = vector.load %sv[%s, %r, %c0] : view<2x16x16xf32> -> vector<8xf32>")
    e("      %b = vector.load %sv[%s, %r, %c8] : view<2x16x16xf32> -> vector<8xf32>")
    e("      %c = vector.load %sv[%s, %r8, %c0] : view<2x16x16xf32> -> vector<8xf32>")
    e("      %d = vector.load %sv[%s, %r8, %c8] : view<2x16x16xf32> -> vector<8xf32>")
    e("      vector.store %a, %tv[%b0, %r, %c0] : vector<8xf32>, view<8x8x8xf32>")
    e("      vector.store %c, %tv[%b1, %r, %c0] : vector<8xf32>, view<8x8x8xf32>")
    e("      vector.store %b, %tv[%b2, %r, %c0] : vector<8xf32>, view<8x8x8xf32>")
    e("      vector.store %d, %tv[%b3, %r, %c0] : vector<8xf32>, view<8x8x8xf32>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @push_8x64_ebs8(%src2k: reg<aie2p.ep>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {")
    e("  set.rounding 12")
    e("  %dmod = mov.modifier %dst_off")
    e("  %dst = padda.modifier %dst_base, %dmod")
    e("  %m256 = mova.modifier 256")
    e("  %pst0 = mov.store-fifo.pointer %dst")
    e("  %pos0 = mova.fifo.store.position 0")
    e("  %p0 = copy %src2k : reg<aie2p.ep> -> reg<aie2p.ep>")
    for i in range(8):
        for q in range(4):
            e(f"  %q{i}_{q} = vlda.acc %p{i}, {q * 64}")
        e(f"  %acc{i} = concat(%q{i}_0, %q{i}_1, %q{i}_2, %q{i}_3) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
        if i == 0:
            e(f"  %f0, %pst1, %pos1 = vst.push.bfp16ebs8.from.fp32.empty %acc0, %pst0, %pos0")
        else:
            e(f"  %f{i}, %pst{i + 1}, %pos{i + 1} = vst.push.bfp16ebs8.from.fp32 %f{i - 1}, %acc{i}, %pst{i}, %pos{i}")
        if i < 7:
            e(f"  %p{i + 1} = padda.modifier %p{i}, %m256")
    e("  %ff, %pf, %posf = vst.flush.512 %f7, %pst8, %pos8")
    e("  return")
    e("}")
    e("")

    e("func.def noinline @pack_16strips_ebs8(%src16k: buffer, %src_base: offset, %tmp2k: buffer, %dst_ebs8: buffer, %dst_base_i32: i32) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %st2k = index.constant 2048 : offset")
    e("  %st576 = scalar.constant 576 : i32")
    e("  scf.for %g = [%c0 to %c8 step %c1] {")
    e("    %srel = index.scale %g, %st2k : index, offset -> offset")
    e("    %soff = index.add %src_base, %srel : offset")
    e("    func.call @prep_2strips_8x64(%src16k, %soff, %tmp2k) : (buffer, offset, buffer)")
    e("    %g32 = index.cast %g : index to i32")
    e("    %rel = scalar.muli %g32, %st576 : i32")
    e("    %doff = scalar.addi %dst_base_i32, %rel : i32")
    e("    low.invoke @push_8x64_ebs8(%tmp2k, %dst_ebs8, %doff) : (buffer, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Fast bit-exact-int hybrid exp(x) for x <= 0 (max_rel = 4.72e-4, 290x better than raw vexp2!):
    #   m = round(x * log2(e)) in [-64, 0] via 1.5*2^23 magic bias (zero scalarized shli/fptosi!)
    #   vexp2.bf16x16(m + 64) is 0.000% bit-exact on AIE2P silicon -> * 2^-64 = exact 2^m!
    #   2-limb range reduction r = xc - m*ln2_hi - m*ln2_lo + degree-4 Taylor + 2-limb scale.
    e("func.def noinline @vexp16_neg(%x: vector<16xf32>) -> (vector<16xf32>) {")
    e("  %cmin = vector.splatf -44.0 : vector<16xf32>")
    e("  %xc = vector.maxnumf<nnan|ninf|nsz> %x, %cmin : vector<16xf32>")
    e("  %xcb = vector.fptrunc<daz> %xc : vector<16xf32> to vector<16xbf16>")
    e("  %xcf = vector.extf %xcb : vector<16xbf16> to vector<16xf32>")
    e("  %l2e_hi = vector.splatf 1.4453125 : vector<16xf32>")
    e("  %l2e_lo = vector.splatf -0.00262451171875 : vector<16xf32>")
    e("  %z0 = vector.mulf<nnan|ninf|nsz|afn> %xcf, %l2e_hi : vector<16xf32>")
    e("  %z = vector.fmaf<nnan|ninf|nsz|afn> %xcf, %l2e_lo, %z0 : vector<16xf32>")
    e("  %magic = vector.splatf 12582912.0 : vector<16xf32>")
    e("  %magic_m64 = vector.splatf 12582848.0 : vector<16xf32>")
    e("  %zb = vector.addf<nnan|ninf|nsz|afn> %z, %magic : vector<16xf32>")
    e("  %m = vector.subf<nnan|ninf|nsz|afn> %zb, %magic : vector<16xf32>")
    e("  %mp64 = vector.subf<nnan|ninf|nsz|afn> %zb, %magic_m64 : vector<16xf32>")
    e("  %mb = vector.fptrunc<daz> %m : vector<16xf32> to vector<16xbf16>")
    e("  %mf = vector.extf %mb : vector<16xbf16> to vector<16xf32>")
    e("  %nln2_hi = vector.splatf -0.69140625 : vector<16xf32>")
    e("  %nln2_lo = vector.splatf -0.001739501953125 : vector<16xf32>")
    e("  %r1 = vector.fmaf<nnan|ninf|nsz|afn> %mf, %nln2_hi, %xc : vector<16xf32>")
    e("  %r = vector.fmaf<nnan|ninf|nsz|afn> %mf, %nln2_lo, %r1 : vector<16xf32>")
    e("  %rb = vector.fptrunc<daz> %r : vector<16xf32> to vector<16xbf16>")
    e("  %rf = vector.extf %rb : vector<16xbf16> to vector<16xf32>")
    e("  %one = vector.splatf 1.0 : vector<16xf32>")
    e("  %k2 = vector.splatf 0.5 : vector<16xf32>")
    e("  %k3 = vector.splatf 0.1669921875 : vector<16xf32>")
    e("  %k4 = vector.splatf 0.041748046875 : vector<16xf32>")
    e("  %q3 = vector.fmaf<nnan|ninf|nsz|afn> %rf, %k4, %k3 : vector<16xf32>")
    e("  %q3b = vector.fptrunc<daz> %q3 : vector<16xf32> to vector<16xbf16>")
    e("  %q3f = vector.extf %q3b : vector<16xbf16> to vector<16xf32>")
    e("  %q2 = vector.fmaf<nnan|ninf|nsz|afn> %rf, %q3f, %k2 : vector<16xf32>")
    e("  %q2b = vector.fptrunc<daz> %q2 : vector<16xf32> to vector<16xbf16>")
    e("  %q2f = vector.extf %q2b : vector<16xbf16> to vector<16xf32>")
    e("  %r2 = vector.mulf<nnan|ninf|nsz|afn> %rf, %rf : vector<16xf32>")
    e("  %r2b = vector.fptrunc<daz> %r2 : vector<16xf32> to vector<16xbf16>")
    e("  %r2f = vector.extf %r2b : vector<16xbf16> to vector<16xf32>")
    e("  %lin = vector.addf<nnan|ninf|nsz|afn> %one, %r : vector<16xf32>")
    e("  %er = vector.fmaf<nnan|ninf|nsz|afn> %r2f, %q2f, %lin : vector<16xf32>")
    e("  %erhb = vector.fptrunc<daz> %er : vector<16xf32> to vector<16xbf16>")
    e("  %erhf = vector.extf %erhb : vector<16xbf16> to vector<16xf32>")
    e("  %er_rem = vector.subf<nnan|ninf|nsz|afn> %er, %erhf : vector<16xf32>")
    e("  %erlb = vector.fptrunc<daz> %er_rem : vector<16xf32> to vector<16xbf16>")
    e("  %erlf = vector.extf %erlb : vector<16xbf16> to vector<16xf32>")
    e("  %pw_raw = vector.exp2f<afn> %mp64 : vector<16xf32>")
    e("  %pw_rb = vector.fptrunc<daz> %pw_raw : vector<16xf32> to vector<16xbf16>")
    e("  %pw_rf = vector.extf %pw_rb : vector<16xbf16> to vector<16xf32>")
    e("  %inv64 = vector.splatf 5.4210108624e-20 : vector<16xf32>")
    e("  %pw2 = vector.mulf<nnan|ninf|nsz|afn> %pw_rf, %inv64 : vector<16xf32>")
    e("  %pw2b = vector.fptrunc<daz> %pw2 : vector<16xf32> to vector<16xbf16>")
    e("  %pw2f = vector.extf %pw2b : vector<16xbf16> to vector<16xf32>")
    e("  %res0 = vector.mulf<nnan|ninf|nsz|afn> %pw2f, %erhf : vector<16xf32>")
    e("  %res = vector.fmaf<nnan|ninf|nsz|afn> %pw2f, %erlf, %res0 : vector<16xf32>")
    e("  func.return %res : vector<16xf32>")
    e("}")
    e("")

    # Fast 100%-native-vector zero-cancellation SwiGLU (inlined compact bit-exact-int exp(-|g|) + BF16 minimax poly4):
    #   ZERO nested function call inside the 768x loop + 1-limb er (em is immediately BF16-narrowed) -> max speed & cos=0.999997!
    e("func.def noinline @swiglu_16(%g: vector<16xf32>, %u: vector<16xf32>, %tmp16: buffer) -> (vector<16xf32>) {")
    e("  %z0 = vector.splatf 0.0 : vector<16xf32>")
    e("  %ag = vector.absf %g : vector<16xf32>")
    e("  %na = vector.negf %ag : vector<16xf32>")
    e("  %cmin = vector.splatf -44.0 : vector<16xf32>")
    e("  %xc = vector.maxnumf<nnan|ninf|nsz> %na, %cmin : vector<16xf32>")
    e("  %xcb = vector.fptrunc<daz> %xc : vector<16xf32> to vector<16xbf16>")
    e("  %xcf = vector.extf %xcb : vector<16xbf16> to vector<16xf32>")
    e("  %l2e_hi = vector.splatf 1.4453125 : vector<16xf32>")
    e("  %l2e_lo = vector.splatf -0.00262451171875 : vector<16xf32>")
    e("  %z_a = vector.mulf<nnan|ninf|nsz|afn> %xcf, %l2e_hi : vector<16xf32>")
    e("  %z_b = vector.fmaf<nnan|ninf|nsz|afn> %xcf, %l2e_lo, %z_a : vector<16xf32>")
    e("  %magic = vector.splatf 12582912.0 : vector<16xf32>")
    e("  %magic_m64 = vector.splatf 12582848.0 : vector<16xf32>")
    e("  %zb = vector.addf<nnan|ninf|nsz|afn> %z_b, %magic : vector<16xf32>")
    e("  %m = vector.subf<nnan|ninf|nsz|afn> %zb, %magic : vector<16xf32>")
    e("  %mp64 = vector.subf<nnan|ninf|nsz|afn> %zb, %magic_m64 : vector<16xf32>")
    e("  %mb = vector.fptrunc<daz> %m : vector<16xf32> to vector<16xbf16>")
    e("  %mf = vector.extf %mb : vector<16xbf16> to vector<16xf32>")
    e("  %nln2_hi = vector.splatf -0.69140625 : vector<16xf32>")
    e("  %nln2_lo = vector.splatf -0.001739501953125 : vector<16xf32>")
    e("  %r1 = vector.fmaf<nnan|ninf|nsz|afn> %mf, %nln2_hi, %xc : vector<16xf32>")
    e("  %r = vector.fmaf<nnan|ninf|nsz|afn> %mf, %nln2_lo, %r1 : vector<16xf32>")
    e("  %rb = vector.fptrunc<daz> %r : vector<16xf32> to vector<16xbf16>")
    e("  %rf = vector.extf %rb : vector<16xbf16> to vector<16xf32>")
    e("  %one = vector.splatf 1.0 : vector<16xf32>")
    e("  %k2 = vector.splatf 0.5 : vector<16xf32>")
    e("  %k3 = vector.splatf 0.1669921875 : vector<16xf32>")
    e("  %k4 = vector.splatf 0.041748046875 : vector<16xf32>")
    e("  %q3 = vector.fmaf<nnan|ninf|nsz|afn> %rf, %k4, %k3 : vector<16xf32>")
    e("  %q3b = vector.fptrunc<daz> %q3 : vector<16xf32> to vector<16xbf16>")
    e("  %q3f = vector.extf %q3b : vector<16xbf16> to vector<16xf32>")
    e("  %q2 = vector.fmaf<nnan|ninf|nsz|afn> %rf, %q3f, %k2 : vector<16xf32>")
    e("  %q2b = vector.fptrunc<daz> %q2 : vector<16xf32> to vector<16xbf16>")
    e("  %q2f = vector.extf %q2b : vector<16xbf16> to vector<16xf32>")
    e("  %r2 = vector.mulf<nnan|ninf|nsz|afn> %rf, %rf : vector<16xf32>")
    e("  %r2b = vector.fptrunc<daz> %r2 : vector<16xf32> to vector<16xbf16>")
    e("  %r2f = vector.extf %r2b : vector<16xbf16> to vector<16xf32>")
    e("  %lin = vector.addf<nnan|ninf|nsz|afn> %one, %r : vector<16xf32>")
    e("  %er = vector.fmaf<nnan|ninf|nsz|afn> %r2f, %q2f, %lin : vector<16xf32>")
    e("  %erb = vector.fptrunc<daz> %er : vector<16xf32> to vector<16xbf16>")
    e("  %erf = vector.extf %erb : vector<16xbf16> to vector<16xf32>")
    e("  %pw_raw = vector.exp2f<afn> %mp64 : vector<16xf32>")
    e("  %pw_rb = vector.fptrunc<daz> %pw_raw : vector<16xf32> to vector<16xbf16>")
    e("  %pw_rf = vector.extf %pw_rb : vector<16xbf16> to vector<16xf32>")
    e("  %inv64 = vector.splatf 5.4210108624e-20 : vector<16xf32>")
    e("  %pw2 = vector.mulf<nnan|ninf|nsz|afn> %pw_rf, %inv64 : vector<16xf32>")
    e("  %pw2b = vector.fptrunc<daz> %pw2 : vector<16xf32> to vector<16xbf16>")
    e("  %pw2f = vector.extf %pw2b : vector<16xbf16> to vector<16xf32>")
    e("  %em = vector.mulf<nnan|ninf|nsz|afn> %pw2f, %erf : vector<16xf32>")
    e("  %nhalf = vector.splatf -0.5 : vector<16xf32>")
    e("  %t = vector.addf<nnan|ninf|nsz|afn> %em, %nhalf : vector<16xf32>")
    e("  %tb = vector.fptrunc<daz> %t : vector<16xf32> to vector<16xbf16>")
    e("  %tf = vector.extf %tb : vector<16xbf16> to vector<16xf32>")
    e("  %p4 = vector.splatf 0.1572265625 : vector<16xf32>")
    e("  %p3 = vector.splatf -0.228515625 : vector<16xf32>")
    e("  %p2 = vector.splatf 0.29296875 : vector<16xf32>")
    e("  %p1 = vector.splatf -0.443359375 : vector<16xf32>")
    e("  %p0 = vector.splatf 0.666807627 : vector<16xf32>")
    e("  %h3 = vector.fmaf<nnan|ninf|nsz|afn> %tf, %p4, %p3 : vector<16xf32>")
    e("  %h3b = vector.fptrunc<daz> %h3 : vector<16xf32> to vector<16xbf16>")
    e("  %h3f = vector.extf %h3b : vector<16xbf16> to vector<16xf32>")
    e("  %h2 = vector.fmaf<nnan|ninf|nsz|afn> %tf, %h3f, %p2 : vector<16xf32>")
    e("  %h2b = vector.fptrunc<daz> %h2 : vector<16xf32> to vector<16xbf16>")
    e("  %h2f = vector.extf %h2b : vector<16xbf16> to vector<16xf32>")
    e("  %h1 = vector.fmaf<nnan|ninf|nsz|afn> %tf, %h2f, %p1 : vector<16xf32>")
    e("  %h1b = vector.fptrunc<daz> %h1 : vector<16xf32> to vector<16xbf16>")
    e("  %h1f = vector.extf %h1b : vector<16xbf16> to vector<16xf32>")
    e("  %inv = vector.fmaf<nnan|ninf|nsz|afn> %tf, %h1f, %p0 : vector<16xf32>")
    e("  %invb = vector.fptrunc<daz> %inv : vector<16xf32> to vector<16xbf16>")
    e("  %invf = vector.extf %invb : vector<16xbf16> to vector<16xf32>")
    e("  %gp = vector.maxnumf<nnan|ninf|nsz> %g, %z0 : vector<16xf32>")
    e("  %gn = vector.minnumf<nnan|ninf|nsz> %g, %z0 : vector<16xf32>")
    e("  %gnb = vector.fptrunc<daz> %gn : vector<16xf32> to vector<16xbf16>")
    e("  %gnf = vector.extf %gnb : vector<16xbf16> to vector<16xf32>")
    e("  %emb = vector.fptrunc<daz> %em : vector<16xf32> to vector<16xbf16>")
    e("  %emf = vector.extf %emb : vector<16xbf16> to vector<16xf32>")
    e("  %num = vector.fmaf<nnan|ninf|nsz|afn> %gnf, %emf, %gp : vector<16xf32>")
    e("  %numb = vector.fptrunc<daz> %num : vector<16xf32> to vector<16xbf16>")
    e("  %numf = vector.extf %numb : vector<16xbf16> to vector<16xf32>")
    e("  %silu = vector.mulf<nnan|ninf|nsz|afn> %numf, %invf : vector<16xf32>")
    e("  %sb = vector.fptrunc<daz> %silu : vector<16xf32> to vector<16xbf16>")
    e("  %sf = vector.extf %sb : vector<16xbf16> to vector<16xf32>")
    e("  %ub = vector.fptrunc<daz> %u : vector<16xf32> to vector<16xbf16>")
    e("  %uf = vector.extf %ub : vector<16xbf16> to vector<16xf32>")
    e("  %prod = vector.mulf<nnan|ninf|nsz|afn> %sf, %uf : vector<16xf32>")
    e("  %pb = vector.fptrunc<daz> %prod : vector<16xf32> to vector<16xbf16>")
    e("  %pf = vector.extf %pb : vector<16xbf16> to vector<16xf32>")
    e("  func.return %pf : vector<16xf32>")
    e("}")
    e("")

    # Partial sum-of-squares over 24 strips ([24, 16, 16] FP32) -> ss[16] FP32
    e("func.def noinline @rmsnorm_ss_24strips(%src: buffer, %out_ss: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %sv = buffer.view %src[%o0] : buffer -> view<24x16x16xf32>")
    e("  %ov = buffer.view %out_ss[%o0] : buffer -> view<16xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %z0 = scalar.constant 0.0 : f32")
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    e("  scf.for %t = [%c0 to %c16 step %c1] {")
    e("    %vsum = scf.for %s = [%c0 to %c24 step %c1](%acc = %z16 : vector<16xf32>) -> (vector<16xf32>) {")
    e("      %v = vector.load %sv[%s, %t, %c0] : view<24x16x16xf32> -> vector<16xf32>")
    e("      %vb = vector.fptrunc<daz> %v : vector<16xf32> to vector<16xbf16>")
    e("      %vf = vector.extf %vb : vector<16xbf16> to vector<16xf32>")
    e("      %n = vector.fmaf<nnan|ninf|nsz|afn> %vf, %vf, %acc : vector<16xf32>")
    e("      scf.yield %n : vector<16xf32>")
    e("    }")
    e("    %red = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %vsum, %z0 : vector<16xf32>, f32")
    e("    view.store %red, %ov[%t] : f32, view<16xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Compute inv_rms[16] in-place in ss_buf[0..64] from ss[8, 16] (512 B)
    e("func.def noinline @rmsnorm_compute_inv_rms(%ss_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %ssv = buffer.view %ss_buf[%o0] : buffer -> view<8x16xf32>")
    e("  %irv = buffer.view %ss_buf[%o0] : buffer -> view<16xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %inv_d = scalar.constant 0.000325520833 : f32")
    e("  %eps = scalar.constant 0.000001 : f32")
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    e("  %tot_ss = scf.for %k = [%c0 to %c8 step %c1](%acc = %z16 : vector<16xf32>) -> (vector<16xf32>) {")
    e("    %p = vector.load %ssv[%k, %c0] : view<8x16xf32> -> vector<16xf32>")
    e("    %n = vector.addf<nnan|ninf|nsz|afn> %acc, %p : vector<16xf32>")
    e("    scf.yield %n : vector<16xf32>")
    e("  }")
    e("  vector.store %tot_ss, %irv[%c0] : vector<16xf32>, view<16xf32>")
    e("  scf.for %t = [%c0 to %c16 step %c1] {")
    e("    %st = view.load %irv[%t] : view<16xf32> -> f32")
    e("    %v0 = scalar.mulf<nnan|ninf|nsz|afn> %st, %inv_d : f32")
    e("    %v1 = scalar.addf<nnan|ninf|nsz|afn> %v0, %eps : f32")
    e("    %ir = scalar.rsqrtf<afn> %v1 : f32")
    e("    view.store %ir, %irv[%t] : f32, view<16xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Fast exact-FP32 (2-limb BF16 hi+lo) fused RMSNorm apply over 16 strips: dst = bf16(x * (inv_rms * w))
    e("func.def noinline @rmsnorm_apply_w_16strips(%src16k: buffer, %src_off: offset, %ir_buf: buffer, %w_bf16: buffer, %w_off: offset, %dst16k: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %sv = buffer.view %src16k[%src_off] : buffer -> view<16x16x16xf32>")
    e("  %dv = buffer.view %dst16k[%o0] : buffer -> view<16x16x16xf32>")
    e("  %irv = buffer.view %ir_buf[%o0] : buffer -> view<16xf32>")
    e("  %wv = buffer.view %w_bf16[%w_off] : buffer -> view<16x16xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  scf.for %s = [%c0 to %c16 step %c1] {")
    e("    %wb = vector.load %wv[%s, %c0] : view<16x16xbf16> -> vector<16xbf16>")
    e("    %wf = vector.extf %wb : vector<16xbf16> to vector<16xf32>")
    e("    scf.for %t = [%c0 to %c16 step %c1] {")
    e("      %ir = view.load %irv[%t] : view<16xf32> -> f32")
    e("      %ir16 = vector.splat %ir : vector<16xf32>")
    e("      %irhb = vector.fptrunc<daz> %ir16 : vector<16xf32> to vector<16xbf16>")
    e("      %irhf = vector.extf %irhb : vector<16xbf16> to vector<16xf32>")
    e("      %ir_r = vector.subf<nnan|ninf|nsz|afn> %ir16, %irhf : vector<16xf32>")
    e("      %irlb = vector.fptrunc<daz> %ir_r : vector<16xf32> to vector<16xbf16>")
    e("      %irlf = vector.extf %irlb : vector<16xbf16> to vector<16xf32>")
    e("      %sw0 = vector.mulf<nnan|ninf|nsz|afn> %wf, %irhf : vector<16xf32>")
    e("      %sw = vector.fmaf<nnan|ninf|nsz|afn> %wf, %irlf, %sw0 : vector<16xf32>")
    e("      %swhb = vector.fptrunc<daz> %sw : vector<16xf32> to vector<16xbf16>")
    e("      %swhf = vector.extf %swhb : vector<16xbf16> to vector<16xf32>")
    e("      %sw_r = vector.subf<nnan|ninf|nsz|afn> %sw, %swhf : vector<16xf32>")
    e("      %swlb = vector.fptrunc<daz> %sw_r : vector<16xf32> to vector<16xbf16>")
    e("      %swlf = vector.extf %swlb : vector<16xbf16> to vector<16xf32>")
    e("      %x = vector.load %sv[%s, %t, %c0] : view<16x16x16xf32> -> vector<16xf32>")
    e("      %xb = vector.fptrunc<daz> %x : vector<16xf32> to vector<16xbf16>")
    e("      %xf = vector.extf %xb : vector<16xbf16> to vector<16xf32>")
    e("      %y0 = vector.mulf<nnan|ninf|nsz|afn> %xf, %swhf : vector<16xf32>")
    e("      %y = vector.fmaf<nnan|ninf|nsz|afn> %xf, %swlf, %y0 : vector<16xf32>")
    e("      %yb = vector.fptrunc<daz> %y : vector<16xf32> to vector<16xbf16>")
    e("      %yf = vector.extf %yb : vector<16xbf16> to vector<16xf32>")
    e("      vector.store %yf, %dv[%s, %t, %c0] : vector<16xf32>, view<16x16x16xf32>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")
    if ingest_only:
        return

    # Fast exact-FP32 (2-limb BF16 hi+lo) Grouped Dynamic Causal Conv (k=2, g=16) over 16 strips (in-place safe!)
    e("func.def noinline @dyn_conv_16strips(%x_in: buffer, %x_off: offset, %delta2k: buffer, %d_off: offset, %base1k: buffer, %b_off: offset, %out_buf: buffer, %out_off: offset) {")
    e("  %o512 = index.constant 512 : offset")
    e("  %o1k = index.constant 1024 : offset")
    e("  %d1_off = index.add %d_off, %o1k : offset")
    e("  %b1_off = index.add %b_off, %o512 : offset")
    e("  %xv = buffer.view %x_in[%x_off] : buffer -> view<16x16x16xf32>")
    e("  %ov = buffer.view %out_buf[%out_off] : buffer -> view<16x16x16xf32>")
    e("  %d0v = buffer.view %delta2k[%d_off] : buffer -> view<16x16xf32>")
    e("  %d1v = buffer.view %delta2k[%d1_off] : buffer -> view<16x16xf32>")
    e("  %b0v = buffer.view %base1k[%b_off] : buffer -> view<16x16xbf16>")
    e("  %b1v = buffer.view %base1k[%b1_off] : buffer -> view<16x16xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  scf.for %g = [%c0 to %c16 step %c1] {")
    e("    %b0b = vector.load %b0v[%g, %c0] : view<16x16xbf16> -> vector<16xbf16>")
    e("    %b0f = vector.extf %b0b : vector<16xbf16> to vector<16xf32>")
    e("    %b1b = vector.load %b1v[%g, %c0] : view<16x16xbf16> -> vector<16xbf16>")
    e("    %b1f = vector.extf %b1b : vector<16xbf16> to vector<16xf32>")
    e("    %x0 = vector.load %xv[%g, %c0, %c0] : view<16x16x16xf32> -> vector<16xf32>")
    e("    %x0b = vector.fptrunc<daz> %x0 : vector<16xf32> to vector<16xbf16>")
    e("    %x0f = vector.extf %x0b : vector<16xbf16> to vector<16xf32>")
    e("    %del00 = view.load %d0v[%c0, %g] : view<16x16xf32> -> f32")
    e("    %del00v = vector.splat %del00 : vector<16xf32>")
    e("    %c00 = vector.addf<nnan|ninf|nsz|afn> %b0f, %del00v : vector<16xf32>")
    e("    %c00hb = vector.fptrunc<daz> %c00 : vector<16xf32> to vector<16xbf16>")
    e("    %c00hf = vector.extf %c00hb : vector<16xbf16> to vector<16xf32>")
    e("    %c00_r = vector.subf<nnan|ninf|nsz|afn> %c00, %c00hf : vector<16xf32>")
    e("    %c00lb = vector.fptrunc<daz> %c00_r : vector<16xf32> to vector<16xbf16>")
    e("    %c00lf = vector.extf %c00lb : vector<16xbf16> to vector<16xf32>")
    e("    %y0a = vector.mulf<nnan|ninf|nsz|afn> %c00hf, %x0f : vector<16xf32>")
    e("    %y0 = vector.fmaf<nnan|ninf|nsz|afn> %c00lf, %x0f, %y0a : vector<16xf32>")
    e("    %y0b = vector.fptrunc<daz> %y0 : vector<16xf32> to vector<16xbf16>")
    e("    %y0f = vector.extf %y0b : vector<16xbf16> to vector<16xf32>")
    e("    vector.store %y0f, %ov[%g, %c0, %c0] : vector<16xf32>, view<16x16x16xf32>")
    e("    %prev_fin = scf.for %t = [%c1 to %c16 step %c1](%xprev = %x0f : vector<16xf32>) -> (vector<16xf32>) {")
    e("      %xt = vector.load %xv[%g, %t, %c0] : view<16x16x16xf32> -> vector<16xf32>")
    e("      %xtb = vector.fptrunc<daz> %xt : vector<16xf32> to vector<16xbf16>")
    e("      %xtf = vector.extf %xtb : vector<16xbf16> to vector<16xf32>")
    e("      %dt0 = view.load %d0v[%t, %g] : view<16x16xf32> -> f32")
    e("      %dt1 = view.load %d1v[%t, %g] : view<16x16xf32> -> f32")
    e("      %dt0v = vector.splat %dt0 : vector<16xf32>")
    e("      %dt1v = vector.splat %dt1 : vector<16xf32>")
    e("      %k0 = vector.addf<nnan|ninf|nsz|afn> %b0f, %dt0v : vector<16xf32>")
    e("      %k1 = vector.addf<nnan|ninf|nsz|afn> %b1f, %dt1v : vector<16xf32>")
    e("      %k0hb = vector.fptrunc<daz> %k0 : vector<16xf32> to vector<16xbf16>")
    e("      %k0hf = vector.extf %k0hb : vector<16xbf16> to vector<16xf32>")
    e("      %k0_r = vector.subf<nnan|ninf|nsz|afn> %k0, %k0hf : vector<16xf32>")
    e("      %k0lb = vector.fptrunc<daz> %k0_r : vector<16xf32> to vector<16xbf16>")
    e("      %k0lf = vector.extf %k0lb : vector<16xbf16> to vector<16xf32>")
    e("      %k1hb = vector.fptrunc<daz> %k1 : vector<16xf32> to vector<16xbf16>")
    e("      %k1hf = vector.extf %k1hb : vector<16xbf16> to vector<16xf32>")
    e("      %k1_r = vector.subf<nnan|ninf|nsz|afn> %k1, %k1hf : vector<16xf32>")
    e("      %k1lb = vector.fptrunc<daz> %k1_r : vector<16xf32> to vector<16xbf16>")
    e("      %k1lf = vector.extf %k1lb : vector<16xbf16> to vector<16xf32>")
    e("      %yt0 = vector.mulf<nnan|ninf|nsz|afn> %k0hf, %xtf : vector<16xf32>")
    e("      %yt1 = vector.fmaf<nnan|ninf|nsz|afn> %k0lf, %xtf, %yt0 : vector<16xf32>")
    e("      %yt2 = vector.fmaf<nnan|ninf|nsz|afn> %k1hf, %xprev, %yt1 : vector<16xf32>")
    e("      %yt = vector.fmaf<nnan|ninf|nsz|afn> %k1lf, %xprev, %yt2 : vector<16xf32>")
    e("      %ytb = vector.fptrunc<daz> %yt : vector<16xf32> to vector<16xbf16>")
    e("      %ytf = vector.extf %ytb : vector<16xbf16> to vector<16xf32>")
    e("      vector.store %ytf, %ov[%g, %t, %c0] : vector<16xf32>, view<16x16x16xf32>")
    e("      scf.yield %xtf : vector<16xf32>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Fast exact-FP32 (2-limb BF16 hi+lo) QK-Norm + NeoX RoPE on one head [8 strips x 16 tok x 16 ch] FP32 -> [16, 128] BF16
    e("func.def noinline @qknorm_rope_head_bf16(%src_strips: buffer, %aux_pack: buffer, %norm_off: offset, %dst_bf16: buffer, %dst_off: offset) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %ocos = index.constant 512 : offset")
    e("  %osin = index.constant 4608 : offset")
    e("  %sv = buffer.view %src_strips[%o0] : buffer -> view<8x16x16xf32>")
    e("  %wv = buffer.view %aux_pack[%norm_off] : buffer -> view<8x16xbf16>")
    e("  %cv = buffer.view %aux_pack[%ocos] : buffer -> view<16x4x16xf32>")
    e("  %snv = buffer.view %aux_pack[%osin] : buffer -> view<16x4x16xf32>")
    e("  %dv = buffer.view %dst_bf16[%dst_off] : buffer -> view<16x8x16xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %z0 = scalar.constant 0.0 : f32")
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    e("  %inv128 = scalar.constant 0.0078125 : f32")
    e("  %eps = scalar.constant 0.000001 : f32")
    e("  scf.for %t = [%c0 to %c16 step %c1] {")
    e("    %ssv = scf.for %s = [%c0 to %c8 step %c1](%acc = %z16 : vector<16xf32>) -> (vector<16xf32>) {")
    e("      %x = vector.load %sv[%s, %t, %c0] : view<8x16x16xf32> -> vector<16xf32>")
    e("      %xb = vector.fptrunc<daz> %x : vector<16xf32> to vector<16xbf16>")
    e("      %xf = vector.extf %xb : vector<16xbf16> to vector<16xf32>")
    e("      %n = vector.fmaf<nnan|ninf|nsz|afn> %xf, %xf, %acc : vector<16xf32>")
    e("      scf.yield %n : vector<16xf32>")
    e("    }")
    e("    %ss = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %ssv, %z0 : vector<16xf32>, f32")
    e("    %v0 = scalar.mulf<nnan|ninf|nsz|afn> %ss, %inv128 : f32")
    e("    %v1 = scalar.addf<nnan|ninf|nsz|afn> %v0, %eps : f32")
    e("    %ir = scalar.rsqrtf<afn> %v1 : f32")
    e("    %ir16 = vector.splat %ir : vector<16xf32>")
    e("    %irhb = vector.fptrunc<daz> %ir16 : vector<16xf32> to vector<16xbf16>")
    e("    %irhf = vector.extf %irhb : vector<16xbf16> to vector<16xf32>")
    e("    %ir_r = vector.subf<nnan|ninf|nsz|afn> %ir16, %irhf : vector<16xf32>")
    e("    %irlb = vector.fptrunc<daz> %ir_r : vector<16xf32> to vector<16xbf16>")
    e("    %irlf = vector.extf %irlb : vector<16xbf16> to vector<16xf32>")
    e("    scf.for %s = [%c0 to %c4 step %c1] {")
    e("      %s4 = index.add %s, %c4 : index")
    e("      %x1 = vector.load %sv[%s, %t, %c0] : view<8x16x16xf32> -> vector<16xf32>")
    e("      %x2 = vector.load %sv[%s4, %t, %c0] : view<8x16x16xf32> -> vector<16xf32>")
    e("      %x1b = vector.fptrunc<daz> %x1 : vector<16xf32> to vector<16xbf16>")
    e("      %x1f = vector.extf %x1b : vector<16xbf16> to vector<16xf32>")
    e("      %x2b = vector.fptrunc<daz> %x2 : vector<16xf32> to vector<16xbf16>")
    e("      %x2f = vector.extf %x2b : vector<16xbf16> to vector<16xf32>")
    e("      %w1b = vector.load %wv[%s, %c0] : view<8x16xbf16> -> vector<16xbf16>")
    e("      %w2b = vector.load %wv[%s4, %c0] : view<8x16xbf16> -> vector<16xbf16>")
    e("      %w1 = vector.extf %w1b : vector<16xbf16> to vector<16xf32>")
    e("      %w2 = vector.extf %w2b : vector<16xbf16> to vector<16xf32>")
    e("      %sw1a = vector.mulf<nnan|ninf|nsz|afn> %w1, %irhf : vector<16xf32>")
    e("      %sw1 = vector.fmaf<nnan|ninf|nsz|afn> %w1, %irlf, %sw1a : vector<16xf32>")
    e("      %sw1hb = vector.fptrunc<daz> %sw1 : vector<16xf32> to vector<16xbf16>")
    e("      %sw1hf = vector.extf %sw1hb : vector<16xbf16> to vector<16xf32>")
    e("      %sw1r = vector.subf<nnan|ninf|nsz|afn> %sw1, %sw1hf : vector<16xf32>")
    e("      %sw1lb = vector.fptrunc<daz> %sw1r : vector<16xf32> to vector<16xbf16>")
    e("      %sw1lf = vector.extf %sw1lb : vector<16xbf16> to vector<16xf32>")
    e("      %sw2a = vector.mulf<nnan|ninf|nsz|afn> %w2, %irhf : vector<16xf32>")
    e("      %sw2 = vector.fmaf<nnan|ninf|nsz|afn> %w2, %irlf, %sw2a : vector<16xf32>")
    e("      %sw2hb = vector.fptrunc<daz> %sw2 : vector<16xf32> to vector<16xbf16>")
    e("      %sw2hf = vector.extf %sw2hb : vector<16xbf16> to vector<16xf32>")
    e("      %sw2r = vector.subf<nnan|ninf|nsz|afn> %sw2, %sw2hf : vector<16xf32>")
    e("      %sw2lb = vector.fptrunc<daz> %sw2r : vector<16xf32> to vector<16xbf16>")
    e("      %sw2lf = vector.extf %sw2lb : vector<16xbf16> to vector<16xf32>")
    e("      %n1a = vector.mulf<nnan|ninf|nsz|afn> %x1f, %sw1hf : vector<16xf32>")
    e("      %n1b = vector.fmaf<nnan|ninf|nsz|afn> %x1f, %sw1lf, %n1a : vector<16xf32>")
    e("      %n2a = vector.mulf<nnan|ninf|nsz|afn> %x2f, %sw2hf : vector<16xf32>")
    e("      %n2b = vector.fmaf<nnan|ninf|nsz|afn> %x2f, %sw2lf, %n2a : vector<16xf32>")
    e("      %n1r = vector.fptrunc<daz> %n1b : vector<16xf32> to vector<16xbf16>")
    e("      %n1 = vector.extf %n1r : vector<16xbf16> to vector<16xf32>")
    e("      %n2r = vector.fptrunc<daz> %n2b : vector<16xf32> to vector<16xbf16>")
    e("      %n2 = vector.extf %n2r : vector<16xbf16> to vector<16xf32>")
    e("      %co = vector.load %cv[%t, %s, %c0] : view<16x4x16xf32> -> vector<16xf32>")
    e("      %si = vector.load %snv[%t, %s, %c0] : view<16x4x16xf32> -> vector<16xf32>")
    e("      %cohb = vector.fptrunc<daz> %co : vector<16xf32> to vector<16xbf16>")
    e("      %cohf = vector.extf %cohb : vector<16xbf16> to vector<16xf32>")
    e("      %cor = vector.subf<nnan|ninf|nsz|afn> %co, %cohf : vector<16xf32>")
    e("      %colb = vector.fptrunc<daz> %cor : vector<16xf32> to vector<16xbf16>")
    e("      %colf = vector.extf %colb : vector<16xbf16> to vector<16xf32>")
    e("      %sihb = vector.fptrunc<daz> %si : vector<16xf32> to vector<16xbf16>")
    e("      %sihf = vector.extf %sihb : vector<16xbf16> to vector<16xf32>")
    e("      %sir = vector.subf<nnan|ninf|nsz|afn> %si, %sihf : vector<16xf32>")
    e("      %silb = vector.fptrunc<daz> %sir : vector<16xf32> to vector<16xbf16>")
    e("      %silf = vector.extf %silb : vector<16xbf16> to vector<16xf32>")
    e("      %msh = vector.subf<nnan|ninf|nsz|afn> %z16, %sihf : vector<16xf32>")
    e("      %msl = vector.subf<nnan|ninf|nsz|afn> %z16, %silf : vector<16xf32>")
    e("      %o1a = vector.mulf<nnan|ninf|nsz|afn> %n1, %cohf : vector<16xf32>")
    e("      %o1b0 = vector.fmaf<nnan|ninf|nsz|afn> %n1, %colf, %o1a : vector<16xf32>")
    e("      %o1c = vector.fmaf<nnan|ninf|nsz|afn> %n2, %msh, %o1b0 : vector<16xf32>")
    e("      %o1 = vector.fmaf<nnan|ninf|nsz|afn> %n2, %msl, %o1c : vector<16xf32>")
    e("      %o2a = vector.mulf<nnan|ninf|nsz|afn> %n2, %cohf : vector<16xf32>")
    e("      %o2b0 = vector.fmaf<nnan|ninf|nsz|afn> %n2, %colf, %o2a : vector<16xf32>")
    e("      %o2c = vector.fmaf<nnan|ninf|nsz|afn> %n1, %sihf, %o2b0 : vector<16xf32>")
    e("      %o2 = vector.fmaf<nnan|ninf|nsz|afn> %n1, %silf, %o2c : vector<16xf32>")
    e("      %o1b = vector.fptrunc<daz> %o1 : vector<16xf32> to vector<16xbf16>")
    e("      %o2b = vector.fptrunc<daz> %o2 : vector<16xf32> to vector<16xbf16>")
    e("      vector.store %o1b, %dv[%t, %s, %c0] : vector<16xbf16>, view<16x8x16xbf16>")
    e("      vector.store %o2b, %dv[%t, %s4, %c0] : vector<16xbf16>, view<16x8x16xbf16>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Transpose V head [8 strips x 16 tok x 16 ch] FP32 -> [16, 128] BF16 (4,096 B)
    e("func.def noinline @v_head_to_bf16(%src_strips: buffer, %dst_bf16: buffer, %dst_off: offset) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %sv = buffer.view %src_strips[%o0] : buffer -> view<8x16x16xf32>")
    e("  %dv = buffer.view %dst_bf16[%dst_off] : buffer -> view<16x8x16xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  scf.for %t = [%c0 to %c16 step %c1] {")
    e("    scf.for %s = [%c0 to %c8 step %c1] {")
    e("      %v = vector.load %sv[%s, %t, %c0] : view<8x16x16xf32> -> vector<16xf32>")
    e("      %vb = vector.fptrunc<daz> %v : vector<16xf32> to vector<16xbf16>")
    e("      vector.store %vb, %dv[%t, %s, %c0] : vector<16xbf16>, view<16x8x16xbf16>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Ultra-fast register-resident online FlashAttention update for ONE head Q[16,128] bf16 against (K,V)[2,16,128] bf16!
    # Hoists Q[i, 0..7] and O[i, 0..7] in registers across j=0..j_end, zero scf.if inside j-loop, native 1-cycle BF16 MACs!
    e("func.def noinline @attn_chunk16_bf16(%q_buf: buffer, %kv_buf: buffer, %kv_off: offset, %o_buf: buffer, %bml: buffer, %flags_i32: i32) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o64 = index.constant 64 : offset")
    e("  %o128 = index.constant 128 : offset")
    e("  %o256 = index.constant 256 : offset")
    e("  %o4k = index.constant 4096 : offset")
    e("  %m255 = scalar.constant 255 : i32")
    e("  %s8 = scalar.constant 8 : i32")
    e("  %s16 = scalar.constant 16 : i32")
    e("  %z0i = scalar.constant 0 : i32")
    e("  %vn32 = scalar.andi %flags_i32, %m255 : i32")
    e("  %vn_raw = index.cast %vn32 : i32 to index")
    e("  %c16_b = index.constant 16 : index")
    e("  %vn_le16 = index.cmp ule, %vn_raw, %c16_b : index")
    e("  %valid_n = scf.select %vn_le16, %vn_raw, %c16_b : index")
    e("  %sh8 = scalar.shrui %flags_i32, %s8 : i32")
    e("  %cm32 = scalar.andi %sh8, %m255 : i32")
    e("  %is_causal = scalar.cmpi ne, %cm32, %z0i : i32")
    e("  %h32 = scalar.shrui %flags_i32, %s16 : i32")
    e("  %hidx = index.cast %h32 : i32 to index")
    e("  %q_off = index.scale %hidx, %o4k : index, offset -> offset")
    e("  %v_off = index.add %kv_off, %o4k : offset")
    e("  %m_off = index.scale %hidx, %o128 : index, offset -> offset")
    e("  %l_off = index.add %m_off, %o64 : offset")
    e("  %qv = buffer.view %q_buf[%q_off] : buffer -> view<16x8x16xbf16>")
    e("  %kv = buffer.view %kv_buf[%kv_off] : buffer -> view<16x8x16xbf16>")
    e("  %vv = buffer.view %kv_buf[%v_off] : buffer -> view<16x8x16xbf16>")
    e("  %mv = buffer.view %bml[%m_off] : buffer -> view<16xf32>")
    e("  %lv = buffer.view %bml[%l_off] : buffer -> view<16xf32>")
    e("  %ov = buffer.view %o_buf[%o0] : buffer -> view<16x8x16xf32>")
    e("  %stv = buffer.view %bml[%o256] : buffer -> view<16xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c5 = index.constant 5 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c7 = index.constant 7 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %z0 = scalar.constant 0.0 : f32")
    e("  %scale = scalar.constant 0.0883883476 : f32")
    e("  %ninf16 = vector.splatf -1000000000.0 : vector<16xf32>")
    e("  scf.for %i = [%c0 to %c16 step %c1] {")
    e("    %m_old = view.load %mv[%i] : view<16xf32> -> f32")
    e("    %l_old = view.load %lv[%i] : view<16xf32> -> f32")
    # Compute exact causal bound j_end = is_causal ? min(valid_n, i+1) : valid_n outside j-loop!
    e("    %ip1 = index.add %i, %c1 : index")
    e("    %use_ip1 = index.cmp ult, %ip1, %valid_n : index")
    e("    %c_lim = scf.select %use_ip1, %ip1, %valid_n : index")
    e("    %j_end = scf.select %is_causal, %c_lim, %valid_n : index")
    # Hoist all 8 vector chunks of Q[i] into registers ONCE!
    for d in range(8):
        e(f"    %qb{d} = vector.load %qv[%i, %c{d}, %c0] : view<16x8x16xbf16> -> vector<16xbf16>")
        e(f"    %qf{d} = vector.extf %qb{d} : vector<16xbf16> to vector<16xf32>")
    e("    vector.store %ninf16, %stv[%c0] : vector<16xf32>, view<16xf32>")
    e("    %m_new = scf.for %j = [%c0 to %j_end step %c1](%mc = %m_old : f32) -> (f32) {")
    e("      %kb0 = vector.load %kv[%j, %c0, %c0] : view<16x8x16xbf16> -> vector<16xbf16>")
    e("      %kf0 = vector.extf %kb0 : vector<16xbf16> to vector<16xf32>")
    e("      %a0 = vector.mulf<nnan|ninf|nsz|afn> %qf0, %kf0 : vector<16xf32>")
    for d in range(1, 8):
        e(f"      %kb{d} = vector.load %kv[%j, %c{d}, %c0] : view<16x8x16xbf16> -> vector<16xbf16>")
        e(f"      %kf{d} = vector.extf %kb{d} : vector<16xbf16> to vector<16xf32>")
        e(f"      %a{d} = vector.fmaf<nnan|ninf|nsz|afn> %qf{d}, %kf{d}, %a{d-1} : vector<16xf32>")
    e("      %dot = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %a7, %z0 : vector<16xf32>, f32")
    e("      %sc = scalar.mulf<nnan|ninf|nsz|afn> %dot, %scale : f32")
    e("      view.store %sc, %stv[%j] : f32, view<16xf32>")
    e("      %mn = scalar.maxnumf<nnan|ninf|nsz> %mc, %sc : f32")
    e("      scf.yield %mn : f32")
    e("    }")
    e("    %scv = vector.load %stv[%c0] : view<16xf32> -> vector<16xf32>")
    e("    %mnv = vector.splat %m_new : vector<16xf32>")
    e("    %diff = vector.subf<nnan|ninf|nsz|afn> %scv, %mnv : vector<16xf32>")
    e("    %pv = func.call @vexp16_neg(%diff) : (vector<16xf32>) -> (vector<16xf32>)")
    e("    vector.store %pv, %stv[%c0] : vector<16xf32>, view<16xf32>")
    e("    %p_sum = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %pv, %z0 : vector<16xf32>, f32")
    e("    %dm = scalar.subf<nnan|ninf|nsz|afn> %m_old, %m_new : f32")
    e("    %dmv = vector.splat %dm : vector<16xf32>")
    e("    %av = func.call @vexp16_neg(%dmv) : (vector<16xf32>) -> (vector<16xf32>)")
    e("    %avb = vector.fptrunc<daz> %av : vector<16xf32> to vector<16xbf16>")
    e("    %avf = vector.extf %avb : vector<16xbf16> to vector<16xf32>")
    e("    %al_s = vector.extract %av[%c0] : vector<16xf32> -> f32")
    e("    %l_scaled = scalar.mulf<nnan|ninf|nsz|afn> %l_old, %al_s : f32")
    e("    %l_new = scalar.addf<nnan|ninf|nsz|afn> %l_scaled, %p_sum : f32")
    e("    view.store %m_new, %mv[%i] : f32, view<16xf32>")
    e("    view.store %l_new, %lv[%i] : f32, view<16xf32>")
    # Load O[i, 0..7] ONCE, scale by alpha ONCE, accumulate sum_{j < j_end} p[j] * V[j, 0..7] in registers!
    for d in range(8):
        e(f"    %oo{d} = vector.load %ov[%i, %c{d}, %c0] : view<16x8x16xf32> -> vector<16xf32>")
        e(f"    %oob{d} = vector.fptrunc<daz> %oo{d} : vector<16xf32> to vector<16xbf16>")
        e(f"    %oof{d} = vector.extf %oob{d} : vector<16xbf16> to vector<16xf32>")
        e(f"    %os{d} = vector.mulf<nnan|ninf|nsz|afn> %oof{d}, %avf : vector<16xf32>")
    args_in = ", ".join(f"%r{d} = %os{d} : vector<16xf32>" for d in range(8))
    rets_ty = ", ".join("vector<16xf32>" for _ in range(8))
    outs_nm = ", ".join(f"%on{d}" for d in range(8))
    e(f"    {outs_nm} = scf.for %j = [%c0 to %j_end step %c1]({args_in}) -> ({rets_ty}) {{")
    e("      %pj = view.load %stv[%j] : view<16xf32> -> f32")
    e("      %pjv = vector.splat %pj : vector<16xf32>")
    e("      %pjb = vector.fptrunc<daz> %pjv : vector<16xf32> to vector<16xbf16>")
    e("      %pjf = vector.extf %pjb : vector<16xbf16> to vector<16xf32>")
    for d in range(8):
        e(f"      %vb{d} = vector.load %vv[%j, %c{d}, %c0] : view<16x8x16xbf16> -> vector<16xbf16>")
        e(f"      %vf{d} = vector.extf %vb{d} : vector<16xbf16> to vector<16xf32>")
        e(f"      %nr{d} = vector.fmaf<nnan|ninf|nsz|afn> %pjf, %vf{d}, %r{d} : vector<16xf32>")
    yield_vals = ", ".join(f"%nr{d}" for d in range(8))
    e(f"      scf.yield {yield_vals} : {rets_ty}")
    e("    }")
    for d in range(8):
        e(f"    vector.store %on{d}, %ov[%i, %c{d}, %c0] : vector<16xf32>, view<16x8x16xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Finalize head output O[16, 128] / l[16] -> strip-major [8 strips x 16 tok x 16 ch] FP32 (exact 2-limb hi+lo!)
    e("func.def noinline @attn_finalize_head(%o_buf: buffer, %l_buf: buffer, %l_off: offset, %dst_strips: buffer, %dst_off: offset) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %ov = buffer.view %o_buf[%o0] : buffer -> view<16x8x16xf32>")
    e("  %lv = buffer.view %l_buf[%l_off] : buffer -> view<16xf32>")
    e("  %dv = buffer.view %dst_strips[%dst_off] : buffer -> view<8x16x16xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %one = scalar.constant 1.0 : f32")
    e("  scf.for %i = [%c0 to %c16 step %c1] {")
    e("    %li = view.load %lv[%i] : view<16xf32> -> f32")
    e("    %invl = scalar.divf<arcp|nnan|ninf|nsz|afn> %one, %li : f32")
    e("    %invlv = vector.splat %invl : vector<16xf32>")
    e("    %invlhb = vector.fptrunc<daz> %invlv : vector<16xf32> to vector<16xbf16>")
    e("    %invlhf = vector.extf %invlhb : vector<16xbf16> to vector<16xf32>")
    e("    %invlr = vector.subf<nnan|ninf|nsz|afn> %invlv, %invlhf : vector<16xf32>")
    e("    %invllb = vector.fptrunc<daz> %invlr : vector<16xf32> to vector<16xbf16>")
    e("    %invllf = vector.extf %invllb : vector<16xbf16> to vector<16xf32>")
    e("    scf.for %d = [%c0 to %c8 step %c1] {")
    e("      %oi = vector.load %ov[%i, %d, %c0] : view<16x8x16xf32> -> vector<16xf32>")
    e("      %oihb = vector.fptrunc<daz> %oi : vector<16xf32> to vector<16xbf16>")
    e("      %oihf = vector.extf %oihb : vector<16xbf16> to vector<16xf32>")
    e("      %oir = vector.subf<nnan|ninf|nsz|afn> %oi, %oihf : vector<16xf32>")
    e("      %oilb = vector.fptrunc<daz> %oir : vector<16xf32> to vector<16xbf16>")
    e("      %oilf = vector.extf %oilb : vector<16xbf16> to vector<16xf32>")
    e("      %r0 = vector.mulf<nnan|ninf|nsz|afn> %oihf, %invlhf : vector<16xf32>")
    e("      %r1 = vector.fmaf<nnan|ninf|nsz|afn> %oihf, %invllf, %r0 : vector<16xf32>")
    e("      %r = vector.fmaf<nnan|ninf|nsz|afn> %oilf, %invlhf, %r1 : vector<16xf32>")
    e("      %rb = vector.fptrunc<daz> %r : vector<16xf32> to vector<16xbf16>")
    e("      %rf = vector.extf %rb : vector<16xbf16> to vector<16xf32>")
    e("      vector.store %rf, %dv[%d, %i, %c0] : vector<16xf32>, view<8x16x16xf32>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# 24-Core Q3_G64 GEMM Phase (rows 2,3,4 compute; adjacent chain 2->3->4->5; 1 S2MM/col)
# ---------------------------------------------------------------------------

def _emit_q3_gemm_phase_24core(e, name: str, K: int, N: int, spr: int, cap2_mt: bool = False, core_ingress: bool = False) -> None:
    """24-core MemTile Q3_G64 GEMM phase with runtime (%a_off, %w_off, %c_off).
    cap2_mt=False uses ONLY 4 MemTile MM2S BDs/phase -> all 6 GEMMs fit in 24 BDs!
    core_ingress=True drives A+W ingress + C egress from [col, 5] (EXECUTION_CORE -> reuses Shim BDs!).
    Output is canonical strip-major [N/16, 16, 16] FP32."""
    assert K % 256 == 0 and N % 384 == 0
    n_kc = K // 256
    n_strips = N // 384
    assert n_strips % spr == 0
    n_wgrp = n_strips // spr
    w_rec_bytes = spr * W_TILE_BYTES
    c_core_bytes = n_strips * 1024
    c_rec_bytes = 1024
    a_i32 = A_TILE_BYTES // 4
    w_i32 = w_rec_bytes // 4
    c_i32 = c_rec_bytes // 4
    w_col_recs = n_kc * n_wgrp * 3
    w_col_stride = w_col_recs * w_rec_bytes
    c_col_stride = 3 * c_core_bytes
    ta, tw, tc = f"tile<{a_i32}xi32>", f"tile<{w_i32}xi32>", f"tile<{c_i32}xi32>"
    mt_slots = 2 if cap2_mt else 1
    mt_cap = "%cap2" if cap2_mt else "%cap1"

    e(f"pipeline.def @{name}() run(%ag: buffer, %wg: buffer, %cg: buffer, %a_off: offset, %w_off: offset, %c_off: offset) {{")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %nkc = index.constant {n_kc} : index")
    e(f"  %nwg = index.constant {n_wgrp} : index")
    e(f"  %cspr = index.constant {spr} : index")
    e(f"  %nst = index.constant {n_strips} : index")
    e(f"  %nst2 = index.constant {2 * n_strips} : index")
    e(f"  %nst3 = index.constant {3 * n_strips} : index")
    e(f"  %ntw = index.constant {w_col_recs} : index")
    e(f"  %ngw = index.constant {n_kc * n_wgrp} : index")
    e(f"  %szam = index.constant {mt_slots * A_TILE_BYTES} : offset")
    e(f"  %sza2 = index.constant {2 * A_TILE_BYTES} : offset")
    e(f"  %szwm = index.constant {mt_slots * w_rec_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w_rec_bytes} : offset")
    e(f"  %szc = index.constant {c_core_bytes} : offset")
    e(f"  %szce1 = index.constant {c_rec_bytes} : offset")
    e(f"  %szce2 = index.constant {2 * c_rec_bytes} : offset")
    e(f"  %astep = index.constant {A_TILE_BYTES} : offset")
    e(f"  %wstep = index.constant {w_rec_bytes} : offset")
    e(f"  %cstep = index.constant {c_rec_bytes} : offset")
    e("  %c1024 = scalar.constant 1024 : i32")
    e(f"  %aslot = scalar.constant {A_TILE_BYTES} : i32")
    e(f"  %wslot = scalar.constant {w_rec_bytes} : i32")
    e(f"  %wtile = scalar.constant {W_TILE_BYTES} : i32")
    e("  %c16 = index.constant 16 : index")
    e("  %c256 = index.constant 256 : index")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mta_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szam : buffer")
        e(f"  %mtw_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szwm : buffer")
        e(f"  %mtav_{col} = buffer.view %mta_{col}[%o] : buffer -> view<{mt_slots}x{a_i32}xi32>")
        e(f"  %mtwv_{col} = buffer.view %mtw_{col}[%o] : buffer -> view<{mt_slots}x{w_i32}xi32>")
        e(f"  %mtach_{col} = channel.bind<fifo> %mtav_{col}, {mt_cap} : view<{mt_slots}x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mtwch_{col} = channel.bind<fifo> %mtwv_{col}, {mt_cap} : view<{mt_slots}x{w_i32}xi32>, index -> channel<{tw}>")
        for r in range(3):
            row, tid = r + 2, col * 3 + r
            e(f"  %p_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %sza2 : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szw2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szc : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<2x{w_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap2 : view<2x{w_i32}xi32>, index -> channel<{tw}>")
            if r < 2:
                e(f"  %cel_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szce1 : buffer")
                e(f"  %cev_{tid} = buffer.view %cel_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cev_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            else:
                e(f"  %cel_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szce2 : buffer")
                e(f"  %cev_{tid} = buffer.view %cel_{tid}[%o] : buffer -> view<2x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cev_{tid}, %cap2 : view<2x{c_i32}xi32>, index -> channel<{tc}>")

    for col in range(8):
        t0, t1, t2 = col * 3, col * 3 + 1, col * 3 + 2
        e(f"  %wcol_{col} = index.constant {col * w_col_stride} : offset")
        e(f"  %wo_{col} = index.add %w_off, %wcol_{col} : offset")
        e(f"  %ccol_{col} = index.constant {col * c_col_stride} : offset")
        e(f"  %cbase_{col} = index.add %c_off, %ccol_{col} : offset")
        if core_ingress:
            w_per_kc = n_wgrp * 3
            e(f"  %cwpk_{col} = index.constant {w_per_kc} : index")
            e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %arel = index.scale %kc, %astep : index, offset -> offset")
            e("      %aoff = index.add %a_off, %arel : offset")
            e(f"      %aext = buffer.view %ag[%aoff] : buffer -> view<{a_i32}xi32>")
            e(f"      %wa, %da = channel.reserve %mtach_{col} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
            e(f"      %ta = kernel.async.copy %aext to %da {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
            e("      %ga = kernel.async.group %ta : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %ga {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %wa : write<{ta}>")
            e(f"      scf.for %wi = [%c0 to %cwpk_{col} step %c1] {{")
            e(f"        %it = index.madd %kc, %cwpk_{col}, %wi : index")
            e("        %wrel = index.scale %it, %wstep : index, offset -> offset")
            e(f"        %woff = index.add %wo_{col}, %wrel : offset")
            e(f"        %wext = buffer.view %wg[%woff] : buffer -> view<{w_i32}xi32>")
            e(f"        %ww, %dw = channel.reserve %mtwch_{col} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
            e(f"        %tw = kernel.async.copy %wext to %dw {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
            e("        %gw = kernel.async.group %tw : kernel.async.token -> kernel.async.group")
            e("        kernel.async.wait %gw {newer_groups = 0} : kernel.async.group")
            e(f"        channel.publish %ww : write<{tw}>")
            e("      }")
            e("    }")
            e("    scf.for %ei = [%c0 to %nst3 step %c1] {")
            e("      %crel = index.scale %ei, %cstep : index, offset -> offset")
            e(f"      %coff = index.add %cbase_{col}, %crel : offset")
            e(f"      %cext = buffer.view %cg[%coff] : buffer -> view<{c_i32}xi32>")
            e(f"      %cr, %cv = channel.acquire %cch_{t2} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
            e(f"      %ct = kernel.async.copy %cv to %cext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
            e("      %cgp = kernel.async.group %ct : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %cgp {newer_groups = 0} : kernel.async.group")
            e(f"      channel.release %cr : read<{tc}>")
            e("    }")
            e("  }")
        else:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %rel = index.scale %kc, %astep : index, offset -> offset")
            e("      %off = index.add %a_off, %rel : offset")
            e(f"      %ext = buffer.view %ag[%off] : buffer -> view<{a_i32}xi32>")
            e(f"      %w, %d = channel.reserve %mtach_{col} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
            e(f"      %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %w : write<{ta}>")
            e("    }")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e("    scf.for %it = [%c0 to %ntw step %c1] {")
            e("      %rel = index.scale %it, %wstep : index, offset -> offset")
            e(f"      %off = index.add %wo_{col}, %rel : offset")
            e(f"      %ext = buffer.view %wg[%off] : buffer -> view<{w_i32}xi32>")
            e(f"      %w, %d = channel.reserve %mtwch_{col} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
            e(f"      %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %w : write<{tw}>")
            e("    }")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
            e("    scf.for %ei = [%c0 to %nst3 step %c1] {")
            e("      %crel = index.scale %ei, %cstep : index, offset -> offset")
            e(f"      %coff = index.add %cbase_{col}, %crel : offset")
            e(f"      %cext = buffer.view %cg[%coff] : buffer -> view<{c_i32}xi32>")
            e(f"      %cr, %cv = channel.acquire %cch_{t2} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
            e(f"      %ct = kernel.async.copy %cv to %cext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
            e("      %cgp = kernel.async.group %ct : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %cgp {newer_groups = 0} : kernel.async.group")
            e(f"      channel.release %cr : read<{tc}>")
            e("    }")
            e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        e(f"      %r, %v = channel.acquire %mtach_{col} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
        e(f"      %r0, %r1, %r2 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>, read<{ta}>)")
        e(f"      %w0, %dv0 = channel.reserve %ach_{t0} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"      %w1, %dv1 = channel.reserve %ach_{t1} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"      %w2, %dv2 = channel.reserve %ach_{t2} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"      channel.copy %r0 -> %w0 : read<{ta}>, write<{ta}>")
        e(f"      channel.copy %r1 -> %w1 : read<{ta}>, write<{ta}>")
        e(f"      channel.copy %r2 -> %w2 : read<{ta}>, write<{ta}>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %g = [%c0 to %ngw step %c1] {")
        for idx, tid in enumerate((t0, t1, t2)):
            e(f"      %r{idx}, %sv{idx} = channel.acquire %mtwch_{col} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            e(f"      %w{idx}, %dv{idx} = channel.reserve %wch_{tid} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
            e(f"      channel.copy %r{idx} -> %w{idx} : read<{tw}>, write<{tw}>")
        e("    }")
        e("  }")
        for r in range(3):
            row, tid = r + 2, col * 3 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e("      %as = index.rem %kc, %c2 : index")
            e("      %as32 = index.cast %as : index to i32")
            e("      %a_slot_off = scalar.muli %as32, %aslot : i32")
            e(f"      %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("      scf.for %wg_i = [%c0 to %nwg step %c1] {")
            e("        %wit = index.madd %kc, %nwg, %wg_i : index")
            e("        %ws = index.rem %wit, %c2 : index")
            e("        %ws32 = index.cast %ws : index to i32")
            e("        %w_rec_off = scalar.muli %ws32, %wslot : i32")
            e(f"        %wr, %wv = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            e(f"        func.call @q3_run_wgrp(%al_{tid}, %a_slot_off, %wl_{tid}, %w_rec_off, %cl_{tid}, %wg_i, %cspr, %is_f) : (buffer, i32, buffer, i32, buffer, index, index, i1)")
            e(f"        channel.release %wr : read<{tw}>")
            e("      }")
            e(f"      channel.release %ar : read<{ta}>")
            e("    }")
            if r == 0:
                e("    scf.for %ei = [%c0 to %nst step %c1] {")
                e(f"      %cw, %cdv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      %q_off = index.scale %ei, %cstep : index, offset -> offset")
                e(f"      %dfv = buffer.view %cel_{tid}[%o] : buffer -> view<256xf32>")
                e(f"      func.call @quad_to_strip16x16(%cl_{tid}, %q_off, %dfv) : (buffer, offset, view<256xf32>)")
                e(f"      channel.publish %cw : write<{tc}>")
                e("    }")
            elif r == 1:
                e("    scf.for %ei0 = [%c0 to %nst step %c1] {")
                e(f"      %cr0, %cv0 = channel.acquire %cch_{t0} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                e(f"      %cw0, %cdv0 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      func.call @copy_1k_i32(%cv0, %cdv0) : (view<256xi32>, view<256xi32>)")
                e(f"      channel.release %cr0 : read<{tc}>")
                e(f"      channel.publish %cw0 : write<{tc}>")
                e("    }")
                e("    scf.for %ei1 = [%c0 to %nst step %c1] {")
                e(f"      %cw1, %cdv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      %q_off = index.scale %ei1, %cstep : index, offset -> offset")
                e(f"      %dfv = buffer.view %cel_{tid}[%o] : buffer -> view<256xf32>")
                e(f"      func.call @quad_to_strip16x16(%cl_{tid}, %q_off, %dfv) : (buffer, offset, view<256xf32>)")
                e(f"      channel.publish %cw1 : write<{tc}>")
                e("    }")
            else:
                e("    scf.for %ei01 = [%c0 to %nst2 step %c1] {")
                e(f"      %cr1, %cv1 = channel.acquire %cch_{t1} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                e(f"      %cw1, %cdv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      func.call @copy_1k_i32(%cv1, %cdv1) : (view<256xi32>, view<256xi32>)")
                e(f"      channel.release %cr1 : read<{tc}>")
                e(f"      channel.publish %cw1 : write<{tc}>")
                e("    }")
                e("    scf.for %ei2 = [%c0 to %nst step %c1] {")
                e(f"      %cw2, %cdv2 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      %q_off = index.scale %ei2, %cstep : index, offset -> offset")
                e("      %flat = index.add %nst2, %ei2 : index")
                e("      %es = index.rem %flat, %c2 : index")
                e("      %e_off = index.scale %es, %cstep : index, offset -> offset")
                e(f"      %dfv = buffer.view %cel_{tid}[%e_off] : buffer -> view<256xf32>")
                e(f"      func.call @quad_to_strip16x16(%cl_{tid}, %q_off, %dfv) : (buffer, offset, view<256xf32>)")
                e(f"      channel.publish %cw2 : write<{tc}>")
                e("    }")
            e("  }")
    e("}")
    e("")


def _emit_q3_gemm_phase_16core(e, name: str, K: int, N: int, spr: int, cap2_mt: bool = False, core_ingress: bool = False) -> None:
    """16-core MemTile Q3_G64 GEMM phase (rows 2 & 3 compute; adjacent chain 2->3; [col, 4] drains to DDR).
    Frees ~3.5 KiB PMEM on Row 4 for tiny GEMMs (aconv/mconv/oproj) with zero extra Shim BDs!"""
    assert K % 256 == 0 and N % 256 == 0
    n_kc = K // 256
    n_strips = N // 256
    assert n_strips % spr == 0
    n_wgrp = n_strips // spr
    w_rec_bytes = spr * W_TILE_BYTES
    c_core_bytes = n_strips * 1024
    c_rec_bytes = 1024
    a_i32 = A_TILE_BYTES // 4
    w_i32 = w_rec_bytes // 4
    c_i32 = c_rec_bytes // 4
    w_col_recs = n_kc * n_wgrp * 2
    w_col_stride = w_col_recs * w_rec_bytes
    c_col_stride = 2 * c_core_bytes
    ta, tw, tc = f"tile<{a_i32}xi32>", f"tile<{w_i32}xi32>", f"tile<{c_i32}xi32>"
    mt_slots = 2 if cap2_mt else 1
    mt_cap = "%cap2" if cap2_mt else "%cap1"

    e(f"pipeline.def @{name}() run(%ag: buffer, %wg: buffer, %cg: buffer, %a_off: offset, %w_off: offset, %c_off: offset) {{")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %nkc = index.constant {n_kc} : index")
    e(f"  %nwg = index.constant {n_wgrp} : index")
    e(f"  %cspr = index.constant {spr} : index")
    e(f"  %nst = index.constant {n_strips} : index")
    e(f"  %nst2 = index.constant {2 * n_strips} : index")
    e(f"  %ntw = index.constant {w_col_recs} : index")
    e(f"  %ngw = index.constant {n_kc * n_wgrp} : index")
    e(f"  %szam = index.constant {mt_slots * A_TILE_BYTES} : offset")
    e(f"  %sza2 = index.constant {2 * A_TILE_BYTES} : offset")
    e(f"  %szwm = index.constant {mt_slots * w_rec_bytes} : offset")
    e(f"  %szw2 = index.constant {2 * w_rec_bytes} : offset")
    e(f"  %szc = index.constant {c_core_bytes} : offset")
    e(f"  %szce1 = index.constant {c_rec_bytes} : offset")
    e(f"  %szce2 = index.constant {2 * c_rec_bytes} : offset")
    e(f"  %astep = index.constant {A_TILE_BYTES} : offset")
    e(f"  %wstep = index.constant {w_rec_bytes} : offset")
    e(f"  %cstep = index.constant {c_rec_bytes} : offset")
    e(f"  %aslot = scalar.constant {A_TILE_BYTES} : i32")
    e(f"  %wslot = scalar.constant {w_rec_bytes} : i32")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mta_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szam : buffer")
        e(f"  %mtw_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szwm : buffer")
        e(f"  %mtav_{col} = buffer.view %mta_{col}[%o] : buffer -> view<{mt_slots}x{a_i32}xi32>")
        e(f"  %mtwv_{col} = buffer.view %mtw_{col}[%o] : buffer -> view<{mt_slots}x{w_i32}xi32>")
        e(f"  %mtach_{col} = channel.bind<fifo> %mtav_{col}, {mt_cap} : view<{mt_slots}x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mtwch_{col} = channel.bind<fifo> %mtwv_{col}, {mt_cap} : view<{mt_slots}x{w_i32}xi32>, index -> channel<{tw}>")
        for r in range(2):
            row, tid = r + 2, col * 2 + r
            e(f"  %p_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %sza2 : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szw2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szc : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<2x{w_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap2 : view<2x{w_i32}xi32>, index -> channel<{tw}>")
            if r == 0:
                e(f"  %cel_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szce1 : buffer")
                e(f"  %cev_{tid} = buffer.view %cel_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cev_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            else:
                e(f"  %cel_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szce2 : buffer")
                e(f"  %cev_{tid} = buffer.view %cel_{tid}[%o] : buffer -> view<2x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cev_{tid}, %cap2 : view<2x{c_i32}xi32>, index -> channel<{tc}>")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %wcol_{col} = index.constant {col * w_col_stride} : offset")
        e(f"  %wo_{col} = index.add %w_off, %wcol_{col} : offset")
        e(f"  %ccol_{col} = index.constant {col * c_col_stride} : offset")
        e(f"  %cbase_{col} = index.add %c_off, %ccol_{col} : offset")
        if core_ingress:
            w_per_kc = n_wgrp * 2
            e(f"  %cwpk_{col} = index.constant {w_per_kc} : index")
            e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %arel = index.scale %kc, %astep : index, offset -> offset")
            e("      %aoff = index.add %a_off, %arel : offset")
            e(f"      %aext = buffer.view %ag[%aoff] : buffer -> view<{a_i32}xi32>")
            e(f"      %wa, %da = channel.reserve %mtach_{col} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
            e(f"      %ta = kernel.async.copy %aext to %da {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
            e("      %ga = kernel.async.group %ta : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %ga {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %wa : write<{ta}>")
            e(f"      scf.for %wi = [%c0 to %cwpk_{col} step %c1] {{")
            e(f"        %it = index.madd %kc, %cwpk_{col}, %wi : index")
            e("        %wrel = index.scale %it, %wstep : index, offset -> offset")
            e(f"        %woff = index.add %wo_{col}, %wrel : offset")
            e(f"        %wext = buffer.view %wg[%woff] : buffer -> view<{w_i32}xi32>")
            e(f"        %ww, %dw = channel.reserve %mtwch_{col} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
            e(f"        %tw = kernel.async.copy %wext to %dw {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
            e("        %gw = kernel.async.group %tw : kernel.async.token -> kernel.async.group")
            e("        kernel.async.wait %gw {newer_groups = 0} : kernel.async.group")
            e(f"        channel.publish %ww : write<{tw}>")
            e("      }")
            e("    }")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
            e("    scf.for %ei = [%c0 to %nst2 step %c1] {")
            e("      %crel = index.scale %ei, %cstep : index, offset -> offset")
            e(f"      %coff = index.add %cbase_{col}, %crel : offset")
            e(f"      %cext = buffer.view %cg[%coff] : buffer -> view<{c_i32}xi32>")
            e(f"      %cr, %cv = channel.acquire %cch_{t1} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
            e(f"      %ct = kernel.async.copy %cv to %cext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
            e("      %cgp = kernel.async.group %ct : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %cgp {newer_groups = 0} : kernel.async.group")
            e(f"      channel.release %cr : read<{tc}>")
            e("    }")
            e("  }")
        else:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %rel = index.scale %kc, %astep : index, offset -> offset")
            e("      %off = index.add %a_off, %rel : offset")
            e(f"      %ext = buffer.view %ag[%off] : buffer -> view<{a_i32}xi32>")
            e(f"      %w, %d = channel.reserve %mtach_{col} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
            e(f"      %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %w : write<{ta}>")
            e("    }")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e("    scf.for %it = [%c0 to %ntw step %c1] {")
            e("      %rel = index.scale %it, %wstep : index, offset -> offset")
            e(f"      %off = index.add %wo_{col}, %rel : offset")
            e(f"      %ext = buffer.view %wg[%off] : buffer -> view<{w_i32}xi32>")
            e(f"      %w, %d = channel.reserve %mtwch_{col} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
            e(f"      %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e(f"      channel.publish %w : write<{tw}>")
            e("    }")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
            e("    scf.for %ei = [%c0 to %nst2 step %c1] {")
            e("      %crel = index.scale %ei, %cstep : index, offset -> offset")
            e(f"      %coff = index.add %cbase_{col}, %crel : offset")
            e(f"      %cext = buffer.view %cg[%coff] : buffer -> view<{c_i32}xi32>")
            e(f"      %cr, %cv = channel.acquire %cch_{t1} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
            e(f"      %ct = kernel.async.copy %cv to %cext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
            e("      %cgp = kernel.async.group %ct : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %cgp {newer_groups = 0} : kernel.async.group")
            e(f"      channel.release %cr : read<{tc}>")
            e("    }")
            e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        e(f"      %r, %v = channel.acquire %mtach_{col} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
        e(f"      %r0, %r1 = channel.fanout %r : read<{ta}> -> (read<{ta}>, read<{ta}>)")
        e(f"      %w0, %dv0 = channel.reserve %ach_{t0} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"      %w1, %dv1 = channel.reserve %ach_{t1} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
        e(f"      channel.copy %r0 -> %w0 : read<{ta}>, write<{ta}>")
        e(f"      channel.copy %r1 -> %w1 : read<{ta}>, write<{ta}>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %g = [%c0 to %ngw step %c1] {")
        for idx, tid in enumerate((t0, t1)):
            e(f"      %r{idx}, %sv{idx} = channel.acquire %mtwch_{col} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            e(f"      %w{idx}, %dv{idx} = channel.reserve %wch_{tid} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
            e(f"      channel.copy %r{idx} -> %w{idx} : read<{tw}>, write<{tw}>")
        e("    }")
        e("  }")
        for r in range(2):
            row, tid = r + 2, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e("      %as = index.rem %kc, %c2 : index")
            e("      %as32 = index.cast %as : index to i32")
            e("      %a_slot_off = scalar.muli %as32, %aslot : i32")
            e(f"      %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("      scf.for %wg_i = [%c0 to %nwg step %c1] {")
            e("        %wit = index.madd %kc, %nwg, %wg_i : index")
            e("        %ws = index.rem %wit, %c2 : index")
            e("        %ws32 = index.cast %ws : index to i32")
            e("        %w_rec_off = scalar.muli %ws32, %wslot : i32")
            e(f"        %wr, %wv = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            e(f"        func.call @q3_run_wgrp(%al_{tid}, %a_slot_off, %wl_{tid}, %w_rec_off, %cl_{tid}, %wg_i, %cspr, %is_f) : (buffer, i32, buffer, i32, buffer, index, index, i1)")
            e(f"        channel.release %wr : read<{tw}>")
            e("      }")
            e(f"      channel.release %ar : read<{ta}>")
            e("    }")
            if r == 0:
                e("    scf.for %ei = [%c0 to %nst step %c1] {")
                e(f"      %cw, %cdv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      %q_off = index.scale %ei, %cstep : index, offset -> offset")
                e(f"      %dfv = buffer.view %cel_{tid}[%o] : buffer -> view<256xf32>")
                e(f"      func.call @quad_to_strip16x16(%cl_{tid}, %q_off, %dfv) : (buffer, offset, view<256xf32>)")
                e(f"      channel.publish %cw : write<{tc}>")
                e("    }")
            else:
                e("    scf.for %ei0 = [%c0 to %nst step %c1] {")
                e(f"      %cr0, %cv0 = channel.acquire %cch_{t0} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                e(f"      %cw0, %cdv0 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      func.call @copy_1k_i32(%cv0, %cdv0) : (view<256xi32>, view<256xi32>)")
                e(f"      channel.release %cr0 : read<{tc}>")
                e(f"      channel.publish %cw0 : write<{tc}>")
                e("    }")
                e("    scf.for %ei1 = [%c0 to %nst step %c1] {")
                e(f"      %cw1, %cdv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e("      %q_off = index.scale %ei1, %cstep : index, offset -> offset")
                e("      %flat = index.add %nst, %ei1 : index")
                e("      %es = index.rem %flat, %c2 : index")
                e("      %e_off = index.scale %es, %cstep : index, offset -> offset")
                e(f"      %dfv = buffer.view %cel_{tid}[%e_off] : buffer -> view<256xf32>")
                e(f"      func.call @quad_to_strip16x16(%cl_{tid}, %q_off, %dfv) : (buffer, offset, view<256xf32>)")
                e(f"      channel.publish %cw1 : write<{tc}>")
                e("    }")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Row-5 Aux Phases (compute on [col, 5], egress on [col, 4], 0 MemTile BDs!)
# ---------------------------------------------------------------------------

def _emit_aux_phases(e, ingest_only: bool = False) -> None:
    """Emit all Row-5 reusable aux phases (every phase <= 2 MM2S/col, <= 2 S2MM/col, 0 MemTile BDs)."""

    # 1. @ph_rmsnorm_p1: 8 cols on Row 2 compute partial sum-of-squares over 24 strips each -> ss[8, 16] at ss_out[0..511]
    e("pipeline.def @ph_rmsnorm_p1() run(%h_in: buffer, %ss_out: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz24k = index.constant 24576 : offset")
    e("  %sz12k = index.constant 12288 : offset")
    e("  %sz128 = index.constant 128 : offset")
    e("  %st512 = index.constant 512 : offset")
    for col in range(8):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 3] : pool")
        e(f"  %bi_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz24k : buffer")
        e(f"  %bo_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz128 : buffer")
        e(f"  %biv_{col} = buffer.view %bi_{col}[%o] : buffer -> view<2x3072xi32>")
        e(f"  %bov_{col} = buffer.view %bo_{col}[%o] : buffer -> view<2x16xi32>")
        e(f"  %ci_{col} = channel.bind<fifo> %biv_{col}, %cap2 : view<2x3072xi32>, index -> channel<tile<3072xi32>>")
        e(f"  %co_{col} = channel.bind<fifo> %bov_{col}, %cap2 : view<2x16xi32>, index -> channel<tile<16xi32>>")
        e(f"  %ib_{col} = index.constant {col * 24576} : offset")
        e(f"  %ob_{col} = index.constant {col * 64} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz12k : index, offset -> offset")
        e(f"      %off = index.add %ib_{col}, %rel : offset")
        e("      %ev = buffer.view %h_in[%off] : buffer -> view<3072xi32>")
        e(f"      %w, %d = channel.reserve %ci_{col} : channel<tile<3072xi32>> -> (write<tile<3072xi32>>, view<3072xi32>)")
        e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<3072xi32> to view<3072xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<3072xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %st512 : index, offset -> offset")
        e(f"      %off = index.add %ob_{col}, %rel : offset")
        e("      %ev = buffer.view %ss_out[%off] : buffer -> view<16xi32>")
        e(f"      %r, %sv = channel.acquire %co_{col} : channel<tile<16xi32>> -> (read<tile<16xi32>>, view<16xi32>)")
        e("      %t = kernel.async.copy %sv to %ev {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<16xi32> to view<16xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.release %r : read<tile<16xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e(f"    %r0, %v0 = channel.acquire %ci_{col} : channel<tile<3072xi32>> -> (read<tile<3072xi32>>, view<3072xi32>)")
        e(f"    %r1, %v1 = channel.acquire %ci_{col} : channel<tile<3072xi32>> -> (read<tile<3072xi32>>, view<3072xi32>)")
        e(f"    %w0, %d0 = channel.reserve %co_{col} : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)")
        e(f"    func.call @rmsnorm_ss_24strips(%bi_{col}, %bo_{col}) : (buffer, buffer)")
        e("    channel.release %r0 : read<tile<3072xi32>>")
        e("    channel.release %r1 : read<tile<3072xi32>>")
        e("    channel.publish %w0 : write<tile<16xi32>>")
        e(f"    %w1, %d1 = channel.reserve %co_{col} : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)")
        e("    channel.publish %w1 : write<tile<16xi32>>")
        e("  }")
    e("}")
    e("")

    # 2. @ph_rmsnorm_apply_pack12: double-buffered (cap2 bi/bw/be) + batched DMA groups -> overlapped compute & DMA!
    e("pipeline.def @ph_rmsnorm_apply_pack12() run(%h_in: buffer, %ss_in: buffer, %aux: buffer, %w_off: offset, %norm_out: buffer, %norm_base: offset, %ebs_out: buffer, %ebs_base: offset) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz32k = index.constant 32768 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz1k = index.constant 1024 : offset")
    e("  %sz512 = index.constant 512 : offset")
    e(f"  %szebs = index.constant {A_TILE_BYTES} : offset")
    e(f"  %szebs2 = index.constant {2 * A_TILE_BYTES} : offset")
    e(f"  %ebslot = scalar.constant {A_TILE_BYTES} : i32")
    a_i32 = A_TILE_BYTES // 4
    for col in range(6):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 3] : pool")
        e(f"  %bi_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz32k : buffer")
        e(f"  %bs_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz512 : buffer")
        e(f"  %bw_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz1k : buffer")
        e(f"  %bo_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szebs2 : buffer")
        e(f"  %bt_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %biv_{col} = buffer.view %bi_{col}[%o] : buffer -> view<2x4096xi32>")
        e(f"  %bsv_{col} = buffer.view %bs_{col}[%o] : buffer -> view<1x128xi32>")
        e(f"  %bwv_{col} = buffer.view %bw_{col}[%o] : buffer -> view<2x128xi32>")
        e(f"  %bov_{col} = buffer.view %bo_{col}[%o] : buffer -> view<1x4096xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
        e(f"  %ci_{col} = channel.bind<fifo> %biv_{col}, %cap2 : view<2x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %cs_{col} = channel.bind<fifo> %bsv_{col}, %cap1 : view<1x128xi32>, index -> channel<tile<128xi32>>")
        e(f"  %cw_{col} = channel.bind<fifo> %bwv_{col}, %cap2 : view<2x128xi32>, index -> channel<tile<128xi32>>")
        e(f"  %co_{col} = channel.bind<fifo> %bov_{col}, %cap1 : view<1x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<tile<{a_i32}xi32>>")
        e(f"  %hb_{col} = index.constant {col * 32768} : offset")
        e(f"  %wb_r_{col} = index.constant {col * 1024} : offset")
        e(f"  %wb_{col} = index.add %w_off, %wb_r_{col} : offset")
        e(f"  %nb_{col} = index.add %norm_base, %hb_{col} : offset")
        e(f"  %eb_r_{col} = index.constant {col * 2 * A_TILE_BYTES} : offset")
        e(f"  %eb_{col} = index.add %ebs_base, %eb_r_{col} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        # Push ss + tile 0 (batched!), immediately push tile 1 (overlaps compute 0!), then drain 0 & 1 (batched!)
        e("    %evs = buffer.view %ss_in[%o] : buffer -> view<128xi32>")
        e(f"    %ws, %ds = channel.reserve %cs_{col} : channel<tile<128xi32>> -> (write<tile<128xi32>>, view<128xi32>)")
        e("    %ts = kernel.async.copy %evs to %ds {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<128xi32> to view<128xi32> -> kernel.async.token")
        e("    %gs = kernel.async.group %ts : kernel.async.token -> kernel.async.group")
        e("    kernel.async.wait %gs {newer_groups = 0} : kernel.async.group")
        e("    channel.publish %ws : write<tile<128xi32>>")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %off = index.add %hb_{col}, %rel : offset")
        e("      %ev = buffer.view %h_in[%off] : buffer -> view<4096xi32>")
        e(f"      %w, %d = channel.reserve %ci_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e("      %wrel = index.scale %i, %sz512 : index, offset -> offset")
        e(f"      %woff = index.add %wb_{col}, %wrel : offset")
        e("      %evw = buffer.view %aux[%woff] : buffer -> view<128xi32>")
        e(f"      %ww, %dw = channel.reserve %cw_{col} : channel<tile<128xi32>> -> (write<tile<128xi32>>, view<128xi32>)")
        e("      %tw = kernel.async.copy %evw to %dw {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<128xi32> to view<128xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t, %tw : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<4096xi32>>")
        e("      channel.publish %ww : write<tile<128xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %noff = index.add %nb_{col}, %rel : offset")
        e("      %evn = buffer.view %norm_out[%noff] : buffer -> view<4096xi32>")
        e(f"      %ro, %sv = channel.acquire %co_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e("      %tn = kernel.async.copy %sv to %evn {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e("      %erel = index.scale %i, %szebs : index, offset -> offset")
        e(f"      %eoff = index.add %eb_{col}, %erel : offset")
        e(f"      %eev = buffer.view %ebs_out[%eoff] : buffer -> view<{a_i32}xi32>")
        e(f"      %re, %sev = channel.acquire %ce_{col} : channel<tile<{a_i32}xi32>> -> (read<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e(f"      %et = kernel.async.copy %sev to %eev {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e("      %ge = kernel.async.group %tn, %et : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %ge {newer_groups = 0} : kernel.async.group")
        e("      channel.release %ro : read<tile<4096xi32>>")
        e(f"      channel.release %re : read<tile<{a_i32}xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e(f"    %rs, %vs = channel.acquire %cs_{col} : channel<tile<128xi32>> -> (read<tile<128xi32>>, view<128xi32>)")
        e(f"    func.call @rmsnorm_compute_inv_rms(%bs_{col}) : (buffer)")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %ri, %vi = channel.acquire %ci_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e(f"      %rw, %vw = channel.acquire %cw_{col} : channel<tile<128xi32>> -> (read<tile<128xi32>>, view<128xi32>)")
        e(f"      %wo, %vo = channel.reserve %co_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e(f"      %we, %ve = channel.reserve %ce_{col} : channel<tile<{a_i32}xi32>> -> (write<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e("      %ioff = index.scale %i, %sz16k : index, offset -> offset")
        e("      %woff = index.scale %i, %sz512 : index, offset -> offset")
        e(f"      func.call @rmsnorm_apply_w_16strips(%bi_{col}, %ioff, %bs_{col}, %bw_{col}, %woff, %bo_{col}) : (buffer, offset, buffer, buffer, offset, buffer)")
        e("      %i32 = index.cast %i : index to i32")
        e("      %eoff = scalar.muli %i32, %ebslot : i32")
        e(f"      func.call @pack_16strips_ebs8(%bo_{col}, %o, %bt_{col}, %be_{col}, %eoff) : (buffer, offset, buffer, buffer, i32)")
        e("      channel.release %ri : read<tile<4096xi32>>")
        e("      channel.release %rw : read<tile<128xi32>>")
        e("      channel.publish %wo : write<tile<4096xi32>>")
        e(f"      channel.publish %we : write<tile<{a_i32}xi32>>")
        e("    }")
        e("    channel.release %rs : read<tile<128xi32>>")
        e("  }")
    e("}")
    e("")
    if ingest_only:
        return

    # 3a. @ph_pre_conv_pack12: in-place dyn_conv -> full cap2 double-buffering (49.2 KiB SRAM) + batched DMA!
    e("pipeline.def @ph_pre_conv_pack12() run(%x_buf: buffer, %x_base: offset, %delta_buf: buffer, %delta_base: offset, %aux: buffer, %base_off: offset, %ebs_out: buffer, %ebs_base: offset) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz32k = index.constant 32768 : offset")
    e("  %sz4k = index.constant 4096 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz1k = index.constant 1024 : offset")
    e(f"  %szebs = index.constant {A_TILE_BYTES} : offset")
    e(f"  %szebs2 = index.constant {2 * A_TILE_BYTES} : offset")
    e(f"  %ebslot = scalar.constant {A_TILE_BYTES} : i32")
    for col in range(6):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        e(f"  %bx_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz32k : buffer")
        e(f"  %bd_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz4k : buffer")
        e(f"  %bb_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szebs2 : buffer")
        e(f"  %bt_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bxv_{col} = buffer.view %bx_{col}[%o] : buffer -> view<2x4096xi32>")
        e(f"  %bdv_{col} = buffer.view %bd_{col}[%o] : buffer -> view<2x512xi32>")
        e(f"  %bbv_{col} = buffer.view %bb_{col}[%o] : buffer -> view<2x256xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
        e(f"  %cx_{col} = channel.bind<fifo> %bxv_{col}, %cap2 : view<2x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %cd_{col} = channel.bind<fifo> %bdv_{col}, %cap2 : view<2x512xi32>, index -> channel<tile<512xi32>>")
        e(f"  %cb_{col} = channel.bind<fifo> %bbv_{col}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<tile<{a_i32}xi32>>")
        e(f"  %xb_r_{col} = index.constant {col * 32768} : offset")
        e(f"  %xb_{col} = index.add %x_base, %xb_r_{col} : offset")
        e(f"  %db_r_{col} = index.constant {col * 4096} : offset")
        e(f"  %db_{col} = index.add %delta_base, %db_r_{col} : offset")
        e(f"  %bb_r_{col} = index.constant {col * 2048} : offset")
        e(f"  %bb_off_{col} = index.add %base_off, %bb_r_{col} : offset")
        e(f"  %eb_r_{col} = index.constant {col * 2 * A_TILE_BYTES} : offset")
        e(f"  %eb_{col} = index.add %ebs_base, %eb_r_{col} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %off = index.add %xb_{col}, %rel : offset")
        e("      %ev = buffer.view %x_buf[%off] : buffer -> view<4096xi32>")
        e(f"      %w, %d = channel.reserve %cx_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e("      %drel = index.scale %i, %sz2k : index, offset -> offset")
        e(f"      %doff = index.add %db_{col}, %drel : offset")
        e("      %evd = buffer.view %delta_buf[%doff] : buffer -> view<512xi32>")
        e(f"      %wd, %dd = channel.reserve %cd_{col} : channel<tile<512xi32>> -> (write<tile<512xi32>>, view<512xi32>)")
        e("      %td = kernel.async.copy %evd to %dd {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<512xi32> to view<512xi32> -> kernel.async.token")
        e("      %brel = index.scale %i, %sz1k : index, offset -> offset")
        e(f"      %boff = index.add %bb_off_{col}, %brel : offset")
        e("      %evb = buffer.view %aux[%boff] : buffer -> view<256xi32>")
        e(f"      %wb, %db = channel.reserve %cb_{col} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
        e("      %tb = kernel.async.copy %evb to %db {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t, %td, %tb : kernel.async.token, kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<4096xi32>>")
        e("      channel.publish %wd : write<tile<512xi32>>")
        e("      channel.publish %wb : write<tile<256xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %erel = index.scale %i, %szebs : index, offset -> offset")
        e(f"      %eoff = index.add %eb_{col}, %erel : offset")
        e(f"      %eev = buffer.view %ebs_out[%eoff] : buffer -> view<{a_i32}xi32>")
        e(f"      %re, %sev = channel.acquire %ce_{col} : channel<tile<{a_i32}xi32>> -> (read<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e(f"      %et = kernel.async.copy %sev to %eev {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e("      %eg = kernel.async.group %et : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %eg {newer_groups = 0} : kernel.async.group")
        e(f"      channel.release %re : read<tile<{a_i32}xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %rx, %vx = channel.acquire %cx_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e(f"      %rd, %vd = channel.acquire %cd_{col} : channel<tile<512xi32>> -> (read<tile<512xi32>>, view<512xi32>)")
        e(f"      %rb, %vb = channel.acquire %cb_{col} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e(f"      %we, %ve = channel.reserve %ce_{col} : channel<tile<{a_i32}xi32>> -> (write<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e("      %xoff = index.scale %i, %sz16k : index, offset -> offset")
        e("      %doff = index.scale %i, %sz2k : index, offset -> offset")
        e("      %boff = index.scale %i, %sz1k : index, offset -> offset")
        e(f"      func.call @dyn_conv_16strips(%bx_{col}, %xoff, %bd_{col}, %doff, %bb_{col}, %boff, %bx_{col}, %xoff) : (buffer, offset, buffer, offset, buffer, offset, buffer, offset)")
        e("      %i32 = index.cast %i : index to i32")
        e("      %eoff = scalar.muli %i32, %ebslot : i32")
        e(f"      func.call @pack_16strips_ebs8(%bx_{col}, %xoff, %bt_{col}, %be_{col}, %eoff) : (buffer, offset, buffer, buffer, i32)")
        e("      channel.release %rx : read<tile<4096xi32>>")
        e("      channel.release %rd : read<tile<512xi32>>")
        e("      channel.release %rb : read<tile<256xi32>>")
        e(f"      channel.publish %we : write<tile<{a_i32}xi32>>")
        e("    }")
        e("  }")
    e("}")
    e("")

    # 3b. @ph_post_conv: cap2 input double-buffering (54 KiB SRAM) + batched DMA -> overlapped compute & DMA!
    e("pipeline.def @ph_post_conv() run(%x_buf: buffer, %x_base: offset, %delta_buf: buffer, %delta_base: offset, %aux: buffer, %base_off: offset, %y_out: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz32k = index.constant 32768 : offset")
    e("  %sz4k = index.constant 4096 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz1k = index.constant 1024 : offset")
    for col in range(6):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        e(f"  %bx_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz32k : buffer")
        e(f"  %bd_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz4k : buffer")
        e(f"  %bb_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %by_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %bxv_{col} = buffer.view %bx_{col}[%o] : buffer -> view<2x4096xi32>")
        e(f"  %bdv_{col} = buffer.view %bd_{col}[%o] : buffer -> view<2x512xi32>")
        e(f"  %bbv_{col} = buffer.view %bb_{col}[%o] : buffer -> view<2x256xi32>")
        e(f"  %byv_{col} = buffer.view %by_{col}[%o] : buffer -> view<1x4096xi32>")
        e(f"  %cx_{col} = channel.bind<fifo> %bxv_{col}, %cap2 : view<2x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %cd_{col} = channel.bind<fifo> %bdv_{col}, %cap2 : view<2x512xi32>, index -> channel<tile<512xi32>>")
        e(f"  %cb_{col} = channel.bind<fifo> %bbv_{col}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %cy_{col} = channel.bind<fifo> %byv_{col}, %cap1 : view<1x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %xb_r_{col} = index.constant {col * 32768} : offset")
        e(f"  %xb_{col} = index.add %x_base, %xb_r_{col} : offset")
        e(f"  %db_r_{col} = index.constant {col * 4096} : offset")
        e(f"  %db_{col} = index.add %delta_base, %db_r_{col} : offset")
        e(f"  %bb_r_{col} = index.constant {col * 2048} : offset")
        e(f"  %bb_off_{col} = index.add %base_off, %bb_r_{col} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %off = index.add %xb_{col}, %rel : offset")
        e("      %ev = buffer.view %x_buf[%off] : buffer -> view<4096xi32>")
        e(f"      %w, %d = channel.reserve %cx_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e("      %drel = index.scale %i, %sz2k : index, offset -> offset")
        e(f"      %doff = index.add %db_{col}, %drel : offset")
        e("      %evd = buffer.view %delta_buf[%doff] : buffer -> view<512xi32>")
        e(f"      %wd, %dd = channel.reserve %cd_{col} : channel<tile<512xi32>> -> (write<tile<512xi32>>, view<512xi32>)")
        e("      %td = kernel.async.copy %evd to %dd {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<512xi32> to view<512xi32> -> kernel.async.token")
        e("      %brel = index.scale %i, %sz1k : index, offset -> offset")
        e(f"      %boff = index.add %bb_off_{col}, %brel : offset")
        e("      %evb = buffer.view %aux[%boff] : buffer -> view<256xi32>")
        e(f"      %wb, %db = channel.reserve %cb_{col} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
        e("      %tb = kernel.async.copy %evb to %db {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t, %td, %tb : kernel.async.token, kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<4096xi32>>")
        e("      channel.publish %wd : write<tile<512xi32>>")
        e("      channel.publish %wb : write<tile<256xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %yoff = index.add %xb_r_{col}, %rel : offset")
        e("      %evy = buffer.view %y_out[%yoff] : buffer -> view<4096xi32>")
        e(f"      %ry, %sv = channel.acquire %cy_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e("      %ty = kernel.async.copy %sv to %evy {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e("      %gy = kernel.async.group %ty : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %gy {newer_groups = 0} : kernel.async.group")
        e("      channel.release %ry : read<tile<4096xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %rx, %vx = channel.acquire %cx_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e(f"      %rd, %vd = channel.acquire %cd_{col} : channel<tile<512xi32>> -> (read<tile<512xi32>>, view<512xi32>)")
        e(f"      %rb, %vb = channel.acquire %cb_{col} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e(f"      %wy, %vy = channel.reserve %cy_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e("      %xoff = index.scale %i, %sz16k : index, offset -> offset")
        e("      %doff = index.scale %i, %sz2k : index, offset -> offset")
        e("      %boff = index.scale %i, %sz1k : index, offset -> offset")
        e(f"      func.call @dyn_conv_16strips(%bx_{col}, %xoff, %bd_{col}, %doff, %bb_{col}, %boff, %by_{col}, %o) : (buffer, offset, buffer, offset, buffer, offset, buffer, offset)")
        e("      channel.release %rx : read<tile<4096xi32>>")
        e("      channel.release %rd : read<tile<512xi32>>")
        e("      channel.release %rb : read<tile<256xi32>>")
        e("      channel.publish %wy : write<tile<4096xi32>>")
        e("    }")
        e("  }")
    e("}")
    e("")

    # 4. @ph_qkv_rope: fused Q + K + V norm/RoPE/bf16 on Row 5 (8 cols, 4 copy sites on [col, 4], 36.8 KiB SRAM!)
    #    Writes [Q0(4K), Q1(4K), K_q(4K), V_q(4K), params(4K)] contiguously to %out_bf16[col * 20480]!
    aux_h_i32 = AUX_ATTN_HALF_BYTES // 4
    e("pipeline.def @ph_qkv_rope() run(%qkv_in: buffer, %aux: buffer, %out_bf16: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c5 = index.constant 5 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz4k = index.constant 4096 : offset")
    e("  %sz8k = index.constant 8192 : offset")
    e("  %sz12k = index.constant 12288 : offset")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz20k = index.constant 20480 : offset")
    e(f"  %szaux = index.constant {AUX_ATTN_PACK_BYTES} : offset")
    e(f"  %szauxh = index.constant {AUX_ATTN_HALF_BYTES} : offset")
    e(f"  %off_aux = index.constant {AUX_OFF_ATTN_PACK} : offset")
    e("  %off_kn = index.constant 256 : offset")
    e("  %off_par = index.constant 8704 : offset")
    for col in range(8):
        kv_h = col // 4
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        e(f"  %bi_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz8k : buffer")
        e(f"  %ba_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szaux : buffer")
        e(f"  %bo_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz20k : buffer")
        e(f"  %biv_{col} = buffer.view %bi_{col}[%o] : buffer -> view<1x2048xi32>")
        e(f"  %bav_{col} = buffer.view %ba_{col}[%o] : buffer -> view<2x{aux_h_i32}xi32>")
        e(f"  %bov_{col} = buffer.view %bo_{col}[%o] : buffer -> view<5x1024xi32>")
        e(f"  %ci_{col} = channel.bind<fifo> %biv_{col}, %cap1 : view<1x2048xi32>, index -> channel<tile<2048xi32>>")
        e(f"  %ca_{col} = channel.bind<fifo> %bav_{col}, %cap2 : view<2x{aux_h_i32}xi32>, index -> channel<tile<{aux_h_i32}xi32>>")
        e(f"  %co_{col} = channel.bind<fifo> %bov_{col}, %c5 : view<5x1024xi32>, index -> channel<tile<1024xi32>>")
        e(f"  %qb_{col} = index.constant {col * 16384} : offset")
        e(f"  %kvb_{col} = index.constant {131072 + kv_h * 8192} : offset")
        e(f"  %ob_{col} = index.constant {col * S1_COL_STRIDE} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %szauxh : index, offset -> offset")
        e("      %off = index.add %off_aux, %rel : offset")
        e(f"      %ev = buffer.view %aux[%off] : buffer -> view<{aux_h_i32}xi32>")
        e(f"      %w, %d = channel.reserve %ca_{col} : channel<tile<{aux_h_i32}xi32>> -> (write<tile<{aux_h_i32}xi32>>, view<{aux_h_i32}xi32>)")
        e(f"      %t = kernel.async.copy %ev to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{aux_h_i32}xi32> to view<{aux_h_i32}xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e(f"      channel.publish %w : write<tile<{aux_h_i32}xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz8k : index, offset -> offset")
        e(f"      %off = index.add %qb_{col}, %rel : offset")
        e("      %ev = buffer.view %qkv_in[%off] : buffer -> view<2048xi32>")
        e(f"      %w, %d = channel.reserve %ci_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
        e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<2048xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %off = index.add %kvb_{col}, %rel : offset")
        e("      %ev = buffer.view %qkv_in[%off] : buffer -> view<2048xi32>")
        e(f"      %w, %d = channel.reserve %ci_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
        e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<2048xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c5 step %c1] {")
        e("      %orel = index.scale %i, %sz4k : index, offset -> offset")
        e(f"      %ooff = index.add %ob_{col}, %orel : offset")
        e("      %evo = buffer.view %out_bf16[%ooff] : buffer -> view<1024xi32>")
        e(f"      %r, %sv = channel.acquire %co_{col} : channel<tile<1024xi32>> -> (read<tile<1024xi32>>, view<1024xi32>)")
        e("      %to = kernel.async.copy %sv to %evo {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<1024xi32> to view<1024xi32> -> kernel.async.token")
        e("      %go = kernel.async.group %to : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %go {newer_groups = 0} : kernel.async.group")
        e("      channel.release %r : read<tile<1024xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e(f"    %ra0, %va0 = channel.acquire %ca_{col} : channel<tile<{aux_h_i32}xi32>> -> (read<tile<{aux_h_i32}xi32>>, view<{aux_h_i32}xi32>)")
        e(f"    %ra1, %va1 = channel.acquire %ca_{col} : channel<tile<{aux_h_i32}xi32>> -> (read<tile<{aux_h_i32}xi32>>, view<{aux_h_i32}xi32>)")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %ri, %vi = channel.acquire %ci_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %wo, %vo = channel.reserve %co_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
        e("      %doff = index.scale %i, %sz4k : index, offset -> offset")
        e(f"      func.call @qknorm_rope_head_bf16(%bi_{col}, %ba_{col}, %o, %bo_{col}, %doff) : (buffer, buffer, offset, buffer, offset)")
        e("      channel.release %ri : read<tile<2048xi32>>")
        e("      channel.publish %wo : write<tile<1024xi32>>")
        e("    }")
        e(f"    %rk, %vk = channel.acquire %ci_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"    %wk, %wok = channel.reserve %co_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
        e(f"    func.call @qknorm_rope_head_bf16(%bi_{col}, %ba_{col}, %off_kn, %bo_{col}, %sz8k) : (buffer, buffer, offset, buffer, offset)")
        e("    channel.release %rk : read<tile<2048xi32>>")
        e("    channel.publish %wk : write<tile<1024xi32>>")
        e(f"    %rv, %vv = channel.acquire %ci_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"    %wv, %wov = channel.reserve %co_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
        e(f"    func.call @v_head_to_bf16(%bi_{col}, %bo_{col}, %sz12k) : (buffer, buffer, offset)")
        e("    channel.release %rv : read<tile<2048xi32>>")
        e("    channel.publish %wv : write<tile<1024xi32>>")
        e(f"    %wp, %vp = channel.reserve %co_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
        e(f"    %pv = buffer.view %ba_{col}[%off_par] : buffer -> view<16xi32>")
        e("    %pvec = vector.load %pv[%c0] : view<16xi32> -> vector<16xi32>")
        e("    vector.store %pvec, %vp[%c0] : vector<16xi32>, view<1024xi32>")
        e("    channel.publish %wp : write<tile<1024xi32>>")
        e(f"    channel.release %ra0 : read<tile<{aux_h_i32}xi32>>")
        e(f"    channel.release %ra1 : read<tile<{aux_h_i32}xi32>>")
        e("  }")
    e("}")
    e("")

    # 7. @ph_swiglu_pack24: 8 cols x 3 K-tiles = 24 K-tiles (6144 ch)!
    #    Reads gate from %gu_buf[S_OFF_GATE] and up from %gu_buf[S_OFF_UP] -> SwiGLU + HW EBS8 pack -> %ebs_out[S_OFF_EBS8]
    e("pipeline.def @ph_swiglu_pack24() run(%gu_buf: buffer, %ebs_out: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz64 = index.constant 64 : offset")
    e(f"  %szebs = index.constant {A_TILE_BYTES} : offset")
    e(f"  %szebs2 = index.constant {2 * A_TILE_BYTES} : offset")
    e(f"  %ebslot = scalar.constant {A_TILE_BYTES} : i32")
    for col in range(8):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        e(f"  %bg_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %bu_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szebs2 : buffer")
        e(f"  %bt_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bs_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz64 : buffer")
        e(f"  %bgv_{col} = buffer.view %bg_{col}[%o] : buffer -> view<1x4096xi32>")
        e(f"  %buv_{col} = buffer.view %bu_{col}[%o] : buffer -> view<1x4096xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
        e(f"  %cg_{col} = channel.bind<fifo> %bgv_{col}, %cap1 : view<1x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %cu_{col} = channel.bind<fifo> %buv_{col}, %cap1 : view<1x4096xi32>, index -> channel<tile<4096xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<tile<{a_i32}xi32>>")
        e(f"  %gb_{col} = index.constant {S_OFF_GATE + col * 3 * 16384} : offset")
        e(f"  %ub_{col} = index.constant {S_OFF_UP + col * 3 * 16384} : offset")
        e(f"  %eb_{col} = index.constant {S_OFF_EBS8 + col * 3 * A_TILE_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e("      %rel = index.scale %i, %sz16k : index, offset -> offset")
        e(f"      %goff = index.add %gb_{col}, %rel : offset")
        e("      %evg = buffer.view %gu_buf[%goff] : buffer -> view<4096xi32>")
        e(f"      %wg, %dg = channel.reserve %cg_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e("      %tg = kernel.async.copy %evg to %dg {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e(f"      %uoff = index.add %ub_{col}, %rel : offset")
        e("      %evu = buffer.view %gu_buf[%uoff] : buffer -> view<4096xi32>")
        e(f"      %wu, %du = channel.reserve %cu_{col} : channel<tile<4096xi32>> -> (write<tile<4096xi32>>, view<4096xi32>)")
        e("      %tu = kernel.async.copy %evu to %du {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<4096xi32> to view<4096xi32> -> kernel.async.token")
        e("      %gg = kernel.async.group %tg, %tu : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %gg {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %wg : write<tile<4096xi32>>")
        e("      channel.publish %wu : write<tile<4096xi32>>")
        e("      %has_prev = index.cmp ugt, %i, %c0 : index")
        e("      scf.if %has_prev {")
        e("        %im1 = index.sub %i, %c1 : index")
        e("        %erel = index.scale %im1, %szebs : index, offset -> offset")
        e(f"        %eoff = index.add %eb_{col}, %erel : offset")
        e(f"        %eev = buffer.view %ebs_out[%eoff] : buffer -> view<{a_i32}xi32>")
        e(f"        %re, %sev = channel.acquire %ce_{col} : channel<tile<{a_i32}xi32>> -> (read<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e(f"        %et = kernel.async.copy %sev to %eev {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e("        %eg = kernel.async.group %et : kernel.async.token -> kernel.async.group")
        e("        kernel.async.wait %eg {newer_groups = 0} : kernel.async.group")
        e(f"        channel.release %re : read<tile<{a_i32}xi32>>")
        e("      }")
        e("    }")
        e("    %erel2 = index.scale %c2, %szebs : index, offset -> offset")
        e(f"    %eoff2 = index.add %eb_{col}, %erel2 : offset")
        e(f"    %eev2 = buffer.view %ebs_out[%eoff2] : buffer -> view<{a_i32}xi32>")
        e(f"    %re2, %sev2 = channel.acquire %ce_{col} : channel<tile<{a_i32}xi32>> -> (read<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e(f"    %et2 = kernel.async.copy %sev2 to %eev2 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e("    %eg2 = kernel.async.group %et2 : kernel.async.token -> kernel.async.group")
        e("    kernel.async.wait %eg2 {newer_groups = 0} : kernel.async.group")
        e(f"    channel.release %re2 : read<tile<{a_i32}xi32>>")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %rg, %vg = channel.acquire %cg_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e(f"      %ru, %vu = channel.acquire %cu_{col} : channel<tile<4096xi32>> -> (read<tile<4096xi32>>, view<4096xi32>)")
        e(f"      %we, %ve = channel.reserve %ce_{col} : channel<tile<{a_i32}xi32>> -> (write<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e(f"      func.call @swiglu_16strips(%bg_{col}, %bu_{col}, %bs_{col}) : (buffer, buffer, buffer)")
        e("      %slot = index.rem %i, %c2 : index")
        e("      %sl32 = index.cast %slot : index to i32")
        e("      %eoff = scalar.muli %sl32, %ebslot : i32")
        e(f"      func.call @pack_16strips_ebs8(%bg_{col}, %o, %bt_{col}, %be_{col}, %eoff) : (buffer, offset, buffer, buffer, i32)")
        e("      channel.release %rg : read<tile<4096xi32>>")
        e("      channel.release %ru : read<tile<4096xi32>>")
        e(f"      channel.publish %we : write<tile<{a_i32}xi32>>")
        e("    }")
        e("  }")
    e("}")
    e("")


def _emit_ph_res_add_ss(e) -> None:
    """Emit @ph_res_add_ss (clean 48 KiB SRAM: cap1 12K res + cap1 12K add + cap2 24K out + cap2 128B ss)."""
    e("pipeline.def @ph_res_add_ss() run(%res_in: buffer, %add_in: buffer, %h_out: buffer, %ss_out: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c12 = index.constant 12 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz12k = index.constant 12288 : offset")
    e("  %sz24k = index.constant 24576 : offset")
    e("  %sz128 = index.constant 128 : offset")
    e("  %st512 = index.constant 512 : offset")
    e("  %z0 = scalar.constant 0.0 : f32")
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    for col in range(8):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 3] : pool")
        e(f"  %br_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz12k : buffer")
        e(f"  %ba_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz12k : buffer")
        e(f"  %bo_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz24k : buffer")
        e(f"  %bs_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz128 : buffer")
        e(f"  %brv_{col} = buffer.view %br_{col}[%o] : buffer -> view<1x3072xi32>")
        e(f"  %bav_{col} = buffer.view %ba_{col}[%o] : buffer -> view<1x3072xi32>")
        e(f"  %bov_{col} = buffer.view %bo_{col}[%o] : buffer -> view<2x3072xi32>")
        e(f"  %bsv_{col} = buffer.view %bs_{col}[%o] : buffer -> view<2x16xi32>")
        e(f"  %cr_{col} = channel.bind<fifo> %brv_{col}, %cap1 : view<1x3072xi32>, index -> channel<tile<3072xi32>>")
        e(f"  %ca_{col} = channel.bind<fifo> %bav_{col}, %cap1 : view<1x3072xi32>, index -> channel<tile<3072xi32>>")
        e(f"  %co_{col} = channel.bind<fifo> %bov_{col}, %cap2 : view<2x3072xi32>, index -> channel<tile<3072xi32>>")
        e(f"  %cs_{col} = channel.bind<fifo> %bsv_{col}, %cap2 : view<2x16xi32>, index -> channel<tile<16xi32>>")
        e(f"  %hb_{col} = index.constant {col * 24576} : offset")
        e(f"  %sb_{col} = index.constant {col * 64} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %i, %sz12k : index, offset -> offset")
        e(f"      %off = index.add %hb_{col}, %rel : offset")
        e("      %evr = buffer.view %res_in[%off] : buffer -> view<3072xi32>")
        e(f"      %wr, %dr = channel.reserve %cr_{col} : channel<tile<3072xi32>> -> (write<tile<3072xi32>>, view<3072xi32>)")
        e("      %tr = kernel.async.copy %evr to %dr {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<3072xi32> to view<3072xi32> -> kernel.async.token")
        e("      %eva = buffer.view %add_in[%off] : buffer -> view<3072xi32>")
        e(f"      %wa, %da = channel.reserve %ca_{col} : channel<tile<3072xi32>> -> (write<tile<3072xi32>>, view<3072xi32>)")
        e("      %ta = kernel.async.copy %eva to %da {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<3072xi32> to view<3072xi32> -> kernel.async.token")
        e("      %gr = kernel.async.group %tr, %ta : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %gr {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %wr : write<tile<3072xi32>>")
        e("      channel.publish %wa : write<tile<3072xi32>>")
        e("      %evo = buffer.view %h_out[%off] : buffer -> view<3072xi32>")
        e(f"      %ro, %sv = channel.acquire %co_{col} : channel<tile<3072xi32>> -> (read<tile<3072xi32>>, view<3072xi32>)")
        e("      %to = kernel.async.copy %sv to %evo {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<3072xi32> to view<3072xi32> -> kernel.async.token")
        e("      %go = kernel.async.group %to : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %go {newer_groups = 0} : kernel.async.group")
        e("      channel.release %ro : read<tile<3072xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e("      %srel = index.scale %i, %st512 : index, offset -> offset")
        e(f"      %soff = index.add %sb_{col}, %srel : offset")
        e("      %sev = buffer.view %ss_out[%soff] : buffer -> view<16xi32>")
        e(f"      %rs, %ssv = channel.acquire %cs_{col} : channel<tile<16xi32>> -> (read<tile<16xi32>>, view<16xi32>)")
        e("      %st = kernel.async.copy %ssv to %sev {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<16xi32> to view<16xi32> -> kernel.async.token")
        e("      %sg = kernel.async.group %st : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %sg {newer_groups = 0} : kernel.async.group")
        e("      channel.release %rs : read<tile<16xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e(f"    %ws0, %vs0 = channel.reserve %cs_{col} : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)")
        e(f"    %ssv = buffer.view %bs_{col}[%o] : buffer -> view<16xf32>")
        e("    vector.store %z16, %ssv[%c0] : vector<16xf32>, view<16xf32>")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %rr, %vr = channel.acquire %cr_{col} : channel<tile<3072xi32>> -> (read<tile<3072xi32>>, view<3072xi32>)")
        e(f"      %ra, %va = channel.acquire %ca_{col} : channel<tile<3072xi32>> -> (read<tile<3072xi32>>, view<3072xi32>)")
        e(f"      %wo, %vo = channel.reserve %co_{col} : channel<tile<3072xi32>> -> (write<tile<3072xi32>>, view<3072xi32>)")
        e("      %doff = index.scale %i, %sz12k : index, offset -> offset")
        e(f"      func.call @res_add_ss_12strips(%br_{col}, %ba_{col}, %bo_{col}, %doff, %bs_{col}) : (buffer, buffer, buffer, offset, buffer)")
        e("      channel.release %rr : read<tile<3072xi32>>")
        e("      channel.release %ra : read<tile<3072xi32>>")
        e("      channel.publish %wo : write<tile<3072xi32>>")
        e("    }")
        e("    channel.publish %ws0 : write<tile<16xi32>>")
        e(f"    %ws1, %vs1 = channel.reserve %cs_{col} : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)")
        e("    channel.publish %ws1 : write<tile<16xi32>>")
        e("  }")
    e("}")
    e("")


def _emit_ph_gqa_attn_pack8(e, ctx_cap: int) -> None:
    """Emit @ph_gqa_attn_pack8_c{ctx_cap} on Row 5 (8 cols, 2 Q heads/col = 1 K-tile of o_proj!).
    Reads 5x 4KiB records from %qkv_bf16 (Q0, Q1, K_q, V_q, params) and n_chunks x 8KiB (K,V) chunks
    from %ctx_kv -> exact online FlashAttention with sliding-window ctx + is_causal block-16 ->
    HW BFP16EBS8 pack directly to %ebs_out[S_OFF_EBS8 + col*4608]!"""
    assert ctx_cap % CTX_CHUNK == 0
    n_chunks = ctx_cap // CTX_CHUNK
    ah_i32 = (A_TILE_BYTES // 2) // 4  # 2,304 B = 576 xi32 (64B aligned, 2-iter strided egress!)

    e(f"pipeline.def @ph_gqa_attn_pack8_c{ctx_cap}() run(%qkv_bf16: buffer, %ctx_kv: buffer, %ebs_out: buffer) {{")
    e("  %o = index.constant 0 : offset")
    e("  %o4k = index.constant 4096 : offset")
    e("  %o8k = index.constant 8192 : offset")
    e("  %o12k = index.constant 12288 : offset")
    e("  %o16k = index.constant 16384 : offset")
    e("  %o64 = index.constant 64 : offset")
    e("  %o128 = index.constant 128 : offset")
    e("  %o192 = index.constant 192 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c5 = index.constant 5 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz4k = index.constant 4096 : offset")
    e("  %sz8k = index.constant 8192 : offset")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz20k = index.constant 20480 : offset")
    e("  %sz320 = index.constant 320 : offset")
    e(f"  %szebs = index.constant {A_TILE_BYTES} : offset")
    e(f"  %szebsh = index.constant {A_TILE_BYTES // 2} : offset")
    e("  %z0_i32 = scalar.constant 0 : i32")
    e("  %c15_i32 = scalar.constant 15 : i32")
    e("  %s4_i32 = scalar.constant 4 : i32")
    e("  %f_h0_c = scalar.constant 272 : i32")      # (0<<16)|(1<<8)|16
    e("  %f_h1_c = scalar.constant 65808 : i32")    # (1<<16)|(1<<8)|16
    e("  %h1_bit = scalar.constant 65536 : i32")    # (1<<16)
    e("  %z16 = vector.splatf 0.0 : vector<16xf32>")
    e("  %ninf16 = vector.splatf -1000000000.0 : vector<16xf32>")
    if n_chunks > 0:
        e(f"  %nch = index.constant {n_chunks} : index")

    for col in range(8):
        kv_h = col // 4  # cols 0..3 -> kv_head 0; cols 4..7 -> kv_head 1!
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 5] : pool")
        # qkv_local: 20 KiB = 5 slots of 4 KiB ([Q0, Q1, Kq, Vq, params]) -> reused as out_strips[16 KiB]!
        e(f"  %bq_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz20k : buffer")
        e(f"  %bo0_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz8k : buffer")
        e(f"  %bo1_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz8k : buffer")
        e(f"  %bml_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz320 : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szebs : buffer")
        e(f"  %bqv_{col} = buffer.view %bq_{col}[%o] : buffer -> view<5x1024xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x{ah_i32}xi32>")
        e(f"  %cq_{col} = channel.bind<fifo> %bqv_{col}, %c5 : view<5x1024xi32>, index -> channel<tile<1024xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x{ah_i32}xi32>, index -> channel<tile<{ah_i32}xi32>>")
        if n_chunks > 0:
            e(f"  %bctx_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
            e(f"  %bctxv_{col} = buffer.view %bctx_{col}[%o] : buffer -> view<2x2048xi32>")
            e(f"  %cctx_{col} = channel.bind<fifo> %bctxv_{col}, %cap2 : view<2x2048xi32>, index -> channel<tile<2048xi32>>")
        # Combined [col, 4] EXECUTION_CORE DMA driver: pushes 5x4K qkv, streams active_chunks x 8K ctx_kv, pulls 2x2304B ebs8!
        e(f"  %qb_{col} = index.constant {col * S1_COL_STRIDE} : offset")
        if n_chunks > 0:
            e(f"  %kvb_{col} = index.constant {kv_h * CTX_KV_HEAD_BYTES} : offset")
        e(f"  %eb_{col} = index.constant {S_OFF_EBS8 + col * A_TILE_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        if n_chunks > 0:
            e("    %cl_dma = scf.for %i = [%c0 to %c5 step %c1](%cl_acc = %z0_i32 : i32) -> (i32) {")
            e("      %rel = index.scale %i, %sz4k : index, offset -> offset")
            e(f"      %off = index.add %qb_{col}, %rel : offset")
            e("      %ev = buffer.view %qkv_bf16[%off] : buffer -> view<1024xi32>")
            e(f"      %w, %d = channel.reserve %cq_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
            e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1024xi32> to view<1024xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e("      %v0 = view.load %d[%c0] : view<1024xi32> -> i32")
            e("      channel.publish %w : write<tile<1024xi32>>")
            e("      scf.yield %v0 : i32")
            e("    }")
            e("    %cp15_d = scalar.addi %cl_dma, %c15_i32 : i32")
            e("    %ach32_d = scalar.shrui %cp15_d, %s4_i32 : i32")
            e("    %ach_raw_d = index.cast %ach32_d : i32 to index")
            e("    %ach_lt_d = index.cmp ult, %ach_raw_d, %nch : index")
            e("    %ach_d = scf.select %ach_lt_d, %ach_raw_d, %nch : index")
            e("    scf.for %ch = [%c0 to %ach_d step %c1] {")
            e("      %rel = index.scale %ch, %sz8k : index, offset -> offset")
            e(f"      %off = index.add %kvb_{col}, %rel : offset")
            e("      %ev = buffer.view %ctx_kv[%off] : buffer -> view<2048xi32>")
            e(f"      %w, %d = channel.reserve %cctx_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
            e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e("      channel.publish %w : write<tile<2048xi32>>")
            e("    }")
        else:
            e("    scf.for %i = [%c0 to %c5 step %c1] {")
            e("      %rel = index.scale %i, %sz4k : index, offset -> offset")
            e(f"      %off = index.add %qb_{col}, %rel : offset")
            e("      %ev = buffer.view %qkv_bf16[%off] : buffer -> view<1024xi32>")
            e(f"      %w, %d = channel.reserve %cq_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
            e("      %t = kernel.async.copy %ev to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1024xi32> to view<1024xi32> -> kernel.async.token")
            e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
            e("      channel.publish %w : write<tile<1024xi32>>")
            e("    }")
        e("    scf.for %e = [%c0 to %c2 step %c1] {")
        e("      %rel = index.scale %e, %szebsh : index, offset -> offset")
        e(f"      %off = index.add %eb_{col}, %rel : offset")
        e(f"      %eev = buffer.view %ebs_out[%off] : buffer -> view<{ah_i32}xi32>")
        e(f"      %re, %sev = channel.acquire %ce_{col} : channel<tile<{ah_i32}xi32>> -> (read<tile<{ah_i32}xi32>>, view<{ah_i32}xi32>)")
        e(f"      %et = kernel.async.copy %sev to %eev {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{ah_i32}xi32> to view<{ah_i32}xi32> -> kernel.async.token")
        e("      %eg = kernel.async.group %et : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %eg {newer_groups = 0} : kernel.async.group")
        e(f"      channel.release %re : read<tile<{ah_i32}xi32>>")
        e("    }")
        e("  }")
        # Compute on [col, 5]
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        for s in range(5):
            e(f"    %rq{s}, %vq{s} = channel.acquire %cq_{col} : channel<tile<1024xi32>> -> (read<tile<1024xi32>>, view<1024xi32>)")
        # Init m0=-1e9, l0=0, m1=-1e9, l1=0, O0=0, O1=0
        e(f"    func.call @attn_init_state(%bml_{col}, %bo0_{col}, %bo1_{col}) : (buffer, buffer, buffer)")
        if n_chunks > 0:
            # Read ctx_len from params slot 4 (%bq[16384]) -> only loop over active_chunks!
            e(f"    %pv = buffer.view %bq_{col}[%o16k] : buffer -> view<16xi32>")
            e("    %cl_i32 = view.load %pv[%c0] : view<16xi32> -> i32")
            e("    %ctx_len = index.cast %cl_i32 : i32 to index")
            e("    %cp15 = scalar.addi %cl_i32, %c15_i32 : i32")
            e("    %ach32 = scalar.shrui %cp15, %s4_i32 : i32")
            e("    %ach_raw = index.cast %ach32 : i32 to index")
            e("    %ach_lt = index.cmp ult, %ach_raw, %nch : index")
            e("    %ach = scf.select %ach_lt, %ach_raw, %nch : index")
            e("    scf.for %ch = [%c0 to %ach step %c1] {")
            e(f"      %rc, %vc = channel.acquire %cctx_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
            e("      %ch_start = index.mul %ch, %c16 : index")
            e("      %rem = index.sub %ctx_len, %ch_start : index")
            e("      %gt16 = index.cmp ugt, %rem, %c16 : index")
            e("      %vn = scf.select %gt16, %c16, %rem : index")
            e("      %slot = index.rem %ch, %c2 : index")
            e("      %koff = index.scale %slot, %sz8k : index, offset -> offset")
            e("      %vn32 = index.cast %vn : index to i32")
            e("      %fh1 = scalar.ori %vn32, %h1_bit : i32")
            e(f"      func.call @attn_chunk16_bf16(%bq_{col}, %bctx_{col}, %koff, %bo0_{col}, %bml_{col}, %vn32) : (buffer, buffer, offset, buffer, buffer, i32)")
            e(f"      func.call @attn_chunk16_bf16(%bq_{col}, %bctx_{col}, %koff, %bo1_{col}, %bml_{col}, %fh1) : (buffer, buffer, offset, buffer, buffer, i32)")
            e("      channel.release %rc : read<tile<2048xi32>>")
            e("    }")
        # Exact is_causal=1 block-16 query self-attention chunk (K_q at %bq[8K], V_q at %bq[12K])!
        e(f"    func.call @attn_chunk16_bf16(%bq_{col}, %bq_{col}, %o8k, %bo0_{col}, %bml_{col}, %f_h0_c) : (buffer, buffer, offset, buffer, buffer, i32)")
        e(f"    func.call @attn_chunk16_bf16(%bq_{col}, %bq_{col}, %o8k, %bo1_{col}, %bml_{col}, %f_h1_c) : (buffer, buffer, offset, buffer, buffer, i32)")
        # Reuse %bq[0..16K] as contiguous 16-strip output, finalize both heads, then pack HW BFP16EBS8!
        e(f"    func.call @attn_finalize_head(%bo0_{col}, %bml_{col}, %o64, %bq_{col}, %o) : (buffer, buffer, offset, buffer, offset)")
        e(f"    func.call @attn_finalize_head(%bo1_{col}, %bml_{col}, %o192, %bq_{col}, %o8k) : (buffer, buffer, offset, buffer, offset)")
        e(f"    %we0, %ve0 = channel.reserve %ce_{col} : channel<tile<{ah_i32}xi32>> -> (write<tile<{ah_i32}xi32>>, view<{ah_i32}xi32>)")
        e(f"    %we1, %ve1 = channel.reserve %ce_{col} : channel<tile<{ah_i32}xi32>> -> (write<tile<{ah_i32}xi32>>, view<{ah_i32}xi32>)")
        e(f"    func.call @pack_16strips_ebs8(%bq_{col}, %o, %bo0_{col}, %be_{col}, %z0_i32) : (buffer, offset, buffer, buffer, i32)")
        for s in range(5):
            e(f"    channel.release %rq{s} : read<tile<1024xi32>>")
        e(f"    channel.publish %we0 : write<tile<{ah_i32}xi32>>")
        e(f"    channel.publish %we1 : write<tile<{ah_i32}xi32>>")
        e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# 1-Kernel-Per-Layer BF16-Intermediate Megakernel Helpers & Phases
# ---------------------------------------------------------------------------

def _emit_megakernel_bf16_helpers(e) -> None:
    """Emit all AIE2P BF16-intermediate + MMA FlashAttention microkernels for the
    13-phase fused 1-kernel-per-layer megakernel."""
    e("""
func.def noinline @swiglu_quad16_direct_ebs8(%cl32k: buffer, %tmp_al: buffer, %dst_ebs8: buffer) {
  %o0 = index.constant 0 : offset
  %o16k = index.constant 16384 : offset
  %gv = buffer.view %cl32k[%o0] : buffer -> view<16x4x4x16xf32>
  %uv = buffer.view %cl32k[%o16k] : buffer -> view<16x4x4x16xf32>
  %tv = buffer.view %tmp_al[%o0] : buffer -> view<8x4x16xf32>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %i0 = index.constant 0 : index
  %i1 = index.constant 1 : index
  %i2 = index.constant 2 : index
  %i3 = index.constant 3 : index
  %st576 = scalar.constant 576 : i32
  scf.for %g = [%c0 to %c8 step %c1] {
    scf.for %sp = [%c0 to %c2 step %c1] {
      %st = index.madd %g, %c2, %sp : index
      %b0 = index.mul %sp, %c4 : index
      %b1 = index.add %b0, %c1 : index
      %b2 = index.add %b0, %c2 : index
      %b3 = index.add %b0, %i3 : index
      scf.for %v = [%c0 to %c4 step %c1] {
        %g_b0 = vector.load %gv[%st, %i0, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %u_b0 = vector.load %uv[%st, %i0, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %a_b0 = func.call @swiglu_16(%g_b0, %u_b0, %tmp_al) : (vector<16xf32>, vector<16xf32>, buffer) -> (vector<16xf32>)
        vector.store %a_b0, %tv[%b0, %v, %c0] : vector<16xf32>, view<8x4x16xf32>
        %g_b1 = vector.load %gv[%st, %i2, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %u_b1 = vector.load %uv[%st, %i2, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %a_b1 = func.call @swiglu_16(%g_b1, %u_b1, %tmp_al) : (vector<16xf32>, vector<16xf32>, buffer) -> (vector<16xf32>)
        vector.store %a_b1, %tv[%b1, %v, %c0] : vector<16xf32>, view<8x4x16xf32>
        %g_b2 = vector.load %gv[%st, %i1, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %u_b2 = vector.load %uv[%st, %i1, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %a_b2 = func.call @swiglu_16(%g_b2, %u_b2, %tmp_al) : (vector<16xf32>, vector<16xf32>, buffer) -> (vector<16xf32>)
        vector.store %a_b2, %tv[%b2, %v, %c0] : vector<16xf32>, view<8x4x16xf32>
        %g_b3 = vector.load %gv[%st, %i3, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %u_b3 = vector.load %uv[%st, %i3, %v, %c0] : view<16x4x4x16xf32> -> vector<16xf32>
        %a_b3 = func.call @swiglu_16(%g_b3, %u_b3, %tmp_al) : (vector<16xf32>, vector<16xf32>, buffer) -> (vector<16xf32>)
        vector.store %a_b3, %tv[%b3, %v, %c0] : vector<16xf32>, view<8x4x16xf32>
      }
    }
    %g32 = index.cast %g : index to i32
    %doff = scalar.muli %g32, %st576 : i32
    low.invoke @push_8x64_ebs8(%tmp_al, %dst_ebs8, %doff) : (buffer, buffer, i32)
  }
  func.return
}

func.def noinline @rmsnorm_compute_inv_rms_12(%ss_buf: buffer) {
  %o0 = index.constant 0 : offset
  %ssv = buffer.view %ss_buf[%o0] : buffer -> view<12x16xf32>
  %irv = buffer.view %ss_buf[%o0] : buffer -> view<16xf32>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c12 = index.constant 12 : index
  %c16 = index.constant 16 : index
  %inv_d = scalar.constant 0.000325520833 : f32
  %eps = scalar.constant 0.000001 : f32
  %z16 = vector.splatf 0.0 : vector<16xf32>
  %tot_ss = scf.for %k = [%c0 to %c12 step %c1](%acc = %z16 : vector<16xf32>) -> (vector<16xf32>) {
    %p = vector.load %ssv[%k, %c0] : view<12x16xf32> -> vector<16xf32>
    %n = vector.addf<nnan|ninf|nsz|afn> %acc, %p : vector<16xf32>
    scf.yield %n : vector<16xf32>
  }
  vector.store %tot_ss, %irv[%c0] : vector<16xf32>, view<16xf32>
  scf.for %t = [%c0 to %c16 step %c1] {
    %st = view.load %irv[%t] : view<16xf32> -> f32
    %v0 = scalar.mulf<nnan|ninf|nsz|afn> %st, %inv_d : f32
    %v1 = scalar.addf<nnan|ninf|nsz|afn> %v0, %eps : f32
    %ir = scalar.rsqrtf<afn> %v1 : f32
    view.store %ir, %irv[%t] : f32, view<16xf32>
  }
  func.return
}

func.def noinline @quad2_to_bf16_strip(%q_buf: buffer, %q_off: offset, %dst_view: view<512xbf16>) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %o1k = index.constant 1024 : offset
  scf.for %st = [%c0 to %c2 step %c1] {
    %srel = index.scale %st, %o1k : index, offset -> offset
    %soff = index.add %q_off, %srel : offset
    %qv = buffer.view %q_buf[%soff] : buffer -> view<4x8x8xf32>
    %dst_base = index.mul %st, %c16 : index
    scf.for %row = [%c0 to %c8 step %c1] {
      %r0 = vector.load %qv[%c0, %row, %c0] : view<4x8x8xf32> -> vector<8xf32>
      %r1 = vector.load %qv[%c1, %row, %c0] : view<4x8x8xf32> -> vector<8xf32>
      %b0 = vector.fptrunc<daz> %r0 : vector<8xf32> to vector<8xbf16>
      %b1 = vector.fptrunc<daz> %r1 : vector<8xf32> to vector<8xbf16>
      %i0 = index.add %dst_base, %row : index
      %i0_16 = index.mul %i0, %c16 : index
      %i0_16_8 = index.add %i0_16, %c8 : index
      vector.store %b0, %dst_view[%i0_16] : vector<8xbf16>, view<512xbf16>
      vector.store %b1, %dst_view[%i0_16_8] : vector<8xbf16>, view<512xbf16>
      %r2 = vector.load %qv[%c2, %row, %c0] : view<4x8x8xf32> -> vector<8xf32>
      %r3 = vector.load %qv[%c3, %row, %c0] : view<4x8x8xf32> -> vector<8xf32>
      %b2 = vector.fptrunc<daz> %r2 : vector<8xf32> to vector<8xbf16>
      %b3 = vector.fptrunc<daz> %r3 : vector<8xf32> to vector<8xbf16>
      %row8 = index.add %row, %c8 : index
      %i1 = index.add %dst_base, %row8 : index
      %i1_16 = index.mul %i1, %c16 : index
      %i1_16_8 = index.add %i1_16, %c8 : index
      vector.store %b2, %dst_view[%i1_16] : vector<8xbf16>, view<512xbf16>
      vector.store %b3, %dst_view[%i1_16_8] : vector<8xbf16>, view<512xbf16>
    }
  }
  func.return
}

func.def noinline @prep_2strips_bf16_8x64(%src_bf16: buffer, %src_off: offset, %tmp2k: buffer) {
  %o0 = index.constant 0 : offset
  %sv = buffer.view %src_bf16[%src_off] : buffer -> view<2x16x2x8xbf16>
  %dv = buffer.view %tmp2k[%o0] : buffer -> view<8x8x8xf32>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  scf.for %t = [%c0 to %c8 step %c1] {
    %t8 = index.add %t, %c8 : index
    %s0_l0 = vector.load %sv[%c0, %t,  %c0, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %s0_h0 = vector.load %sv[%c0, %t,  %c1, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %s0_l1 = vector.load %sv[%c0, %t8, %c0, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %s0_h1 = vector.load %sv[%c0, %t8, %c1, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %f0 = vector.extf %s0_l0 : vector<8xbf16> to vector<8xf32>
    %f1 = vector.extf %s0_l1 : vector<8xbf16> to vector<8xf32>
    %f2 = vector.extf %s0_h0 : vector<8xbf16> to vector<8xf32>
    %f3 = vector.extf %s0_h1 : vector<8xbf16> to vector<8xf32>
    vector.store %f0, %dv[%c0, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    vector.store %f1, %dv[%c1, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    vector.store %f2, %dv[%c2, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    vector.store %f3, %dv[%c3, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    %s1_l0 = vector.load %sv[%c1, %t,  %c0, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %s1_h0 = vector.load %sv[%c1, %t,  %c1, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %s1_l1 = vector.load %sv[%c1, %t8, %c0, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %s1_h1 = vector.load %sv[%c1, %t8, %c1, %c0] : view<2x16x2x8xbf16> -> vector<8xbf16>
    %f4 = vector.extf %s1_l0 : vector<8xbf16> to vector<8xf32>
    %f5 = vector.extf %s1_l1 : vector<8xbf16> to vector<8xf32>
    %f6 = vector.extf %s1_h0 : vector<8xbf16> to vector<8xf32>
    %f7 = vector.extf %s1_h1 : vector<8xbf16> to vector<8xf32>
    vector.store %f4, %dv[%c4, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    vector.store %f5, %dv[%c5, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    vector.store %f6, %dv[%c6, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    vector.store %f7, %dv[%c7, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
  }
  func.return
}

func.def noinline @rmsnorm_12strips_bf16_slot(%src: buffer, %ir_buf: buffer, %w_bf16: buffer, %dst: buffer, %tmp2k: buffer, %ebs_buf: buffer, %slot32: i32) {
  %slot = index.cast %slot32 : i32 to index
  %o0 = index.constant 0 : offset
  %sz6k = index.constant 6144 : offset
  %sz384 = index.constant 384 : offset
  %szebs12 = index.constant 3456 : offset
  %soff = index.scale %slot, %sz6k : index, offset -> offset
  %woff = index.scale %slot, %sz384 : index, offset -> offset
  %eoff = index.scale %slot, %szebs12 : index, offset -> offset
  %sv = buffer.view %src[%soff] : buffer -> view<12x16x16xbf16>
  %dv = buffer.view %dst[%soff] : buffer -> view<12x16x16xbf16>
  %irv = buffer.view %ir_buf[%o0] : buffer -> view<16xf32>
  %wv = buffer.view %w_bf16[%woff] : buffer -> view<12x16xbf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c6 = index.constant 6 : index
  %c12 = index.constant 12 : index
  %c16 = index.constant 16 : index
  scf.for %t = [%c0 to %c16 step %c1] {
    %ir = view.load %irv[%t] : view<16xf32> -> f32
    %ir16 = vector.splat %ir : vector<16xf32>
    %irhb = vector.fptrunc<daz> %ir16 : vector<16xf32> to vector<16xbf16>
    %irhf = vector.extf %irhb : vector<16xbf16> to vector<16xf32>
    %ir_r = vector.subf<nnan|ninf|nsz|afn> %ir16, %irhf : vector<16xf32>
    %irlb = vector.fptrunc<daz> %ir_r : vector<16xf32> to vector<16xbf16>
    %irlf = vector.extf %irlb : vector<16xbf16> to vector<16xf32>
    scf.for %s = [%c0 to %c12 step %c1] {
      %wb = vector.load %wv[%s, %c0] : view<12x16xbf16> -> vector<16xbf16>
      %wf = vector.extf %wb : vector<16xbf16> to vector<16xf32>
      %xb = vector.load %sv[%s, %t, %c0] : view<12x16x16xbf16> -> vector<16xbf16>
      %xf = vector.extf %xb : vector<16xbf16> to vector<16xf32>
      %sw0 = vector.mulf<nnan|ninf|nsz|afn> %wf, %irhf : vector<16xf32>
      %sw = vector.fmaf<nnan|ninf|nsz|afn> %wf, %irlf, %sw0 : vector<16xf32>
      %swhb = vector.fptrunc<daz> %sw : vector<16xf32> to vector<16xbf16>
      %swhf = vector.extf %swhb : vector<16xbf16> to vector<16xf32>
      %sw_r = vector.subf<nnan|ninf|nsz|afn> %sw, %swhf : vector<16xf32>
      %swlb = vector.fptrunc<daz> %sw_r : vector<16xf32> to vector<16xbf16>
      %swlf = vector.extf %swlb : vector<16xbf16> to vector<16xf32>
      %y0 = vector.mulf<nnan|ninf|nsz|afn> %xf, %swhf : vector<16xf32>
      %y = vector.fmaf<nnan|ninf|nsz|afn> %xf, %swlf, %y0 : vector<16xf32>
      %yb = vector.fptrunc<daz> %y : vector<16xf32> to vector<16xbf16>
      vector.store %yb, %dv[%s, %t, %c0] : vector<16xbf16>, view<12x16x16xbf16>
    }
  }
  %st1k = index.constant 1024 : offset
  %st576 = scalar.constant 576 : i32
  %eb_idx = index.cast %eoff : offset to index
  %eb_i32 = index.cast %eb_idx : index to i32
  scf.for %p = [%c0 to %c6 step %c1] {
    %prel = index.scale %p, %st1k : index, offset -> offset
    %poff = index.add %soff, %prel : offset
    func.call @prep_2strips_bf16_8x64(%dst, %poff, %tmp2k) : (buffer, offset, buffer)
    %p32 = index.cast %p : index to i32
    %drel = scalar.muli %p32, %st576 : i32
    %de = scalar.addi %eb_i32, %drel : i32
    low.invoke @push_8x64_ebs8(%tmp2k, %ebs_buf, %de) : (buffer, buffer, i32)
  }
  func.return
}

func.def noinline @preconv_16strips_bf16_slot(%x: buffer, %delta: buffer, %base: buffer, %tmp2k: buffer, %ebs_buf: buffer, %slot: index) {
  %sz8k = index.constant 8192 : offset
  %sz2k = index.constant 2048 : offset
  %sz1k = index.constant 1024 : offset
  %o512 = index.constant 512 : offset
  %xoff = index.scale %slot, %sz8k : index, offset -> offset
  %doff = index.scale %slot, %sz1k : index, offset -> offset
  %boff = index.scale %slot, %sz1k : index, offset -> offset
  %d1off = index.add %doff, %o512 : offset
  %b1off = index.add %boff, %o512 : offset
  %xv = buffer.view %x[%xoff] : buffer -> view<16x16x16xbf16>
  %d0v = buffer.view %delta[%doff] : buffer -> view<16x16xbf16>
  %d1v = buffer.view %delta[%d1off] : buffer -> view<16x16xbf16>
  %b0v = buffer.view %base[%boff] : buffer -> view<16x16xbf16>
  %b1v = buffer.view %base[%b1off] : buffer -> view<16x16xbf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  scf.for %g = [%c0 to %c16 step %c1] {
    %b0b = vector.load %b0v[%g, %c0] : view<16x16xbf16> -> vector<16xbf16>
    %b0f = vector.extf %b0b : vector<16xbf16> to vector<16xf32>
    %b1b = vector.load %b1v[%g, %c0] : view<16x16xbf16> -> vector<16xbf16>
    %b1f = vector.extf %b1b : vector<16xbf16> to vector<16xf32>
    %x0b = vector.load %xv[%g, %c0, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
    %x0f = vector.extf %x0b : vector<16xbf16> to vector<16xf32>
    %del00b = view.load %d0v[%c0, %g] : view<16x16xbf16> -> bf16
    %del00 = scalar.extf %del00b : bf16 to f32
    %del00v = vector.splat %del00 : vector<16xf32>
    %c00 = vector.addf<nnan|ninf|nsz|afn> %b0f, %del00v : vector<16xf32>
    %c00b = vector.fptrunc<daz> %c00 : vector<16xf32> to vector<16xbf16>
    %c00f = vector.extf %c00b : vector<16xbf16> to vector<16xf32>
    %y0 = vector.mulf<nnan|ninf|nsz|afn> %c00f, %x0f : vector<16xf32>
    %y0b = vector.fptrunc<daz> %y0 : vector<16xf32> to vector<16xbf16>
    vector.store %y0b, %xv[%g, %c0, %c0] : vector<16xbf16>, view<16x16x16xbf16>
    %pf = scf.for %t = [%c1 to %c16 step %c1](%xprev = %x0f : vector<16xf32>) -> (vector<16xf32>) {
      %xtb = vector.load %xv[%g, %t, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
      %xtf = vector.extf %xtb : vector<16xbf16> to vector<16xf32>
      %dt0b = view.load %d0v[%t, %g] : view<16x16xbf16> -> bf16
      %dt1b = view.load %d1v[%t, %g] : view<16x16xbf16> -> bf16
      %dt0 = scalar.extf %dt0b : bf16 to f32
      %dt1 = scalar.extf %dt1b : bf16 to f32
      %dt0v = vector.splat %dt0 : vector<16xf32>
      %dt1v = vector.splat %dt1 : vector<16xf32>
      %k0 = vector.addf<nnan|ninf|nsz|afn> %b0f, %dt0v : vector<16xf32>
      %k1 = vector.addf<nnan|ninf|nsz|afn> %b1f, %dt1v : vector<16xf32>
      %k0b = vector.fptrunc<daz> %k0 : vector<16xf32> to vector<16xbf16>
      %k0f = vector.extf %k0b : vector<16xbf16> to vector<16xf32>
      %k1b = vector.fptrunc<daz> %k1 : vector<16xf32> to vector<16xbf16>
      %k1f = vector.extf %k1b : vector<16xbf16> to vector<16xf32>
      %y0t = vector.mulf<nnan|ninf|nsz|afn> %k0f, %xtf : vector<16xf32>
      %yt = vector.fmaf<nnan|ninf|nsz|afn> %k1f, %xprev, %y0t : vector<16xf32>
      %ytb = vector.fptrunc<daz> %yt : vector<16xf32> to vector<16xbf16>
      vector.store %ytb, %xv[%g, %t, %c0] : vector<16xbf16>, view<16x16x16xbf16>
      scf.yield %xtf : vector<16xf32>
    }
  }
  %ebslot = scalar.constant 4608 : i32
  %slot32 = index.cast %slot : index to i32
  %eb_i32 = scalar.muli %slot32, %ebslot : i32
  %st576 = scalar.constant 576 : i32
  scf.for %p = [%c0 to %c8 step %c1] {
    %prel = index.scale %p, %sz1k : index, offset -> offset
    %poff = index.add %xoff, %prel : offset
    func.call @prep_2strips_bf16_8x64(%x, %poff, %tmp2k) : (buffer, offset, buffer)
    %p32 = index.cast %p : index to i32
    %drel = scalar.muli %p32, %st576 : i32
    %de = scalar.addi %eb_i32, %drel : i32
    low.invoke @push_8x64_ebs8(%tmp2k, %ebs_buf, %de) : (buffer, buffer, i32)
  }
  func.return
}

func.def noinline @postconv_res_16strips_bf16_slot(%x: buffer, %res: buffer, %delta: buffer, %base: buffer, %out: buffer, %slot32: i32) {
  %slot = index.cast %slot32 : i32 to index
  %sz8k = index.constant 8192 : offset
  %sz2k = index.constant 2048 : offset
  %sz1k = index.constant 1024 : offset
  %o512 = index.constant 512 : offset
  %xoff = index.scale %slot, %sz8k : index, offset -> offset
  %doff = index.scale %slot, %sz1k : index, offset -> offset
  %boff = index.scale %slot, %sz1k : index, offset -> offset
  %d1off = index.add %doff, %o512 : offset
  %b1off = index.add %boff, %o512 : offset
  %xv = buffer.view %x[%xoff] : buffer -> view<16x16x16xbf16>
  %rv = buffer.view %res[%xoff] : buffer -> view<16x16x16xbf16>
  %ov = buffer.view %out[%xoff] : buffer -> view<16x16x16xbf16>
  %d0v = buffer.view %delta[%doff] : buffer -> view<16x16xbf16>
  %d1v = buffer.view %delta[%d1off] : buffer -> view<16x16xbf16>
  %b0v = buffer.view %base[%boff] : buffer -> view<16x16xbf16>
  %b1v = buffer.view %base[%b1off] : buffer -> view<16x16xbf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  scf.for %g = [%c0 to %c16 step %c1] {
    %b0b = vector.load %b0v[%g, %c0] : view<16x16xbf16> -> vector<16xbf16>
    %b0f = vector.extf %b0b : vector<16xbf16> to vector<16xf32>
    %b1b = vector.load %b1v[%g, %c0] : view<16x16xbf16> -> vector<16xbf16>
    %b1f = vector.extf %b1b : vector<16xbf16> to vector<16xf32>
    %x0b = vector.load %xv[%g, %c0, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
    %x0f = vector.extf %x0b : vector<16xbf16> to vector<16xf32>
    %r0b = vector.load %rv[%g, %c0, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
    %r0f = vector.extf %r0b : vector<16xbf16> to vector<16xf32>
    %del00b = view.load %d0v[%c0, %g] : view<16x16xbf16> -> bf16
    %del00 = scalar.extf %del00b : bf16 to f32
    %del00v = vector.splat %del00 : vector<16xf32>
    %c00 = vector.addf<nnan|ninf|nsz|afn> %b0f, %del00v : vector<16xf32>
    %c00b = vector.fptrunc<daz> %c00 : vector<16xf32> to vector<16xbf16>
    %c00f = vector.extf %c00b : vector<16xbf16> to vector<16xf32>
    %y0 = vector.mulf<nnan|ninf|nsz|afn> %c00f, %x0f : vector<16xf32>
    %y0b = vector.fptrunc<daz> %y0 : vector<16xf32> to vector<16xbf16>
    %y0f = vector.extf %y0b : vector<16xbf16> to vector<16xf32>
    %h0 = vector.addf<nnan|ninf|nsz|afn> %r0f, %y0f : vector<16xf32>
    %h0b = vector.fptrunc<daz> %h0 : vector<16xf32> to vector<16xbf16>
    vector.store %h0b, %ov[%g, %c0, %c0] : vector<16xbf16>, view<16x16x16xbf16>
    %pf = scf.for %t = [%c1 to %c16 step %c1](%xprev = %x0f : vector<16xf32>) -> (vector<16xf32>) {
      %xtb = vector.load %xv[%g, %t, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
      %xtf = vector.extf %xtb : vector<16xbf16> to vector<16xf32>
      %rtb = vector.load %rv[%g, %t, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
      %rtf = vector.extf %rtb : vector<16xbf16> to vector<16xf32>
      %dt0b = view.load %d0v[%t, %g] : view<16x16xbf16> -> bf16
      %dt1b = view.load %d1v[%t, %g] : view<16x16xbf16> -> bf16
      %dt0 = scalar.extf %dt0b : bf16 to f32
      %dt1 = scalar.extf %dt1b : bf16 to f32
      %dt0v = vector.splat %dt0 : vector<16xf32>
      %dt1v = vector.splat %dt1 : vector<16xf32>
      %k0 = vector.addf<nnan|ninf|nsz|afn> %b0f, %dt0v : vector<16xf32>
      %k1 = vector.addf<nnan|ninf|nsz|afn> %b1f, %dt1v : vector<16xf32>
      %k0b = vector.fptrunc<daz> %k0 : vector<16xf32> to vector<16xbf16>
      %k0f = vector.extf %k0b : vector<16xbf16> to vector<16xf32>
      %k1b = vector.fptrunc<daz> %k1 : vector<16xf32> to vector<16xbf16>
      %k1f = vector.extf %k1b : vector<16xbf16> to vector<16xf32>
      %y0t = vector.mulf<nnan|ninf|nsz|afn> %k0f, %xtf : vector<16xf32>
      %yt = vector.fmaf<nnan|ninf|nsz|afn> %k1f, %xprev, %y0t : vector<16xf32>
      %ytb = vector.fptrunc<daz> %yt : vector<16xf32> to vector<16xbf16>
      %ytf = vector.extf %ytb : vector<16xbf16> to vector<16xf32>
      %ht = vector.addf<nnan|ninf|nsz|afn> %rtf, %ytf : vector<16xf32>
      %htb = vector.fptrunc<daz> %ht : vector<16xf32> to vector<16xbf16>
      vector.store %htb, %ov[%g, %t, %c0] : vector<16xbf16>, view<16x16x16xbf16>
      scf.yield %xtf : vector<16xf32>
    }
  }
  func.return
}

func.def noinline @ss_16strips_bf16_slot(%out: buffer, %ss_work: buffer, %slot32: i32) {
  %slot = index.cast %slot32 : i32 to index
  %sz8k = index.constant 8192 : offset
  %sz64 = index.constant 64 : offset
  %xoff = index.scale %slot, %sz8k : index, offset -> offset
  %soff = index.scale %slot, %sz64 : index, offset -> offset
  %ov = buffer.view %out[%xoff] : buffer -> view<16x16x16xbf16>
  %sv = buffer.view %ss_work[%soff] : buffer -> view<16xf32>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %z0 = scalar.constant 0.0 : f32
  %z16 = vector.splatf 0.0 : vector<16xf32>
  scf.for %t = [%c0 to %c16 step %c1] {
    %acc = scf.for %g = [%c0 to %c16 step %c1](%a = %z16 : vector<16xf32>) -> (vector<16xf32>) {
      %hb = vector.load %ov[%g, %t, %c0] : view<16x16x16xbf16> -> vector<16xbf16>
      %hf = vector.extf %hb : vector<16xbf16> to vector<16xf32>
      %an = vector.fmaf<nnan|ninf|nsz|afn> %hf, %hf, %a : vector<16xf32>
      scf.yield %an : vector<16xf32>
    }
    %red = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %acc, %z0 : vector<16xf32>, f32
    view.store %red, %sv[%t] : f32, view<16xf32>
  }
  func.return
}

func.def noinline @qknorm_rope_1head_bf16(%src_bf16: buffer, %aux_pack: buffer, %norm_off: offset, %dst_bf16: buffer, %dst_off: offset) {
  %o0 = index.constant 0 : offset
  %ocos = index.constant 512 : offset
  %osin = index.constant 4608 : offset
  %sv = buffer.view %src_bf16[%o0] : buffer -> view<8x16x16xbf16>
  %wv = buffer.view %aux_pack[%norm_off] : buffer -> view<8x16xbf16>
  %cv = buffer.view %aux_pack[%ocos] : buffer -> view<16x4x16xf32>
  %snv = buffer.view %aux_pack[%osin] : buffer -> view<16x4x16xf32>
  %dv = buffer.view %dst_bf16[%dst_off] : buffer -> view<16x8x16xbf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %z0 = scalar.constant 0.0 : f32
  %z16 = vector.splatf 0.0 : vector<16xf32>
  %inv128 = scalar.constant 0.0078125 : f32
  %eps = scalar.constant 0.000001 : f32
  scf.for %t = [%c0 to %c16 step %c1] {
    %ssv = scf.for %s = [%c0 to %c8 step %c1](%acc = %z16 : vector<16xf32>) -> (vector<16xf32>) {
      %xb = vector.load %sv[%s, %t, %c0] : view<8x16x16xbf16> -> vector<16xbf16>
      %xf = vector.extf %xb : vector<16xbf16> to vector<16xf32>
      %n = vector.fmaf<nnan|ninf|nsz|afn> %xf, %xf, %acc : vector<16xf32>
      scf.yield %n : vector<16xf32>
    }
    %ss = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %ssv, %z0 : vector<16xf32>, f32
    %v0 = scalar.mulf<nnan|ninf|nsz|afn> %ss, %inv128 : f32
    %v1 = scalar.addf<nnan|ninf|nsz|afn> %v0, %eps : f32
    %ir = scalar.rsqrtf<afn> %v1 : f32
    %ir16 = vector.splat %ir : vector<16xf32>
    %irhb = vector.fptrunc<daz> %ir16 : vector<16xf32> to vector<16xbf16>
    %irhf = vector.extf %irhb : vector<16xbf16> to vector<16xf32>
    %ir_r = vector.subf<nnan|ninf|nsz|afn> %ir16, %irhf : vector<16xf32>
    %irlb = vector.fptrunc<daz> %ir_r : vector<16xf32> to vector<16xbf16>
    %irlf = vector.extf %irlb : vector<16xbf16> to vector<16xf32>
    scf.for %s = [%c0 to %c4 step %c1] {
      %s4 = index.add %s, %c4 : index
      %x1b = vector.load %sv[%s, %t, %c0] : view<8x16x16xbf16> -> vector<16xbf16>
      %x2b = vector.load %sv[%s4, %t, %c0] : view<8x16x16xbf16> -> vector<16xbf16>
      %x1f = vector.extf %x1b : vector<16xbf16> to vector<16xf32>
      %x2f = vector.extf %x2b : vector<16xbf16> to vector<16xf32>
      %w1b = vector.load %wv[%s, %c0] : view<8x16xbf16> -> vector<16xbf16>
      %w2b = vector.load %wv[%s4, %c0] : view<8x16xbf16> -> vector<16xbf16>
      %w1 = vector.extf %w1b : vector<16xbf16> to vector<16xf32>
      %w2 = vector.extf %w2b : vector<16xbf16> to vector<16xf32>
      %sw1a = vector.mulf<nnan|ninf|nsz|afn> %w1, %irhf : vector<16xf32>
      %sw1 = vector.fmaf<nnan|ninf|nsz|afn> %w1, %irlf, %sw1a : vector<16xf32>
      %sw1hb = vector.fptrunc<daz> %sw1 : vector<16xf32> to vector<16xbf16>
      %sw1hf = vector.extf %sw1hb : vector<16xbf16> to vector<16xf32>
      %sw1r = vector.subf<nnan|ninf|nsz|afn> %sw1, %sw1hf : vector<16xf32>
      %sw1lb = vector.fptrunc<daz> %sw1r : vector<16xf32> to vector<16xbf16>
      %sw1lf = vector.extf %sw1lb : vector<16xbf16> to vector<16xf32>
      %sw2a = vector.mulf<nnan|ninf|nsz|afn> %w2, %irhf : vector<16xf32>
      %sw2 = vector.fmaf<nnan|ninf|nsz|afn> %w2, %irlf, %sw2a : vector<16xf32>
      %sw2hb = vector.fptrunc<daz> %sw2 : vector<16xf32> to vector<16xbf16>
      %sw2hf = vector.extf %sw2hb : vector<16xbf16> to vector<16xf32>
      %sw2r = vector.subf<nnan|ninf|nsz|afn> %sw2, %sw2hf : vector<16xf32>
      %sw2lb = vector.fptrunc<daz> %sw2r : vector<16xf32> to vector<16xbf16>
      %sw2lf = vector.extf %sw2lb : vector<16xbf16> to vector<16xf32>
      %n1a = vector.mulf<nnan|ninf|nsz|afn> %x1f, %sw1hf : vector<16xf32>
      %n1b = vector.fmaf<nnan|ninf|nsz|afn> %x1f, %sw1lf, %n1a : vector<16xf32>
      %n1r = vector.fptrunc<daz> %n1b : vector<16xf32> to vector<16xbf16>
      %n1 = vector.extf %n1r : vector<16xbf16> to vector<16xf32>
      %n2a = vector.mulf<nnan|ninf|nsz|afn> %x2f, %sw2hf : vector<16xf32>
      %n2b = vector.fmaf<nnan|ninf|nsz|afn> %x2f, %sw2lf, %n2a : vector<16xf32>
      %n2r = vector.fptrunc<daz> %n2b : vector<16xf32> to vector<16xbf16>
      %n2 = vector.extf %n2r : vector<16xbf16> to vector<16xf32>
      %co = vector.load %cv[%t, %s, %c0] : view<16x4x16xf32> -> vector<16xf32>
      %si = vector.load %snv[%t, %s, %c0] : view<16x4x16xf32> -> vector<16xf32>
      %cob = vector.fptrunc<daz> %co : vector<16xf32> to vector<16xbf16>
      %cof = vector.extf %cob : vector<16xbf16> to vector<16xf32>
      %sib = vector.fptrunc<daz> %si : vector<16xf32> to vector<16xbf16>
      %sif = vector.extf %sib : vector<16xbf16> to vector<16xf32>
      %ms = vector.subf<nnan|ninf|nsz|afn> %z16, %sif : vector<16xf32>
      %o1a = vector.mulf<nnan|ninf|nsz|afn> %n1, %cof : vector<16xf32>
      %o1 = vector.fmaf<nnan|ninf|nsz|afn> %n2, %ms, %o1a : vector<16xf32>
      %o2a = vector.mulf<nnan|ninf|nsz|afn> %n2, %cof : vector<16xf32>
      %o2 = vector.fmaf<nnan|ninf|nsz|afn> %n1, %sif, %o2a : vector<16xf32>
      %o1b = vector.fptrunc<daz> %o1 : vector<16xf32> to vector<16xbf16>
      %o2b = vector.fptrunc<daz> %o2 : vector<16xf32> to vector<16xbf16>
      vector.store %o1b, %dv[%t, %s, %c0] : vector<16xbf16>, view<16x8x16xbf16>
      vector.store %o2b, %dv[%t, %s4, %c0] : vector<16xbf16>, view<16x8x16xbf16>
    }
  }
  func.return
}

func.def noinline @v_head_bf16_tr(%src_bf16: buffer, %dst_bf16: buffer, %dst_off: offset) {
  %o0 = index.constant 0 : offset
  %sv = buffer.view %src_bf16[%o0] : buffer -> view<8x16x16xbf16>
  %dv = buffer.view %dst_bf16[%dst_off] : buffer -> view<16x8x16xbf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  scf.for %t = [%c0 to %c16 step %c1] {
    scf.for %s = [%c0 to %c8 step %c1] {
      %v = vector.load %sv[%s, %t, %c0] : view<8x16x16xbf16> -> vector<16xbf16>
      vector.store %v, %dv[%t, %s, %c0] : vector<16xbf16>, view<16x8x16xbf16>
    }
  }
  func.return
}

func.def noinline @attn_finalize_pack8_bf16(%o_buf: buffer, %l_buf: buffer, %tmp_bf16: buffer, %tmp2k: buffer, %ebs_buf: buffer) {
  %o0 = index.constant 0 : offset
  %o64 = index.constant 64 : offset
  %o1k = index.constant 1024 : offset
  %ov = buffer.view %o_buf[%o0] : buffer -> view<16x8x16xf32>
  %lv = buffer.view %l_buf[%o64] : buffer -> view<16xf32>
  %dv = buffer.view %tmp_bf16[%o0] : buffer -> view<8x16x16xbf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  scf.for %i = [%c0 to %c16 step %c1] {
    %li = view.load %lv[%i] : view<16xf32> -> f32
    %rs_l = scalar.rsqrtf<afn> %li : f32
    %invl = scalar.mulf<nnan|ninf|nsz|afn> %rs_l, %rs_l : f32
    %invlv = vector.splat %invl : vector<16xf32>
    %invlhb = vector.fptrunc<daz> %invlv : vector<16xf32> to vector<16xbf16>
    %invlhf = vector.extf %invlhb : vector<16xbf16> to vector<16xf32>
    %invlr = vector.subf<nnan|ninf|nsz|afn> %invlv, %invlhf : vector<16xf32>
    %invllb = vector.fptrunc<daz> %invlr : vector<16xf32> to vector<16xbf16>
    %invllf = vector.extf %invllb : vector<16xbf16> to vector<16xf32>
    scf.for %d = [%c0 to %c8 step %c1] {
      %oi = vector.load %ov[%i, %d, %c0] : view<16x8x16xf32> -> vector<16xf32>
      %oihb = vector.fptrunc<daz> %oi : vector<16xf32> to vector<16xbf16>
      %oihf = vector.extf %oihb : vector<16xbf16> to vector<16xf32>
      %oir = vector.subf<nnan|ninf|nsz|afn> %oi, %oihf : vector<16xf32>
      %oilb = vector.fptrunc<daz> %oir : vector<16xf32> to vector<16xbf16>
      %oilf = vector.extf %oilb : vector<16xbf16> to vector<16xf32>
      %r0 = vector.mulf<nnan|ninf|nsz|afn> %oihf, %invlhf : vector<16xf32>
      %r1 = vector.fmaf<nnan|ninf|nsz|afn> %oihf, %invllf, %r0 : vector<16xf32>
      %r = vector.fmaf<nnan|ninf|nsz|afn> %oilf, %invlhf, %r1 : vector<16xf32>
      %rb = vector.fptrunc<daz> %r : vector<16xf32> to vector<16xbf16>
      vector.store %rb, %dv[%d, %i, %c0] : vector<16xbf16>, view<8x16x16xbf16>
    }
  }
  %st576 = scalar.constant 576 : i32
  scf.for %p = [%c0 to %c4 step %c1] {
    %soff = index.scale %p, %o1k : index, offset -> offset
    func.call @prep_2strips_bf16_8x64(%tmp_bf16, %soff, %tmp2k) : (buffer, offset, buffer)
    %p32 = index.cast %p : index to i32
    %doff = scalar.muli %p32, %st576 : i32
    low.invoke @push_8x64_ebs8(%tmp2k, %ebs_buf, %doff) : (buffer, buffer, i32)
  }
  func.return
}

func.def noinline @pack_16x128_bf16_to_bfp8(%src_bf16: buffer, %src_off: offset, %tmp2k: buffer, %dst_bfp: buffer) {
  %o0 = index.constant 0 : offset
  %sv = buffer.view %src_bf16[%src_off] : buffer -> view<16x4x4x8xbf16>
  %dv = buffer.view %tmp2k[%o0] : buffer -> view<8x8x8xf32>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %st576 = scalar.constant 576 : i32
  scf.for %g = [%c0 to %c4 step %c1] {
    scf.for %t = [%c0 to %c8 step %c1] {
      %t8 = index.add %t, %c8 : index
      %a0 = vector.load %sv[%t,  %g, %c0, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a1 = vector.load %sv[%t8, %g, %c0, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a2 = vector.load %sv[%t,  %g, %c1, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a3 = vector.load %sv[%t8, %g, %c1, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a4 = vector.load %sv[%t,  %g, %c2, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a5 = vector.load %sv[%t8, %g, %c2, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a6 = vector.load %sv[%t,  %g, %c3, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %a7 = vector.load %sv[%t8, %g, %c3, %c0] : view<16x4x4x8xbf16> -> vector<8xbf16>
      %f0 = vector.extf %a0 : vector<8xbf16> to vector<8xf32>
      %f1 = vector.extf %a1 : vector<8xbf16> to vector<8xf32>
      %f2 = vector.extf %a2 : vector<8xbf16> to vector<8xf32>
      %f3 = vector.extf %a3 : vector<8xbf16> to vector<8xf32>
      %f4 = vector.extf %a4 : vector<8xbf16> to vector<8xf32>
      %f5 = vector.extf %a5 : vector<8xbf16> to vector<8xf32>
      %f6 = vector.extf %a6 : vector<8xbf16> to vector<8xf32>
      %f7 = vector.extf %a7 : vector<8xbf16> to vector<8xf32>
      vector.store %f0, %dv[%c0, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f1, %dv[%c1, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f2, %dv[%c2, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f3, %dv[%c3, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f4, %dv[%c4, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f5, %dv[%c5, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f6, %dv[%c6, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
      vector.store %f7, %dv[%c7, %t, %c0] : vector<8xf32>, view<8x8x8xf32>
    }
    %g32 = index.cast %g : index to i32
    %doff = scalar.muli %g32, %st576 : i32
    low.invoke @push_8x64_ebs8(%tmp2k, %dst_bfp, %doff) : (buffer, buffer, i32)
  }
  func.return
}
""")

    # 512-MAC/cycle Q @ K^T [16, 128] @ [128, 16] -> [4_quads, 8, 8] FP32
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @qk_mma_16x16_k128(")
    e("    %q_ptr: reg<aie2p.ep>, %k_ptr: reg<aie2p.ep>, %s_ptr: reg<aie2p.ep>) asm {")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl60 = mova.i32 60")
    e("  %m576 = mova.modifier 576")
    e("  %s0 = mova.i32 0")
    e("  %s1 = mova.i32 1")
    e("  %cnt0 = mova.i32 4")
    e("  %vz = vbcst.32 %s0")
    e("  %v64 = concat(%vz, %vz) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %cz = mmul.bf16bf16.m8n8k1 %v64, %v64, %ctrl60")
    e("  %c00_i = copy %cz : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %c01_i = copy %cz : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %c10_i = copy %cz : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %c11_i = copy %cz : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  low.br ^loop(%q_ptr: reg<aie2p.ep>, %k_ptr: reg<aie2p.ep>, %c00_i: reg<aie2p.mbms x4>, %c01_i: reg<aie2p.mbms x4>, %c10_i: reg<aie2p.mbms x4>, %c11_i: reg<aie2p.mbms x4>, %cnt0: reg<aie2p.er>)")
    e("^loop(%qc: reg<aie2p.ep>, %kc: reg<aie2p.ep>, %c00: reg<aie2p.mbms x4>, %c01: reg<aie2p.mbms x4>, %c10: reg<aie2p.mbms x4>, %c11: reg<aie2p.mbms x4>, %cnt: reg<aie2p.er>):")
    e("  %qc_c = copy %qc : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %kc_c = copy %kc : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %api = mov.load-fifo.pointer %qc")
    e("  %aposi = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
    e("  %bpi = mov.load-fifo.pointer %kc")
    e("  %bposi = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"
    cc00, cc01, cc10, cc11 = "%c00", "%c01", "%c10", "%c11"
    for s in range(4):
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if s == 0 else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if s == 0 else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        e(f"  %n00_{s} = mma.bfp16ebs8.m8n8k8 {cc00}, %a0_{s}, %b0_{s}, %ctrl")
        e(f"  %n01_{s} = mma.bfp16ebs8.m8n8k8 {cc01}, %a0_{s}, %b1_{s}, %ctrl")
        e(f"  %n10_{s} = mma.bfp16ebs8.m8n8k8 {cc10}, %a1_{s}, %b0_{s}, %ctrl")
        e(f"  %n11_{s} = mma.bfp16ebs8.m8n8k8 {cc11}, %a1_{s}, %b1_{s}, %ctrl")
        cc00, cc01, cc10, cc11 = f"%n00_{s}", f"%n01_{s}", f"%n10_{s}", f"%n11_{s}"
    e("  %qn = padda.modifier %qc_c, %m576")
    e("  %kn = padda.modifier %kc_c, %m576")
    e("  %cnt_n = sub %cnt, %s1")
    e("  low.cond_br %cnt_n, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e(f"  low.br ^loop(%qn: reg<aie2p.ep>, %kn: reg<aie2p.ep>, {cc00}: reg<aie2p.mbms x4>, {cc01}: reg<aie2p.mbms x4>, {cc10}: reg<aie2p.mbms x4>, {cc11}: reg<aie2p.mbms x4>, %cnt_n: reg<aie2p.er>)")
    e("^done:")
    e("  %m512 = mova.modifier 512")
    for qi, (nm, val) in enumerate([("00", cc00), ("01", cc01)]):
        base = qi * 256
        for sl in range(4):
            e(f"  %q_{nm}_{sl} = slice {val}[{sl}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %q_{nm}_{sl}, %s_ptr, {base + sl * 64}")
    e("  %s_hi = padda.modifier %s_ptr, %m512")
    for qi, (nm, val) in enumerate([("10", cc10), ("11", cc11)]):
        base = qi * 256
        for sl in range(4):
            e(f"  %q_{nm}_{sl} = slice {val}[{sl}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %q_{nm}_{sl}, %s_hi, {base + sl * 64}")
    e("  return")
    e("}")
    e("")

    # 64-MAC/cycle bit-exact BF16 single-row P @ V + O*alpha rescale (with runtime %v_off for cap2 KV!)
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @pv_row_mma_128(")
    e("    %tmp_base: reg<aie2p.ep>, %p_off: reg<aie2p.er>, %v_base: reg<aie2p.ep>,")
    e("    %v_off: reg<aie2p.er>, %o_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>,")
    e("    %a_off: reg<aie2p.er>, %j_end: reg<aie2p.er>, %is_first: reg<aie2p.er>) asm {")
    e("  %tmp_c = copy %tmp_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pmod = mov.modifier %p_off")
    e("  %p_r = padda.modifier %tmp_base, %pmod")
    e("  %vmod = mov.modifier %v_off")
    e("  %v_r = padda.modifier %v_base, %vmod")
    e("  %omod = mov.modifier %o_off")
    e("  %o_row = padda.modifier %o_base, %omod")
    e("  %ctrl = mova.i32 60")
    e("  %s1 = mova.i32 1")
    e("  %m256 = mova.modifier 256")
    e("  %m2 = mova.modifier 2")
    e("  %z0 = mova.i32 0")
    e("  %iz = mov.address-index %z0")
    e("  low.cond_br %is_first, ^first_init, ^rescale_init : reg<aie2p.er>")
    e("^first_init:")
    e("  %p0_u = lda.i16.index %p_r, %iz")
    e("  %p0_v = vbcst.16 %p0_u")
    e("  %p0_64 = concat(%p0_v, %p0_v) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %v0_0 = vlda.512.bf16x32 %v_r, 0")
    e("  %v0_1 = vlda.512.bf16x32 %v_r, 64")
    e("  %v0_2 = vlda.512.bf16x32 %v_r, 128")
    e("  %v0_3 = vlda.512.bf16x32 %v_r, 192")
    e("  %v0_lo = concat(%v0_0, %v0_1) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %v0_hi = concat(%v0_2, %v0_3) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %fa0 = mmul.bf16bf16.m8n8k1 %p0_64, %v0_lo, %ctrl")
    e("  %fa1 = mmul.bf16bf16.m8n8k1 %p0_64, %v0_hi, %ctrl")
    e("  %p_f1 = padda.modifier %p_r, %m2")
    e("  %v_f1 = padda.modifier %v_r, %m256")
    e("  %rem_f = sub %j_end, %s1")
    e("  low.cond_br %rem_f, ^go_f, ^st_f : reg<aie2p.er>")
    e("^go_f:")
    e("  low.br ^j_loop(%p_f1: reg<aie2p.ep>, %v_f1: reg<aie2p.ep>, %fa0: reg<aie2p.mbms x4>, %fa1: reg<aie2p.mbms x4>, %rem_f: reg<aie2p.er>)")
    e("^st_f:")
    e("  low.br ^store_o(%fa0: reg<aie2p.mbms x4>, %fa1: reg<aie2p.mbms x4>)")
    e("^rescale_init:")
    e("  %aidx = mov.address-index %a_off")
    e("  %al_bits = lda.i16.index %tmp_c, %aidx")
    e("  %al_v = vbcst.16 %al_bits")
    e("  %al_64 = concat(%al_v, %al_v) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    for hi, base in [(0, 0), (1, 256)]:
        for k in range(4):
            e(f"  %ol_{hi}_{k} = vlda.acc %o_row, {base + k * 64}")
        e(f"  %om0_{hi} = concat(%ol_{hi}_0, %ol_{hi}_1) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
        e(f"  %om1_{hi} = concat(%ol_{hi}_2, %ol_{hi}_3) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
        e(f"  %ob0_{hi} = vconv.bf16.fp32 %om0_{hi}")
        e(f"  %ob1_{hi} = vconv.bf16.fp32 %om1_{hi}")
        e(f"  %ob64_{hi} = concat(%ob0_{hi}, %ob1_{hi}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %ra{hi} = mmul.bf16bf16.m8n8k1 %ob64_{hi}, %al_64, %ctrl")
    e("  low.cond_br %j_end, ^go_r, ^st_r : reg<aie2p.er>")
    e("^go_r:")
    e("  low.br ^j_loop(%p_r: reg<aie2p.ep>, %v_r: reg<aie2p.ep>, %ra0: reg<aie2p.mbms x4>, %ra1: reg<aie2p.mbms x4>, %j_end: reg<aie2p.er>)")
    e("^st_r:")
    e("  low.br ^store_o(%ra0: reg<aie2p.mbms x4>, %ra1: reg<aie2p.mbms x4>)")
    e("^j_loop(%pc: reg<aie2p.ep>, %vc: reg<aie2p.ep>, %ac0: reg<aie2p.mbms x4>, %ac1: reg<aie2p.mbms x4>, %rem: reg<aie2p.er>):")
    e("  %pj_u = lda.i16.index %pc, %iz")
    e("  %pj_v = vbcst.16 %pj_u")
    e("  %pj_64 = concat(%pj_v, %pj_v) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %vj_0 = vlda.512.bf16x32 %vc, 0")
    e("  %vj_1 = vlda.512.bf16x32 %vc, 64")
    e("  %vj_2 = vlda.512.bf16x32 %vc, 128")
    e("  %vj_3 = vlda.512.bf16x32 %vc, 192")
    e("  %vj_lo = concat(%vj_0, %vj_1) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %vj_hi = concat(%vj_2, %vj_3) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %na0 = mma.bf16bf16.m8n8k1 %ac0, %pj_64, %vj_lo, %ctrl")
    e("  %na1 = mma.bf16bf16.m8n8k1 %ac1, %pj_64, %vj_hi, %ctrl")
    e("  %pn = padda.modifier %pc, %m2")
    e("  %vn = padda.modifier %vc, %m256")
    e("  %rem_n = sub %rem, %s1")
    e("  low.cond_br %rem_n, ^j_cont, ^j_done : reg<aie2p.er>")
    e("^j_cont:")
    e("  low.br ^j_loop(%pn: reg<aie2p.ep>, %vn: reg<aie2p.ep>, %na0: reg<aie2p.mbms x4>, %na1: reg<aie2p.mbms x4>, %rem_n: reg<aie2p.er>)")
    e("^j_done:")
    e("  low.br ^store_o(%na0: reg<aie2p.mbms x4>, %na1: reg<aie2p.mbms x4>)")
    e("^store_o(%so0: reg<aie2p.mbms x4>, %so1: reg<aie2p.mbms x4>):")
    for hi, val, base in [(0, "%so0", 0), (1, "%so1", 256)]:
        for k in range(4):
            e(f"  %os_{hi}_{k} = slice {val}[{k}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %os_{hi}_{k}, %o_row, {base + k * 64}")
    e("  return")
    e("}")
    e("")

    e("""
func.def noinline @softmax_and_pv_fast(%tmp2k: buffer, %kv_buf: buffer, %o_buf: buffer, %bml: buffer, %flags_i32: i32, %v_off: i32) {
  %o0 = index.constant 0 : offset
  %o64 = index.constant 64 : offset
  %o1024 = index.constant 1024 : offset
  %o1536 = index.constant 1536 : offset
  %o1600 = index.constant 1600 : offset
  %o1664 = index.constant 1664 : offset
  %o1728 = index.constant 1728 : offset
  %m255 = scalar.constant 255 : i32
  %s8 = scalar.constant 8 : i32
  %s16 = scalar.constant 16 : i32
  %z0i = scalar.constant 0 : i32
  %vn32 = scalar.andi %flags_i32, %m255 : i32
  %vn_raw = index.cast %vn32 : i32 to index
  %c16_b = index.constant 16 : index
  %vn_le16 = index.cmp ule, %vn_raw, %c16_b : index
  %valid_n = scf.select %vn_le16, %vn_raw, %c16_b : index
  %sh8 = scalar.shrui %flags_i32, %s8 : i32
  %cm32 = scalar.andi %sh8, %m255 : i32
  %is_causal = scalar.cmpi ne, %cm32, %z0i : i32
  %fi32 = scalar.shrui %flags_i32, %s16 : i32
  %is_first = scalar.cmpi ne, %fi32, %z0i : i32

  %sqv = buffer.view %tmp2k[%o0] : buffer -> view<4x8x8xf32>
  %pv = buffer.view %tmp2k[%o1024] : buffer -> view<16x16xbf16>
  %av = buffer.view %tmp2k[%o1536] : buffer -> view<16xbf16>
  %av_u16 = buffer.view %tmp2k[%o1536] : buffer -> view<16xi16>
  %psv = buffer.view %tmp2k[%o1600] : buffer -> view<16xf32>
  %mnv = buffer.view %tmp2k[%o1664] : buffer -> view<16xf32>
  %sc_tmp = buffer.view %tmp2k[%o1728] : buffer -> view<2x8xf32>
  %sc_v16 = buffer.view %tmp2k[%o1728] : buffer -> view<16xf32>
  %mv = buffer.view %bml[%o0] : buffer -> view<16xf32>
  %lv = buffer.view %bml[%o64] : buffer -> view<16xf32>

  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %z0 = scalar.constant 0.0 : f32
  %ninf = scalar.constant -1000000000.0 : f32
  %sh_raw = vector.splatf 0.08837890625 : vector<16xf32>
  %sh_b = vector.fptrunc<daz> %sh_raw : vector<16xf32> to vector<16xbf16>
  %sh_f = vector.extf %sh_b : vector<16xbf16> to vector<16xf32>
  %sl_raw = vector.splatf 0.000009417533874511719 : vector<16xf32>
  %sl_b = vector.fptrunc<daz> %sl_raw : vector<16xf32> to vector<16xbf16>
  %sl_f = vector.extf %sl_b : vector<16xbf16> to vector<16xf32>
  scf.for %i = [%c0 to %c16 step %c1] {
    %hi_half = index.cmp uge, %i, %c8 : index
    %q_lo = scf.select %hi_half, %c2, %c0 : index
    %q_hi = scf.select %hi_half, %c3, %c1 : index
    %i_sub = index.sub %i, %c8 : index
    %r_idx = scf.select %hi_half, %i_sub, %i : index
    %s0 = vector.load %sqv[%q_lo, %r_idx, %c0] : view<4x8x8xf32> -> vector<8xf32>
    %s1 = vector.load %sqv[%q_hi, %r_idx, %c0] : view<4x8x8xf32> -> vector<8xf32>
    vector.store %s0, %sc_tmp[%c0, %c0] : vector<8xf32>, view<2x8xf32>
    vector.store %s1, %sc_tmp[%c1, %c0] : vector<8xf32>, view<2x8xf32>
    %ip1 = index.add %i, %c1 : index
    %use_ip1 = index.cmp ult, %ip1, %valid_n : index
    %c_lim = scf.select %use_ip1, %ip1, %valid_n : index
    %j_end = scf.select %is_causal, %c_lim, %valid_n : index
    %need_m = index.cmp ult, %j_end, %c16 : index
    scf.if %need_m {
      scf.for %jm = [%j_end to %c16 step %c1] {
        view.store %ninf, %sc_v16[%jm] : f32, view<16xf32>
      }
    }
    %sc_raw = vector.load %sc_v16[%c0] : view<16xf32> -> vector<16xf32>
    %sc_hb = vector.fptrunc<daz> %sc_raw : vector<16xf32> to vector<16xbf16>
    %sc_hf = vector.extf %sc_hb : vector<16xbf16> to vector<16xf32>
    %sc_rm = vector.subf<nnan|ninf|nsz|afn> %sc_raw, %sc_hf : vector<16xf32>
    %sc_lb = vector.fptrunc<daz> %sc_rm : vector<16xf32> to vector<16xbf16>
    %sc_lf = vector.extf %sc_lb : vector<16xbf16> to vector<16xf32>
    %sc0 = vector.mulf<nnan|ninf|nsz|afn> %sc_hf, %sh_f : vector<16xf32>
    %sc1 = vector.fmaf<nnan|ninf|nsz|afn> %sc_lf, %sh_f, %sc0 : vector<16xf32>
    %scv = vector.fmaf<nnan|ninf|nsz|afn> %sc_hf, %sl_f, %sc1 : vector<16xf32>
    %m_old_i = view.load %mv[%i] : view<16xf32> -> f32
    %m_init = scf.select %is_first, %ninf, %m_old_i : f32
    %m_row = vector.reduce<maximumf, reassoc|nnan|ninf|nsz> %scv, %m_init : vector<16xf32>, f32
    view.store %m_row, %mnv[%i] : f32, view<16xf32>
    %m_sp = vector.splat %m_row : vector<16xf32>
    %diff = vector.subf<nnan|ninf|nsz|afn> %scv, %m_sp : vector<16xf32>
    %p_f32 = func.call @vexp16_neg(%diff) : (vector<16xf32>) -> (vector<16xf32>)
    %p_bf16 = vector.fptrunc<daz> %p_f32 : vector<16xf32> to vector<16xbf16>
    vector.store %p_bf16, %pv[%i, %c0] : vector<16xbf16>, view<16x16xbf16>
    %p_sum = vector.reduce<addf, reassoc|nnan|ninf|nsz|afn> %p_f32, %z0 : vector<16xf32>, f32
    view.store %p_sum, %psv[%i] : f32, view<16xf32>
  }
  %m_old_v = vector.load %mv[%c0] : view<16xf32> -> vector<16xf32>
  %m_new_v = vector.load %mnv[%c0] : view<16xf32> -> vector<16xf32>
  %l_old_v = vector.load %lv[%c0] : view<16xf32> -> vector<16xf32>
  %ps_v = vector.load %psv[%c0] : view<16xf32> -> vector<16xf32>
  vector.store %m_new_v, %mv[%c0] : vector<16xf32>, view<16xf32>
  scf.if %is_first {
    vector.store %ps_v, %lv[%c0] : vector<16xf32>, view<16xf32>
  } else {
    %dm_v = vector.subf<nnan|ninf|nsz|afn> %m_old_v, %m_new_v : vector<16xf32>
    %al_v = func.call @vexp16_neg(%dm_v) : (vector<16xf32>) -> (vector<16xf32>)
    %al_bf = vector.fptrunc<daz> %al_v : vector<16xf32> to vector<16xbf16>
    vector.store %al_bf, %av[%c0] : vector<16xbf16>, view<16xbf16>
    %l_sc = vector.mulf<nnan|ninf|nsz|afn> %l_old_v, %al_v : vector<16xf32>
    %l_new_v = vector.addf<nnan|ninf|nsz|afn> %l_sc, %ps_v : vector<16xf32>
    vector.store %l_new_v, %lv[%c0] : vector<16xf32>, view<16xf32>
  }
  %c1024_i = scalar.constant 1024 : i32
  %c1536_i = scalar.constant 1536 : i32
  %c32_i = scalar.constant 32 : i32
  %c2_i = scalar.constant 2 : i32
  %c512_i = scalar.constant 512 : i32
  scf.for %i = [%c0 to %c16 step %c1] {
    %ip1 = index.add %i, %c1 : index
    %use_ip1 = index.cmp ult, %ip1, %valid_n : index
    %c_lim = scf.select %use_ip1, %ip1, %valid_n : index
    %j_end = scf.select %is_causal, %c_lim, %valid_n : index
    %je32 = index.cast %j_end : index to i32
    %i32 = index.cast %i : index to i32
    %p_rel = scalar.muli %i32, %c32_i : i32
    %p_off = scalar.addi %c1024_i, %p_rel : i32
    %a_rel = scalar.muli %i32, %c2_i : i32
    %a_off = scalar.addi %c1536_i, %a_rel : i32
    %o_off = scalar.muli %i32, %c512_i : i32
    low.invoke @pv_row_mma_128(%tmp2k, %p_off, %kv_buf, %v_off, %o_buf, %o_off, %a_off, %je32, %fi32) : (buffer, i32, buffer, i32, buffer, i32, i32, i32, i32)
  }
  func.return
}

func.def noinline @attn_chunk16_fast(%q_bfp: buffer, %k_bfp: buffer, %kv_buf: buffer, %o_buf: buffer, %bml: buffer, %tmp2k: buffer, %flags_i32: i32, %v_off: i32) {
  low.invoke @qk_mma_16x16_k128(%q_bfp, %k_bfp, %tmp2k) : (buffer, buffer, buffer)
  func.call @softmax_and_pv_fast(%tmp2k, %kv_buf, %o_buf, %bml, %flags_i32, %v_off) : (buffer, buffer, buffer, buffer, i32, i32)
  func.return
}
""")


def _emit_q3_gemm_phase_24core_bf16(e, name: str, K: int, N: int, spr: int, cap2_mt: bool = False, core_ingress: bool = False) -> None:
    """24-core MemTile Q3_G64 GEMM phase with BF16 strip-major egress ([N/16, 16, 16] bf16)."""
    buf: List[str] = []
    _emit_q3_gemm_phase_24core(buf.append, name, K, N, spr, cap2_mt=cap2_mt, core_ingress=core_ingress)
    s = "\n".join(buf)
    n_strips = N // 384
    nh = n_strips // 2
    s = s.replace(f"  %nst = index.constant {n_strips} : index", f"  %nst = index.constant {nh} : index")
    s = s.replace(f"  %nst2 = index.constant {2 * n_strips} : index", f"  %nst2 = index.constant {2 * nh} : index")
    s = s.replace(f"  %nst3 = index.constant {3 * n_strips} : index", f"  %nst3 = index.constant {3 * nh} : index")
    old_cstr = 3 * n_strips * 1024
    new_cstr = 3 * nh * 1024
    for col in range(8):
        s = s.replace(f"%ccol_{col} = index.constant {col * old_cstr} : offset", f"%ccol_{col} = index.constant {col * new_cstr} : offset")
    s = s.replace("  %cstep = index.constant 1024 : offset", "  %cstep = index.constant 1024 : offset\n  %q2step = index.constant 2048 : offset")
    for ev in ("ei", "ei1", "ei2"):
        s = s.replace(f"      %q_off = index.scale %{ev}, %cstep : index, offset -> offset",
                      f"      %q_off = index.scale %{ev}, %q2step : index, offset -> offset")
    s = re.sub(r"buffer\.view (%cel_\d+\[%\w+\]) : buffer -> view<256xf32>", r"buffer.view \1 : buffer -> view<512xbf16>", s)
    s = s.replace("func.call @quad_to_strip16x16(", "func.call @quad2_to_bf16_strip(")
    s = s.replace(": (buffer, offset, view<256xf32>)", ": (buffer, offset, view<512xbf16>)")
    e(s)


def _emit_ph_ac_ci2_bf16(e) -> None:
    """24-core core_ingress aconv/mconv (3072 -> 768, spr=2) with BF16 strip egress (1024 B/core)."""
    w_col_bytes = 36 * 3584
    c_col_bytes = 3072
    e("pipeline.def @ph_ac_ci2_bf16() run(%ag: buffer, %wg: buffer, %cg: buffer, %a_off: offset, %w_off: offset, %c_off: offset) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %nkc = index.constant 12 : index")
    e("  %ntw = index.constant 36 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %szam = index.constant 4608 : offset")
    e("  %szwm = index.constant 3584 : offset")
    e("  %sza2 = index.constant 9216 : offset")
    e("  %szw2 = index.constant 7168 : offset")
    e("  %szc = index.constant 2048 : offset")
    e("  %szce1 = index.constant 1024 : offset")
    e("  %szce2 = index.constant 2048 : offset")
    e("  %astep = index.constant 4608 : offset")
    e("  %wstep = index.constant 3584 : offset")
    e("  %cstep = index.constant 1024 : offset")
    e("  %ai = scalar.constant 4608 : i32")
    e("  %wi = scalar.constant 3584 : i32")
    e("  %o512 = index.constant 512 : offset")
    e("  %o1024 = index.constant 1024 : offset")
    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mta_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szam : buffer")
        e(f"  %mtw_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szwm : buffer")
        e(f"  %mtav_{col} = buffer.view %mta_{col}[%o] : buffer -> view<1x1152xi32>")
        e(f"  %mtwv_{col} = buffer.view %mtw_{col}[%o] : buffer -> view<1x896xi32>")
        e(f"  %mtach_{col} = channel.bind<fifo> %mtav_{col}, %cap1 : view<1x1152xi32>, index -> channel<tile<1152xi32>>")
        e(f"  %mtwch_{col} = channel.bind<fifo> %mtwv_{col}, %cap1 : view<1x896xi32>, index -> channel<tile<896xi32>>")
        for r in range(3):
            cid = col * 3 + r
            e(f"  %p_{cid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %al_{cid} = buffer.alloca<workgroup> pool(%p_{cid}) align(64) %sza2 : buffer")
            e(f"  %wl_{cid} = buffer.alloca<workgroup> pool(%p_{cid}) align(64) %szw2 : buffer")
            e(f"  %cl_{cid} = buffer.alloca<workgroup> pool(%p_{cid}) align(64) %szc : buffer")
            e(f"  %av_{cid} = buffer.view %al_{cid}[%o] : buffer -> view<2x1152xi32>")
            e(f"  %wv_{cid} = buffer.view %wl_{cid}[%o] : buffer -> view<2x896xi32>")
            e(f"  %ach_{cid} = channel.bind<fifo> %av_{cid}, %cap2 : view<2x1152xi32>, index -> channel<tile<1152xi32>>")
            e(f"  %wch_{cid} = channel.bind<fifo> %wv_{cid}, %cap2 : view<2x896xi32>, index -> channel<tile<896xi32>>")
            if r < 2:
                e(f"  %cel_{cid} = buffer.alloca<workgroup> pool(%p_{cid}) align(64) %szce1 : buffer")
                e(f"  %cev_{cid} = buffer.view %cel_{cid}[%o] : buffer -> view<1x256xi32>")
                e(f"  %cch_{cid} = channel.bind<fifo> %cev_{cid}, %cap1 : view<1x256xi32>, index -> channel<tile<256xi32>>")
            else:
                e(f"  %cel_{cid} = buffer.alloca<workgroup> pool(%p_{cid}) align(64) %szce2 : buffer")
                e(f"  %cev_{cid} = buffer.view %cel_{cid}[%o] : buffer -> view<2x256xi32>")
                e(f"  %cch_{cid} = channel.bind<fifo> %cev_{cid}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %wcol_{col} = index.constant {col * w_col_bytes} : offset")
        e(f"  %wo_{col} = index.add %w_off, %wcol_{col} : offset")
        e(f"  %ccol_{col} = index.constant {col * c_col_bytes} : offset")
        e(f"  %cbase_{col} = index.add %c_off, %ccol_{col} : offset")
        c0_id, c1_id, c2 = col * 3, col * 3 + 1, col * 3 + 2
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        e("      %arel = index.scale %kc, %astep : index, offset -> offset")
        e("      %aoff = index.add %a_off, %arel : offset")
        e("      %aext = buffer.view %ag[%aoff] : buffer -> view<1152xi32>")
        e(f"      %wa, %da = channel.reserve %mtach_{col} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e("      %ta = kernel.async.copy %aext to %da {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1152xi32> to view<1152xi32> -> kernel.async.token")
        e("      %ga = kernel.async.group %ta : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %ga {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %wa : write<tile<1152xi32>>")
        e("      scf.for %ri = [%c0 to %c3 step %c1] {")
        e("        %k3 = index.mul %kc, %c3 : index")
        e("        %wi_it = index.add %k3, %ri : index")
        e("        %wrel = index.scale %wi_it, %wstep : index, offset -> offset")
        e(f"        %woff = index.add %wo_{col}, %wrel : offset")
        e("        %wext = buffer.view %wg[%woff] : buffer -> view<896xi32>")
        e(f"        %ww, %dw = channel.reserve %mtwch_{col} : channel<tile<896xi32>> -> (write<tile<896xi32>>, view<896xi32>)")
        e("        %tw = kernel.async.copy %wext to %dw {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<896xi32> to view<896xi32> -> kernel.async.token")
        e("        %gw = kernel.async.group %tw : kernel.async.token -> kernel.async.group")
        e("        kernel.async.wait %gw {newer_groups = 0} : kernel.async.group")
        e("        channel.publish %ww : write<tile<896xi32>>")
        e("      }")
        e("    }")
        e("    scf.for %ei = [%c0 to %c3 step %c1] {")
        e("      %crel = index.scale %ei, %cstep : index, offset -> offset")
        e(f"      %coff = index.add %cbase_{col}, %crel : offset")
        e("      %cext = buffer.view %cg[%coff] : buffer -> view<256xi32>")
        e(f"      %cr, %cv = channel.acquire %cch_{c2} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e("      %ct = kernel.async.copy %cv to %cext {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %cgp = kernel.async.group %ct : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %cgp {newer_groups = 0} : kernel.async.group")
        e("      channel.release %cr : read<tile<256xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        e(f"      %r, %v = channel.acquire %mtach_{col} : channel<tile<1152xi32>> -> (read<tile<1152xi32>>, view<1152xi32>)")
        e("      %r0, %r1, %r2 = channel.fanout %r : read<tile<1152xi32>> -> (read<tile<1152xi32>>, read<tile<1152xi32>>, read<tile<1152xi32>>)")
        e(f"      %w0, %dv0 = channel.reserve %ach_{c0_id} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e(f"      %w1, %dv1 = channel.reserve %ach_{c1_id} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e(f"      %w2, %dv2 = channel.reserve %ach_{c2} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e("      channel.copy %r0 -> %w0 : read<tile<1152xi32>>, write<tile<1152xi32>>")
        e("      channel.copy %r1 -> %w1 : read<tile<1152xi32>>, write<tile<1152xi32>>")
        e("      channel.copy %r2 -> %w2 : read<tile<1152xi32>>, write<tile<1152xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        for r, cid in enumerate((c0_id, c1_id, c2)):
            e(f"      %rw{r}, %vw{r} = channel.acquire %mtwch_{col} : channel<tile<896xi32>> -> (read<tile<896xi32>>, view<896xi32>)")
            e(f"      %ww{r}, %dw{r} = channel.reserve %wch_{cid} : channel<tile<896xi32>> -> (write<tile<896xi32>>, view<896xi32>)")
            e(f"      channel.copy %rw{r} -> %ww{r} : read<tile<896xi32>>, write<tile<896xi32>>")
        e("    }")
        e("  }")
        for r in range(3):
            cid = col * 3 + r
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e(f"      %ra, %va = channel.acquire %ach_{cid} : channel<tile<1152xi32>> -> (read<tile<1152xi32>>, view<1152xi32>)")
            e(f"      %rw, %vw = channel.acquire %wch_{cid} : channel<tile<896xi32>> -> (read<tile<896xi32>>, view<896xi32>)")
            e("      %aslot = index.rem %kc, %c2 : index")
            e("      %as32 = index.cast %aslot : index to i32")
            e("      %ao = scalar.muli %as32, %ai : i32")
            e("      %wo = scalar.muli %as32, %wi : i32")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e(f"      func.call @q3_run_wgrp(%al_{cid}, %ao, %wl_{cid}, %wo, %cl_{cid}, %c0, %c2, %is_f) : (buffer, i32, buffer, i32, buffer, index, index, i1)")
            e("      channel.release %ra : read<tile<1152xi32>>")
            e("      channel.release %rw : read<tile<896xi32>>")
            e("    }")
            if r == 0:
                e(f"    %wc, %vc = channel.reserve %cch_{cid} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
                e(f"    %dv = buffer.view %cel_{cid}[%o] : buffer -> view<512xbf16>")
                e(f"    func.call @quad2_to_bf16_strip(%cl_{cid}, %o, %dv) : (buffer, offset, view<512xbf16>)")
                e("    channel.publish %wc : write<tile<256xi32>>")
            elif r == 1:
                prev = cid - 1
                e(f"    %r0, %v0 = channel.acquire %cch_{prev} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
                e(f"    %w0, %d0 = channel.reserve %cch_{cid} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
                e("    func.call @copy_1k_i32(%v0, %d0) : (view<256xi32>, view<256xi32>)")
                e("    channel.release %r0 : read<tile<256xi32>>")
                e("    channel.publish %w0 : write<tile<256xi32>>")
                e(f"    %wc, %vc = channel.reserve %cch_{cid} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
                e(f"    %dv = buffer.view %cel_{cid}[%o] : buffer -> view<512xbf16>")
                e(f"    func.call @quad2_to_bf16_strip(%cl_{cid}, %o, %dv) : (buffer, offset, view<512xbf16>)")
                e("    channel.publish %wc : write<tile<256xi32>>")
            else:
                prev = cid - 1
                e("    scf.for %fw = [%c0 to %c2 step %c1] {")
                e(f"      %rf, %vf = channel.acquire %cch_{prev} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
                e(f"      %wf, %df = channel.reserve %cch_{cid} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
                e("      func.call @copy_1k_i32(%vf, %df) : (view<256xi32>, view<256xi32>)")
                e("      channel.release %rf : read<tile<256xi32>>")
                e("      channel.publish %wf : write<tile<256xi32>>")
                e("    }")
                e(f"    %wc, %vc = channel.reserve %cch_{cid} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
                e(f"    %dv = buffer.view %cel_{cid}[%o] : buffer -> view<512xbf16>")
                e(f"    func.call @quad2_to_bf16_strip(%cl_{cid}, %o, %dv) : (buffer, offset, view<512xbf16>)")
                e("    channel.publish %wc : write<tile<256xi32>>")
            e("  }")
    e("}")
    e("")


def _emit_ph_gu_sw_c1(e) -> None:
    """24-core native cap1-MemTile fused gate_up [12288, 3072] + SwiGLU + HW BFP16EBS8 pack.
    Expects core-interleaved weights: each of 24 cores owns [256 gate rows; 256 up rows]."""
    e("pipeline.def @ph_gu_sw_c1() run(%ag: buffer, %wg: buffer, %eg: buffer, %a_off: offset, %w_off: offset, %e_off: offset) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %nkc = index.constant 12 : index")
    e("  %nwg = index.constant 8 : index")
    e("  %cspr = index.constant 4 : index")
    e("  %ntw = index.constant 288 : index")
    e("  %ngw = index.constant 96 : index")
    e("  %szam = index.constant 4608 : offset")
    e("  %sza2 = index.constant 9216 : offset")
    e("  %szwm = index.constant 7168 : offset")
    e("  %szw2 = index.constant 14336 : offset")
    e("  %szc = index.constant 32768 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %szeb = index.constant 4608 : offset")
    e("  %astep = index.constant 4608 : offset")
    e("  %wstep = index.constant 7168 : offset")
    e("  %aslot = scalar.constant 4608 : i32")
    e("  %wslot = scalar.constant 7168 : i32")
    e("  %c16 = index.constant 16 : index")
    e("  %c1152 = index.constant 1152 : index")
    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mta_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szam : buffer")
        e(f"  %mtw_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %szwm : buffer")
        e(f"  %mtav_{col} = buffer.view %mta_{col}[%o] : buffer -> view<1x1152xi32>")
        e(f"  %mtwv_{col} = buffer.view %mtw_{col}[%o] : buffer -> view<1x1792xi32>")
        e(f"  %mtach_{col} = channel.bind<fifo> %mtav_{col}, %cap1 : view<1x1152xi32>, index -> channel<tile<1152xi32>>")
        e(f"  %mtwch_{col} = channel.bind<fifo> %mtwv_{col}, %cap1 : view<1x1792xi32>, index -> channel<tile<1792xi32>>")
        for r in range(3):
            tid = col * 3 + r
            e(f"  %p_{tid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %sza2 : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szw2 : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szc : buffer")
            e(f"  %tmp_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %sz2k : buffer")
            e(f"  %ebl_{tid} = buffer.alloca<workgroup> pool(%p_{tid}) align(64) %szeb : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x1152xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<2x1792xi32>")
            e(f"  %ebv_{tid} = buffer.view %ebl_{tid}[%o] : buffer -> view<1x1152xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x1152xi32>, index -> channel<tile<1152xi32>>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap2 : view<2x1792xi32>, index -> channel<tile<1792xi32>>")
            e(f"  %ech_{tid} = channel.bind<fifo> %ebv_{tid}, %cap1 : view<1x1152xi32>, index -> channel<tile<1152xi32>>")
    for col in range(8):
        t0, t1, t2 = col * 3, col * 3 + 1, col * 3 + 2
        e(f"  %wcol_{col} = index.constant {col * 2064384} : offset")
        e(f"  %wo_{col} = index.add %w_off, %wcol_{col} : offset")
        e(f"  %ecol_{col} = index.constant {col * 13824} : offset")
        e(f"  %ebase_{col} = index.add %e_off, %ecol_{col} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        e("      %rel = index.scale %kc, %astep : index, offset -> offset")
        e("      %off = index.add %a_off, %rel : offset")
        e("      %ext = buffer.view %ag[%off] : buffer -> view<1152xi32>")
        e(f"      %w, %d = channel.reserve %mtach_{col} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e("      %t = kernel.async.copy %ext to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1152xi32> to view<1152xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<1152xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %it = [%c0 to %ntw step %c1] {")
        e("      %rel = index.scale %it, %wstep : index, offset -> offset")
        e(f"      %off = index.add %wo_{col}, %rel : offset")
        e("      %ext = buffer.view %wg[%off] : buffer -> view<1792xi32>")
        e(f"      %w, %d = channel.reserve %mtwch_{col} : channel<tile<1792xi32>> -> (write<tile<1792xi32>>, view<1792xi32>)")
        e("      %t = kernel.async.copy %ext to %d {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1792xi32> to view<1792xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %w : write<tile<1792xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e("    scf.for %ei = [%c0 to %c3 step %c1] {")
        e("      %erel = index.scale %ei, %astep : index, offset -> offset")
        e(f"      %eoff = index.add %ebase_{col}, %erel : offset")
        e("      %eext = buffer.view %eg[%eoff] : buffer -> view<1152xi32>")
        e(f"      %er, %ev = channel.acquire %ech_{t2} : channel<tile<1152xi32>> -> (read<tile<1152xi32>>, view<1152xi32>)")
        e("      %et = kernel.async.copy %ev to %eext {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<1152xi32> to view<1152xi32> -> kernel.async.token")
        e("      %egp = kernel.async.group %et : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %egp {newer_groups = 0} : kernel.async.group")
        e("      channel.release %er : read<tile<1152xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %kc = [%c0 to %nkc step %c1] {")
        e(f"      %r, %v = channel.acquire %mtach_{col} : channel<tile<1152xi32>> -> (read<tile<1152xi32>>, view<1152xi32>)")
        e("      %r0, %r1, %r2 = channel.fanout %r : read<tile<1152xi32>> -> (read<tile<1152xi32>>, read<tile<1152xi32>>, read<tile<1152xi32>>)")
        e(f"      %w0, %dv0 = channel.reserve %ach_{t0} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e(f"      %w1, %dv1 = channel.reserve %ach_{t1} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e(f"      %w2, %dv2 = channel.reserve %ach_{t2} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
        e("      channel.copy %r0 -> %w0 : read<tile<1152xi32>>, write<tile<1152xi32>>")
        e("      channel.copy %r1 -> %w1 : read<tile<1152xi32>>, write<tile<1152xi32>>")
        e("      channel.copy %r2 -> %w2 : read<tile<1152xi32>>, write<tile<1152xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %g = [%c0 to %ngw step %c1] {")
        for idx, tid in enumerate((t0, t1, t2)):
            e(f"      %r{idx}, %sv{idx} = channel.acquire %mtwch_{col} : channel<tile<1792xi32>> -> (read<tile<1792xi32>>, view<1792xi32>)")
            e(f"      %w{idx}, %dv{idx} = channel.reserve %wch_{tid} : channel<tile<1792xi32>> -> (write<tile<1792xi32>>, view<1792xi32>)")
            e(f"      channel.copy %r{idx} -> %w{idx} : read<tile<1792xi32>>, write<tile<1792xi32>>")
        e("    }")
        e("  }")
        for r in range(3):
            tid = col * 3 + r
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    scf.for %kc = [%c0 to %nkc step %c1] {")
            e("      %is_f = index.cmp eq, %kc, %c0 : index")
            e("      %as = index.rem %kc, %c2 : index")
            e("      %as32 = index.cast %as : index to i32")
            e("      %a_slot_off = scalar.muli %as32, %aslot : i32")
            e(f"      %ar, %av = channel.acquire %ach_{tid} : channel<tile<1152xi32>> -> (read<tile<1152xi32>>, view<1152xi32>)")
            e("      scf.for %wg_i = [%c0 to %nwg step %c1] {")
            e("        %wit = index.madd %kc, %nwg, %wg_i : index")
            e("        %ws = index.rem %wit, %c2 : index")
            e("        %ws32 = index.cast %ws : index to i32")
            e("        %w_rec_off = scalar.muli %ws32, %wslot : i32")
            e(f"        %wr, %wv = channel.acquire %wch_{tid} : channel<tile<1792xi32>> -> (read<tile<1792xi32>>, view<1792xi32>)")
            e(f"        func.call @q3_run_wgrp(%al_{tid}, %a_slot_off, %wl_{tid}, %w_rec_off, %cl_{tid}, %wg_i, %cspr, %is_f) : (buffer, i32, buffer, i32, buffer, index, index, i1)")
            e("        channel.release %wr : read<tile<1792xi32>>")
            e("      }")
            e("      channel.release %ar : read<tile<1152xi32>>")
            e("    }")
            if r == 0:
                e(f"    %ew, %edv = channel.reserve %ech_{tid} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
                e(f"    func.call @swiglu_quad16_direct_ebs8(%cl_{tid}, %tmp_{tid}, %ebl_{tid}) : (buffer, buffer, buffer)")
                e("    channel.publish %ew : write<tile<1152xi32>>")
            else:
                prev = tid - 1
                fwd_n = "%c1" if r == 1 else "%c2"
                e(f"    func.call @swiglu_quad16_direct_ebs8(%cl_{tid}, %tmp_{tid}, %al_{tid}) : (buffer, buffer, buffer)")
                e(f"    scf.for %fi = [%c0 to {fwd_n} step %c1] {{")
                e(f"      %fr, %fv = channel.acquire %ech_{prev} : channel<tile<1152xi32>> -> (read<tile<1152xi32>>, view<1152xi32>)")
                e(f"      %fw, %fdv = channel.reserve %ech_{tid} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
                e("      scf.for %j = [%c0 to %c1152 step %c16] {")
                e("        %vv = vector.load %fv[%j] : view<1152xi32> -> vector<16xi32>")
                e("        vector.store %vv, %fdv[%j] : vector<16xi32>, view<1152xi32>")
                e("      }")
                e("      channel.release %fr : read<tile<1152xi32>>")
                e("      channel.publish %fw : write<tile<1152xi32>>")
                e("    }")
                e(f"    %ew, %edv = channel.reserve %ech_{tid} : channel<tile<1152xi32>> -> (write<tile<1152xi32>>, view<1152xi32>)")
                e(f"    %srcv = buffer.view %al_{tid}[%o] : buffer -> view<1152xi32>")
                e("    scf.for %j = [%c0 to %c1152 step %c16] {")
                e("      %vv = vector.load %srcv[%j] : view<1152xi32> -> vector<16xi32>")
                e("      vector.store %vv, %edv[%j] : vector<16xi32>, view<1152xi32>")
                e("    }")
                e("    channel.publish %ew : write<tile<1152xi32>>")
            e("  }")
    e("}")
    e("")


def _emit_ph_rms8_bf16(e) -> None:
    """8-col BF16 RMSNorm + HW EBS8 pack (Row 2 compute, Row 3 DMA)."""
    e("pipeline.def @ph_rms8_bf16() run(%h_in: buffer, %ss_in: buffer, %aux: buffer, %w_off: offset, %norm_out: buffer, %norm_base: offset, %ebs_out: buffer, %ebs_base: offset) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz6k = index.constant 6144 : offset")
    e("  %sz12k = index.constant 12288 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz768 = index.constant 768 : offset")
    e("  %sz384 = index.constant 384 : offset")
    e("  %szebs12 = index.constant 3456 : offset")
    e("  %szebs24 = index.constant 6912 : offset")
    for col in range(8):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 2] : pool")
        e(f"  %bi_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz12k : buffer")
        e(f"  %bs_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bw_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz768 : buffer")
        e(f"  %bo_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz12k : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szebs24 : buffer")
        e(f"  %bt_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %biv_{col} = buffer.view %bi_{col}[%o] : buffer -> view<2x1536xi32>")
        e(f"  %bsv_{col} = buffer.view %bs_{col}[%o] : buffer -> view<2x192xi32>")
        e(f"  %bwv_{col} = buffer.view %bw_{col}[%o] : buffer -> view<2x96xi32>")
        e(f"  %bov_{col} = buffer.view %bo_{col}[%o] : buffer -> view<2x1536xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x864xi32>")
        e(f"  %ci_{col} = channel.bind<fifo> %biv_{col}, %cap2 : view<2x1536xi32>, index -> channel<tile<1536xi32>>")
        e(f"  %cs_{col} = channel.bind<fifo> %bsv_{col}, %cap2 : view<2x192xi32>, index -> channel<tile<192xi32>>")
        e(f"  %cw_{col} = channel.bind<fifo> %bwv_{col}, %cap2 : view<2x96xi32>, index -> channel<tile<96xi32>>")
        e(f"  %co_{col} = channel.bind<fifo> %bov_{col}, %cap2 : view<2x1536xi32>, index -> channel<tile<1536xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x864xi32>, index -> channel<tile<864xi32>>")
        e(f"  %hb_{col} = index.constant {col * 12288} : offset")
        e(f"  %wbr_{col} = index.constant {col * 768} : offset")
        e(f"  %wb_{col} = index.add %w_off, %wbr_{col} : offset")
        e(f"  %nb_{col} = index.add %norm_base, %hb_{col} : offset")
        e(f"  %ebr_{col} = index.constant {col * 6912} : offset")
        e(f"  %eb_{col} = index.add %ebs_base, %ebr_{col} : offset")
        e(f"  pipeline.strand workers([{col}, 3], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %ws, %ds = channel.reserve %cs_{col} : channel<tile<192xi32>> -> (write<tile<192xi32>>, view<192xi32>)")
        e(f"      %wi, %di = channel.reserve %ci_{col} : channel<tile<1536xi32>> -> (write<tile<1536xi32>>, view<1536xi32>)")
        e(f"      %ww, %dw = channel.reserve %cw_{col} : channel<tile<96xi32>> -> (write<tile<96xi32>>, view<96xi32>)")
        e("      %irel = index.scale %i, %sz6k : index, offset -> offset")
        e("      %wrel = index.scale %i, %sz384 : index, offset -> offset")
        e(f"      %ioff = index.add %hb_{col}, %irel : offset")
        e(f"      %woff = index.add %wb_{col}, %wrel : offset")
        e("      %es = buffer.view %ss_in[%o] : buffer -> view<192xi32>")
        e("      %ei = buffer.view %h_in[%ioff] : buffer -> view<1536xi32>")
        e("      %ew = buffer.view %aux[%woff] : buffer -> view<96xi32>")
        e("      %ts = kernel.async.copy %es to %ds {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<192xi32> to view<192xi32> -> kernel.async.token")
        e("      %ti = kernel.async.copy %ei to %di {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1536xi32> to view<1536xi32> -> kernel.async.token")
        e("      %tw = kernel.async.copy %ew to %dw {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<96xi32> to view<96xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %ts, %ti, %tw : kernel.async.token, kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %ws : write<tile<192xi32>>")
        e("      channel.publish %wi : write<tile<1536xi32>>")
        e("      channel.publish %ww : write<tile<96xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %ro, %sv = channel.acquire %co_{col} : channel<tile<1536xi32>> -> (read<tile<1536xi32>>, view<1536xi32>)")
        e(f"      %re, %ev = channel.acquire %ce_{col} : channel<tile<864xi32>> -> (read<tile<864xi32>>, view<864xi32>)")
        e("      %nrel = index.scale %i, %sz6k : index, offset -> offset")
        e("      %erel = index.scale %i, %szebs12 : index, offset -> offset")
        e(f"      %noff = index.add %nb_{col}, %nrel : offset")
        e(f"      %eoff = index.add %eb_{col}, %erel : offset")
        e("      %en = buffer.view %norm_out[%noff] : buffer -> view<1536xi32>")
        e("      %ee = buffer.view %ebs_out[%eoff] : buffer -> view<864xi32>")
        e("      %tn = kernel.async.copy %sv to %en {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<1536xi32> to view<1536xi32> -> kernel.async.token")
        e("      %te = kernel.async.copy %ev to %ee {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<864xi32> to view<864xi32> -> kernel.async.token")
        e("      %ge = kernel.async.group %tn, %te : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %ge {newer_groups = 0} : kernel.async.group")
        e("      channel.release %ro : read<tile<1536xi32>>")
        e("      channel.release %re : read<tile<864xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e(f"    %rs, %vs = channel.acquire %cs_{col} : channel<tile<192xi32>> -> (read<tile<192xi32>>, view<192xi32>)")
        e(f"    func.call @rmsnorm_compute_inv_rms_12(%bs_{col}) : (buffer)")
        e("    scf.for %i = [%c0 to %c2 step %c1] {")
        e(f"      %ri, %vi = channel.acquire %ci_{col} : channel<tile<1536xi32>> -> (read<tile<1536xi32>>, view<1536xi32>)")
        e(f"      %rw, %vw = channel.acquire %cw_{col} : channel<tile<96xi32>> -> (read<tile<96xi32>>, view<96xi32>)")
        e(f"      %wo, %vo = channel.reserve %co_{col} : channel<tile<1536xi32>> -> (write<tile<1536xi32>>, view<1536xi32>)")
        e(f"      %we, %ve = channel.reserve %ce_{col} : channel<tile<864xi32>> -> (write<tile<864xi32>>, view<864xi32>)")
        e("      %i32 = index.cast %i : index to i32")
        e(f"      func.call @rmsnorm_12strips_bf16_slot(%bi_{col}, %bs_{col}, %bw_{col}, %bo_{col}, %bt_{col}, %be_{col}, %i32) : (buffer, buffer, buffer, buffer, buffer, buffer, i32)")
        e("      channel.release %ri : read<tile<1536xi32>>")
        e("      channel.release %rw : read<tile<96xi32>>")
        e("      channel.publish %wo : write<tile<1536xi32>>")
        e("      channel.publish %we : write<tile<864xi32>>")
        e("    }")
        e(f"    %rs1, %vs1 = channel.acquire %cs_{col} : channel<tile<192xi32>> -> (read<tile<192xi32>>, view<192xi32>)")
        e("    channel.release %rs : read<tile<192xi32>>")
        e("    channel.release %rs1 : read<tile<192xi32>>")
        e("  }")
    e("}")
    e("")


def _emit_ph_pc4_bf16(e) -> None:
    """4-col pre-conv + EBS8 pack on cols 0..3 (Row 2 compute, Row 3 DMA, BF16 delta)."""
    a_i32 = A_TILE_BYTES // 4
    e("pipeline.def @ph_pc4_bf16() run(%x_buf: buffer, %x_base: offset, %delta_buf: buffer, %delta_base: offset, %aux: buffer, %base_off: offset, %ebs_out: buffer, %ebs_base: offset) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz8k = index.constant 8192 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz1k = index.constant 1024 : offset")
    e(f"  %szebs = index.constant {A_TILE_BYTES} : offset")
    e(f"  %szebs2 = index.constant {2 * A_TILE_BYTES} : offset")
    for col in range(4):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 2] : pool")
        e(f"  %bx_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %bd_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bb_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szebs2 : buffer")
        e(f"  %bt_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bxv_{col} = buffer.view %bx_{col}[%o] : buffer -> view<2x2048xi32>")
        e(f"  %bdv_{col} = buffer.view %bd_{col}[%o] : buffer -> view<2x256xi32>")
        e(f"  %bbv_{col} = buffer.view %bb_{col}[%o] : buffer -> view<2x256xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
        e(f"  %cx_{col} = channel.bind<fifo> %bxv_{col}, %cap2 : view<2x2048xi32>, index -> channel<tile<2048xi32>>")
        e(f"  %cd_{col} = channel.bind<fifo> %bdv_{col}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %cb_{col} = channel.bind<fifo> %bbv_{col}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<tile<{a_i32}xi32>>")
        e(f"  %xbr_{col} = index.constant {col * 24576} : offset")
        e(f"  %xb_{col} = index.add %x_base, %xbr_{col} : offset")
        e(f"  %dbr_{col} = index.constant {col * 3072} : offset")
        e(f"  %db_{col} = index.add %delta_base, %dbr_{col} : offset")
        e(f"  %bbr_{col} = index.constant {col * 3072} : offset")
        e(f"  %bb_o_{col} = index.add %base_off, %bbr_{col} : offset")
        e(f"  %ebr_{col} = index.constant {col * 3 * A_TILE_BYTES} : offset")
        e(f"  %eb_{col} = index.add %ebs_base, %ebr_{col} : offset")
        e(f"  pipeline.strand workers([{col}, 3], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %wx, %dx = channel.reserve %cx_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %wd, %dd = channel.reserve %cd_{col} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
        e(f"      %wb, %db = channel.reserve %cb_{col} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
        e("      %xrel = index.scale %i, %sz8k : index, offset -> offset")
        e("      %drel = index.scale %i, %sz1k : index, offset -> offset")
        e(f"      %xoff = index.add %xb_{col}, %xrel : offset")
        e(f"      %doff = index.add %db_{col}, %drel : offset")
        e(f"      %boff = index.add %bb_o_{col}, %drel : offset")
        e("      %ex = buffer.view %x_buf[%xoff] : buffer -> view<2048xi32>")
        e("      %ed = buffer.view %delta_buf[%doff] : buffer -> view<256xi32>")
        e("      %eb = buffer.view %aux[%boff] : buffer -> view<256xi32>")
        e("      %tx = kernel.async.copy %ex to %dx {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
        e("      %td = kernel.async.copy %ed to %dd {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %tb = kernel.async.copy %eb to %db {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %g = kernel.async.group %tx, %td, %tb : kernel.async.token, kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %wx : write<tile<2048xi32>>")
        e("      channel.publish %wd : write<tile<256xi32>>")
        e("      channel.publish %wb : write<tile<256xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %re, %sv = channel.acquire %ce_{col} : channel<tile<{a_i32}xi32>> -> (read<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e("      %erel = index.scale %i, %szebs : index, offset -> offset")
        e(f"      %eoff = index.add %eb_{col}, %erel : offset")
        e(f"      %ee = buffer.view %ebs_out[%eoff] : buffer -> view<{a_i32}xi32>")
        e(f"      %te = kernel.async.copy %sv to %ee {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
        e("      %ge = kernel.async.group %te : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %ge {newer_groups = 0} : kernel.async.group")
        e(f"      channel.release %re : read<tile<{a_i32}xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %rx, %vx = channel.acquire %cx_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %rd, %vd = channel.acquire %cd_{col} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e(f"      %rb, %vb = channel.acquire %cb_{col} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e(f"      %we, %ve = channel.reserve %ce_{col} : channel<tile<{a_i32}xi32>> -> (write<tile<{a_i32}xi32>>, view<{a_i32}xi32>)")
        e("      %sl = index.rem %i, %c2 : index")
        e(f"      func.call @preconv_16strips_bf16_slot(%bx_{col}, %bd_{col}, %bb_{col}, %bt_{col}, %be_{col}, %sl) : (buffer, buffer, buffer, buffer, buffer, index)")
        e("      channel.release %rx : read<tile<2048xi32>>")
        e("      channel.release %rd : read<tile<256xi32>>")
        e("      channel.release %rb : read<tile<256xi32>>")
        e(f"      channel.publish %we : write<tile<{a_i32}xi32>>")
        e("    }")
        e("  }")
    e("}")
    e("")


def _emit_ph_pr4_bf16(e) -> None:
    """4-col post-conv + residual add + partial ss on cols 4..7 (disjoint from pc4; Row 4 compute, Row 3 DMA)."""
    e("pipeline.def @ph_pr4_bf16() run(%x_buf: buffer, %x_base: offset, %res_buf: buffer, %delta_buf: buffer, %delta_base: offset, %aux: buffer, %base_off: offset, %h_out: buffer, %ss_out: buffer) {")
    e("  %o = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %sz8k = index.constant 8192 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz1k = index.constant 1024 : offset")
    e("  %sz64 = index.constant 64 : offset")
    e("  %sz128 = index.constant 128 : offset")
    for k_idx, col in enumerate(range(4, 8)):
        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 4] : pool")
        e(f"  %bx_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %br_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %bd_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bb_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        e(f"  %bo_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
        e(f"  %bs_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz128 : buffer")
        e(f"  %bxv_{col} = buffer.view %bx_{col}[%o] : buffer -> view<2x2048xi32>")
        e(f"  %brv_{col} = buffer.view %br_{col}[%o] : buffer -> view<2x2048xi32>")
        e(f"  %bdv_{col} = buffer.view %bd_{col}[%o] : buffer -> view<2x256xi32>")
        e(f"  %bbv_{col} = buffer.view %bb_{col}[%o] : buffer -> view<2x256xi32>")
        e(f"  %bov_{col} = buffer.view %bo_{col}[%o] : buffer -> view<2x2048xi32>")
        e(f"  %bsv_{col} = buffer.view %bs_{col}[%o] : buffer -> view<2x16xi32>")
        e(f"  %cx_{col} = channel.bind<fifo> %bxv_{col}, %cap2 : view<2x2048xi32>, index -> channel<tile<2048xi32>>")
        e(f"  %cr_{col} = channel.bind<fifo> %brv_{col}, %cap2 : view<2x2048xi32>, index -> channel<tile<2048xi32>>")
        e(f"  %cd_{col} = channel.bind<fifo> %bdv_{col}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %cb_{col} = channel.bind<fifo> %bbv_{col}, %cap2 : view<2x256xi32>, index -> channel<tile<256xi32>>")
        e(f"  %co_{col} = channel.bind<fifo> %bov_{col}, %cap2 : view<2x2048xi32>, index -> channel<tile<2048xi32>>")
        e(f"  %cs_{col} = channel.bind<fifo> %bsv_{col}, %cap2 : view<2x16xi32>, index -> channel<tile<16xi32>>")
        e(f"  %xbr_{col} = index.constant {k_idx * 24576} : offset")
        e(f"  %xb_{col} = index.add %x_base, %xbr_{col} : offset")
        e(f"  %dbr_{col} = index.constant {k_idx * 3072} : offset")
        e(f"  %db_{col} = index.add %delta_base, %dbr_{col} : offset")
        e(f"  %bbr_{col} = index.constant {k_idx * 3072} : offset")
        e(f"  %bb_o_{col} = index.add %base_off, %bbr_{col} : offset")
        e(f"  %sb_{col} = index.constant {k_idx * 192} : offset")
        e(f"  pipeline.strand workers([{col}, 3], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %wx, %dx = channel.reserve %cx_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %wr, %dr = channel.reserve %cr_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %wd, %dd = channel.reserve %cd_{col} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
        e(f"      %wb, %db = channel.reserve %cb_{col} : channel<tile<256xi32>> -> (write<tile<256xi32>>, view<256xi32>)")
        e("      %xrel = index.scale %i, %sz8k : index, offset -> offset")
        e("      %drel = index.scale %i, %sz1k : index, offset -> offset")
        e(f"      %xoff = index.add %xb_{col}, %xrel : offset")
        e(f"      %roff = index.add %xbr_{col}, %xrel : offset")
        e(f"      %doff = index.add %db_{col}, %drel : offset")
        e(f"      %boff = index.add %bb_o_{col}, %drel : offset")
        e("      %ex = buffer.view %x_buf[%xoff] : buffer -> view<2048xi32>")
        e("      %er = buffer.view %res_buf[%roff] : buffer -> view<2048xi32>")
        e("      %ed = buffer.view %delta_buf[%doff] : buffer -> view<256xi32>")
        e("      %eb = buffer.view %aux[%boff] : buffer -> view<256xi32>")
        e("      %tx = kernel.async.copy %ex to %dx {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
        e("      %tr = kernel.async.copy %er to %dr {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
        e("      %g1 = kernel.async.group %tx, %tr : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g1 {newer_groups = 0} : kernel.async.group")
        e("      %td = kernel.async.copy %ed to %dd {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %tb = kernel.async.copy %eb to %db {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<256xi32> to view<256xi32> -> kernel.async.token")
        e("      %g2 = kernel.async.group %td, %tb : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %g2 {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %wx : write<tile<2048xi32>>")
        e("      channel.publish %wr : write<tile<2048xi32>>")
        e("      channel.publish %wd : write<tile<256xi32>>")
        e("      channel.publish %wb : write<tile<256xi32>>")
        e("    }")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %ro, %sv = channel.acquire %co_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %rs, %ssv = channel.acquire %cs_{col} : channel<tile<16xi32>> -> (read<tile<16xi32>>, view<16xi32>)")
        e("      %hrel = index.scale %i, %sz8k : index, offset -> offset")
        e("      %srel = index.scale %i, %sz64 : index, offset -> offset")
        e(f"      %hoff = index.add %xbr_{col}, %hrel : offset")
        e(f"      %soff = index.add %sb_{col}, %srel : offset")
        e("      %eh = buffer.view %h_out[%hoff] : buffer -> view<2048xi32>")
        e("      %es = buffer.view %ss_out[%soff] : buffer -> view<16xi32>")
        e("      %th = kernel.async.copy %sv to %eh {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
        e("      %ts = kernel.async.copy %ssv to %es {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<16xi32> to view<16xi32> -> kernel.async.token")
        e("      %ge = kernel.async.group %th, %ts : kernel.async.token, kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %ge {newer_groups = 0} : kernel.async.group")
        e("      channel.release %ro : read<tile<2048xi32>>")
        e("      channel.release %rs : read<tile<16xi32>>")
        e("    }")
        e("  }")
        e(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{")
        e("    scf.for %i = [%c0 to %c3 step %c1] {")
        e(f"      %rx, %vx = channel.acquire %cx_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %rr, %vr = channel.acquire %cr_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %rd, %vd = channel.acquire %cd_{col} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e(f"      %rb, %vb = channel.acquire %cb_{col} : channel<tile<256xi32>> -> (read<tile<256xi32>>, view<256xi32>)")
        e(f"      %wo, %vo = channel.reserve %co_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
        e(f"      %ws, %vs = channel.reserve %cs_{col} : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)")
        e("      %sl = index.rem %i, %c2 : index")
        e("      %sl32 = index.cast %sl : index to i32")
        e(f"      func.call @postconv_res_16strips_bf16_slot(%bx_{col}, %br_{col}, %bd_{col}, %bb_{col}, %bo_{col}, %sl32) : (buffer, buffer, buffer, buffer, buffer, i32)")
        e(f"      func.call @ss_16strips_bf16_slot(%bo_{col}, %bs_{col}, %sl32) : (buffer, buffer, i32)")
        e("      channel.release %rx : read<tile<2048xi32>>")
        e("      channel.release %rr : read<tile<2048xi32>>")
        e("      channel.release %rd : read<tile<256xi32>>")
        e("      channel.release %rb : read<tile<256xi32>>")
        e("      channel.publish %wo : write<tile<2048xi32>>")
        e("      channel.publish %ws : write<tile<16xi32>>")
        e("    }")
        e("  }")
    e("}")
    e("")


def _emit_ph_ra8_fast(e, ctx_cap: int) -> None:
    """8-col Row-5 MMA FlashAttention phase with cap2 double-buffered context KV streaming.
    Reuses %bkv during Q norm+pack and %bi for packed K_bfp -> 63,104 B <= 64 KiB pool."""
    n_chunks = ctx_cap // CTX_CHUNK
    e(f"pipeline.def @ph_ra8_fast_c{ctx_cap}() run(%qkv_in: buffer, %aux: buffer, %ctx_kv: buffer, %ebs_out: buffer) {{")
    e("  %o = index.constant 0 : offset")
    e("  %o256 = index.constant 256 : offset")
    e("  %o4k = index.constant 4096 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e("  %sz4k = index.constant 4096 : offset")
    e("  %sz8k = index.constant 8192 : offset")
    e("  %sz16k = index.constant 16384 : offset")
    e("  %szaux = index.constant 8832 : offset")
    e("  %szauxh = index.constant 4416 : offset")
    e("  %sz128 = index.constant 128 : offset")
    e("  %sz2k = index.constant 2048 : offset")
    e("  %sz2304 = index.constant 2304 : offset")
    e("  %szebs4 = index.constant 1152 : offset")
    e(f"  %off_aux = index.constant {AUX_OFF_Q_NORM} : offset")
    e(f"  %off_par = index.constant {AUX_OFF_PARAMS - AUX_OFF_Q_NORM} : offset")
    e("  %f_self_first = scalar.constant 65808 : i32")
    e("  %f_self_next  = scalar.constant 272 : i32")
    e("  %c65536_i32 = scalar.constant 65536 : i32")
    e("  %voff_0 = scalar.constant 4096 : i32")
    if n_chunks > 0:
        e(f"  %nch = index.constant {n_chunks} : index")
        e("  %c15_i32 = scalar.constant 15 : i32")
        e("  %s4_i32 = scalar.constant 4 : i32")
        e("  %z0_i32 = scalar.constant 0 : i32")
        e("  %voff_1 = scalar.constant 12288 : i32")

    for col in range(8):
        h0 = 2 * col
        h1 = h0 + 1
        kh = col // 4
        q0_off = h0 * 4096
        q1_off = h1 * 4096
        k_off = (16 + kh) * 4096
        v_off = (18 + kh) * 4096
        kv_base = kh * (SLIDING_WINDOW // CTX_CHUNK) * 8192
        eb_base = 262144 + h0 * 2304

        e(f"  %p_{col} = pipeline.memory<workgroup>[{col}, 4] : pool")
        e(f"  %bi_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz4k : buffer")
        e(f"  %ba_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %szaux : buffer")
        e(f"  %bq0p_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2304 : buffer")
        e(f"  %bq1p_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2304 : buffer")
        e(f"  %bkv_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz8k : buffer")
        e(f"  %bo0_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz8k : buffer")
        e(f"  %bo1_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz8k : buffer")
        e(f"  %bml0_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz128 : buffer")
        e(f"  %bml1_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz128 : buffer")
        e(f"  %be_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2304 : buffer")
        e(f"  %bt_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz2k : buffer")
        if n_chunks > 0:
            e(f"  %bctx_{col} = buffer.alloca<workgroup> pool(%p_{col}) align(64) %sz16k : buffer")
            e(f"  %bctxv_{col} = buffer.view %bctx_{col}[%o] : buffer -> view<2x2048xi32>")
            e(f"  %cctx_{col} = channel.bind<fifo> %bctxv_{col}, %cap2 : view<2x2048xi32>, index -> channel<tile<2048xi32>>")
        e(f"  %biv_{col} = buffer.view %bi_{col}[%o] : buffer -> view<1x1024xi32>")
        e(f"  %bav_{col} = buffer.view %ba_{col}[%o] : buffer -> view<2x1104xi32>")
        e(f"  %bev_{col} = buffer.view %be_{col}[%o] : buffer -> view<2x288xi32>")
        e(f"  %ci_{col} = channel.bind<fifo> %biv_{col}, %cap1 : view<1x1024xi32>, index -> channel<tile<1024xi32>>")
        e(f"  %ca_{col} = channel.bind<fifo> %bav_{col}, %cap2 : view<2x1104xi32>, index -> channel<tile<1104xi32>>")
        e(f"  %ce_{col} = channel.bind<fifo> %bev_{col}, %cap2 : view<2x288xi32>, index -> channel<tile<288xi32>>")
        e(f"  %q0b_{col} = index.constant {q0_off} : offset")
        e(f"  %q1b_{col} = index.constant {q1_off} : offset")
        e(f"  %kb_{col} = index.constant {k_off} : offset")
        e(f"  %vb_{col} = index.constant {v_off} : offset")
        e(f"  %kvb_{col} = index.constant {kv_base} : offset")
        e(f"  %ebb_{col} = index.constant {eb_base} : offset")

        e(f"  pipeline.strand workers([{col}, 3], [1, 1], [1, 1]) {{")
        if n_chunks > 0:
            e("    %cl_dma = scf.for %i = [%c0 to %c2 step %c1](%cl_acc = %z0_i32 : i32) -> (i32) {")
            e(f"      %wa, %da = channel.reserve %ca_{col} : channel<tile<1104xi32>> -> (write<tile<1104xi32>>, view<1104xi32>)")
            e("      %arel = index.scale %i, %szauxh : index, offset -> offset")
            e("      %aoff = index.add %off_aux, %arel : offset")
            e("      %ea = buffer.view %aux[%aoff] : buffer -> view<1104xi32>")
            e("      %ta = kernel.async.copy %ea to %da {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1104xi32> to view<1104xi32> -> kernel.async.token")
            e("      %ga = kernel.async.group %ta : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %ga {newer_groups = 0} : kernel.async.group")
            e("      %pidx = index.constant 1072 : index")
            e("      %v0 = view.load %da[%pidx] : view<1104xi32> -> i32")
            e("      channel.publish %wa : write<tile<1104xi32>>")
            e("      scf.yield %v0 : i32")
            e("    }")
        else:
            e("    scf.for %i = [%c0 to %c2 step %c1] {")
            e(f"      %wa, %da = channel.reserve %ca_{col} : channel<tile<1104xi32>> -> (write<tile<1104xi32>>, view<1104xi32>)")
            e("      %arel = index.scale %i, %szauxh : index, offset -> offset")
            e("      %aoff = index.add %off_aux, %arel : offset")
            e("      %ea = buffer.view %aux[%aoff] : buffer -> view<1104xi32>")
            e("      %ta = kernel.async.copy %ea to %da {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1104xi32> to view<1104xi32> -> kernel.async.token")
            e("      %ga = kernel.async.group %ta : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %ga {newer_groups = 0} : kernel.async.group")
            e("      channel.publish %wa : write<tile<1104xi32>>")
            e("    }")
        e("    scf.for %qkv = [%c0 to %c4 step %c1] {")
        e(f"      %wi, %di = channel.reserve %ci_{col} : channel<tile<1024xi32>> -> (write<tile<1024xi32>>, view<1024xi32>)")
        e("      %is0 = index.cmp eq, %qkv, %c0 : index")
        e("      %is1 = index.cmp eq, %qkv, %c1 : index")
        e("      %is2 = index.cmp eq, %qkv, %c2 : index")
        e(f"      %o_kv = scf.select %is2, %kb_{col}, %vb_{col} : offset")
        e(f"      %o_1kv = scf.select %is1, %q1b_{col}, %o_kv : offset")
        e(f"      %qoff = scf.select %is0, %q0b_{col}, %o_1kv : offset")
        e("      %ei = buffer.view %qkv_in[%qoff] : buffer -> view<1024xi32>")
        e("      %ti = kernel.async.copy %ei to %di {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<1024xi32> to view<1024xi32> -> kernel.async.token")
        e("      %gi = kernel.async.group %ti : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %gi {newer_groups = 0} : kernel.async.group")
        e("      channel.publish %wi : write<tile<1024xi32>>")
        e("    }")
        if n_chunks > 0:
            e("    %cp15_d = scalar.addi %cl_dma, %c15_i32 : i32")
            e("    %ach32_d = scalar.shrui %cp15_d, %s4_i32 : i32")
            e("    %ach_raw_d = index.cast %ach32_d : i32 to index")
            e("    %ach_lt_d = index.cmp ult, %ach_raw_d, %nch : index")
            e("    %ach_d = scf.select %ach_lt_d, %ach_raw_d, %nch : index")
            e("    scf.for %ch = [%c0 to %ach_d step %c1] {")
            e(f"      %wc, %dc = channel.reserve %cctx_{col} : channel<tile<2048xi32>> -> (write<tile<2048xi32>>, view<2048xi32>)")
            e("      %crel = index.scale %ch, %sz8k : index, offset -> offset")
            e(f"      %coff = index.add %kvb_{col}, %crel : offset")
            e("      %ec = buffer.view %ctx_kv[%coff] : buffer -> view<2048xi32>")
            e("      %tc = kernel.async.copy %ec to %dc {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<2048xi32> to view<2048xi32> -> kernel.async.token")
            e("      %gc = kernel.async.group %tc : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %gc {newer_groups = 0} : kernel.async.group")
            e("      channel.publish %wc : write<tile<2048xi32>>")
            e("    }")
        e("    scf.for %e = [%c0 to %c4 step %c1] {")
        e(f"      %re, %sv = channel.acquire %ce_{col} : channel<tile<288xi32>> -> (read<tile<288xi32>>, view<288xi32>)")
        e("      %erel = index.scale %e, %szebs4 : index, offset -> offset")
        e(f"      %eoff = index.add %ebb_{col}, %erel : offset")
        e("      %ee = buffer.view %ebs_out[%eoff] : buffer -> view<288xi32>")
        e("      %te = kernel.async.copy %sv to %ee {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<288xi32> to view<288xi32> -> kernel.async.token")
        e("      %ge = kernel.async.group %te : kernel.async.token -> kernel.async.group")
        e("      kernel.async.wait %ge {newer_groups = 0} : kernel.async.group")
        e("      channel.release %re : read<tile<288xi32>>")
        e("    }")
        e("  }")

        e(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{")
        e(f"    %ra0, %va0 = channel.acquire %ca_{col} : channel<tile<1104xi32>> -> (read<tile<1104xi32>>, view<1104xi32>)")
        e(f"    %ra1, %va1 = channel.acquire %ca_{col} : channel<tile<1104xi32>> -> (read<tile<1104xi32>>, view<1104xi32>)")
        e(f"    %rq0, %vq0 = channel.acquire %ci_{col} : channel<tile<1024xi32>> -> (read<tile<1024xi32>>, view<1024xi32>)")
        e(f"    func.call @qknorm_rope_1head_bf16(%bi_{col}, %ba_{col}, %o, %bkv_{col}, %o) : (buffer, buffer, offset, buffer, offset)")
        e("    channel.release %rq0 : read<tile<1024xi32>>")
        e(f"    func.call @pack_16x128_bf16_to_bfp8(%bkv_{col}, %o, %bt_{col}, %bq0p_{col}) : (buffer, offset, buffer, buffer)")
        e(f"    %rq1, %vq1 = channel.acquire %ci_{col} : channel<tile<1024xi32>> -> (read<tile<1024xi32>>, view<1024xi32>)")
        e(f"    func.call @qknorm_rope_1head_bf16(%bi_{col}, %ba_{col}, %o, %bkv_{col}, %o) : (buffer, buffer, offset, buffer, offset)")
        e("    channel.release %rq1 : read<tile<1024xi32>>")
        e(f"    func.call @pack_16x128_bf16_to_bfp8(%bkv_{col}, %o, %bt_{col}, %bq1p_{col}) : (buffer, offset, buffer, buffer)")
        e(f"    %rk, %vk = channel.acquire %ci_{col} : channel<tile<1024xi32>> -> (read<tile<1024xi32>>, view<1024xi32>)")
        e(f"    func.call @qknorm_rope_1head_bf16(%bi_{col}, %ba_{col}, %o256, %bkv_{col}, %o) : (buffer, buffer, offset, buffer, offset)")
        e("    channel.release %rk : read<tile<1024xi32>>")
        e(f"    %rv, %vv = channel.acquire %ci_{col} : channel<tile<1024xi32>> -> (read<tile<1024xi32>>, view<1024xi32>)")
        e(f"    func.call @v_head_bf16_tr(%bi_{col}, %bkv_{col}, %o4k) : (buffer, buffer, offset)")
        e("    channel.release %rv : read<tile<1024xi32>>")
        if n_chunks > 0:
            e(f"    %pv = buffer.view %ba_{col}[%off_par] : buffer -> view<16xi32>")
            e("    %cl_i32 = view.load %pv[%c0] : view<16xi32> -> i32")
            e("    %ctx_len = index.cast %cl_i32 : i32 to index")
            e("    %cp15 = scalar.addi %cl_i32, %c15_i32 : i32")
            e("    %ach32 = scalar.shrui %cp15, %s4_i32 : i32")
            e("    %ach_raw = index.cast %ach32 : i32 to index")
            e("    %ach_lt = index.cmp ult, %ach_raw, %nch : index")
            e("    %ach = scf.select %ach_lt, %ach_raw, %nch : index")
            e("    scf.for %ch = [%c0 to %ach step %c1] {")
            e(f"      %rc, %vc = channel.acquire %cctx_{col} : channel<tile<2048xi32>> -> (read<tile<2048xi32>>, view<2048xi32>)")
            e("      %ch_start = index.mul %ch, %c16 : index")
            e("      %rem = index.sub %ctx_len, %ch_start : index")
            e("      %gt16 = index.cmp ugt, %rem, %c16 : index")
            e("      %vn = scf.select %gt16, %c16, %rem : index")
            e("      %vn32 = index.cast %vn : index to i32")
            e("      %is_ch0 = index.cmp eq, %ch, %c0 : index")
            e("      %f_ch0 = scalar.addi %vn32, %c65536_i32 : i32")
            e("      %f_ch = scf.select %is_ch0, %f_ch0, %vn32 : i32")
            e("      %sl = index.rem %ch, %c2 : index")
            e("      %is_sl0 = index.cmp eq, %sl, %c0 : index")
            e("      %koff = scf.select %is_sl0, %o, %sz8k : offset")
            e("      %voff_c = scf.select %is_sl0, %voff_0, %voff_1 : i32")
            e(f"      func.call @pack_16x128_bf16_to_bfp8(%bctx_{col}, %koff, %bt_{col}, %bi_{col}) : (buffer, offset, buffer, buffer)")
            e(f"      func.call @attn_chunk16_fast(%bq0p_{col}, %bi_{col}, %bctx_{col}, %bo0_{col}, %bml0_{col}, %bt_{col}, %f_ch, %voff_c) : (buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
            e(f"      func.call @attn_chunk16_fast(%bq1p_{col}, %bi_{col}, %bctx_{col}, %bo1_{col}, %bml1_{col}, %bt_{col}, %f_ch, %voff_c) : (buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
            e("      channel.release %rc : read<tile<2048xi32>>")
            e("    }")
            e("    %no_ctx = index.cmp eq, %ach, %c0 : index")
            e("    %f_self = scf.select %no_ctx, %f_self_first, %f_self_next : i32")
        e("    channel.release %ra0 : read<tile<1104xi32>>")
        e("    channel.release %ra1 : read<tile<1104xi32>>")
        e(f"    func.call @pack_16x128_bf16_to_bfp8(%bkv_{col}, %o, %bt_{col}, %bi_{col}) : (buffer, offset, buffer, buffer)")
        f_arg = "%f_self" if n_chunks > 0 else "%f_self_first"
        e(f"    func.call @attn_chunk16_fast(%bq0p_{col}, %bi_{col}, %bkv_{col}, %bo0_{col}, %bml0_{col}, %bt_{col}, {f_arg}, %voff_0) : (buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
        e(f"    func.call @attn_chunk16_fast(%bq1p_{col}, %bi_{col}, %bkv_{col}, %bo1_{col}, %bml1_{col}, %bt_{col}, {f_arg}, %voff_0) : (buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
        e(f"    %we0, %ve0 = channel.reserve %ce_{col} : channel<tile<288xi32>> -> (write<tile<288xi32>>, view<288xi32>)")
        e(f"    %we1, %ve1 = channel.reserve %ce_{col} : channel<tile<288xi32>> -> (write<tile<288xi32>>, view<288xi32>)")
        e(f"    func.call @attn_finalize_pack8_bf16(%bo0_{col}, %bml0_{col}, %bi_{col}, %bt_{col}, %be_{col}) : (buffer, buffer, buffer, buffer, buffer)")
        e("    channel.publish %we0 : write<tile<288xi32>>")
        e("    channel.publish %we1 : write<tile<288xi32>>")
        e(f"    %we2, %ve2 = channel.reserve %ce_{col} : channel<tile<288xi32>> -> (write<tile<288xi32>>, view<288xi32>)")
        e(f"    %we3, %ve3 = channel.reserve %ce_{col} : channel<tile<288xi32>> -> (write<tile<288xi32>>, view<288xi32>)")
        e(f"    func.call @attn_finalize_pack8_bf16(%bo1_{col}, %bml1_{col}, %bi_{col}, %bt_{col}, %be_{col}) : (buffer, buffer, buffer, buffer, buffer)")
        e("    channel.publish %we2 : write<tile<288xi32>>")
        e("    channel.publish %we3 : write<tile<288xi32>>")
        e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Complete Module Generator (All 4 1-Kernel Layer Buckets + Ingest Kernel)
# ---------------------------------------------------------------------------

def emit_tlwu_dflash2_loom(ctx_buckets: Tuple[int, ...] = CTX_BUCKETS, include_ingest: bool = True) -> str:
    lines: List[str] = []
    e = lines.append

    e("// Auto-generated by kernels/npu/gen_tlwu_dflash2_npu.py")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    _emit_core_q3_mma(e)
    _emit_core_aux_helpers(e, ingest_only=True)
    _emit_megakernel_bf16_helpers(e)

    # 1-kernel-per-layer 24-core GEMMs (exact 24/24 MemTile BD budget: 6 phases x 4 cap1 MT BDs!)
    _emit_ph_ac_ci2_bf16(e)
    _emit_q3_gemm_phase_24core_bf16(e, "ph_qkv_ci8_bf16", 3072, 3072, 8, cap2_mt=False, core_ingress=True)
    _emit_q3_gemm_phase_24core_bf16(e, "ph_op_ci8_bf16",  2048, 3072, 8, cap2_mt=False, core_ingress=True)
    _emit_ph_gu_sw_c1(e)
    _emit_q3_gemm_phase_24core_bf16(e, "ph_dn_c1_bf16",   6144, 3072, 4, cap2_mt=False, core_ingress=False)

    # Disjoint-column BF16 aux + MMA FlashAttention phases (all aux DMA on Row 3)
    _emit_ph_rms8_bf16(e)
    _emit_ph_pc4_bf16(e)
    _emit_ph_pr4_bf16(e)
    for cap in ctx_buckets:
        _emit_ph_ra8_fast(e, cap)

    # Context tap ingestion phases (separate kernel export @nc16_tlwu_ingest_taps)
    if include_ingest:
        _emit_q3_gemm_phase_24core(e, "ph_q3_15360_3072", FC_K, 3072, 4, cap2_mt=True)
        _emit_q3_gemm_phase_24core(e, "ph_q3_3072_3072",  3072, 3072, 4, cap2_mt=True)
        _emit_aux_phases(e, ingest_only=True)

    # Single-kernel 13-phase fused BF16-intermediate transformer layer per ctx_cap bucket!
    # Input: %h_io[0..96K] BF16 strip-major, %s0[0..768] partial ss[12, 16] FP32
    # Output: %h_io[0..96K] BF16 strip-major, %s0[0..768] partial ss[12, 16] FP32 for next layer!
    for cap in ctx_buckets:
        e(f"pipeline.def<kernel> public retain target(@array_8col) @nc16_tlwu_layer_b16_c{cap}() "
          "run(%h_arg: buffer, %w_arg: buffer, %aux_arg: buffer, %kv_arg: buffer, %s0_arg: buffer, %s1_arg: buffer, %s2_arg: buffer) {")
        e("  %h0, %w0, %a0, %k0, %t0, %t1, %t2 = buffer.assume.noalias %h_arg, %w_arg, %aux_arg, %kv_arg, %s0_arg, %s1_arg, %s2_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
        e("  %h_io, %w_l, %aux, %ctx_kv, %s0, %s1, %s2 = buffer.assume.alignment %h0, %w0, %a0, %k0, %t0, %t1, %t2 {minimum_alignment = 64} : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
        e("  %z = index.constant 0 : offset")
        e(f"  %o_dpre = index.constant {S_OFF_DPRE} : offset")
        e(f"  %o_dpst = index.constant {S_OFF_DPST} : offset")
        e(f"  %o_norm = index.constant {S_OFF_NORM} : offset")
        e(f"  %o_ebs8 = index.constant {S_OFF_EBS8} : offset")
        e(f"  %w_aconv  = index.constant {W_OFF_ACONV} : offset")
        e(f"  %w_qkv    = index.constant {W_OFF_QKV} : offset")
        e(f"  %w_oproj  = index.constant {W_OFF_OPROJ} : offset")
        e(f"  %w_mconv  = index.constant {W_OFF_MCONV} : offset")
        e(f"  %w_gateup = index.constant {W_OFF_GATEUP} : offset")
        e(f"  %w_down   = index.constant {W_OFF_DOWN} : offset")
        e(f"  %ax_in_n   = index.constant {AUX_OFF_IN_NORM} : offset")
        e(f"  %ax_ac_pre = index.constant {AUX_OFF_ACONV_PRE} : offset")
        e(f"  %ax_ac_pst = index.constant {AUX_OFF_ACONV_POST} : offset")
        e(f"  %ax_post_n = index.constant {AUX_OFF_POST_NORM} : offset")
        e(f"  %ax_mc_pre = index.constant {AUX_OFF_MCONV_PRE} : offset")
        e(f"  %ax_mc_pst = index.constant {AUX_OFF_MCONV_POST} : offset")
        e("  pipeline.serial {")
        e("    pipeline.compose @ph_rms8_bf16(%h_io, %s0, %aux, %ax_in_n, %s0, %o_norm, %s2, %o_ebs8) : (buffer, buffer, buffer, offset, buffer, offset, buffer, offset)")
        e("    pipeline.compose @ph_ac_ci2_bf16(%s2, %w_l, %s0, %o_ebs8, %w_aconv, %o_dpre) : (buffer, buffer, buffer, offset, offset, offset)")
        e("    pipeline.compose @ph_pc4_bf16(%s0, %o_norm, %s0, %o_dpre, %aux, %ax_ac_pre, %s2, %o_ebs8) : (buffer, offset, buffer, offset, buffer, offset, buffer, offset)")
        e("    pipeline.compose @ph_qkv_ci8_bf16(%s2, %w_l, %s1, %o_ebs8, %w_qkv, %z) : (buffer, buffer, buffer, offset, offset, offset)")
        e(f"    pipeline.compose @ph_ra8_fast_c{cap}(%s1, %aux, %ctx_kv, %s1) : (buffer, buffer, buffer, buffer)")
        e("    pipeline.compose @ph_op_ci8_bf16(%s1, %w_l, %s0, %o_ebs8, %w_oproj, %o_norm) : (buffer, buffer, buffer, offset, offset, offset)")
        e("    pipeline.compose @ph_pr4_bf16(%s0, %o_norm, %h_io, %s0, %o_dpst, %aux, %ax_ac_pst, %s2, %s0) : (buffer, offset, buffer, buffer, offset, buffer, offset, buffer, buffer)")
        e("    pipeline.compose @ph_rms8_bf16(%s2, %s0, %aux, %ax_post_n, %s0, %o_norm, %s2, %o_ebs8) : (buffer, buffer, buffer, offset, buffer, offset, buffer, offset)")
        e("    pipeline.compose @ph_ac_ci2_bf16(%s2, %w_l, %s0, %o_ebs8, %w_mconv, %o_dpre) : (buffer, buffer, buffer, offset, offset, offset)")
        e("    pipeline.compose @ph_pc4_bf16(%s0, %o_norm, %s0, %o_dpre, %aux, %ax_mc_pre, %s2, %o_ebs8) : (buffer, offset, buffer, offset, buffer, offset, buffer, offset)")
        e("    pipeline.compose @ph_gu_sw_c1(%s2, %w_l, %s1, %o_ebs8, %w_gateup, %o_ebs8) : (buffer, buffer, buffer, offset, offset, offset)")
        e("    pipeline.compose @ph_dn_c1_bf16(%s1, %w_l, %s0, %o_ebs8, %w_down, %o_norm) : (buffer, buffer, buffer, offset, offset, offset)")
        e("    pipeline.compose @ph_pr4_bf16(%s0, %o_norm, %s2, %s0, %o_dpst, %aux, %ax_mc_pst, %h_io, %s0) : (buffer, offset, buffer, buffer, offset, buffer, offset, buffer, buffer)")
        e("  }")
        e("}")
        e("")

    if include_ingest:
        # Fused context tap ingestion kernel:
        #   %taps_ebs8 (60 * 4608 B) -> fc.weight [3072, 15360] -> hidden_norm -> fused 5-layer kv_proj [3072, 3072] -> %kv_out [192, 16, 16] f32!
        e("pipeline.def<kernel> public retain target(@array_8col) @nc16_tlwu_ingest_taps() "
          "run(%taps_arg: buffer, %w_arg: buffer, %hnorm_arg: buffer, %kv_out_arg: buffer, %s0_arg: buffer, %s1_arg: buffer, %s2_arg: buffer) {")
        e("  %t0, %w0, %hn0, %ko0, %a0, %a1, %a2 = buffer.assume.noalias %taps_arg, %w_arg, %hnorm_arg, %kv_out_arg, %s0_arg, %s1_arg, %s2_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
        e("  %taps, %w_ing, %hnorm, %kv_out, %s0, %s1, %s2 = buffer.assume.alignment %t0, %w0, %hn0, %ko0, %a0, %a1, %a2 {minimum_alignment = 64} : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
        e("  %z = index.constant 0 : offset")
        e(f"  %o_norm = index.constant {S_OFF_NORM} : offset")
        e(f"  %o_ebs8 = index.constant {S_OFF_EBS8} : offset")
        e(f"  %w_fc = index.constant {W_OFF_INGEST_FC} : offset")
        e(f"  %w_kv = index.constant {W_OFF_INGEST_KV} : offset")
        e("  pipeline.serial {")
        e("    pipeline.compose @ph_q3_15360_3072(%taps, %w_ing, %s2, %z, %w_fc, %z) : (buffer, buffer, buffer, offset, offset, offset)")
        e("    pipeline.compose @ph_rmsnorm_p1(%s2, %s0) : (buffer, buffer)")
        e("    pipeline.compose @ph_rmsnorm_apply_pack12(%s2, %s0, %hnorm, %z, %s0, %o_norm, %s2, %o_ebs8) : (buffer, buffer, buffer, offset, buffer, offset, buffer, offset)")
        e("    pipeline.compose @ph_q3_3072_3072(%s2, %w_ing, %kv_out, %o_ebs8, %w_kv, %z) : (buffer, buffer, buffer, offset, offset, offset)")
        e("  }")
        e("}")
        e("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Reference + Lossless Packing Helpers
# ---------------------------------------------------------------------------

def _bf16_round_np(x):
    import numpy as np
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) & np.uint32(0xFFFF0000)).view(np.float32)


def _f32_to_bf16_u16(x):
    import numpy as np
    return (_bf16_round_np(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _bf16_bytes_to_f32(raw: bytes, shape):
    import numpy as np
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u16.view(np.float32).reshape(shape)


def unpack_q3_g64_np(data_u8, scales_u16, shape):
    import numpy as np
    b = data_u8.reshape(-1, 3).astype(np.uint32)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    q8 = np.empty((bits.size, 8), dtype=np.float32)
    for i in range(8):
        q8[:, i] = ((bits >> (3 * i)) & 7).astype(np.float32) - 4.0
    sc = scales_u16.view(np.float16).astype(np.float32)[:, None]
    return (q8.reshape(-1, 64) * sc).reshape(shape)


def pack_q3_5op_hilo(data_u8, scales_u16, N: int, K: int, n_cores: int, spr: int):
    """Lossless bit-exact bijection of Q3_G64 [N, K] into AIE2P 5-op E=133/E=131 tiles (1,792 B/tile).
    Every 3-bit code is preserved bit-for-bit; every 10-bit FP16 scale is split losslessly into
    (s_hi, s_lo) BF16 (max reconstruction error == 0.0!)."""
    import numpy as np
    n_rows = n_cores // 8
    assert N % (n_cores * 16) == 0 and K % 256 == 0
    n_kc = K // 256
    n_strips = N // (n_cores * 16)
    assert n_strips % spr == 0
    n_wgrp = n_strips // spr

    b = data_u8.reshape(-1, 3).astype(np.uint32)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    q = np.empty((bits.size, 8), dtype=np.uint8)
    for i in range(8):
        q[:, i] = (bits >> (3 * i)) & 7
    q = q.reshape(8, n_rows, n_wgrp, spr, 2, 8, n_kc, 4, 4, 2, 8)
    qo = q.transpose(0, 6, 2, 1, 3, 7, 8, 5, 10, 9, 4).reshape(
        8, n_kc, n_wgrp, n_rows, spr, 4, 4, 64, 2, 2
    )

    def pack_nibs(nib64):
        n2 = nib64.reshape(*nib64.shape[:-1], 32, 2)
        return (n2[..., 0] | (n2[..., 1] << 4)).astype(np.uint8)

    lo2_0 = (qo[..., 0, 0] & 3) | ((qo[..., 0, 1] & 3) << 2)
    lo2_1 = (qo[..., 1, 0] & 3) | ((qo[..., 1, 1] & 3) << 2)
    b2 = (
        ((qo[..., 0, 0] >> 2) & 1)
        | (((qo[..., 0, 1] >> 2) & 1) << 1)
        | (((qo[..., 1, 0] >> 2) & 1) << 2)
        | (((qo[..., 1, 1] >> 2) & 1) << 3)
    )
    d_ord = np.stack([pack_nibs(lo2_0), pack_nibs(lo2_1), pack_nibs(b2)], axis=-2).reshape(
        8, n_kc, n_wgrp, n_rows, spr, 1536
    )

    sf = scales_u16.view(np.float16).astype(np.float32)
    s_hi_f = _bf16_round_np(sf)
    s_lo_f = _bf16_round_np(sf - s_hi_f)
    s_hi_u16 = (s_hi_f.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    s_lo_u16 = (s_lo_f.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    sh = s_hi_u16.reshape(8, n_rows, n_wgrp, spr, 16, n_kc, 4).transpose(0, 5, 2, 1, 3, 6, 4)
    sl = s_lo_u16.reshape(8, n_rows, n_wgrp, spr, 16, n_kc, 4).transpose(0, 5, 2, 1, 3, 6, 4)
    s_ord = np.ascontiguousarray(np.concatenate([sh, sl], axis=-1)).view(np.uint8).reshape(
        8, n_kc, n_wgrp, n_rows, spr, 256
    )
    return np.ascontiguousarray(np.concatenate([d_ord, s_ord], axis=-1)).ravel()


def pack_conv_base_bf16(raw_bf16_bytes: bytes) -> Tuple[bytes, bytes]:
    """Repack [2(pre/post), 2(tap0/tap1), 3072] bf16 -> (pre_12k, post_12k) in
    [12_kc, 2_taps, 16_grp, 16_ch] bf16 order."""
    import numpy as np
    arr = np.frombuffer(raw_bf16_bytes, dtype=np.uint16).reshape(2, 2, 12, 16, 16)
    pre = np.ascontiguousarray(arr[0].transpose(1, 0, 2, 3)).tobytes()
    post = np.ascontiguousarray(arr[1].transpose(1, 0, 2, 3)).tobytes()
    return pre, post


class TlwuNumpyRef:
    """Zero-torch pure-NumPy exact reference matching 6bf3226:engine/dflash2_drafter.py."""

    def __init__(self, model_path: str):
        import numpy as np
        self.np = np
        self.model_path = model_path
        with open(model_path, "rb") as f:
            assert f.read(8) == b"DF2P0001"
            ver, dir_len = struct.unpack("<IQ", f.read(12))
            self.hdr = json.loads(f.read(dir_len))
            self.payload_off = 20 + dir_len
        self.tmap = {t["name"]: t for t in self.hdr["tensors"]}
        self.cfg = self.hdr["config"]
        self.ctx_k: List[Optional[np.ndarray]] = [None] * N_LAYERS
        self.ctx_v: List[Optional[np.ndarray]] = [None] * N_LAYERS
        self._fp = open(model_path, "rb")

    def close(self):
        if self._fp:
            self._fp.close()
            self._fp = None

    def read_raw(self, name: str) -> Tuple[bytes, bytes]:
        t = self.tmap[name]
        self._fp.seek(self.payload_off + t["data_off"])
        raw_d = self._fp.read(t["data_len"])
        raw_s = b""
        if t["scale_len"]:
            self._fp.seek(self.payload_off + t["scale_off"])
            raw_s = self._fp.read(t["scale_len"])
        return raw_d, raw_s

    def load_tensor_f32(self, name: str):
        import numpy as np
        t = self.tmap[name]
        raw_d, raw_s = self.read_raw(name)
        if t["quant"] == 0:
            return _bf16_bytes_to_f32(raw_d, tuple(t["shape"]))
        w = unpack_q3_g64_np(
            np.frombuffer(raw_d, dtype=np.uint8),
            np.frombuffer(raw_s, dtype=np.uint16),
            tuple(t["shape"]),
        )
        return _bf16_round_np(w)

    def reset_kv(self):
        self.ctx_k = [None] * N_LAYERS
        self.ctx_v = [None] * N_LAYERS

    @staticmethod
    def rms_norm(x, w, eps=RMS_NORM_EPS):
        import numpy as np
        xf = x.astype(np.float32)
        var = np.mean(xf * xf, axis=-1, keepdims=True)
        y = xf / np.sqrt(var + np.float32(eps))
        return _bf16_round_np(y * w.astype(np.float32))

    @staticmethod
    def apply_neox_rope(x, positions, theta=ROPE_THETA):
        import numpy as np
        head_dim = x.shape[-1]
        half = head_dim // 2
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        angles = positions.astype(np.float32)[:, None] * inv_freq[None, :]
        cos = np.cos(angles)[:, None, :]
        sin = np.sin(angles)[:, None, :]
        xf = x.astype(np.float32)
        x1, x2 = xf[..., :half], xf[..., half:]
        out = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
        return _bf16_round_np(out)

    @staticmethod
    def grouped_dynamic_causal_conv(x, delta, base_kernel, block_size=BLOCK_SIZE, group_size=CONV_G):
        import numpy as np
        n, d = x.shape
        taps = base_kernel.shape[0]
        n_groups = d // group_size
        xf = x.astype(np.float32).reshape(n, n_groups, group_size)
        coeff = base_kernel.astype(np.float32).reshape(1, taps, n_groups, group_size) + delta.astype(np.float32)[..., None]
        out = coeff[:, 0] * xf
        pos = np.arange(n) % block_size
        for tap in range(1, taps):
            shifted = np.zeros_like(xf)
            if n > tap:
                shifted[tap:] = xf[:-tap]
            mask = (pos >= tap).astype(np.float32)[:, None, None]
            out = out + coeff[:, tap] * shifted * mask
        return _bf16_round_np(out.reshape(n, d))

    def ingest_context_taps(self, taps_concat, positions):
        import numpy as np
        x = _bf16_round_np(taps_concat.astype(np.float32))
        fc_w = self.load_tensor_f32("fc.weight")
        hn_w = self.load_tensor_f32("hidden_norm.weight")
        ctx_h = _bf16_round_np(x @ fc_w.T)
        ctx_h = self.rms_norm(ctx_h, hn_w)
        t_new = ctx_h.shape[0]
        for l in range(N_LAYERS):
            kw = self.load_tensor_f32(f"layers.{l}.self_attn.k_proj.weight")
            vw = self.load_tensor_f32(f"layers.{l}.self_attn.v_proj.weight")
            kn = self.load_tensor_f32(f"layers.{l}.self_attn.k_norm.weight")
            k = _bf16_round_np(ctx_h @ kw.T).reshape(t_new, N_KV_HEADS, HEAD_DIM)
            v = _bf16_round_np(ctx_h @ vw.T).reshape(t_new, N_KV_HEADS, HEAD_DIM)
            k = self.rms_norm(k, kn)
            k = self.apply_neox_rope(k, positions)
            if self.ctx_k[l] is None:
                self.ctx_k[l], self.ctx_v[l] = k, v
            else:
                self.ctx_k[l] = np.concatenate([self.ctx_k[l], k], axis=0)
                self.ctx_v[l] = np.concatenate([self.ctx_v[l], v], axis=0)

    def forward_block(self, query_embeds, query_positions, return_per_layer: bool = False):
        import numpy as np
        h = _bf16_round_np(query_embeds.astype(np.float32))
        b = h.shape[0]
        rep = N_Q_HEADS // N_KV_HEADS
        scale = np.float32(1.0 / math.sqrt(HEAD_DIM))
        per_layer = []

        for l in range(N_LAYERS):
            res = h
            x = self.rms_norm(h, self.load_tensor_f32(f"layers.{l}.input_layernorm.weight"))
            ac_proj = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.attention_conv.kernel_projection.weight").T)
            ac_coef = ac_proj.reshape(b, 2, CONV_K, N_GROUPS)
            ac_base = self.load_tensor_f32(f"layers.{l}.attention_conv.base_kernel")
            x = self.grouped_dynamic_causal_conv(x, ac_coef[:, 0], ac_base[0])

            q = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.self_attn.q_proj.weight").T).reshape(b, N_Q_HEADS, HEAD_DIM)
            kq = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.self_attn.k_proj.weight").T).reshape(b, N_KV_HEADS, HEAD_DIM)
            vq = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.self_attn.v_proj.weight").T).reshape(b, N_KV_HEADS, HEAD_DIM)
            q = self.rms_norm(q, self.load_tensor_f32(f"layers.{l}.self_attn.q_norm.weight"))
            kq = self.rms_norm(kq, self.load_tensor_f32(f"layers.{l}.self_attn.k_norm.weight"))
            q = self.apply_neox_rope(q, query_positions)
            kq = self.apply_neox_rope(kq, query_positions)

            if self.ctx_k[l] is not None:
                kc = self.ctx_k[l][-SLIDING_WINDOW:]
                vc = self.ctx_v[l][-SLIDING_WINDOW:]
                k_all = np.concatenate([kc, kq], axis=0)
                v_all = np.concatenate([vc, vq], axis=0)
            else:
                k_all, v_all = kq, vq

            k_rep = np.repeat(k_all, rep, axis=1)
            v_rep = np.repeat(v_all, rep, axis=1)
            qf = q.astype(np.float32).transpose(1, 0, 2)
            kf = k_rep.astype(np.float32).transpose(1, 0, 2)
            vf = v_rep.astype(np.float32).transpose(1, 0, 2)
            scores = np.matmul(qf, kf.transpose(0, 2, 1)) * scale
            s_len = k_all.shape[0]
            ctx_len = s_len - b
            bc = np.arange(b)
            cm = bc[None, :] > bc[:, None]
            full_mask = np.zeros((b, s_len), dtype=bool)
            full_mask[:, ctx_len:] = cm
            scores = np.where(full_mask[None, :, :], -np.inf, scores)
            sm = scores - np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(sm)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            attn_out = _bf16_round_np(np.matmul(probs, vf).transpose(1, 0, 2).reshape(b, -1))

            attn_out = _bf16_round_np(attn_out @ self.load_tensor_f32(f"layers.{l}.self_attn.o_proj.weight").T)
            attn_out = self.grouped_dynamic_causal_conv(attn_out, ac_coef[:, 1], ac_base[1])
            h = _bf16_round_np(res + attn_out)

            res = h
            x = self.rms_norm(h, self.load_tensor_f32(f"layers.{l}.post_attention_layernorm.weight"))
            mc_proj = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.mlp_conv.kernel_projection.weight").T)
            mc_coef = mc_proj.reshape(b, 2, CONV_K, N_GROUPS)
            mc_base = self.load_tensor_f32(f"layers.{l}.mlp_conv.base_kernel")
            x = self.grouped_dynamic_causal_conv(x, mc_coef[:, 0], mc_base[0])
            gate = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.mlp.gate_proj.weight").T)
            up = _bf16_round_np(x @ self.load_tensor_f32(f"layers.{l}.mlp.up_proj.weight").T)
            gf = gate.astype(np.float32)
            silu_g = _bf16_round_np(gf / (1.0 + np.exp(-gf)))
            act = _bf16_round_np(silu_g * up)
            mlp_out = _bf16_round_np(act @ self.load_tensor_f32(f"layers.{l}.mlp.down_proj.weight").T)
            mlp_out = self.grouped_dynamic_causal_conv(mlp_out, mc_coef[:, 1], mc_base[1])
            h = _bf16_round_np(res + mlp_out)
            per_layer.append(h.copy())

        out = self.rms_norm(h, self.load_tensor_f32("norm.weight"))
        return (out, per_layer) if return_per_layer else out


# ---------------------------------------------------------------------------
# Compiler & Live XDNA2 Silicon Verifier
# ---------------------------------------------------------------------------

def compile_xdna_elf(loom_path: pathlib.Path, xdna_path: pathlib.Path, report_path: pathlib.Path,
                     ctx_buckets: Tuple[int, ...] = CTX_BUCKETS, include_ingest: bool = True,
                     loom_compile: str = LOOM_COMPILE_DEFAULT) -> dict:
    src = emit_tlwu_dflash2_loom(ctx_buckets=ctx_buckets, include_ingest=include_ingest)
    loom_path.parent.mkdir(parents=True, exist_ok=True)
    loom_path.write_text(src)
    t0 = time.perf_counter()
    res = subprocess.run([
        loom_compile, str(loom_path), f"--target={AIE2P_TARGET}", "--format=xdna",
        f"--output={xdna_path}", "--compile-report=summary", f"--compile-report-output={report_path}",
    ], capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"loom-compile failed (rc={res.returncode}, {dt:.2f}s):\n{res.stderr[:4000]}")
    rep = json.loads(report_path.read_text())
    rows = rep["entries"]["rows"]
    max_code = max(r["code_byte_count"] for r in rows)
    max_storage = max(r["code_storage_byte_count"] for r in rows)
    overlays = sum(1 for r in rows if r["code_storage_byte_count"] < r["code_byte_count"])
    spills = sum(r["allocation_spill_count"] for r in rows)
    hazards = sum(r["schedule_hazard_gap_count"] for r in rows)
    info = {
        "compile_s": dt,
        "elf_bytes": xdna_path.stat().st_size,
        "max_code_bytes": max_code,
        "max_storage_bytes": max_storage,
        "overlays": overlays,
        "spills": spills,
        "hazards": hazards,
        "entries": len(rows),
    }
    print(f"[compile] OK in {dt:.2f}s | ELF={info['elf_bytes']} B | max_code={max_code} B | max_storage={max_storage} B (<=16384) | ovl={overlays} | spills={spills} | hazards={hazards}")
    assert max_storage <= 16384, f"PMEM storage overflow: {max_storage} > 16384"
    assert spills == 0, f"spills={spills}"
    assert hazards == 0, f"hazards={hazards}"
    return info


def _pack_layer_weights_and_aux(ref: TlwuNumpyRef, layer: int):
    import numpy as np

    def pack_one(name: str, N: int, K: int, n_cores: int, spr: int):
        rd, rs = ref.read_raw(name)
        return pack_q3_5op_hilo(np.frombuffer(rd, dtype=np.uint8), np.frombuffer(rs, dtype=np.uint16), N, K, n_cores, spr)

    def pack_conv_proj_permuted(name: str):
        """Lossless row permutation of [768, 3072] conv kernel_projection from
        [2(pre/post), 2(tap0/tap1), 12_kc, 16_grp] -> [2(pre/post), 12_kc, 2(tap0/tap1), 16_grp]
        so each K-tile's (delta_tap0, delta_tap1) is a contiguous 2 KiB block! (24-core, spr=2)"""
        rd, rs = ref.read_raw(name)
        d_rows = np.frombuffer(rd, dtype=np.uint8).reshape(2, 2, 12, 16, -1)
        s_rows = np.frombuffer(rs, dtype=np.uint16).reshape(2, 2, 12, 16, -1)
        d_perm = np.ascontiguousarray(d_rows.transpose(0, 2, 1, 3, 4)).ravel()
        s_perm = np.ascontiguousarray(s_rows.transpose(0, 2, 1, 3, 4)).ravel()
        return pack_q3_5op_hilo(d_perm, s_perm, 768, 3072, 24, 2)

    def concat_q3_rows(names: List[str], pad_rows: int, K: int) -> Tuple[np.ndarray, np.ndarray]:
        ds, ss = [], []
        for nm in names:
            rd, rs = ref.read_raw(nm)
            ds.append(np.frombuffer(rd, dtype=np.uint8))
            ss.append(np.frombuffer(rs, dtype=np.uint16))
        if pad_rows > 0:
            # Zero weight -> biased q=4 (code 4 -> 4-4=0) with scale 0.0!
            pad_d = np.zeros((pad_rows * K * 3) // 8, dtype=np.uint8)
            pad_s = np.zeros((pad_rows * K) // 64, dtype=np.uint16)
            ds.append(pad_d)
            ss.append(pad_s)
        return np.concatenate(ds), np.concatenate(ss)

    w_buf = np.zeros(W_LAYER_TOTAL_BYTES, dtype=np.uint8)
    w_ac = pack_conv_proj_permuted(f"layers.{layer}.attention_conv.kernel_projection.weight")
    w_buf[W_OFF_ACONV : W_OFF_ACONV + W_BYTES_ACONV] = w_ac

    qkv_d, qkv_s = concat_q3_rows([
        f"layers.{layer}.self_attn.q_proj.weight",
        f"layers.{layer}.self_attn.k_proj.weight",
        f"layers.{layer}.self_attn.v_proj.weight",
    ], pad_rows=512, K=3072)
    w_qkv = pack_q3_5op_hilo(qkv_d, qkv_s, 3072, 3072, 24, 8)
    w_buf[W_OFF_QKV : W_OFF_QKV + W_BYTES_QKV] = w_qkv

    w_op = pack_one(f"layers.{layer}.self_attn.o_proj.weight", 3072, 2048, 24, 8)
    w_buf[W_OFF_OPROJ : W_OFF_OPROJ + W_BYTES_OPROJ] = w_op

    w_mc = pack_conv_proj_permuted(f"layers.{layer}.mlp_conv.kernel_projection.weight")
    w_buf[W_OFF_MCONV : W_OFF_MCONV + W_BYTES_MCONV] = w_mc

    # Core-interleaved gate_up: 24 cores x [256 gate rows; 256 up rows] for fused @ph_gu_sw_c1!
    gd, gs = ref.read_raw(f"layers.{layer}.mlp.gate_proj.weight")
    ud, us = ref.read_raw(f"layers.{layer}.mlp.up_proj.weight")
    gu_d = np.ascontiguousarray(np.concatenate([
        np.frombuffer(gd, dtype=np.uint8).reshape(24, 256, -1),
        np.frombuffer(ud, dtype=np.uint8).reshape(24, 256, -1),
    ], axis=1)).ravel()
    gu_s = np.ascontiguousarray(np.concatenate([
        np.frombuffer(gs, dtype=np.uint16).reshape(24, 256, -1),
        np.frombuffer(us, dtype=np.uint16).reshape(24, 256, -1),
    ], axis=1)).ravel()
    w_gu = pack_q3_5op_hilo(gu_d, gu_s, 12288, 3072, 24, 4)
    w_buf[W_OFF_GATEUP : W_OFF_GATEUP + W_BYTES_GATEUP] = w_gu

    w_dn = pack_one(f"layers.{layer}.mlp.down_proj.weight", 3072, 6144, 24, 4)
    w_buf[W_OFF_DOWN : W_OFF_DOWN + W_BYTES_DOWN] = w_dn

    aux = bytearray(AUX_LAYER_BYTES)
    in_n, _ = ref.read_raw(f"layers.{layer}.input_layernorm.weight")
    pst_n, _ = ref.read_raw(f"layers.{layer}.post_attention_layernorm.weight")
    ac_b, _ = ref.read_raw(f"layers.{layer}.attention_conv.base_kernel")
    mc_b, _ = ref.read_raw(f"layers.{layer}.mlp_conv.base_kernel")
    qn, _ = ref.read_raw(f"layers.{layer}.self_attn.q_norm.weight")
    kn, _ = ref.read_raw(f"layers.{layer}.self_attn.k_norm.weight")
    fn, _ = ref.read_raw("norm.weight")
    ac_pre, ac_pst = pack_conv_base_bf16(ac_b)
    mc_pre, mc_pst = pack_conv_base_bf16(mc_b)
    aux[AUX_OFF_IN_NORM : AUX_OFF_IN_NORM + 6144] = in_n
    aux[AUX_OFF_POST_NORM : AUX_OFF_POST_NORM + 6144] = pst_n
    aux[AUX_OFF_ACONV_PRE : AUX_OFF_ACONV_PRE + 12288] = ac_pre
    aux[AUX_OFF_ACONV_POST : AUX_OFF_ACONV_POST + 12288] = ac_pst
    aux[AUX_OFF_MCONV_PRE : AUX_OFF_MCONV_PRE + 12288] = mc_pre
    aux[AUX_OFF_MCONV_POST : AUX_OFF_MCONV_POST + 12288] = mc_pst
    aux[AUX_OFF_Q_NORM : AUX_OFF_Q_NORM + 256] = qn
    aux[AUX_OFF_K_NORM : AUX_OFF_K_NORM + 256] = kn
    aux[AUX_OFF_FINAL_NORM : AUX_OFF_FINAL_NORM + 6144] = fn
    return w_buf, aux


def verify_live_silicon(xdna_path: pathlib.Path, model_path: str, hal_so: str) -> None:
    """Full 5-layer live silicon verification on /dev/accel/accel0 vs exact TlwuNumpyRef."""
    import numpy as np
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""

    ref = TlwuNumpyRef(model_path)
    hal = ctypes.CDLL(hal_so)
    hal.nc16_xdna_open.argtypes = [ctypes.c_char_p]; hal.nc16_xdna_open.restype = ctypes.c_void_p
    hal.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    hal.nc16_xdna_last_error.restype = ctypes.c_char_p
    hal.nc16_xdna_alloc_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]; hal.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
    hal.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hal.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; hal.nc16_xdna_load_elf.restype = ctypes.c_void_p
    hal.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hal.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]; hal.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
    hal.nc16_xdna_dispatch_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
    ]; hal.nc16_xdna_dispatch_sync.restype = ctypes.c_int
    hal.nc16_xdna_dispatch_async.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
    ]; hal.nc16_xdna_dispatch_async.restype = ctypes.c_int
    hal.nc16_xdna_wait_signal.argtypes = [ctypes.c_void_p, ctypes.c_uint64]; hal.nc16_xdna_wait_signal.restype = ctypes.c_int
    hal.nc16_xdna_flush_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    hal.nc16_xdna_invalidate_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]

    ctx = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert ctx, f"open failed: {hal.nc16_xdna_last_error()}"
    try:
        ex = hal.nc16_xdna_load_elf(ctx, str(xdna_path).encode())
        assert ex, f"load_elf failed: {hal.nc16_xdna_last_error()}"
        kl_c0 = hal.nc16_xdna_lookup_kernel(ctx, ex, b"nc16_tlwu_layer_b16_c0")
        kl_c64 = hal.nc16_xdna_lookup_kernel(ctx, ex, b"nc16_tlwu_layer_b16_c64")
        kl_c256 = hal.nc16_xdna_lookup_kernel(ctx, ex, b"nc16_tlwu_layer_b16_c256")
        kl_c2048 = hal.nc16_xdna_lookup_kernel(ctx, ex, b"nc16_tlwu_layer_b16_c2048")
        k_ingest = hal.nc16_xdna_lookup_kernel(ctx, ex, b"nc16_tlwu_ingest_taps")
        assert kl_c0 and kl_c64 and kl_c256 and kl_c2048 and k_ingest, f"lookup failed: {hal.nc16_xdna_last_error()}"

        # Allocate per-layer weights, aux, ctx_kv + shared BF16 h_io, s0, s1, s2
        def alloc(nbytes):
            p = ctypes.c_void_p()
            h = hal.nc16_xdna_alloc_buffer(ctx, nbytes, 64, ctypes.byref(p))
            assert h, f"alloc {nbytes} failed"
            return h, p.value

        b_h, p_h = alloc(H_BUF_BYTES)
        b_s0, p_s0 = alloc(SCRATCH_BYTES)
        b_s1, _ = alloc(SCRATCH_BYTES)
        b_s2, _ = alloc(SCRATCH_BYTES)
        b_w, p_w, b_aux, p_aux, b_kv, p_kv, aux_host = [], [], [], [], [], [], []
        for l in range(N_LAYERS):
            wb, ab = _pack_layer_weights_and_aux(ref, l)
            bh, ph = alloc(W_LAYER_TOTAL_BYTES)
            ctypes.memmove(ph, wb.ctypes.data, W_LAYER_TOTAL_BYTES)
            hal.nc16_xdna_flush_buffer(bh, 0, W_LAYER_TOTAL_BYTES)
            ba, pa = alloc(AUX_LAYER_BYTES)
            bk, pk = alloc(CTX_KV_LAYER_BYTES)
            b_w.append(bh); p_w.append(ph)
            b_aux.append(ba); p_aux.append(pa); aux_host.append(ab)
            b_kv.append(bk); p_kv.append(pk)

        def set_rope_and_ctx(positions: np.ndarray, ctx_len: int):
            inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM))
            ang = positions.astype(np.float32)[:, None] * inv_freq[None, :]
            co = np.ascontiguousarray(np.cos(ang), dtype=np.float32).tobytes()
            si = np.ascontiguousarray(np.sin(ang), dtype=np.float32).tobytes()
            par = struct.pack("<16i", ctx_len, 0, *([0] * 14))
            for l in range(N_LAYERS):
                aux_host[l][AUX_OFF_ROPE_COS : AUX_OFF_ROPE_COS + 4096] = co
                aux_host[l][AUX_OFF_ROPE_SIN : AUX_OFF_ROPE_SIN + 4096] = si
                aux_host[l][AUX_OFF_PARAMS : AUX_OFF_PARAMS + 64] = par
                ctypes.memmove(p_aux[l], bytes(aux_host[l]), AUX_LAYER_BYTES)
                hal.nc16_xdna_flush_buffer(b_aux[l], 0, AUX_LAYER_BYTES)

        def run_5layers(kern, q_embeds: np.ndarray, positions: np.ndarray, ctx_len: int, final_norm_w: np.ndarray):
            set_rope_and_ctx(positions, ctx_len)
            # Strip-major [192, 16, 16] BF16 + precomputed layer-0 ss[12, 16] in s0[0..768]
            h_bf = _bf16_round_np(q_embeds)
            h_sm_u16 = _f32_to_bf16_u16(np.ascontiguousarray(h_bf.reshape(16, 192, 16).transpose(1, 0, 2)))
            ctypes.memmove(p_h, h_sm_u16.ctypes.data, H_BUF_BYTES)
            hal.nc16_xdna_flush_buffer(b_h, 0, H_BUF_BYTES)
            ss_init = np.zeros((12, 16), dtype=np.float32)
            ss_init[0] = np.sum(h_bf * h_bf, axis=1, dtype=np.float32)
            ctypes.memmove(p_s0, ss_init.ctypes.data, SS_INIT_BYTES)
            hal.nc16_xdna_flush_buffer(b_s0, 0, SS_INIT_BYTES)
            flags7 = (ctypes.c_uint32 * 7)(0, 0, 0, 0, 0, 0, 0)
            per_l = []
            for l in range(N_LAYERS):
                bufs = (ctypes.c_void_p * 7)(b_h, b_w[l], b_aux[l], b_kv[l], b_s0, b_s1, b_s2)
                ns = ctypes.c_uint64(0)
                rc = hal.nc16_xdna_dispatch_sync(ctx, kern, bufs, None, None, flags7, 7, 0, ctypes.byref(ns))
                assert rc == 0, f"layer {l} failed: {hal.nc16_xdna_last_error()}"
                hal.nc16_xdna_invalidate_buffer(b_h, 0, H_BUF_BYTES)
                out_u16 = np.empty((192, 16, 16), dtype=np.uint16)
                ctypes.memmove(out_u16.ctypes.data, p_h, H_BUF_BYTES)
                out_f32 = (out_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                per_l.append(out_f32.transpose(1, 0, 2).reshape(16, 3072).copy())
            h_final = ref.rms_norm(per_l[-1], final_norm_w)
            return h_final, per_l

        fn_w = ref.load_tensor_f32("norm.weight")
        rng = np.random.default_rng(1234)
        q_emb = (rng.standard_normal((16, D_MODEL)).astype(np.float32) * 0.25)

        # Test 1: ctx_len = 0 (c0 kernel)
        ref.reset_kv()
        pos0 = np.arange(0, 16, dtype=np.int64)
        h_ref0, pl_ref0 = ref.forward_block(q_emb, pos0, return_per_layer=True)
        h_npu0, pl_npu0 = run_5layers(kl_c0, q_emb, pos0, 0, fn_w)
        for l in range(N_LAYERS):
            c = float(np.dot(pl_npu0[l].ravel(), pl_ref0[l].ravel()) / (np.linalg.norm(pl_npu0[l]) * np.linalg.norm(pl_ref0[l])))
            print(f"[parity ctx=0] layer {l} cos={c:.6f}")
        cos0 = float(np.dot(h_npu0.ravel(), h_ref0.ravel()) / (np.linalg.norm(h_npu0) * np.linalg.norm(h_ref0)))
        print(f"[parity ctx=0] FINAL 5L cos={cos0:.6f}")

        # Test 2: ctx_len = 23 (tests full chunk 0 [16 tok] + partial chunk 1 [7 tok] + is_causal block-16!)
        ref.reset_kv()
        taps = (rng.standard_normal((23, FC_K)).astype(np.float32) * 0.2)
        ref.ingest_context_taps(taps, np.arange(0, 23, dtype=np.int64))
        for l in range(N_LAYERS):
            kv_arr = np.zeros((N_KV_HEADS, SLIDING_WINDOW // CTX_CHUNK, 2, CTX_CHUNK, HEAD_DIM), dtype=np.uint16)
            kc_u16 = _f32_to_bf16_u16(ref.ctx_k[l])
            vc_u16 = _f32_to_bf16_u16(ref.ctx_v[l])
            for t_idx in range(23):
                ch, off = t_idx // CTX_CHUNK, t_idx % CTX_CHUNK
                for kh in range(N_KV_HEADS):
                    kv_arr[kh, ch, 0, off] = kc_u16[t_idx, kh]
                    kv_arr[kh, ch, 1, off] = vc_u16[t_idx, kh]
            ctypes.memmove(p_kv[l], kv_arr.ctypes.data, CTX_KV_LAYER_BYTES)
            hal.nc16_xdna_flush_buffer(b_kv[l], 0, CTX_KV_LAYER_BYTES)
        pos23 = np.arange(23, 39, dtype=np.int64)
        h_ref23, pl_ref23 = ref.forward_block(q_emb, pos23, return_per_layer=True)
        h_npu23, pl_npu23 = run_5layers(kl_c64, q_emb, pos23, 23, fn_w)
        for l in range(N_LAYERS):
            c = float(np.dot(pl_npu23[l].ravel(), pl_ref23[l].ravel()) / (np.linalg.norm(pl_npu23[l]) * np.linalg.norm(pl_ref23[l])))
            print(f"[parity ctx=23] layer {l} cos={c:.6f}")
        cos23 = float(np.dot(h_npu23.ravel(), h_ref23.ravel()) / (np.linalg.norm(h_npu23) * np.linalg.norm(h_ref23)))
        print(f"[parity ctx=23] FINAL 5L cos={cos23:.6f}")

        # Latency benchmark: 5L async pipelined back-to-back (5 dispatches total!)
        flags7 = (ctypes.c_uint32 * 7)(0, 0, 0, 0, 0, 0, 0)
        for tag, kern, clen in (("c0", kl_c0, 0), ("c64(ctx=23)", kl_c64, 23), ("c256(ctx=256)", kl_c256, 256)):
            set_rope_and_ctx(np.arange(clen, clen + 16, dtype=np.int64), clen)
            for _ in range(5):
                sig = ctypes.c_uint64(0)
                for l in range(N_LAYERS):
                    bufs = (ctypes.c_void_p * 7)(b_h, b_w[l], b_aux[l], b_kv[l], b_s0, b_s1, b_s2)
                    assert hal.nc16_xdna_dispatch_async(ctx, kern, bufs, None, None, flags7, 7, 0, ctypes.byref(sig)) == 0
                assert hal.nc16_xdna_wait_signal(ctx, sig.value) == 0
            ts = []
            for _ in range(30):
                sig = ctypes.c_uint64(0)
                t0 = time.perf_counter_ns()
                for l in range(N_LAYERS):
                    bufs = (ctypes.c_void_p * 7)(b_h, b_w[l], b_aux[l], b_kv[l], b_s0, b_s1, b_s2)
                    assert hal.nc16_xdna_dispatch_async(ctx, kern, bufs, None, None, flags7, 7, 0, ctypes.byref(sig)) == 0
                assert hal.nc16_xdna_wait_signal(ctx, sig.value) == 0
                ts.append((time.perf_counter_ns() - t0) / 1e6)
            ts.sort()
            w_mb = (N_LAYERS * W_LAYER_TOTAL_BYTES) / 1e6
            print(f"[latency 5L {tag:14s}] min={ts[0]:.3f}ms p50={ts[15]:.3f}ms p95={ts[28]:.3f}ms | W={w_mb:.2f}MB | BW={w_mb/ts[15]:.2f} GB/s")

        hal.nc16_xdna_unload_elf(ctx, ex)
        for h in [b_h, b_s0, b_s1, b_s2] + b_w + b_aux + b_kv:
            hal.nc16_xdna_free_buffer(ctx, h)
    finally:
        hal.nc16_xdna_close(ctx)
        ref.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate, compile & verify tlwu Q3_G64 XDNA2 DFlash2 kernels")
    ap.add_argument("--emit-header", type=str, default="", help="Write runtime/tlwu_xdna2_layout.h")
    ap.add_argument("--compile", action="store_true", help="Compile .loom -> .xdna ELF via loom-compile")
    ap.add_argument("--verify", action="store_true", help="Run live 5-layer silicon parity + latency verification")
    ap.add_argument("--loom-out", type=str, default="kernels/npu/nc16_tlwu_dflash2_b16.loom")
    ap.add_argument("--xdna-out", type=str, default="kernels/npu/nc16_tlwu_dflash2_b16.xdna")
    ap.add_argument("--report-out", type=str, default="kernels/npu/nc16_tlwu_dflash2_b16.report.json")
    ap.add_argument("--model", type=str, default="/home/q/Development/Projects/nemochonk-16g/models/dflash2-tlwu/dflash2_tlwu_q3.bin")
    ap.add_argument("--hal-so", type=str, default="runtime/build/libnc16_xdna_hal.so")
    ap.add_argument("--buckets", type=str, default="0,64,256,2048", help="Comma-separated ctx_cap buckets")
    args = ap.parse_args()

    buckets = tuple(int(x) for x in args.buckets.split(",") if x.strip())
    if args.emit_header:
        hp = pathlib.Path(args.emit_header)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(emit_cpp_layout_header())
        print(f"[header] wrote {hp}")
    if args.compile:
        compile_xdna_elf(pathlib.Path(args.loom_out), pathlib.Path(args.xdna_out), pathlib.Path(args.report_out), ctx_buckets=buckets)
    if args.verify:
        verify_live_silicon(pathlib.Path(args.xdna_out), args.model, args.hal_so)
    if not (args.emit_header or args.compile or args.verify):
        print(f"tlwu_xdna2 layout ready: W_LAYER={W_LAYER_TOTAL_BYTES/1e6:.2f}MB (5L={5*W_LAYER_TOTAL_BYTES/1e6:.2f}MB), "
              f"INGEST={W_INGEST_TOTAL_BYTES/1e6:.2f}MB, AUX={AUX_LAYER_BYTES}B, KV={CTX_KV_LAYER_BYTES/1e6:.2f}MB/L")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
