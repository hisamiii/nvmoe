#!/usr/bin/env python3
"""Zero-CPU Activation/Aux/GDP/DSA/MoE-Act NPU Forward Micro-Kernels (AIE2P XDNA2).

Generates and compiles all missing BO-to-BO NPU-resident `.xdna` micro-kernels so
that during real `v7.nc16` prefill the CPU does ZERO activation repack, ZERO aux
ops, ZERO 19.4 GB host FP32 GDP bounce, ZERO DSA host bounce, and ZERO MoE
router/gather/ReLU^2/scatter activation compute (`cpu_compute_bytes == 0`):

  1. nc16_zcpu_hcwr_bfp8_{512,2048}      : 3-stream HC-Write + opt BF16-Add + HC-Read +
                                           RMSNorm -> BFP16EBS8 Dense-A (K=3072)
  2. nc16_zcpu_dense_c_untile_{512,2048} : 16-S2MM Dense-C BF16 -> row-major [L, 1024] BF16
                                           with optional BF16 K-chunk accumulate
  3. nc16_zcpu_relu2_dense_a_{512,2048}  : Dense-C BF16 (K=4096) -> hardware vtanh clamped
                                           ReLU^2 -> BFP16EBS8 Dense-A (K=4096)
  4. nc16_zcpu_gdp_in_adapt_{512,2048}   : GDP in-proj BF16 BO -> nc16_4k_gdp raw_in BO
                                           (24 cores, 1 head/core, tail identity-state mask)
  5. nc16_zcpu_gdp_out_to_a_{512,2048}   : nc16_4k_gdp y_s_out BO -> gdp.wo Dense-A BFP16EBS8
  6. nc16_zcpu_dsa_qkv_adapt_{512,2048}  : DSA Q/K/V BF16 BO -> scaled BFP16EBS8 dsa_q + dsa_kv
  7. nc16_zcpu_dsa_o_to_a_{512,2048}     : nc16_4k_dsa o_out BO -> dsa.wo Dense-A BFP16EBS8
  8. nc16_zcpu_moe_w1_relu2_w2a_{64,256} : MoE W1 FP32 tiled C BO -> hardware vtanh clamped
                                           ReLU^2 -> MoE W2 BFP16EBS8 A BO
  9. nc16_zcpu_moe_gather_w1a_{64,256}   : 24-core (32 dims/core = 768) local-SRAM dynamic
                                           indirect token gather -> BFP16EBS8 W1 A BO
 10. nc16_zcpu_moe_scatter_w2c_{64,256}  : 24-core (32 dims/core = 768) local-SRAM dynamic
                                           indirect weighted FP32 scatter-add -> routed_sum BO
 11. nc16_zcpu_rmsnorm_768_a_{512,2048}  : routed_sum FP32 -> RMSNorm+BF16 -> Dense-A (K=768)
 12. nc16_zcpu_router_bf16_adapt_{512,2048}: gate Dense-C BF16 -> nc16_4k_router_top10 FP32 BO

Hard constraints enforced across every ELF:
  - Core SRAM <= 65,536 B (64 KiB)
  - MemTile SRAM <= 524,288 B (512 KiB)
  - 0 ERT egress barriers (flat autonomous Shim S2MM scf.for strands)
  - Verified via `loom-compile --compile-report=details`: status==OK, hazards==0,
    spills==0, code_byte_count<=16384.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb

LOOM_COMPILE_BIN = pathlib.Path(
    "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
)
XDNA_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

HIDDEN = 3072
LATENT_DIM = 768
CLAMP_RELU2 = 16.0
LOG2_E = 1.4426950408889634
DSA_Q_SCALE = 0.0625 * LOG2_E

# Mode flags for nc16_zcpu_hcwr_bfp8 params header (64 B at offset 6144):
#   [0..2]  : write_weight[3] = 2 * sigmoid(write_logit)  (0.0 when read-only)
#   [3..5]  : retention[3]    = 1 - 0.1 * sigmoid(-ret_logit) (1.0 when read-only)
#   [6..8]  : read_alpha[3]   = sigmoid(read_logit)       (0.0 when write-only)
#   [9]     : add_b_scale     = 1.0 for bf16_add_hc_write (mode 3), else 0.0
#   [10]    : rms_eps_scaled  = rms_eps * 3072.0 = 0.03072
#   [11]    : mode_bits (as f32: 0=read_only, 1=write_only, 2=write_read, 3=add_write_read)
HCWR_PARAMS_BYTES = HIDDEN * 2 + 64  # 6,208 B


def _f32_i32(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


def _bf16_u16_scalar(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7F800000) == 0:
        return 0
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_pair_i32(val: float) -> int:
    b = _bf16_u16_scalar(val)
    packed = (b << 16) | b
    return packed - (1 << 32) if packed >= (1 << 31) else packed


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    u[(u & 0x7F800000) == 0] = 0
    lsb = (u >> 16) & 1
    u = (u + np.uint32(0x7FFF) + lsb) >> 16
    return u.astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def pack_hcwr_params_bo(
    norm_w_f32: np.ndarray,
    write_logit_f32: np.ndarray | None = None,
    ret_logit_f32: np.ndarray | None = None,
    read_logit_f32: np.ndarray | None = None,
    mode: int = 0,
    max_forget: float = 0.1,
    rms_eps: float = 1e-5,
) -> np.ndarray:
    """Packs 6,208 B params BO for nc16_zcpu_hcwr_bfp8 (zero CPU activation touch)."""
    out = np.zeros(HCWR_PARAMS_BYTES, dtype=np.uint8)
    if norm_w_f32 is not None:
        out[: HIDDEN * 2] = f32_to_bf16_u16(norm_w_f32).view(np.uint8)
    hdr = np.zeros(16, dtype=np.float32)
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z.astype(np.float64), -60.0, 60.0)))
    if mode == 0:
        hdr[0:3] = 0.0
        hdr[3:6] = 1.0
    else:
        assert write_logit_f32 is not None and ret_logit_f32 is not None
        hdr[0:3] = (2.0 * sig(write_logit_f32)).astype(np.float32)
        hdr[3:6] = (1.0 - max_forget * sig(-ret_logit_f32)).astype(np.float32)
    if mode != 1 and read_logit_f32 is not None:
        hdr[6:9] = sig(read_logit_f32).astype(np.float32)
    hdr[9] = 1.0 if mode == 3 else 0.0
    hdr[10] = float(rms_eps * HIDDEN)
    hdr[11] = float(mode)
    out[HIDDEN * 2 :] = hdr.view(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Shared AIE2P Low-IR Math & Hardware BFP16EBS8 / vtanh Helpers
# ---------------------------------------------------------------------------

def _emit_common_helpers(L: list[str], include_relu2: bool = False, include_bfp8: bool = False, include_rmsnorm: bool = False) -> None:
    e = L.append
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @set_rne() asm {")
    e("  set.rounding 12")
    e("  return")
    e("}")
    e("")

    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vmul_bf16x64_f32(%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {")
    e("  %ctrl = mova.i32 60")
    e("  %c = mmul.bf16bf16.m8n8k1 %a, %b, %ctrl")
    e("  return %c")
    e("}")
    e("")

    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vmac_bf16x64_f32(%acc: reg<aie2p.mbms x4>, %a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {")
    e("  %ctrl = mova.i32 60")
    e("  %c = mma.bf16bf16.m8n8k1 %acc, %a, %b, %ctrl")
    e("  return %c")
    e("}")
    e("")

    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vtrunc_f32x64_bf16(%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {")
    e("  %lo = slice %x[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %hi = slice %x[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %blo = vconv.bf16.fp32 %lo")
    e("  %bhi = vconv.bf16.fp32 %hi")
    e("  %r = concat(%blo, %bhi) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vext_bf16x64_f32(%x: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {")
    e("  %lo = slice %x[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %hi = slice %x[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %flo = vconv.fp32.bf16 %lo")
    e("  %fhi = vconv.fp32.bf16 %hi")
    e("  %r = concat(%flo, %fhi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  return %r")
    e("}")
    e("")

    if include_bfp8:
        # Packs 8 contiguous 8x8 BF16 blocks (1,024 B = 512 BF16) -> 576 B BFP16EBS8 (8 x 72 B)
        # using native AIE2P hardware vst.push.bfp16ebs8.from.fp32!
        e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @pack_8blks_bf16_to_bfp8(")
        e("    %src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>,")
        e("    %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {")
        e("  set.rounding 12")
        e("  %sm = mov.modifier %src_off")
        e("  %dm = mov.modifier %dst_off")
        e("  %src0 = padda.modifier %src_base, %sm")
        e("  %dst = padda.modifier %dst_base, %dm")
        e("  %m512 = mova.modifier 512")
        e("  %src = padda.modifier %src0, %m512")
        e("  %pst0 = mov.store-fifo.pointer %dst")
        e("  %pos0 = mova.fifo.store.position 0")
        fp, pp, posp = None, "%pst0", "%pos0"
        for b in range(8):
            off = -512 + b * 128
            e(f"  %bl_{b} = vlda.512.bf16x32 %src, {off}")
            e(f"  %bh_{b} = vlda.512.bf16x32 %src, {off + 64}")
            e(f"  %fl_{b} = vconv.fp32.bf16 %bl_{b}")
            e(f"  %fh_{b} = vconv.fp32.bf16 %bh_{b}")
            e(f"  %acc_{b} = concat(%fl_{b}, %fh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if b == 0:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %acc_{b}, {pp}, {posp}")
            else:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %acc_{b}, {pp}, {posp}")
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
        e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

        # Packs 8 contiguous 8x8 BF16 blocks scaled by a constant BF16 scale -> 576 B BFP16EBS8
        e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @pack_8blks_bf16_scaled_to_bfp8(")
        e("    %src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>,")
        e("    %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %sc_pair: reg<aie2p.er>) asm {")
        e("  set.rounding 12")
        e("  %sm = mov.modifier %src_off")
        e("  %dm = mov.modifier %dst_off")
        e("  %src0 = padda.modifier %src_base, %sm")
        e("  %dst = padda.modifier %dst_base, %dm")
        e("  %m512 = mova.modifier 512")
        e("  %src = padda.modifier %src0, %m512")
        e("  %ctrl = mova.i32 60")
        e("  %sv = vbcst.32 %sc_pair")
        e("  %s64 = concat(%sv, %sv) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e("  %pst0 = mov.store-fifo.pointer %dst")
        e("  %pos0 = mova.fifo.store.position 0")
        fp, pp, posp = None, "%pst0", "%pos0"
        for b in range(8):
            off = -512 + b * 128
            e(f"  %bl_{b} = vlda.512.bf16x32 %src, {off}")
            e(f"  %bh_{b} = vlda.512.bf16x32 %src, {off + 64}")
            e(f"  %b64_{b} = concat(%bl_{b}, %bh_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %acc_{b} = mmul.bf16bf16.m8n8k1 %b64_{b}, %s64, %ctrl")
            if b == 0:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %acc_{b}, {pp}, {posp}")
            else:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %acc_{b}, {pp}, {posp}")
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
        e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

    if include_relu2:
        # 8 contiguous 8x8 BF16 blocks (1,024 B) -> native vtanh clamped ReLU^2 -> 576 B BFP16EBS8!
        # Formula: z = max(x, 0); cl = bf16(16.0 * vtanh(z / 16.0)); out = cl * cl -> BFP16EBS8.
        e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @relu2_8blks_bf16_to_bfp8(")
        e("    %src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>,")
        e("    %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {")
        e("  set.rounding 12")
        e("  %sm = mov.modifier %src_off")
        e("  %dm = mov.modifier %dst_off")
        e("  %src0 = padda.modifier %src_base, %sm")
        e("  %dst = padda.modifier %dst_base, %dm")
        e("  %m512 = mova.modifier 512")
        e("  %src = padda.modifier %src0, %m512")
        e("  %ctrl = mova.i32 60")
        e("  %rz = mova.i32 0")
        e("  %vz = vbcst.32 %rz")
        e(f"  %rinv = mov.i32 {_bf16_pair_i32(1.0 / CLAMP_RELU2)}")
        e("  %vinv = vbcst.32 %rinv")
        e("  %inv64 = concat(%vinv, %vinv) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %rcl = mov.i32 {_bf16_pair_i32(CLAMP_RELU2)}")
        e("  %vcl = vbcst.32 %rcl")
        e("  %cl64 = concat(%vcl, %vcl) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e("  %pst0 = mov.store-fifo.pointer %dst")
        e("  %pos0 = mova.fifo.store.position 0")
        fp, pp, posp = None, "%pst0", "%pos0"
        for b in range(8):
            off = -512 + b * 128
            e(f"  %bl_{b} = vlda.512.bf16x32 %src, {off}")
            e(f"  %bh_{b} = vlda.512.bf16x32 %src, {off + 64}")
            e(f"  %pl_{b}, %ltl_{b} = vmax_lt.s16x32 %bl_{b}, %vz")
            e(f"  %ph_{b}, %lth_{b} = vmax_lt.s16x32 %bh_{b}, %vz")
            e(f"  %p64_{b} = concat(%pl_{b}, %ph_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %sc_{b} = mmul.bf16bf16.m8n8k1 %p64_{b}, %inv64, %ctrl")
            for q in range(4):
                e(f"  %q_{b}_{q} = slice %sc_{b}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  %t_{b}_{q} = vtanh.bf16x16 %q_{b}_{q}")
            e(f"  %t01_{b} = concat(%t_{b}_0, %t_{b}_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %t23_{b} = concat(%t_{b}_2, %t_{b}_3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %th_{b} = concat(%t01_{b}, %t23_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %cf_{b} = mmul.bf16bf16.m8n8k1 %th_{b}, %cl64, %ctrl")
            e(f"  %cflo_{b} = slice %cf_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %cfhi_{b} = slice %cf_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %cblo_{b} = vconv.bf16.fp32 %cflo_{b}")
            e(f"  %cbhi_{b} = vconv.bf16.fp32 %cfhi_{b}")
            e(f"  %cb_{b} = concat(%cblo_{b}, %cbhi_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %sq_{b} = mmul.bf16bf16.m8n8k1 %cb_{b}, %cb_{b}, %ctrl")
            if b == 0:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %sq_{b}, {pp}, {posp}")
            else:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %sq_{b}, {pp}, {posp}")
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
        e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

        # 8 contiguous 8x8 FP32 blocks (2,048 B) -> native vtanh clamped ReLU^2 -> 576 B BFP16EBS8!
        # Used by MoE W1_C (FP32) -> W2_A (BFP16EBS8) without CPU bounce!
        e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @relu2_8blks_f32_to_bfp8(")
        e("    %src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>,")
        e("    %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {")
        e("  set.rounding 12")
        e("  %sm = mov.modifier %src_off")
        e("  %dm = mov.modifier %dst_off")
        e("  %src0 = padda.modifier %src_base, %sm")
        e("  %dst = padda.modifier %dst_base, %dm")
        e("  %m256 = mova.modifier 256")
        e("  %ctrl = mova.i32 60")
        e("  %rz = mova.i32 0")
        e("  %vz = vbcst.32 %rz")
        e(f"  %rinv = mov.i32 {_bf16_pair_i32(1.0 / CLAMP_RELU2)}")
        e("  %vinv = vbcst.32 %rinv")
        e("  %inv64 = concat(%vinv, %vinv) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %rcl = mov.i32 {_bf16_pair_i32(CLAMP_RELU2)}")
        e("  %vcl = vbcst.32 %rcl")
        e("  %cl64 = concat(%vcl, %vcl) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e("  %pst0 = mov.store-fifo.pointer %dst")
        e("  %pos0 = mova.fifo.store.position 0")
        fp, pp, posp = None, "%pst0", "%pos0"
        cur_sp = "%src0"
        for b in range(8):
            for q in range(4):
                e(f"  %fv_{b}_{q} = vlda.512.i32x16 {cur_sp}, {q * 64}")
                e(f"  %fa_{b}_{q} = vmov.vector512.to.accumulator512 %fv_{b}_{q}")
            e(f"  %a01_{b} = concat(%fa_{b}_0, %fa_{b}_1) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
            e(f"  %a23_{b} = concat(%fa_{b}_2, %fa_{b}_3) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
            e(f"  %bl_{b} = vconv.bf16.fp32 %a01_{b}")
            e(f"  %bh_{b} = vconv.bf16.fp32 %a23_{b}")
            e(f"  %pl_{b}, %ltl_{b} = vmax_lt.s16x32 %bl_{b}, %vz")
            e(f"  %ph_{b}, %lth_{b} = vmax_lt.s16x32 %bh_{b}, %vz")
            e(f"  %p64_{b} = concat(%pl_{b}, %ph_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %sc_{b} = mmul.bf16bf16.m8n8k1 %p64_{b}, %inv64, %ctrl")
            for q in range(4):
                e(f"  %q_{b}_{q} = slice %sc_{b}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  %t_{b}_{q} = vtanh.bf16x16 %q_{b}_{q}")
            e(f"  %t01_{b} = concat(%t_{b}_0, %t_{b}_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %t23_{b} = concat(%t_{b}_2, %t_{b}_3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %th_{b} = concat(%t01_{b}, %t23_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %cf_{b} = mmul.bf16bf16.m8n8k1 %th_{b}, %cl64, %ctrl")
            e(f"  %cflo_{b} = slice %cf_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %cfhi_{b} = slice %cf_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %cblo_{b} = vconv.bf16.fp32 %cflo_{b}")
            e(f"  %cbhi_{b} = vconv.bf16.fp32 %cfhi_{b}")
            e(f"  %cb_{b} = concat(%cblo_{b}, %cbhi_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %sq_{b} = mmul.bf16bf16.m8n8k1 %cb_{b}, %cb_{b}, %ctrl")
            if b == 0:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %sq_{b}, {pp}, {posp}")
            else:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %sq_{b}, {pp}, {posp}")
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
            if b + 1 < 8:
                e(f"  %sp_{b+1} = padda.modifier {cur_sp}, %m256")
                cur_sp = f"%sp_{b+1}"
        e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

    if include_rmsnorm:
        e("func.def inline @split_f32_bf16x64(%x: f32) -> (vector<64xbf16>, vector<64xbf16>) {")
        e("  %xv = vector.splat %x : vector<64xf32>")
        e("  %hi = low.invoke @vtrunc_f32x64_bf16(%xv) : (vector<64xf32>) -> (vector<64xbf16>)")
        e("  %hif = low.invoke @vext_bf16x64_f32(%hi) : (vector<64xbf16>) -> (vector<64xf32>)")
        e("  %rem = vector.subf %xv, %hif : vector<64xf32>")
        e("  %lo = low.invoke @vtrunc_f32x64_bf16(%rem) : (vector<64xf32>) -> (vector<64xbf16>)")
        e("  func.return %hi, %lo : vector<64xbf16>, vector<64xbf16>")
        e("}")
        e("")

        e("func.def inline @vsum64_via_buf(%v: vector<64xf32>, %init: f32, %scratch: view<64xf32>) -> (f32) {")
        e("  %c0 = index.constant 0 : index")
        e("  %c4 = index.constant 4 : index")
        e("  %c8 = index.constant 8 : index")
        e("  %c12 = index.constant 12 : index")
        e("  %c16 = index.constant 16 : index")
        e("  %c32 = index.constant 32 : index")
        e("  %c48 = index.constant 48 : index")
        e("  vector.store %v, %scratch[%c0] : vector<64xf32>, view<64xf32>")
        e("  %q0 = vector.load %scratch[%c0] : view<64xf32> -> vector<16xf32>")
        e("  %q1 = vector.load %scratch[%c16] : view<64xf32> -> vector<16xf32>")
        e("  %q2 = vector.load %scratch[%c32] : view<64xf32> -> vector<16xf32>")
        e("  %q3 = vector.load %scratch[%c48] : view<64xf32> -> vector<16xf32>")
        e("  %s01 = vector.addf %q0, %q1 : vector<16xf32>")
        e("  %s23 = vector.addf %q2, %q3 : vector<16xf32>")
        e("  %s16 = vector.addf %s01, %s23 : vector<16xf32>")
        e("  vector.store %s16, %scratch[%c0] : vector<16xf32>, view<64xf32>")
        e("  %r0 = vector.load %scratch[%c0] : view<64xf32> -> vector<4xf32>")
        e("  %r1 = vector.load %scratch[%c4] : view<64xf32> -> vector<4xf32>")
        e("  %r2 = vector.load %scratch[%c8] : view<64xf32> -> vector<4xf32>")
        e("  %r3 = vector.load %scratch[%c12] : view<64xf32> -> vector<4xf32>")
        e("  %t01 = vector.addf %r0, %r1 : vector<4xf32>")
        e("  %t23 = vector.addf %r2, %r3 : vector<4xf32>")
        e("  %s4 = vector.addf %t01, %t23 : vector<4xf32>")
        e("  %res = vector.reduce<addf> %s4, %init : vector<4xf32>, f32")
        e("  func.return %res : f32")
        e("}")
        e("")


# ---------------------------------------------------------------------------
# Generic 16-Core Zero-ERT Streaming DMA Helpers (8 cols x 2 rows = 16 S2MM)
# ---------------------------------------------------------------------------

def _emit_16core_stream_dma(L: list[str], pfx: str, in_i32: int, out_i32: int, n_iters_per_core: int) -> None:
    e = L.append
    tin, tout = f"tile<{in_i32}xi32>", f"tile<{out_i32}xi32>"
    in_b, out_b = in_i32 * 4, out_i32 * 4
    total_col_in = n_iters_per_core * 2

    e(f"func.def inline @{pfx}_ing(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {total_col_in} : index")
    e(f"  %st = index.constant {in_b} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{pfx}_dist2(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_iters_per_core} : index")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e(f"    %r0, %sv0 = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %w0, %dv0 = channel.reserve %d0 : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    channel.copy %r0 -> %w0 : read<{tin}>, write<{tin}>")
    e(f"    %r1, %sv1 = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %w1, %dv1 = channel.reserve %d1 : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    channel.copy %r1 -> %w1 : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{pfx}_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_iters_per_core} : index")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{pfx}_egr(%dst: buffer, %base: offset, %src: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_iters_per_core} : index")
    e(f"  %st = index.constant {out_b} : offset")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_1shot_bcast_16core(L: list[str], pfx: str, p_i32: int, buf_sym: str) -> None:
    e = L.append
    tp = f"tile<{p_i32}xi32>"
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    toks = []
    for col in range(8):
        e(f"    %po_{pfx}_{col} = index.constant 0 : offset")
        e(f"    %pe_{pfx}_{col} = buffer.view {buf_sym}[%po_{pfx}_{col}] : buffer -> view<{p_i32}xi32>")
        e(f"    %pw_{pfx}_{col}, %pd_{pfx}_{col} = channel.reserve %mt_{pfx}ch_{col} : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
        e(f"    %pt_{pfx}_{col} = kernel.async.copy %pe_{pfx}_{col} to %pd_{pfx}_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{p_i32}xi32> to view<{p_i32}xi32> -> kernel.async.token")
        toks.append(f"%pt_{pfx}_{col}")
    e(f"    %pg_{pfx} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
    e(f"    kernel.async.wait %pg_{pfx} {{newer_groups = 0}} : kernel.async.group")
    for col in range(8):
        e(f"    channel.publish %pw_{pfx}_{col} : write<{tp}>")
    e("  }")


# ---------------------------------------------------------------------------
# Kernel 1: nc16_zcpu_hcwr_bfp8_{L}
# Unified 3-stream HC-Write + opt BF16-Add + HC-Read + RMSNorm -> BFP16EBS8!
# ---------------------------------------------------------------------------

def generate_hcwr_bfp8(seq_len: int = 512, kernel_name: str = "nc16_zcpu_hcwr_bfp8_512") -> str:
    """16-core zero-ERT 3-stream HCWR + opt BF16-Add + RMSNorm -> BFP16EBS8.

    Bindings: (%in_5stream, %params_in, %out_packed)
      - in_5stream: [8_col, L/16, 2_row, 2_half, 5_stream, 1536] BF16 (15,360 B/half)
        streams 0..2 = S_old[0..2], stream 3 = upd_a, stream 4 = upd_b (or 0).
      - params_in : 6,208 B (norm_w[3072] BF16 + 64 B header: ww[3], ret[3], ra[3], add_b, eps*3072, mode).
      - out_packed: [16_tile, L/16, (18,432 + 3,456) = 21,888 B] (S_new[3,3072] BF16 + x_norm[384x9B] BFP16EBS8).
    Core SRAM: in(15,360) + params(6,208) + out(21,888) + mix(6,144) + scr(256) = 49,856 B <= 64 KiB!
    """
    assert seq_len % 16 == 0
    n_tok_per_core = seq_len // 16
    half_in_bytes = 5 * 1536 * 2       # 15,360 B (exact 64B multiple!)
    half_in_i32 = half_in_bytes // 4   # 3,840
    p_i32 = HCWR_PARAMS_BYTES // 4     # 1,552
    out_tok_bytes = 3 * 3072 * 2 + 384 * 9  # 18,432 + 3,456 = 21,888 B (exact 64B multiple!)
    out_tok_i32 = out_tok_bytes // 4        # 5,472
    tin, tp, tout = f"tile<{half_in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_tok_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core 3-stream HC-Write + Add + HC-Read + RMSNorm -> BFP16EBS8 (L={seq_len})")
    _emit_common_helpers(L, include_bfp8=True, include_rmsnorm=True)

    # Custom ingress/dist2 for 2 halves per token
    total_col_halves = n_tok_per_core * 4
    e(f"func.def inline @hcwr_ing(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {total_col_halves} : index")
    e(f"  %st = index.constant {half_in_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{half_in_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{half_in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{half_in_i32}xi32> to view<{half_in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @hcwr_dist2(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_tok_per_core} : index")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    for dst in ("%d0", "%d1"):
        for h in range(2):
            e(f"    %r_{dst[1:]}_{h}, %sv_{dst[1:]}_{h} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{half_in_i32}xi32>)")
            e(f"    %w_{dst[1:]}_{h}, %dv_{dst[1:]}_{h} = channel.reserve {dst} : channel<{tin}> -> (write<{tin}>, view<{half_in_i32}xi32>)")
            e(f"    channel.copy %r_{dst[1:]}_{h} -> %w_{dst[1:]}_{h} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @hcwr_p_bcast2(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
    e(f"  %r0, %r1 = channel.fanout %r : read<{tp}> -> (read<{tp}>, read<{tp}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tp}>, write<{tp}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tp}>, write<{tp}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @hcwr_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_tok_per_core} : index")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_tok_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_tok_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @hcwr_egr(%dst: buffer, %base: offset, %src: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_tok_per_core} : index")
    e(f"  %st = index.constant {out_tok_bytes} : offset")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_tok_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_tok_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_tok_i32}xi32> to view<{out_tok_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Half-token core compute (1,536 dims = 24 x 64 lanes): upd = bf16(upd_a + add_b*upd_b),
    # S_new[s] = bf16(ret[s]*S_old[s] + ww[s]*upd), mix = bf16(sum ra[s]*S_new[s]), acc ss!
    e("func.def noinline @hcwr_half_step(%in_buf: buffer, %out_buf: buffer, %mix_buf: buffer, %h_idx: index, %ss_in: vector<64xf32>, %p_buf: buffer) -> (vector<64xf32>) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o3072 = index.constant 3072 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %o9216 = index.constant 9216 : offset")
    e("  %o12288 = index.constant 12288 : offset")
    e("  %s0_in = buffer.view %in_buf[%o0] : buffer -> view<1536xbf16>")
    e("  %s1_in = buffer.view %in_buf[%o3072] : buffer -> view<1536xbf16>")
    e("  %s2_in = buffer.view %in_buf[%o6144] : buffer -> view<1536xbf16>")
    e("  %ua_in = buffer.view %in_buf[%o9216] : buffer -> view<1536xbf16>")
    e("  %ub_in = buffer.view %in_buf[%o12288] : buffer -> view<1536xbf16>")
    e("  %h_off = index.scale %h_idx, %o3072 : index, offset -> offset")
    e("  %s0_o_off = index.add %o0, %h_off : offset")
    e("  %s1_o_off = index.add %o6144, %h_off : offset")
    e("  %s2_o_off = index.add %o12288, %h_off : offset")
    e("  %s0_out = buffer.view %out_buf[%s0_o_off] : buffer -> view<1536xbf16>")
    e("  %s1_out = buffer.view %out_buf[%s1_o_off] : buffer -> view<1536xbf16>")
    e("  %s2_out = buffer.view %out_buf[%s2_o_off] : buffer -> view<1536xbf16>")
    e("  %mix_v = buffer.view %mix_buf[%h_off] : buffer -> view<1536xbf16>")
    e("  %hdr_v = buffer.view %p_buf[%o6144] : buffer -> view<16xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c5 = index.constant 5 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c7 = index.constant 7 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c9 = index.constant 9 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c1536 = index.constant 1536 : index")
    e("  %ww0 = view.load %hdr_v[%c0] : view<16xf32> -> f32")
    e("  %ww1 = view.load %hdr_v[%c1] : view<16xf32> -> f32")
    e("  %ww2 = view.load %hdr_v[%c2] : view<16xf32> -> f32")
    e("  %rt0 = view.load %hdr_v[%c3] : view<16xf32> -> f32")
    e("  %rt1 = view.load %hdr_v[%c4] : view<16xf32> -> f32")
    e("  %rt2 = view.load %hdr_v[%c5] : view<16xf32> -> f32")
    e("  %ra0 = view.load %hdr_v[%c6] : view<16xf32> -> f32")
    e("  %ra1 = view.load %hdr_v[%c7] : view<16xf32> -> f32")
    e("  %ra2 = view.load %hdr_v[%c8] : view<16xf32> -> f32")
    e("  %ab = view.load %hdr_v[%c9] : view<16xf32> -> f32")
    e("  %w0h, %w0l = func.call @split_f32_bf16x64(%ww0) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %w1h, %w1l = func.call @split_f32_bf16x64(%ww1) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %w2h, %w2l = func.call @split_f32_bf16x64(%ww2) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %t0h, %t0l = func.call @split_f32_bf16x64(%rt0) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %t1h, %t1l = func.call @split_f32_bf16x64(%rt1) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %t2h, %t2l = func.call @split_f32_bf16x64(%rt2) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %r0h, %r0l = func.call @split_f32_bf16x64(%ra0) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %r1h, %r1l = func.call @split_f32_bf16x64(%ra1) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %r2h, %r2l = func.call @split_f32_bf16x64(%ra2) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %abh, %abl = func.call @split_f32_bf16x64(%ab) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %one_b = vector.splatf 1.0 : vector<64xbf16>")
    e("  %ss_out = scf.for %d = [%c0 to %c1536 step %c64](%acc = %ss_in : vector<64xf32>) -> (vector<64xf32>) {")
    e("    %s0 = vector.load %s0_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %s1 = vector.load %s1_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %s2 = vector.load %s2_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %ua = vector.load %ua_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %ub = vector.load %ub_in[%d] : view<1536xbf16> -> vector<64xbf16>")
    e("    %u0 = low.invoke @vmul_bf16x64_f32(%ua, %one_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %u1 = low.invoke @vmac_bf16x64_f32(%u0, %ub, %abh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %ud = low.invoke @vtrunc_f32x64_bf16(%u1) : (vector<64xf32>) -> (vector<64xbf16>)")
    # Update all 3 streams in FP32 -> BF16
    for s in range(3):
        e(f"    %ns{s}_0 = low.invoke @vmul_bf16x64_f32(%s{s}, %t{s}h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s}_1 = low.invoke @vmac_bf16x64_f32(%ns{s}_0, %s{s}, %t{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s}_2 = low.invoke @vmac_bf16x64_f32(%ns{s}_1, %ud, %w{s}h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s}_3 = low.invoke @vmac_bf16x64_f32(%ns{s}_2, %ud, %w{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s} = low.invoke @vtrunc_f32x64_bf16(%ns{s}_3) : (vector<64xf32>) -> (vector<64xbf16>)")
        e(f"    vector.store %ns{s}, %s{s}_out[%d] : vector<64xbf16>, view<1536xbf16>")
    # Read-mix + ss accumulation
    e("    %m0 = low.invoke @vmul_bf16x64_f32(%ns0, %r0h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m1 = low.invoke @vmac_bf16x64_f32(%m0, %ns0, %r0l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m2 = low.invoke @vmac_bf16x64_f32(%m1, %ns1, %r1h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m3 = low.invoke @vmac_bf16x64_f32(%m2, %ns1, %r1l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m4 = low.invoke @vmac_bf16x64_f32(%m3, %ns2, %r2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m5 = low.invoke @vmac_bf16x64_f32(%m4, %ns2, %r2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mb = low.invoke @vtrunc_f32x64_bf16(%m5) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %mb, %mix_v[%d] : vector<64xbf16>, view<1536xbf16>")
    e("    %nacc = low.invoke @vmac_bf16x64_f32(%acc, %mb, %mb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    scf.yield %nacc : vector<64xf32>")
    e("  }")
    e("  func.return %ss_out : vector<64xf32>")
    e("}")
    e("")

    # Finalize RMSNorm on mix_buf[3072] + hardware pack to BFP16EBS8 at out_buf[18432..21888)
    e("func.def noinline @hcwr_norm_pack_3072(%mix_buf: buffer, %p_buf: buffer, %out_buf: buffer, %ss_vec: vector<64xf32>, %scr_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %mix_v = buffer.view %mix_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %nw_v = buffer.view %p_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %hdr_v = buffer.view %p_buf[%o6144] : buffer -> view<16xf32>")
    e("  %tmp_f = buffer.view %scr_buf[%o0] : buffer -> view<64xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c10 = index.constant 10 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c3072 = index.constant 3072 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %ss = func.call @vsum64_via_buf(%ss_vec, %z0f, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("  %eps3072 = view.load %hdr_v[%c10] : view<16xf32> -> f32")
    e("  %ss_v = vector.splat %ss : vector<64xf32>")
    e("  %eps_v = vector.splat %eps3072 : vector<64xf32>")
    e("  %var_v = vector.addf %ss_v, %eps_v : vector<64xf32>")
    e("  vector.store %var_v, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %var = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %ir_raw = scalar.rsqrtf<afn> %var : f32")
    e("  %ir_hi, %ir_lo = func.call @split_f32_bf16x64(%ir_raw) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %sq_hi = vector.splatf 55.5 : vector<64xbf16>")
    e("  %sq_lo = vector.splatf -0.07437416 : vector<64xbf16>")
    e("  %inv0 = low.invoke @vmul_bf16x64_f32(%ir_hi, %sq_hi) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %inv1 = low.invoke @vmac_bf16x64_f32(%inv0, %ir_hi, %sq_lo) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %inv2 = low.invoke @vmac_bf16x64_f32(%inv1, %ir_lo, %sq_hi) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %inv2, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %inv_rms = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %ih, %il = func.call @split_f32_bf16x64(%inv_rms) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  scf.for %d = [%c0 to %c3072 step %c64] {")
    e("    %mb = vector.load %mix_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %nw = vector.load %nw_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %sc0 = low.invoke @vmul_bf16x64_f32(%mb, %ih) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sc1 = low.invoke @vmac_bf16x64_f32(%sc0, %mb, %il) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sch = low.invoke @vtrunc_f32x64_bf16(%sc1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %schf = low.invoke @vext_bf16x64_f32(%sch) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("    %screm = vector.subf %sc1, %schf : vector<64xf32>")
    e("    %scl = low.invoke @vtrunc_f32x64_bf16(%screm) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %y0 = low.invoke @vmul_bf16x64_f32(%sch, %nw) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %y1 = low.invoke @vmac_bf16x64_f32(%y0, %scl, %nw) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %yb = low.invoke @vtrunc_f32x64_bf16(%y1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %yb, %mix_v[%d] : vector<64xbf16>, view<3072xbf16>")
    e("  }")
    # Pack 6 x (8 x 8x8 BF16 = 1024 B) = 6,144 B -> 6 x 576 B = 3,456 B BFP16EBS8 at out_buf[18432..]
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i18432 = scalar.constant 18432 : i32")
    e("  scf.for %b = [%c0 to %c6 step %c1] {")
    e("    %bi = index.cast %b : index to i32")
    e("    %soff = scalar.muli %bi, %i1024 : i32")
    e("    %doff0 = scalar.muli %bi, %i576 : i32")
    e("    %doff = scalar.addi %i18432, %doff0 : i32")
    e("    low.invoke @pack_8blks_bf16_to_bfp8(%mix_buf, %soff, %out_buf, %doff) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%in_5stream: buffer, %params_in: buffer, %out_packed: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %in_5stream, %params_in, %out_packed : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {half_in_bytes} : offset")
    e(f"  %sz_in2 = index.constant {2 * half_in_bytes} : offset")
    e(f"  %sz_p = index.constant {HCWR_PARAMS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_tok_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_tok_bytes} : offset")
    e("  %sz_mix = index.constant 6144 : offset")
    e("  %sz_scr = index.constant 256 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{half_in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{half_in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_tok_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_tok_i32}xi32>, index -> channel<{tout}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %mixb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_mix : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<1x{half_in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_tok_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap1 : view<1x{half_in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_tok_i32}xi32>, index -> channel<{tout}>")

    _emit_1shot_bcast_16core(L, "p", p_i32, "%pg")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * total_col_halves * half_in_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr_p_bcast2(%mt_pch_{col}, %pch_{t0}, %pch_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_tok_per_core * out_tok_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcwr_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %nt = index.constant {n_tok_per_core} : index")
            e("    %z64 = vector.splatf 0.0 : vector<64xf32>")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e("    scf.for %t = [%c0 to %nt step %c1] {")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_tok_i32}xi32>)")
            e(f"      %ir0, %iv0 = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{half_in_i32}xi32>)")
            e(f"      %ss0 = func.call @hcwr_half_step(%inb_{tid}, %ob_{tid}, %mixb_{tid}, %c0, %z64, %pb_{tid}) : (buffer, buffer, buffer, index, vector<64xf32>, buffer) -> (vector<64xf32>)")
            e(f"      channel.release %ir0 : read<{tin}>")
            e(f"      %ir1, %iv1 = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{half_in_i32}xi32>)")
            e(f"      %ss1 = func.call @hcwr_half_step(%inb_{tid}, %ob_{tid}, %mixb_{tid}, %c1, %ss0, %pb_{tid}) : (buffer, buffer, buffer, index, vector<64xf32>, buffer) -> (vector<64xf32>)")
            e(f"      channel.release %ir1 : read<{tin}>")
            e(f"      func.call @hcwr_norm_pack_3072(%mixb_{tid}, %pb_{tid}, %ob_{tid}, %ss1, %scrb_{tid}) : (buffer, buffer, buffer, vector<64xf32>, buffer)")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 2: nc16_zcpu_relu2_dense_a_{L}
# Dense-C BF16 (K=4096) -> hardware vtanh clamped ReLU^2 -> BFP16EBS8 Dense-A!
# ---------------------------------------------------------------------------

def generate_relu2_dense_a(seq_len: int = 512, kernel_name: str = "nc16_zcpu_relu2_dense_a_512") -> str:
    """16-core zero-ERT Dense-C BF16 (K=4096) -> clamped ReLU^2 -> BFP16EBS8 Dense-A.

    Each packet processes 8 x 8x8 BF16 blocks (1,024 B = 512 elems -> 576 B BFP16EBS8).
    For L tokens x 4,096 dims = L * 8 packets (exact match to 16-S2MM Dense-C 8x8 tiles!).
    Core SRAM: in(cap=2: 8,192 B) + out(cap=2: 4,608 B) = 12,800 B <= 64 KiB!
    """
    assert seq_len % 16 == 0
    # Group 4 chunks of 8x8x8 = 4,096 B BF16 -> 2,304 B BFP16EBS8 per DMA packet (64B aligned!)
    in_pkt_bytes = 4096
    out_pkt_bytes = 2304
    in_i32 = in_pkt_bytes // 4
    out_i32 = out_pkt_bytes // 4
    total_pkts = (seq_len * 4096 * 2) // in_pkt_bytes
    assert total_pkts % 16 == 0
    n_iters = total_pkts // 16
    tin, tout = f"tile<{in_i32}xi32>", f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core Dense-C BF16 -> vtanh clamped ReLU^2 -> BFP16EBS8 Dense-A (L={seq_len}, K=4096)")
    _emit_common_helpers(L, include_relu2=True)
    _emit_16core_stream_dma(L, "r2a", in_i32, out_i32, n_iters)

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%c_tiled_in: buffer, %dense_a_out: buffer) {{")
    e("  %iu, %ou = buffer.assume.noalias %c_tiled_in, %dense_a_out : buffer, buffer")
    e("  %ig, %og = buffer.assume.alignment %iu, %ou {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in2 : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * 2 * n_iters * in_pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @r2a_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @r2a_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_iters * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @r2a_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @r2a_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e(f"    %ni = index.constant {n_iters} : index")
            e(f"    %i_in = scalar.constant {in_pkt_bytes} : i32")
            e(f"    %i_out = scalar.constant {out_pkt_bytes} : i32")
            e("    %i1024 = scalar.constant 1024 : i32")
            e("    %i576 = scalar.constant 576 : i32")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e("      %sl = index.rem %it, %c2 : index")
            e("      %sli = index.cast %sl : index to i32")
            e("      %ib = scalar.muli %sli, %i_in : i32")
            e("      %ob = scalar.muli %sli, %i_out : i32")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e("      scf.for %k = [%c0 to %c4 step %c1] {")
            e("        %ki = index.cast %k : index to i32")
            e("        %kr = scalar.muli %ki, %i1024 : i32")
            e("        %kw = scalar.muli %ki, %i576 : i32")
            e("        %soff = scalar.addi %ib, %kr : i32")
            e("        %doff = scalar.addi %ob, %kw : i32")
            e(f"        low.invoke @relu2_8blks_bf16_to_bfp8(%inb_{tid}, %soff, %ob_{tid}, %doff) : (buffer, i32, buffer, i32)")
            e("      }")
            e(f"      channel.release %ir : read<{tin}>")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 3: nc16_zcpu_dense_c_untile_{L}
# 16-S2MM Dense-C BF16 [L, 1024] -> row-major [L, 1024] BF16 (with opt K-acc)
# ---------------------------------------------------------------------------

def generate_dense_c_untile(seq_len: int = 512, kernel_name: str = "nc16_zcpu_dense_c_untile_512") -> str:
    """16-core zero-ERT 16-S2MM Dense-C BF16 untile + optional BF16 residual add.

    Untiles each 16x16 BF16 tile `[2_rh, 2_ch, 8_r, 8_c]` -> row-major `[16_r, 16_c]` BF16
    and adds `acc_in` (set to zero BO for ki==0, previous output BO for ki>0!).
    Core SRAM: in_a(cap=2: 8,192 B) + in_b(cap=2: 8,192 B) + out(cap=2: 8,192 B) = 24,576 B <= 64 KiB!
    """
    assert seq_len % 16 == 0
    pkt_bytes = 4096  # 8 x 512 B (8 tiles of 16x16 BF16 = 2,048 BF16 elements)
    pkt_i32 = pkt_bytes // 4
    total_pkts = (seq_len * 1024 * 2) // pkt_bytes
    assert total_pkts % 16 == 0
    n_iters = total_pkts // 16
    tp = f"tile<{pkt_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core 16-S2MM Dense-C BF16 untile + opt K-chunk add (L={seq_len}, N_tile=1024)")
    _emit_common_helpers(L)

    for tag in ("a", "b"):
        e(f"func.def inline @unt_{tag}_ing(%src: buffer, %base: offset, %dst: channel<{tp}>) {{")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e(f"  %cnt = index.constant {2 * n_iters} : index")
        e(f"  %st = index.constant {pkt_bytes} : offset")
        e("  scf.for %i = [%c0 to %cnt step %c1] {")
        e("    %rel = index.scale %i, %st : index, offset -> offset")
        e("    %off = index.add %base, %rel : offset")
        e(f"    %ext = buffer.view %src[%off] : buffer -> view<{pkt_i32}xi32>")
        e(f"    %w, %v = channel.reserve %dst : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
        e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{pkt_i32}xi32> to view<{pkt_i32}xi32> -> kernel.async.token")
        e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
        e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
        e(f"    channel.publish %w : write<{tp}>")
        e("  }")
        e("  func.return")
        e("}")
        e("")
        e(f"func.def inline @unt_{tag}_dist2(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>) {{")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e(f"  %n = index.constant {n_iters} : index")
        e("  scf.for %i = [%c0 to %n step %c1] {")
        e(f"    %r0, %sv0 = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
        e(f"    %w0, %dv0 = channel.reserve %d0 : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
        e(f"    channel.copy %r0 -> %w0 : read<{tp}>, write<{tp}>")
        e(f"    %r1, %sv1 = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
        e(f"    %w1, %dv1 = channel.reserve %d1 : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
        e(f"    channel.copy %r1 -> %w1 : read<{tp}>, write<{tp}>")
        e("  }")
        e("  func.return")
        e("}")
        e("")

    e(f"func.def inline @unt_fwd(%src: channel<{tp}>, %dst: channel<{tp}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_iters} : index")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tp}>, write<{tp}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @unt_egr(%dst: buffer, %base: offset, %src: channel<{tp}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_iters} : index")
    e(f"  %st = index.constant {pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{pkt_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{pkt_i32}xi32> to view<{pkt_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tp}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Untile 8 x 16x16 BF16 tiles [2_rh, 2_ch, 8_r, 8_c] -> row-major [16_r, 128_c] + add acc_in
    e("func.def noinline @untile_add_4096(%a_v: view<2048xbf16>, %b_v: view<2048xbf16>, %o_v: view<2048xbf16>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c2048 = index.constant 2048 : index")
    e("  %one_b = vector.splatf 1.0 : vector<64xbf16>")
    # First reorder 8 x [2_rh, 2_ch, 8_r, 8_c] into o_v as [16_r, 8_tile, 16_c], then add b_v in 64-lane SIMD!
    e("  scf.for %ti = [%c0 to %c8 step %c1] {")
    e("    %tbase = index.mul %ti, %c256 : index")
    e("    %cbase = index.mul %ti, %c16 : index")
    e("    %c2 = index.constant 2 : index")
    e("    scf.for %rh_i = [%c0 to %c2 step %c1] {")
    e("      %rh = index.mul %rh_i, %c8 : index")
    e("      %rh_src = index.mul %rh_i, %c128 : index")
    e("      scf.for %rr = [%c0 to %c8 step %c1] {")
    e("        %r_row = index.add %rh, %rr : index")
    e("        %row_off = index.mul %r_row, %c128 : index")
    e("        %dst0 = index.add %row_off, %cbase : index")
    e("        %dst1 = index.add %dst0, %c8 : index")
    e("        %rr8 = index.mul %rr, %c8 : index")
    e("        %s0_0 = index.add %tbase, %rh_src : index")
    e("        %src0 = index.add %s0_0, %rr8 : index")
    e("        %src1 = index.add %src0, %c64 : index")
    e("        %v0 = vector.load %a_v[%src0] : view<2048xbf16> -> vector<8xbf16>")
    e("        %v1 = vector.load %a_v[%src1] : view<2048xbf16> -> vector<8xbf16>")
    e("        vector.store %v0, %o_v[%dst0] : vector<8xbf16>, view<2048xbf16>")
    e("        vector.store %v1, %o_v[%dst1] : vector<8xbf16>, view<2048xbf16>")
    e("      }")
    e("    }")
    e("  }")
    e("  scf.for %d = [%c0 to %c2048 step %c64] {")
    e("    %va = vector.load %o_v[%d] : view<2048xbf16> -> vector<64xbf16>")
    e("    %vb = vector.load %b_v[%d] : view<2048xbf16> -> vector<64xbf16>")
    e("    %s0 = low.invoke @vmul_bf16x64_f32(%va, %one_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %s1 = low.invoke @vmac_bf16x64_f32(%s0, %vb, %one_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sb = low.invoke @vtrunc_f32x64_bf16(%s1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %sb, %o_v[%d] : vector<64xbf16>, view<2048xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%c_tiled_in: buffer, %acc_in: buffer, %tok_bf16_out: buffer) {{")
    e("  %au, %bu, %ou = buffer.assume.noalias %c_tiled_in, %acc_in, %tok_bf16_out : buffer, buffer, buffer")
    e("  %ag, %bg, %og = buffer.assume.alignment %au, %bu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz2 = index.constant {2 * pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        for tag in ("a", "b"):
            e(f"  %mt_{tag}_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz2 : buffer")
            e(f"  %mt_{tag}v_{col} = buffer.view %mt_{tag}_{col}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %mt_{tag}ch_{col} = channel.bind<fifo> %mt_{tag}v_{col}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            for tag in ("a", "b", "o"):
                e(f"  %b_{tag}_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz2 : buffer")
                e(f"  %v_{tag}_{tid} = buffer.view %b_{tag}_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
                e(f"  %ch_{tag}_{tid} = channel.bind<fifo> %v_{tag}_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * 2 * n_iters * pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @unt_a_ing(%ag, %coff_{col}, %mt_ach_{col}) : (buffer, offset, channel<{tp}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @unt_a_dist2(%mt_ach_{col}, %ch_a_{t0}, %ch_a_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @unt_b_ing(%bg, %coff_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tp}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @unt_b_dist2(%mt_bch_{col}, %ch_b_{t0}, %ch_b_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_iters * pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @unt_fwd(%ch_o_{t}, %mt_och_{t}) : (channel<{tp}>, channel<{tp}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @unt_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tp}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %ni = index.constant {n_iters} : index")
            e(f"    %st = index.constant {pkt_bytes} : offset")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e("      %sl = index.rem %it, %c2 : index")
            e("      %off = index.scale %sl, %st : index, offset -> offset")
            e(f"      %ra, %va = channel.acquire %ch_a_{tid} : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
            e(f"      %rb, %vb = channel.acquire %ch_b_{tid} : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
            e(f"      %wo, %vo = channel.reserve %ch_o_{tid} : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
            e(f"      %av = buffer.view %b_a_{tid}[%off] : buffer -> view<2048xbf16>")
            e(f"      %bv = buffer.view %b_b_{tid}[%off] : buffer -> view<2048xbf16>")
            e(f"      %ov = buffer.view %b_o_{tid}[%off] : buffer -> view<2048xbf16>")
            e("      func.call @untile_add_4096(%av, %bv, %ov) : (view<2048xbf16>, view<2048xbf16>, view<2048xbf16>)")
            e(f"      channel.release %ra : read<{tp}>")
            e(f"      channel.release %rb : read<{tp}>")
            e(f"      channel.publish %wo : write<{tp}>")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 4: nc16_zcpu_gdp_in_adapt_{L} (24 cores, 1 head/core -> kills 19.4 GB FP32 bounce!)
# ---------------------------------------------------------------------------

def generate_gdp_in_adapt(seq_len: int = 512, kernel_name: str = "nc16_zcpu_gdp_in_adapt_512") -> str:
    """16-core (8 cols x 2 rows) zero-CPU BO-to-BO GDP input adapter (0 ERT, 0 host FP32).

    Each column owns 3 GDP heads (24 heads total across 8 cols). Row 0 processes even
    4-token time-groups (all 3 heads), Row 1 processes odd 4-token time-groups -> 1-to-1
    core-to-Shim-S2MM streaming (16 flat S2MMs, 0 merge3!). Applies exact tail masking
    (`t >= L_real` -> zero v/k/q/gate and beta/decay = -1000.0f for identity S state!).
    Core SRAM: in(cap=2: 12,800 B) + out(cap=2: 12,800 B) + meta(64 B) = 25,664 B <= 64 KiB!
    """
    assert seq_len % 8 == 0
    n_tgrps_per_core = (seq_len // 4) // 2  # 64 (L=512) or 256 (L=2048)
    n_pkts_per_core = 3 * n_tgrps_per_core  # 3 heads per 4-token group
    pkt_bytes = 6400
    pkt_i32 = pkt_bytes // 4  # 1,600
    meta_i32 = 16             # 64 B: [0]=L_real (i32)
    tp = f"tile<{pkt_i32}xi32>"
    tm = f"tile<{meta_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core BO-to-BO GDP Input Adapter (L={seq_len}, 24 heads, 0 host FP32 bounce, tail identity mask)")
    _emit_common_helpers(L)

    # Column ingress streams 2 rows x 3 heads x n_tgrps_per_core packets (contiguous per 4-tok group!)
    e(f"func.def inline @gdpi_ing(%src: buffer, %base: offset, %dst: channel<{tp}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {2 * n_pkts_per_core} : index")
    e(f"  %st = index.constant {pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{pkt_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{pkt_i32}xi32> to view<{pkt_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tp}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @gdpi_dist2(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_tgrps_per_core} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    for dst in ("%d0", "%d1"):
        for h in range(3):
            e(f"    %r_{dst[1:]}_{h}, %sv_{dst[1:]}_{h} = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
            e(f"    %w_{dst[1:]}_{h}, %dv_{dst[1:]}_{h} = channel.reserve {dst} : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
            e(f"    channel.copy %r_{dst[1:]}_{h} -> %w_{dst[1:]}_{h} : read<{tp}>, write<{tp}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @gdpi_m_bcast2(%src: channel<{tm}>, %d0: channel<{tm}>, %d1: channel<{tm}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tm}> -> (read<{tm}>, view<{meta_i32}xi32>)")
    e(f"  %r0, %r1 = channel.fanout %r : read<{tm}> -> (read<{tm}>, read<{tm}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tm}> -> (write<{tm}>, view<{meta_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tm}> -> (write<{tm}>, view<{meta_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tm}>, write<{tm}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tm}>, write<{tm}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @gdpi_fwd(%src: channel<{tp}>, %dst: channel<{tp}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {n_pkts_per_core} : index")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tp}>, write<{tp}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Flat 1-level Shim S2MM egress (16 flat S2MMs, 0 ERT!)
    e(f"func.def inline @gdpi_egr(%dst: buffer, %base: offset, %src: channel<{tp}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {n_pkts_per_core} : index")
    e(f"  %pkt_st = index.constant {pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %pkt_st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{pkt_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{pkt_i32}xi32> to view<{pkt_i32}xi32> -> kernel.async.token")
    e("    %grp = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tp}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @gdpi_pack_4tok(%in_buf: buffer, %out_buf: buffer, %slot_off: offset, %tgrp_idx: index, %l_real: i32) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c768 = index.constant 768 : index")
    e("  %o1600 = index.constant 1600 : offset")
    e("  %o1536 = index.constant 1536 : offset")
    e("  %z64 = vector.splatf 0.0 : vector<64xbf16>")
    e("  %m1000 = scalar.constant -1000.0 : f32")
    e("  %p4 = index.mul %tgrp_idx, %c4 : index")
    e("  scf.for %ti = [%c0 to %c4 step %c1] {")
    e("    %tok_idx = index.add %p4, %ti : index")
    e("    %tok_i32 = index.cast %tok_idx : index to i32")
    e("    %is_valid = scalar.cmpi slt, %tok_i32, %l_real : i32")
    e("    %toff0 = index.scale %ti, %o1600 : index, offset -> offset")
    e("    %toff = index.add %slot_off, %toff0 : offset")
    e("    %in_bf = buffer.view %in_buf[%toff] : buffer -> view<800xbf16>")
    e("    %out_bf = buffer.view %out_buf[%toff] : buffer -> view<800xbf16>")
    e("    %moff = index.add %toff, %o1536 : offset")
    e("    %in_m = buffer.view %in_buf[%moff] : buffer -> view<4xbf16>")
    e("    %out_m = buffer.view %out_buf[%moff] : buffer -> view<4xf32>")
    e("    scf.if %is_valid {")
    e("      scf.for %d = [%c0 to %c768 step %c64] {")
    e("        %v = vector.load %in_bf[%d] : view<800xbf16> -> vector<64xbf16>")
    e("        vector.store %v, %out_bf[%d] : vector<64xbf16>, view<800xbf16>")
    e("      }")
    e("      scf.for %k = [%c0 to %c4 step %c1] {")
    e("        %b = view.load %in_m[%k] : view<4xbf16> -> bf16")
    e("        %f = scalar.extf %b : bf16 to f32")
    e("        view.store %f, %out_m[%k] : f32, view<4xf32>")
    e("      }")
    e("    } else {")
    e("      scf.for %d = [%c0 to %c768 step %c64] {")
    e("        vector.store %z64, %out_bf[%d] : vector<64xbf16>, view<800xbf16>")
    e("      }")
    e("      scf.for %k = [%c0 to %c4 step %c1] {")
    e("        view.store %m1000, %out_m[%k] : f32, view<4xf32>")
    e("      }")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%proj_in: buffer, %meta_in: buffer, %gdp_raw_out: buffer) {{")
    e("  %iu, %mu, %ou = buffer.assume.noalias %proj_in, %meta_in, %gdp_raw_out : buffer, buffer, buffer")
    e("  %ig, %mg, %og = buffer.assume.alignment %iu, %mu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz2 = index.constant {2 * pkt_bytes} : offset")
    e(f"  %sz_m = index.constant {meta_i32 * 4} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz2 : buffer")
        e(f"  %mt_m_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_m : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{pkt_i32}xi32>")
        e(f"  %mt_mv_{col} = buffer.view %mt_m_{col}[%o] : buffer -> view<1x{meta_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")
        e(f"  %mt_mch_{col} = channel.bind<fifo> %mt_mv_{col}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<{tm}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz2 : buffer")
            e(f"  %mb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_m : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz2 : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %mv_{tid} = buffer.view %mb_{tid}[%o] : buffer -> view<1x{meta_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")
            e(f"  %mch_{tid} = channel.bind<fifo> %mv_{tid}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<{tm}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{tp}>")

    _emit_1shot_bcast_16core(L, "m", meta_i32, "%mg")

    col_bytes = 2 * n_pkts_per_core * pkt_bytes
    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * col_bytes} : offset")
        e(f"  %ooff_{t0} = index.constant {t0 * n_pkts_per_core * pkt_bytes} : offset")
        e(f"  %ooff_{t1} = index.constant {t1 * n_pkts_per_core * pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdpi_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tp}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdpi_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdpi_m_bcast2(%mt_mch_{col}, %mch_{t0}, %mch_{t1}) : (channel<{tm}>, channel<{tm}>, channel<{tm}>) }}")
        for t in (t0, t1):
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdpi_fwd(%och_{t}, %mt_och_{t}) : (channel<{tp}>, channel<{tp}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @gdpi_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tp}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c3 = index.constant 3 : index")
            e(f"    %cr = index.constant {r} : index")
            e(f"    %ng = index.constant {n_tgrps_per_core} : index")
            e(f"    %st = index.constant {pkt_bytes} : offset")
            e(f"    %mr, %mv = channel.acquire %mch_{tid} : channel<{tm}> -> (read<{tm}>, view<{meta_i32}xi32>)")
            e("    %l_real = view.load %mv[%c0] : view<16xi32> -> i32")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e("      %g2 = index.mul %g, %c2 : index")
            e("      %tgrp = index.add %g2, %cr : index")
            e("      %g3 = index.mul %g, %c3 : index")
            e("      scf.for %h = [%c0 to %c3 step %c1] {")
            e("        %pidx = index.add %g3, %h : index")
            e("        %sl = index.rem %pidx, %c2 : index")
            e("        %off = index.scale %sl, %st : index, offset -> offset")
            e(f"        %ir, %iv = channel.acquire %inch_{tid} : channel<{tp}> -> (read<{tp}>, view<{pkt_i32}xi32>)")
            e(f"        %ow, %ov = channel.reserve %och_{tid} : channel<{tp}> -> (write<{tp}>, view<{pkt_i32}xi32>)")
            e(f"        func.call @gdpi_pack_4tok(%inb_{tid}, %ob_{tid}, %off, %tgrp, %l_real) : (buffer, buffer, offset, index, i32)")
            e(f"        channel.release %ir : read<{tp}>")
            e(f"        channel.publish %ow : write<{tp}>")
            e("      }")
            e("    }")
            e(f"    channel.release %mr : read<{tm}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 5 & 6 & 7: Generic BF16 -> BFP16EBS8 (optional scale) BO-to-BO Adapters
#   - nc16_zcpu_gdp_out_to_a_{512,2048}  (GDP y_s_out [L, 1536] BF16 -> Dense-A BFP16EBS8)
#   - nc16_zcpu_dsa_qkv_adapt_{512,2048} (DSA Q [L, 4096] BF16 * 0.0625*log2(e) -> dsa_q BFP16EBS8)
#   - nc16_zcpu_dsa_o_to_a_{512,2048}    (DSA O [L, 4096] BF16 -> Dense-A BFP16EBS8)
# ---------------------------------------------------------------------------

def generate_bf16_to_bfp8_adapt(
    seq_len: int,
    width: int,
    kernel_name: str,
    scale: float = 1.0,
) -> str:
    """16-core zero-ERT BF16 -> (optional scale) -> BFP16EBS8 BO-to-BO adapter.

    Streams 4,096 B (2,048 BF16) -> 2,304 B (BFP16EBS8) packets via native hardware
    `vst.push.bfp16ebs8.from.fp32`. Core SRAM = 12,800 B <= 64 KiB!
    """
    in_pkt_bytes = 4096
    out_pkt_bytes = 2304
    in_i32 = in_pkt_bytes // 4
    out_i32 = out_pkt_bytes // 4
    total_bytes = seq_len * width * 2
    assert total_bytes % (16 * in_pkt_bytes) == 0, f"{seq_len}*{width}*2 not divisible by {16*in_pkt_bytes}"
    n_iters = total_bytes // (16 * in_pkt_bytes)
    tin, tout = f"tile<{in_i32}xi32>", f"tile<{out_i32}xi32>"
    scaled = abs(scale - 1.0) > 1e-7

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core BF16 -> BFP16EBS8 Adapter ({kernel_name}, L={seq_len}, D={width}, scale={scale})")
    _emit_common_helpers(L, include_bfp8=True)
    _emit_16core_stream_dma(L, "b2b", in_i32, out_i32, n_iters)

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%bf16_in: buffer, %bfp8_out: buffer) {{")
    e("  %iu, %ou = buffer.assume.noalias %bf16_in, %bfp8_out : buffer, buffer")
    e("  %ig, %og = buffer.assume.alignment %iu, %ou {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in2 : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * 2 * n_iters * in_pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @b2b_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @b2b_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_iters * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @b2b_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @b2b_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e(f"    %ni = index.constant {n_iters} : index")
            e(f"    %i_in = scalar.constant {in_pkt_bytes} : i32")
            e(f"    %i_out = scalar.constant {out_pkt_bytes} : i32")
            e("    %i1024 = scalar.constant 1024 : i32")
            e("    %i576 = scalar.constant 576 : i32")
            if scaled:
                e(f"    %sc_p = scalar.constant {_bf16_pair_i32(scale)} : i32")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e("      %sl = index.rem %it, %c2 : index")
            e("      %sli = index.cast %sl : index to i32")
            e("      %ib = scalar.muli %sli, %i_in : i32")
            e("      %ob = scalar.muli %sli, %i_out : i32")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e("      scf.for %k = [%c0 to %c4 step %c1] {")
            e("        %ki = index.cast %k : index to i32")
            e("        %kr = scalar.muli %ki, %i1024 : i32")
            e("        %kw = scalar.muli %ki, %i576 : i32")
            e("        %soff = scalar.addi %ib, %kr : i32")
            e("        %doff = scalar.addi %ob, %kw : i32")
            if scaled:
                e(f"        low.invoke @pack_8blks_bf16_scaled_to_bfp8(%inb_{tid}, %soff, %ob_{tid}, %doff, %sc_p) : (buffer, i32, buffer, i32, i32)")
            else:
                e(f"        low.invoke @pack_8blks_bf16_to_bfp8(%inb_{tid}, %soff, %ob_{tid}, %doff) : (buffer, i32, buffer, i32)")
            e("      }")
            e(f"      channel.release %ir : read<{tin}>")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 8: nc16_zcpu_moe_w1_relu2_w2a_{64,256}
# MoE W1 FP32 tiled C BO -> hardware vtanh clamped ReLU^2 -> MoE W2 BFP16EBS8 A BO!
# KILLS FusedW1OutRelu2ToW2InRow (~25 GB host FP32 bounce at L=4096!)
# ---------------------------------------------------------------------------

def generate_moe_w1_relu2_w2a(m_batch: int = 64, kernel_name: str = "nc16_zcpu_moe_w1_relu2_w2a_64") -> str:
    """16-core zero-ERT MoE W1 FP32 C -> vtanh clamped ReLU^2 -> W2 BFP16EBS8 A.

    Input : [m_batch, 4096] FP32 tiled C (`m_batch * 16,384 B`: 1 MiB @ M=64, 4 MiB @ M=256).
    Output: [m_batch, 4096] BFP16EBS8 W2 A (`m_batch * 4,608 B`: 294,912 B @ M=64, 1,179,648 B @ M=256).
    Core SRAM: in(cap=2: 16,384 B) + out(cap=2: 4,608 B) = 20,992 B <= 64 KiB!
    """
    assert m_batch % 64 == 0
    in_pkt_bytes = 8192   # 4 x 2,048 B = 4 x (8 x 8x8 FP32) = 2,048 FP32
    out_pkt_bytes = 2304  # 4 x 576 B = 2,304 B BFP16EBS8
    in_i32 = in_pkt_bytes // 4
    out_i32 = out_pkt_bytes // 4
    total_in_bytes = m_batch * 4096 * 4
    assert total_in_bytes % (16 * in_pkt_bytes) == 0
    n_iters = total_in_bytes // (16 * in_pkt_bytes)
    tin, tout = f"tile<{in_i32}xi32>", f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core MoE W1 FP32 C -> vtanh clamped ReLU^2 -> W2 BFP16EBS8 A (M={m_batch}, K=4096)")
    _emit_common_helpers(L, include_relu2=True)
    _emit_16core_stream_dma(L, "mw1", in_i32, out_i32, n_iters)

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%w1_c_f32_in: buffer, %w2_a_bfp8_out: buffer) {{")
    e("  %iu, %ou = buffer.assume.noalias %w1_c_f32_in, %w2_a_bfp8_out : buffer, buffer")
    e("  %ig, %og = buffer.assume.alignment %iu, %ou {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in2 : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * 2 * n_iters * in_pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mw1_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mw1_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_iters * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mw1_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mw1_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c4 = index.constant 4 : index")
            e(f"    %ni = index.constant {n_iters} : index")
            e(f"    %i_in = scalar.constant {in_pkt_bytes} : i32")
            e(f"    %i_out = scalar.constant {out_pkt_bytes} : i32")
            e("    %i2048 = scalar.constant 2048 : i32")
            e("    %i576 = scalar.constant 576 : i32")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e("      %sl = index.rem %it, %c2 : index")
            e("      %sli = index.cast %sl : index to i32")
            e("      %ib = scalar.muli %sli, %i_in : i32")
            e("      %ob = scalar.muli %sli, %i_out : i32")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e("      scf.for %k = [%c0 to %c4 step %c1] {")
            e("        %ki = index.cast %k : index to i32")
            e("        %kr = scalar.muli %ki, %i2048 : i32")
            e("        %kw = scalar.muli %ki, %i576 : i32")
            e("        %soff = scalar.addi %ib, %kr : i32")
            e("        %doff = scalar.addi %ob, %kw : i32")
            e(f"        low.invoke @relu2_8blks_f32_to_bfp8(%inb_{tid}, %soff, %ob_{tid}, %doff) : (buffer, i32, buffer, i32)")
            e("      }")
            e(f"      channel.release %ir : read<{tin}>")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 9: nc16_zcpu_moe_gather_w1a_{64,256}
# 24-core (32 dims/core = 768 EXACT!) local-SRAM dynamic indirect token gather!
# KILLS PackDenseMx768Gather (ZERO CPU activation touch!)
# ---------------------------------------------------------------------------

def generate_moe_gather_w1a(m_batch: int = 64, kernel_name: str = "nc16_zcpu_moe_gather_w1a_64") -> str:
    """16-core (8 cols x 2 rows, 48 dims/core = 768 EXACT!) local-SRAM dynamic indirect gather -> BFP16EBS8.

    1-to-1 core-to-Shim-S2MM (16 flat S2MMs, 0 merge3, 0 ERT)!
    Bindings: (%h_lat_slice_in, %tok_ids_in, %w1_a_out)
      - h_lat_slice_in: [16_core, 256_tok, 48_dim] BF16 (24,576 B/core, 393,216 B total).
      - tok_ids_in    : [m_batch] i32 (indices in [0..255], or -1 for padded rows -> zeroed!).
      - w1_a_out      : [16_core, m_batch/32, 32_tok x 48_dim -> 1,728 B BFP16EBS8 (3 x 576 B!)].
    Core SRAM: h_local(24,576) + ids(1,024) + stage(3,072) + out(cap=2: 3,456) = 32,128 B <= 64 KiB!
    """
    assert m_batch in (64, 256)
    h_bytes = 256 * 48 * 2            # 24,576 B per core
    h_i32 = h_bytes // 4              # 6,144
    ids_bytes = max(64, m_batch * 4)  # 256 B (M=64) or 1,024 B (M=256)
    ids_i32 = ids_bytes // 4
    n_groups = m_batch // 32          # 2 (M=64) or 8 (M=256)
    out_pkt_bytes = 1728              # 32 toks x 48 dims = 1,536 elems = 3 x 512 -> 3 x 576 = 1,728 B (27 x 64 B!)
    out_i32 = out_pkt_bytes // 4      # 432
    th, ti, to = f"tile<{h_i32}xi32>", f"tile<{ids_i32}xi32>", f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core Local-SRAM Indirect MoE Gather -> BFP16EBS8 W1_A (M={m_batch}, D=768=16x48)")
    _emit_common_helpers(L, include_bfp8=True)

    e(f"func.def inline @mg_h_ing(%src: buffer, %base: offset, %dst: channel<{th}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e(f"  %st = index.constant {h_bytes} : offset")
    e("  scf.for %i = [%c0 to %c2 step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{h_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{h_i32}xi32> to view<{h_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{th}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @mg_h_dist2(%src: channel<{th}>, %d0: channel<{th}>, %d1: channel<{th}>) {{")
    for r in range(2):
        e(f"  %r{r}, %sv{r} = channel.acquire %src : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{th}> -> (write<{th}>, view<{h_i32}xi32>)")
        e(f"  channel.copy %r{r} -> %w{r} : read<{th}>, write<{th}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @mg_id_bcast2(%src: channel<{ti}>, %d0: channel<{ti}>, %d1: channel<{ti}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{ti}> -> (read<{ti}>, view<{ids_i32}xi32>)")
    e(f"  %r0, %r1 = channel.fanout %r : read<{ti}> -> (read<{ti}>, read<{ti}>)")
    for r in range(2):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{ti}> -> (write<{ti}>, view<{ids_i32}xi32>)")
        e(f"  channel.copy %r{r} -> %w{r} : read<{ti}>, write<{ti}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @mg_fwd(%src: channel<{to}>, %dst: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{to}>, write<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @mg_egr(%dst: buffer, %base: offset, %src: channel<{to}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {n_groups} : index")
    e(f"  %st = index.constant {out_pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{out_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{to}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def noinline @mg_gather_32(%h_buf: buffer, %ids_v: view<{ids_i32}xi32>, %g_idx: index, %stg_buf: buffer, %out_buf: buffer, %out_off: i32) {{")
    e("  %o0 = index.constant 0 : offset")
    e("  %h_v = buffer.view %h_buf[%o0] : buffer -> view<256x48xbf16>")
    e("  %stg_v = buffer.view %stg_buf[%o0] : buffer -> view<32x48xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %z16 = vector.splatf 0.0 : vector<16xbf16>")
    e("  %izero = scalar.constant 0 : i32")
    e("  %i256 = scalar.constant 256 : i32")
    e("  %g32 = index.mul %g_idx, %c32 : index")
    e("  scf.for %u = [%c0 to %c32 step %c1] {")
    e("    %bi = index.add %g32, %u : index")
    e(f"    %tid_raw = view.load %ids_v[%bi] : view<{ids_i32}xi32> -> i32")
    e("    %ge0 = scalar.cmpi sge, %tid_raw, %izero : i32")
    e("    %lt256 = scalar.cmpi slt, %tid_raw, %i256 : i32")
    e("    %ok = scalar.andi %ge0, %lt256 : i1")
    e("    scf.if %ok {")
    e("      %ti_x = index.cast %tid_raw : i32 to index")
    e("      %ti_c = index.assume %ti_x [range(%ti_x, 0, 255)] : index")
    e("      %r0 = vector.load %h_v[%ti_c, %c0] : view<256x48xbf16> -> vector<16xbf16>")
    e("      %r1 = vector.load %h_v[%ti_c, %c16] : view<256x48xbf16> -> vector<16xbf16>")
    e("      %r2 = vector.load %h_v[%ti_c, %c32] : view<256x48xbf16> -> vector<16xbf16>")
    e("      vector.store %r0, %stg_v[%u, %c0] : vector<16xbf16>, view<32x48xbf16>")
    e("      vector.store %r1, %stg_v[%u, %c16] : vector<16xbf16>, view<32x48xbf16>")
    e("      vector.store %r2, %stg_v[%u, %c32] : vector<16xbf16>, view<32x48xbf16>")
    e("    } else {")
    e("      vector.store %z16, %stg_v[%u, %c0] : vector<16xbf16>, view<32x48xbf16>")
    e("      vector.store %z16, %stg_v[%u, %c16] : vector<16xbf16>, view<32x48xbf16>")
    e("      vector.store %z16, %stg_v[%u, %c32] : vector<16xbf16>, view<32x48xbf16>")
    e("    }")
    e("  }")
    # Pack 3,072 B BF16 (3 x 1,024 B) -> 1,728 B BFP16EBS8 (3 x 576 B)
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  scf.for %k = [%c0 to %c3 step %c1] {")
    e("    %ki = index.cast %k : index to i32")
    e("    %soff = scalar.muli %ki, %i1024 : i32")
    e("    %doff0 = scalar.muli %ki, %i576 : i32")
    e("    %doff = scalar.addi %out_off, %doff0 : i32")
    e("    low.invoke @pack_8blks_bf16_to_bfp8(%stg_buf, %soff, %out_buf, %doff) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%h_lat_slice_in: buffer, %tok_ids_in: buffer, %w1_a_out: buffer) {{")
    e("  %hu, %iu, %ou = buffer.assume.noalias %h_lat_slice_in, %tok_ids_in, %w1_a_out : buffer, buffer, buffer")
    e("  %hg, %ig, %og = buffer.assume.alignment %hu, %iu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_h = index.constant {h_bytes} : offset")
    e(f"  %sz_i = index.constant {ids_bytes} : offset")
    e("  %sz_stg = index.constant 3072 : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_h_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_h : buffer")
        e(f"  %mt_id_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_i : buffer")
        e(f"  %mt_hv_{col} = buffer.view %mt_h_{col}[%o] : buffer -> view<1x{h_i32}xi32>")
        e(f"  %mt_idv_{col} = buffer.view %mt_id_{col}[%o] : buffer -> view<1x{ids_i32}xi32>")
        e(f"  %mt_hch_{col} = channel.bind<fifo> %mt_hv_{col}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
        e(f"  %mt_idch_{col} = channel.bind<fifo> %mt_idv_{col}, %cap1 : view<1x{ids_i32}xi32>, index -> channel<{ti}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{to}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %hb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_h : buffer")
            e(f"  %idb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_i : buffer")
            e(f"  %stgb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_stg : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            e(f"  %hv_{tid} = buffer.view %hb_{tid}[%o] : buffer -> view<1x{h_i32}xi32>")
            e(f"  %idv_{tid} = buffer.view %idb_{tid}[%o] : buffer -> view<1x{ids_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %hch_{tid} = channel.bind<fifo> %hv_{tid}, %cap1 : view<1x{h_i32}xi32>, index -> channel<{th}>")
            e(f"  %idch_{tid} = channel.bind<fifo> %idv_{tid}, %cap1 : view<1x{ids_i32}xi32>, index -> channel<{ti}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{to}>")

    _emit_1shot_bcast_16core(L, "id", ids_i32, "%ig")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %hoff_{col} = index.constant {col * 2 * h_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg_h_ing(%hg, %hoff_{col}, %mt_hch_{col}) : (buffer, offset, channel<{th}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg_h_dist2(%mt_hch_{col}, %hch_{t0}, %hch_{t1}) : (channel<{th}>, channel<{th}>, channel<{th}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg_id_bcast2(%mt_idch_{col}, %idch_{t0}, %idch_{t1}) : (channel<{ti}>, channel<{ti}>, channel<{ti}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_groups * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg_fwd(%och_{t}, %mt_och_{t}) : (channel<{to}>, channel<{to}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @mg_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{to}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %i_out = scalar.constant {out_pkt_bytes} : i32")
            e(f"    %hr, %hv = channel.acquire %hch_{tid} : channel<{th}> -> (read<{th}>, view<{h_i32}xi32>)")
            e(f"    %ir, %iv = channel.acquire %idch_{tid} : channel<{ti}> -> (read<{ti}>, view<{ids_i32}xi32>)")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e("      %sl = index.rem %g, %c2 : index")
            e("      %sli = index.cast %sl : index to i32")
            e("      %ooff = scalar.muli %sli, %i_out : i32")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
            e(f"      func.call @mg_gather_32(%hb_{tid}, %iv, %g, %stgb_{tid}, %ob_{tid}, %ooff) : (buffer, view<{ids_i32}xi32>, index, buffer, buffer, i32)")
            e(f"      channel.publish %ow : write<{to}>")
            e("    }")
            e(f"    channel.release %ir : read<{ti}>")
            e(f"    channel.release %hr : read<{th}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 10: nc16_zcpu_moe_scatter_w2c_{64,256}
# 16-core (48 dims/core = 768 EXACT!) local-SRAM dynamic indirect FP32 scatter-add!
# KILLS ScatterAddW2DenseOutCol (ZERO CPU activation touch!)
# ---------------------------------------------------------------------------

def generate_moe_scatter_w2c(m_batch: int = 64, kernel_name: str = "nc16_zcpu_moe_scatter_w2c_64") -> str:
    """16-core (8 cols x 2 rows, 48 dims/core = 768) local-SRAM weighted FP32 scatter-add.

    Uses exactly 2 S2MM channels/core (data_ch multiplexing 8 acc_in + n_groups w2_c_in
    packets of identical 3,072 B size, plus 1-shot meta_ch) + 1 MM2S channel/core ->
    16 flat Shim S2MMs, 0 ERT!
    Bindings: (%data_in, %ids_wts_in, %acc_out)
      - data_in   : [8_col, (8 + n_groups), 2_row, 3,072 B] FP32 (first 8 pkts/core = acc_in, next n_groups = w2_c)
      - ids_wts_in: [2 * m_batch] i32/f32 (first m_batch = tok_ids in [0..127] or -1; next m_batch = f32 weights)
      - acc_out   : [16_core, 128_tok, 48_dim] FP32 (24,576 B/core)
    Core SRAM: acc_local(24,576) + data_in(cap=2: 6,144) + meta(2,048) + acc_out(3,072) = 35,840 B <= 64 KiB!
    """
    assert m_batch in (64, 256)
    pkt_bytes = 3072             # 16 toks x 48 dims x 4 B (same for acc chunk & w2 group!)
    pkt_i32 = pkt_bytes // 4     # 768
    n_groups = m_batch // 16     # 4 (M=64) or 16 (M=256)
    n_data_pkts = 8 + n_groups   # 12 (M=64) or 24 (M=256) packets per core
    meta_bytes = 2 * max(64, m_batch * 4)  # 512 B (M=64) or 2,048 B (M=256)
    meta_i32 = meta_bytes // 4
    td, tm = f"tile<{pkt_i32}xi32>", f"tile<{meta_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core Local-SRAM Indirect FP32 MoE Scatter-Add (M={m_batch}, D=768=16x48, 2 S2MM/core)")
    _emit_common_helpers(L)

    e(f"func.def inline @ms_data_ing(%src: buffer, %base: offset, %dst: channel<{td}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {2 * n_data_pkts} : index")
    e(f"  %st = index.constant {pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{pkt_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{td}> -> (write<{td}>, view<{pkt_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{pkt_i32}xi32> to view<{pkt_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{td}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @ms_data_dist2(%src: channel<{td}>, %d0: channel<{td}>, %d1: channel<{td}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_data_pkts} : index")
    e("  scf.for %k = [%c0 to %n step %c1] {")
    e(f"    %r0, %sv0 = channel.acquire %src : channel<{td}> -> (read<{td}>, view<{pkt_i32}xi32>)")
    e(f"    %w0, %dv0 = channel.reserve %d0 : channel<{td}> -> (write<{td}>, view<{pkt_i32}xi32>)")
    e(f"    channel.copy %r0 -> %w0 : read<{td}>, write<{td}>")
    e(f"    %r1, %sv1 = channel.acquire %src : channel<{td}> -> (read<{td}>, view<{pkt_i32}xi32>)")
    e(f"    %w1, %dv1 = channel.reserve %d1 : channel<{td}> -> (write<{td}>, view<{pkt_i32}xi32>)")
    e(f"    channel.copy %r1 -> %w1 : read<{td}>, write<{td}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @ms_m_bcast2(%src: channel<{tm}>, %d0: channel<{tm}>, %d1: channel<{tm}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tm}> -> (read<{tm}>, view<{meta_i32}xi32>)")
    e(f"  %r0, %r1 = channel.fanout %r : read<{tm}> -> (read<{tm}>, read<{tm}>)")
    for r in range(2):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tm}> -> (write<{tm}>, view<{meta_i32}xi32>)")
        e(f"  channel.copy %r{r} -> %w{r} : read<{tm}>, write<{tm}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @ms_acc_fwd(%src: channel<{td}>, %dst: channel<{td}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  scf.for %k = [%c0 to %c8 step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{td}> -> (read<{td}>, view<{pkt_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{td}> -> (write<{td}>, view<{pkt_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{td}>, write<{td}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @ms_acc_egr(%dst: buffer, %base: offset, %src: channel<{td}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %cnt = index.constant 8 : index")
    e(f"  %st = index.constant {pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %st : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{td}> -> (read<{td}>, view<{pkt_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{pkt_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{pkt_i32}xi32> to view<{pkt_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{td}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    half_meta_bytes = meta_bytes // 2
    half_meta_i32 = half_meta_bytes // 4
    e(f"func.def noinline @ms_scatter_16(%acc_buf: buffer, %w2_v: view<16x48xf32>, %meta_buf: buffer, %g_idx: index) {{")
    e("  %o0 = index.constant 0 : offset")
    e(f"  %ow = index.constant {half_meta_bytes} : offset")
    e("  %acc_v = buffer.view %acc_buf[%o0] : buffer -> view<128x48xf32>")
    e(f"  %ids_v = buffer.view %meta_buf[%o0] : buffer -> view<{half_meta_i32}xi32>")
    e(f"  %wts_v = buffer.view %meta_buf[%ow] : buffer -> view<{half_meta_i32}xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %izero = scalar.constant 0 : i32")
    e("  %i128 = scalar.constant 128 : i32")
    e("  %g16 = index.mul %g_idx, %c16 : index")
    e("  scf.for %u = [%c0 to %c16 step %c1] {")
    e("    %bi = index.add %g16, %u : index")
    e(f"    %tid_raw = view.load %ids_v[%bi] : view<{half_meta_i32}xi32> -> i32")
    e("    %ge0 = scalar.cmpi sge, %tid_raw, %izero : i32")
    e("    %lt128 = scalar.cmpi slt, %tid_raw, %i128 : i32")
    e("    %ok = scalar.andi %ge0, %lt128 : i1")
    e("    scf.if %ok {")
    e(f"      %wt = view.load %wts_v[%bi] : view<{half_meta_i32}xf32> -> f32")
    e("      %ti_x = index.cast %tid_raw : i32 to index")
    e("      %ti_c = index.assume %ti_x [range(%ti_x, 0, 127)] : index")
    e("      %wv = vector.splat %wt : vector<16xf32>")
    for off_sym in ("%c0", "%c16", "%c32"):
        tag = off_sym[2:]
        e(f"      %a{tag} = vector.load %acc_v[%ti_c, {off_sym}] : view<128x48xf32> -> vector<16xf32>")
        e(f"      %x{tag} = vector.load %w2_v[%u, {off_sym}] : view<16x48xf32> -> vector<16xf32>")
        e(f"      %p{tag} = vector.mulf %x{tag}, %wv : vector<16xf32>")
        e(f"      %n{tag} = vector.addf %a{tag}, %p{tag} : vector<16xf32>")
        e(f"      vector.store %n{tag}, %acc_v[%ti_c, {off_sym}] : vector<16xf32>, view<128x48xf32>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%data_in: buffer, %ids_wts_in: buffer, %acc_out: buffer) {{")
    e("  %du, %mu, %aou = buffer.assume.noalias %data_in, %ids_wts_in, %acc_out : buffer, buffer, buffer")
    e("  %dg, %mg, %aog = buffer.assume.alignment %du, %mu, %aou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_d = index.constant {pkt_bytes} : offset")
    e(f"  %sz_d2 = index.constant {2 * pkt_bytes} : offset")
    e(f"  %sz_m = index.constant {meta_bytes} : offset")
    e("  %sz_loc = index.constant 24576 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_d_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_d2 : buffer")
        e(f"  %mt_m_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_m : buffer")
        e(f"  %mt_dv_{col} = buffer.view %mt_d_{col}[%o] : buffer -> view<2x{pkt_i32}xi32>")
        e(f"  %mt_mv_{col} = buffer.view %mt_m_{col}[%o] : buffer -> view<1x{meta_i32}xi32>")
        e(f"  %mt_dch_{col} = channel.bind<fifo> %mt_dv_{col}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{td}>")
        e(f"  %mt_mch_{col} = channel.bind<fifo> %mt_mv_{col}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<{tm}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_ao_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_d2 : buffer")
            e(f"  %mt_aov_{tid} = buffer.view %mt_ao_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %mt_aoch_{tid} = channel.bind<fifo> %mt_aov_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{td}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %loc_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_loc : buffer")
            e(f"  %db_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_d2 : buffer")
            e(f"  %mb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_m : buffer")
            e(f"  %aob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_d : buffer")
            e(f"  %dv_{tid} = buffer.view %db_{tid}[%o] : buffer -> view<2x{pkt_i32}xi32>")
            e(f"  %mv_{tid} = buffer.view %mb_{tid}[%o] : buffer -> view<1x{meta_i32}xi32>")
            e(f"  %aov_{tid} = buffer.view %aob_{tid}[%o] : buffer -> view<1x{pkt_i32}xi32>")
            e(f"  %dch_{tid} = channel.bind<fifo> %dv_{tid}, %cap2 : view<2x{pkt_i32}xi32>, index -> channel<{td}>")
            e(f"  %mch_{tid} = channel.bind<fifo> %mv_{tid}, %cap1 : view<1x{meta_i32}xi32>, index -> channel<{tm}>")
            e(f"  %aoch_{tid} = channel.bind<fifo> %aov_{tid}, %cap1 : view<1x{pkt_i32}xi32>, index -> channel<{td}>")

    _emit_1shot_bcast_16core(L, "m", meta_i32, "%mg")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %doff_{col} = index.constant {col * 2 * n_data_pkts * pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ms_data_ing(%dg, %doff_{col}, %mt_dch_{col}) : (buffer, offset, channel<{td}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ms_data_dist2(%mt_dch_{col}, %dch_{t0}, %dch_{t1}) : (channel<{td}>, channel<{td}>, channel<{td}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ms_m_bcast2(%mt_mch_{col}, %mch_{t0}, %mch_{t1}) : (channel<{tm}>, channel<{tm}>, channel<{tm}>) }}")
        for t in (t0, t1):
            e(f"  %aooff_{t} = index.constant {t * 24576} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ms_acc_fwd(%aoch_{t}, %mt_aoch_{t}) : (channel<{td}>, channel<{td}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ms_acc_egr(%aog, %aooff_{t}, %mt_aoch_{t}) : (buffer, offset, channel<{td}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %c16 = index.constant 16 : index")
            e("    %c768 = index.constant 768 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %st = index.constant {pkt_bytes} : offset")
            e(f"    %mr, %mv = channel.acquire %mch_{tid} : channel<{tm}> -> (read<{tm}>, view<{meta_i32}xi32>)")
            # 1. Load 8 x 3,072 B = 24,576 B acc_in from data_ch
            e("    scf.for %k = [%c0 to %c8 step %c1] {")
            e(f"      %dr, %dv = channel.acquire %dch_{tid} : channel<{td}> -> (read<{td}>, view<{pkt_i32}xi32>)")
            e("      %aoff = index.scale %k, %st : index, offset -> offset")
            e(f"      %dst_k = buffer.view %loc_{tid}[%aoff] : buffer -> view<768xi32>")
            e("      scf.for %j = [%c0 to %c768 step %c16] {")
            e("        %v = vector.load %dv[%j] : view<768xi32> -> vector<16xi32>")
            e("        vector.store %v, %dst_k[%j] : vector<16xi32>, view<768xi32>")
            e("      }")
            e(f"      channel.release %dr : read<{td}>")
            e("    }")
            # 2. Scatter-add n_groups x 16 rows of w2_c from data_ch directly in Core SRAM!
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e("      %pidx = index.add %c8, %g : index")
            e("      %sl = index.rem %pidx, %c2 : index")
            e("      %woff = index.scale %sl, %st : index, offset -> offset")
            e(f"      %wr, %wv = channel.acquire %dch_{tid} : channel<{td}> -> (read<{td}>, view<{pkt_i32}xi32>)")
            e(f"      %w2_f = buffer.view %db_{tid}[%woff] : buffer -> view<16x48xf32>")
            e(f"      func.call @ms_scatter_16(%loc_{tid}, %w2_f, %mb_{tid}, %g) : (buffer, view<16x48xf32>, buffer, index)")
            e(f"      channel.release %wr : read<{td}>")
            e("    }")
            # 3. Emit updated 8 x 3,072 B = 24,576 B acc_local
            e("    scf.for %k = [%c0 to %c8 step %c1] {")
            e(f"      %aw, %av = channel.reserve %aoch_{tid} : channel<{td}> -> (write<{td}>, view<{pkt_i32}xi32>)")
            e("      %aoff = index.scale %k, %st : index, offset -> offset")
            e(f"      %src_k = buffer.view %loc_{tid}[%aoff] : buffer -> view<768xi32>")
            e("      scf.for %j = [%c0 to %c768 step %c16] {")
            e("        %v = vector.load %src_k[%j] : view<768xi32> -> vector<16xi32>")
            e("        vector.store %v, %av[%j] : vector<16xi32>, view<768xi32>")
            e("      }")
            e(f"      channel.publish %aw : write<{td}>")
            e("    }")
            e(f"    channel.release %mr : read<{tm}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 11: nc16_zcpu_rmsnorm_768_a_{512,2048}
# routed_sum FP32 [L, 768] -> RMSNorm + BF16 -> BFP16EBS8 Dense-A (K=768)!
# KILLS nc16_v7_rmsnorm_bf16_f32 + Pack4kDenseAFromF32!
# ---------------------------------------------------------------------------

def generate_rmsnorm_768_a(seq_len: int = 512, kernel_name: str = "nc16_zcpu_rmsnorm_768_a_512") -> str:
    """16-core zero-ERT RMSNorm (D=768, eps=1e-5) -> BFP16EBS8 Dense-A.

    Bindings: (%x_f32_in, %norm_w_bf16_in, %bfp8_out)
      - x_f32_in     : [L, 768] FP32 (3,072 B/tok; grouped 4 tok/pkt = 12,288 B)
      - norm_w_bf16_in: 1,536 B (768 BF16)
      - bfp8_out     : [L, 96 x 9 B = 864 B] BFP16EBS8 (4 tok/pkt = 3,456 B, exact 64B multiple!)
    Core SRAM: in(12,288) + nw(1,536) + bf_tmp(1,536) + out(3,456) + scr(256) = 19,072 B <= 64 KiB!
    """
    assert seq_len % 64 == 0
    toks_per_pkt = 4
    in_pkt_bytes = toks_per_pkt * LATENT_DIM * 4     # 12,288 B
    out_pkt_bytes = toks_per_pkt * (LATENT_DIM // 8) * 9  # 3,456 B (54 x 64 B!)
    in_i32 = in_pkt_bytes // 4
    out_i32 = out_pkt_bytes // 4
    p_i32 = (LATENT_DIM * 2) // 4                    # 384 (1,536 B)
    n_iters = seq_len // (16 * toks_per_pkt)
    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core RMSNorm (D=768) -> BFP16EBS8 Dense-A (L={seq_len})")
    _emit_common_helpers(L, include_bfp8=True, include_rmsnorm=True)
    _emit_16core_stream_dma(L, "rn7", in_i32, out_i32, n_iters)

    e(f"func.def inline @rn7_p_bcast2(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
    e(f"  %r0, %r1 = channel.fanout %r : read<{tp}> -> (read<{tp}>, read<{tp}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tp}>, write<{tp}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tp}>, write<{tp}>")
    e("  func.return")
    e("}")
    e("")

    e("func.def noinline @rn7_step_4tok(%in_buf: buffer, %nw_buf: buffer, %bf_buf: buffer, %out_buf: buffer, %scr_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o3072 = index.constant 3072 : offset")
    e("  %nw_v = buffer.view %nw_buf[%o0] : buffer -> view<768xbf16>")
    e("  %bf_v = buffer.view %bf_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %tmp_f = buffer.view %scr_buf[%o0] : buffer -> view<64xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c768 = index.constant 768 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %z64 = vector.splatf 0.0 : vector<64xf32>")
    e("  %eps768 = vector.splatf 0.00768 : vector<64xf32>")
    e("  %sq_hi = vector.splatf 27.75 : vector<64xbf16>")
    e("  %sq_lo = vector.splatf -0.03718708 : vector<64xbf16>")
    e("  scf.for %u = [%c0 to %c4 step %c1] {")
    e("    %u_in_off = index.scale %u, %o3072 : index, offset -> offset")
    e("    %x_v = buffer.view %in_buf[%u_in_off] : buffer -> view<768xf32>")
    e("    %u_dst0 = index.mul %u, %c768 : index")
    e("    %ss_vec = scf.for %d = [%c0 to %c768 step %c64](%acc = %z64 : vector<64xf32>) -> (vector<64xf32>) {")
    e("      %xf = vector.load %x_v[%d] : view<768xf32> -> vector<64xf32>")
    e("      %xb = low.invoke @vtrunc_f32x64_bf16(%xf) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      %dst_d = index.add %u_dst0, %d : index")
    e("      vector.store %xb, %bf_v[%dst_d] : vector<64xbf16>, view<3072xbf16>")
    e("      %nacc = low.invoke @vmac_bf16x64_f32(%acc, %xb, %xb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      scf.yield %nacc : vector<64xf32>")
    e("    }")
    e("    %ss = func.call @vsum64_via_buf(%ss_vec, %z0f, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("    %ss_v = vector.splat %ss : vector<64xf32>")
    e("    %var_v = vector.addf %ss_v, %eps768 : vector<64xf32>")
    e("    vector.store %var_v, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("    %var = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("    %ir_raw = scalar.rsqrtf<afn> %var : f32")
    e("    %ir_hi, %ir_lo = func.call @split_f32_bf16x64(%ir_raw) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("    %inv0 = low.invoke @vmul_bf16x64_f32(%ir_hi, %sq_hi) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %inv1 = low.invoke @vmac_bf16x64_f32(%inv0, %ir_hi, %sq_lo) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %inv2 = low.invoke @vmac_bf16x64_f32(%inv1, %ir_lo, %sq_hi) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    vector.store %inv2, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("    %inv_rms = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("    %ih, %il = func.call @split_f32_bf16x64(%inv_rms) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("    scf.for %d = [%c0 to %c768 step %c64] {")
    e("      %dst_d = index.add %u_dst0, %d : index")
    e("      %mb = vector.load %bf_v[%dst_d] : view<3072xbf16> -> vector<64xbf16>")
    e("      %nw = vector.load %nw_v[%d] : view<768xbf16> -> vector<64xbf16>")
    e("      %sc0 = low.invoke @vmul_bf16x64_f32(%mb, %ih) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %sc1 = low.invoke @vmac_bf16x64_f32(%sc0, %mb, %il) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %sch = low.invoke @vtrunc_f32x64_bf16(%sc1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      %schf = low.invoke @vext_bf16x64_f32(%sch) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("      %screm = vector.subf %sc1, %schf : vector<64xf32>")
    e("      %scl = low.invoke @vtrunc_f32x64_bf16(%screm) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      %y0 = low.invoke @vmul_bf16x64_f32(%sch, %nw) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %y1 = low.invoke @vmac_bf16x64_f32(%y0, %scl, %nw) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %yb = low.invoke @vtrunc_f32x64_bf16(%y1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("      vector.store %yb, %bf_v[%dst_d] : vector<64xbf16>, view<3072xbf16>")
    e("    }")
    e("  }")
    # Pack 4 tokens * 768 BF16 = 6,144 B -> 6 x 576 B = 3,456 B BFP16EBS8!
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  scf.for %b = [%c0 to %c6 step %c1] {")
    e("    %bi = index.cast %b : index to i32")
    e("    %soff = scalar.muli %bi, %i1024 : i32")
    e("    %doff = scalar.muli %bi, %i576 : i32")
    e("    low.invoke @pack_8blks_bf16_to_bfp8(%bf_buf, %soff, %out_buf, %doff) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%x_f32_in: buffer, %norm_w_in: buffer, %bfp8_out: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %x_f32_in, %norm_w_in, %bfp8_out : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {in_pkt_bytes} : offset")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_p = index.constant {LATENT_DIM * 2} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")
    e("  %sz_bf = index.constant 6144 : offset")
    e("  %sz_scr = index.constant 256 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %bfb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_bf : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")

    _emit_1shot_bcast_16core(L, "p", p_i32, "%pg")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * 2 * n_iters * in_pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rn7_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rn7_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rn7_p_bcast2(%mt_pch_{col}, %pch_{t0}, %pch_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_iters * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rn7_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rn7_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %ni = index.constant {n_iters} : index")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e(f"      func.call @rn7_step_4tok(%inb_{tid}, %pb_{tid}, %bfb_{tid}, %ob_{tid}, %scrb_{tid}) : (buffer, buffer, buffer, buffer, buffer)")
            e(f"      channel.release %ir : read<{tin}>")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Kernel 12: nc16_zcpu_router_bf16_adapt_{512,2048}
# Converts gate Dense-C BF16 [L, 512] -> nc16_4k_router_top10 FP32 logits_in BO!
# ---------------------------------------------------------------------------

def generate_router_bf16_adapt(seq_len: int = 512, kernel_name: str = "nc16_zcpu_router_bf16_adapt_512") -> str:
    """16-core zero-ERT BF16 [L, 512] -> FP32 [L, 512] BO-to-BO router adapter.

    Eliminates CPU BF16->FP32 conversion before `nc16_4k_router_top10_{512,2048}.xdna`.
    Core SRAM: in(cap=2: 8,192 B) + out(cap=2: 16,384 B) = 24,576 B <= 64 KiB!
    """
    assert seq_len % 64 == 0
    in_pkt_bytes = 4096   # 4 tokens x 512 BF16
    out_pkt_bytes = 8192  # 4 tokens x 512 FP32
    in_i32 = in_pkt_bytes // 4
    out_i32 = out_pkt_bytes // 4
    n_iters = (seq_len * 512 * 2) // (16 * in_pkt_bytes)
    tin, tout = f"tile<{in_i32}xi32>", f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Zero-CPU 16-core Router Gate BF16 -> FP32 BO-to-BO Adapter (L={seq_len}, E=512)")
    _emit_common_helpers(L)
    _emit_16core_stream_dma(L, "rta", in_i32, out_i32, n_iters)

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%gate_bf16_in: buffer, %logits_f32_out: buffer) {{")
    e("  %iu, %ou = buffer.assume.noalias %gate_bf16_in, %logits_f32_out : buffer, buffer")
    e("  %ig, %og = buffer.assume.alignment %iu, %ou {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in2 : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o2 : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * 2 * n_iters * in_pkt_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rta_ing(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rta_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_iters * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rta_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rta_egr(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c2048 = index.constant 2048 : index")
            e(f"    %ni = index.constant {n_iters} : index")
            e(f"    %st_i = index.constant {in_pkt_bytes} : offset")
            e(f"    %st_o = index.constant {out_pkt_bytes} : offset")
            e("    scf.for %it = [%c0 to %ni step %c1] {")
            e("      %sl = index.rem %it, %c2 : index")
            e("      %ioff = index.scale %sl, %st_i : index, offset -> offset")
            e("      %ooff = index.scale %sl, %st_o : index, offset -> offset")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e(f"      %ibf = buffer.view %inb_{tid}[%ioff] : buffer -> view<2048xbf16>")
            e(f"      %of32 = buffer.view %ob_{tid}[%ooff] : buffer -> view<2048xf32>")
            e("      scf.for %d = [%c0 to %c2048 step %c64] {")
            e("        %vb = vector.load %ibf[%d] : view<2048xbf16> -> vector<64xbf16>")
            e("        %vf = low.invoke @vext_bf16x64_f32(%vb) : (vector<64xbf16>) -> (vector<64xf32>)")
            e("        vector.store %vf, %of32[%d] : vector<64xf32>, view<2048xf32>")
            e("      }")
            e(f"      channel.release %ir : read<{tin}>")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Full Zero-CPU Forward Kernel Inventory & Compilation Driver
# ---------------------------------------------------------------------------

def build_kernel_specs() -> List[Tuple[str, str, int]]:
    """Returns list of (kernel_name, loom_ir_text, estimated_core_sram_bytes)."""
    specs: List[Tuple[str, str, int]] = []
    for L in (512, 2048):
        specs.append((f"nc16_zcpu_hcwr_bfp8_{L}", generate_hcwr_bfp8(L, f"nc16_zcpu_hcwr_bfp8_{L}"), 49856))
        specs.append((f"nc16_zcpu_dense_c_untile_{L}", generate_dense_c_untile(L, f"nc16_zcpu_dense_c_untile_{L}"), 24576))
        specs.append((f"nc16_zcpu_relu2_dense_a_{L}", generate_relu2_dense_a(L, f"nc16_zcpu_relu2_dense_a_{L}"), 12800))
        specs.append((f"nc16_zcpu_gdp_in_adapt_{L}", generate_gdp_in_adapt(L, f"nc16_zcpu_gdp_in_adapt_{L}"), 25664))
        specs.append((f"nc16_zcpu_gdp_out_to_a_{L}", generate_bf16_to_bfp8_adapt(L, 1536, f"nc16_zcpu_gdp_out_to_a_{L}", 1.0), 12800))
        specs.append((f"nc16_zcpu_dsa_q_adapt_{L}", generate_bf16_to_bfp8_adapt(L, 4096, f"nc16_zcpu_dsa_q_adapt_{L}", DSA_Q_SCALE), 12800))
        specs.append((f"nc16_zcpu_dsa_kv_adapt_{L}", generate_bf16_to_bfp8_adapt(L, 512, f"nc16_zcpu_dsa_kv_adapt_{L}", 1.0), 12800))
        specs.append((f"nc16_zcpu_dsa_o_to_a_{L}", generate_bf16_to_bfp8_adapt(L, 4096, f"nc16_zcpu_dsa_o_to_a_{L}", 1.0), 12800))
        specs.append((f"nc16_zcpu_rmsnorm_768_a_{L}", generate_rmsnorm_768_a(L, f"nc16_zcpu_rmsnorm_768_a_{L}"), 23808))
        specs.append((f"nc16_zcpu_router_bf16_adapt_{L}", generate_router_bf16_adapt(L, f"nc16_zcpu_router_bf16_adapt_{L}"), 24576))
    for M_b in (64, 256):
        specs.append((f"nc16_zcpu_moe_w1_relu2_w2a_{M_b}", generate_moe_w1_relu2_w2a(M_b, f"nc16_zcpu_moe_w1_relu2_w2a_{M_b}"), 20992))
        specs.append((f"nc16_zcpu_moe_gather_w1a_{M_b}", generate_moe_gather_w1a(M_b, f"nc16_zcpu_moe_gather_w1a_{M_b}"), 32128))
        specs.append((f"nc16_zcpu_moe_scatter_w2c_{M_b}", generate_moe_scatter_w2c(M_b, f"nc16_zcpu_moe_scatter_w2c_{M_b}"), 35840))
    return specs


def parse_compile_report(report_path: pathlib.Path) -> Dict[str, object]:
    """Extracts exact per-core metrics from loom-compile --compile-report=details JSON."""
    data = json.loads(report_path.read_text())
    status = data.get("status", {})
    status_code = int(status.get("code", -1)) if isinstance(status, dict) else -1
    status_name = str(status.get("name", "UNKNOWN")) if isinstance(status, dict) else str(status)

    plans = data.get("pipeline_plans", [])
    plan0 = plans[0] if isinstance(plans, list) and plans else {}
    max_code = int(plan0.get("maximum_worker_code_byte_count", 0) or 0)
    max_sram = int(plan0.get("maximum_tile_local_memory_byte_count", 0) or 0)
    min_sram_headroom = int(plan0.get("minimum_tile_local_memory_headroom_byte_count", 0) or 0)
    min_code_headroom = int(plan0.get("minimum_worker_code_headroom_byte_count", 0) or 0)
    binding_count = int(plan0.get("binding_count", 0) or 0)

    sched = data.get("schedule", {})
    max_hazards = int(sched.get("hazard_gap_count", 0) or 0) if isinstance(sched, dict) else 0

    alloc = data.get("allocation", {})
    max_spills = int(alloc.get("spill_count", 0) or 0) if isinstance(alloc, dict) else 0
    spill_bytes = int(alloc.get("materialized_spill_storage_bytes", 0) or 0) if isinstance(alloc, dict) else 0

    tleg = data.get("target_legalization", {})
    scalarized = int(tleg.get("scalarized_op_count", 0) or 0) if isinstance(tleg, dict) else 0

    return {
        "status_code": status_code,
        "status_name": status_name,
        "binding_count": binding_count,
        "max_code_bytes": max_code,
        "min_code_headroom_bytes": min_code_headroom,
        "max_sram_bytes": max_sram,
        "min_sram_headroom_bytes": min_sram_headroom,
        "max_spills": max_spills,
        "spill_bytes": spill_bytes,
        "max_hazards": max_hazards,
        "scalarized_ops": scalarized,
    }


def compile_one(loom_path: pathlib.Path, out_xdna: pathlib.Path, report_path: pathlib.Path) -> Dict[str, object]:
    cmd = [
        str(LOOM_COMPILE_BIN),
        str(loom_path),
        f"--target={XDNA_TARGET}",
        "--format=xdna",
        f"--output={out_xdna}",
        "--compile-report=details",
        f"--compile-report-output={report_path}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"loom-compile failed for {loom_path.name} (rc={res.returncode}):\n"
            f"{res.stderr[-2000:] or res.stdout[-2000:]}"
        )
    stats = parse_compile_report(report_path)
    stats["xdna_bytes"] = out_xdna.stat().st_size
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--compile", action="store_true", help="Compile all generated .loom files via loom-compile")
    ap.add_argument("--filter", type=str, default="", help="Optional substring filter on kernel names")
    ap.add_argument("--summary-json", type=pathlib.Path, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_kernel_specs()
    if args.filter:
        specs = [s for s in specs if args.filter in s[0]]

    summary: Dict[str, Dict[str, object]] = {}
    for name, src, est_sram in specs:
        assert est_sram <= 65536, f"{name} estimated Core SRAM {est_sram} > 65536"
        loom_p = args.out_dir / f"{name}.loom"
        loom_p.write_text(src)
        entry: Dict[str, object] = {"loom_bytes": len(src), "est_core_sram_bytes": est_sram}
        if args.compile:
            xdna_p = args.out_dir / f"{name}.xdna"
            rep_p = args.out_dir / f"{name}.report.json"
            st = compile_one(loom_p, xdna_p, rep_p)
            entry.update(st)
            print(
                f"[OK] {name}: xdna={st['xdna_bytes']}B code<={st['max_code_bytes']}B "
                f"sram~{est_sram}B spills={st['max_spills']} haz={st['max_hazards']}"
            )
            if st["status_code"] != 0 or st["max_hazards"] != 0 or st["max_spills"] != 0 or st["max_code_bytes"] > 16384:
                raise RuntimeError(f"Gate failed for {name}: {st}")
        else:
            print(f"[GEN] {loom_p} ({len(src)} B, est_sram={est_sram} B)")
        summary[name] = entry

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
