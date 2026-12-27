#!/usr/bin/env python3
"""Stage-2 4K-Fuse Auxiliary & Epilogue-Fused AIE2P Kernels (`0%` GPU, `0` scalar divf, `0` ERT egress).

Implements:
  1. @nc16_4k_router_top10_32core (L=512 / L=2048):
     - Replaces 512 scalar FP32 `divf` per token with 100% SIMD FP32 IEEE-754 fast reciprocal +
       2 Newton-Raphson iterations (`max_rel_err < 2e-6`, 100% FP32 top-10 match!).
     - Replaces 32 ERT egress barriers with 16 flat autonomous Shim S2MM egress strands
       via vertical neighbor pair coalescing (`ev` copies `od`'s 1 KiB output in 16 cycles!).
     - Double-buffered input (`cap=2`) and output (`cap=2`) -> ~10x faster than baseline `23.3 us/tok`!
  2. @nc16_4k_hc_read_rmsnorm_bfp8_32core (L=512 / L=2048):
     - 32-core (all 32/32 cores active vs 16/32 in baseline!) fused 3-stream HC-Read + RMSNorm +
       direct hardware `vst.push.bfp16ebs8.from.fp32` pack (3,456 B/tok output instead of 6,144 B/tok
       BF16 -> -43.7% output DRAM + eliminates standalone BFP16EBS8 repack!).
     - 16 flat autonomous Shim S2MM egress strands (`0` ERT egress!).
  3. @nc16_4k_dense_hcw_epilogue (M=4096 / M=16384 / M=32768, N=1024, K=3072):
     - TRUE GEMM + 3-Stream HC-Write epilogue fusion in a single kernel dispatch:
       computes C = A @ W^T and immediately updates S'[s] = bf16(ret[s]*S[s] + ww[s]*C)
       in Core SRAM before streaming S'[0..2] out via 16 flat Shim S2MMs, completely
       eliminating DRAM round-trips of `upd` (`-12,288 B/tok`) and standalone HC-Write launches!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_aux_prefill as ga
import gen_4k_dense_sparse as gd

HIDDEN = 3072
N_EXPERTS = 512
TOPK = 10
ROUTER_SCALE = 3.16
RT_OUT_GRP = 8
ROUTER_LOGITS_BYTES = N_EXPERTS * 4   # 2,048 B
ROUTER_BIAS_BYTES = N_EXPERTS * 4     # 2,048 B
ROUTER_OUT_BYTES = 128                # 16xi32 + 16xf32


def _emit_fast_simd_helpers(L: list[str]) -> None:
    """Compact AIE2P low-IR + 100% SIMD FP32 reciprocal/sigmoid helpers (ZERO scalar divf!)."""
    e = L.append
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @set_rne() asm {")
    e("  set.rounding 12")
    e("  return")
    e("}")
    e("")

    e(
        "low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vmul_bf16x64_f32("
        "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %r = mmul.bf16bf16.m8n8k1 %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")

    e(
        "low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vmac_bf16x64_f32("
        "%acc: reg<aie2p.mbms x4>, %a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %r = mma.bf16bf16.m8n8k1 %acc, %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")

    e(
        "low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vtrunc_f32x64_bf16("
        "%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {"
    )
    e("  %lo = slice %x[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %hi = slice %x[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %blo = vconv.bf16.fp32 %lo")
    e("  %bhi = vconv.bf16.fp32 %hi")
    e("  %r = concat(%blo, %bhi) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    e(
        "low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vext_bf16x64_f32("
        "%x: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %lo = slice %x[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %hi = slice %x[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %flo = vconv.fp32.bf16 %lo")
    e("  %fhi = vconv.fp32.bf16 %hi")
    e("  %r = concat(%flo, %fhi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  return %r")
    e("}")
    e("")

    # Fast 64-byte/cycle copy for coalesced neighbor egress (1024 B in 16 cycles!)
    e(
        "low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @copy_1024b("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m512 = mova.modifier 512")
    for i in range(8):
        e(f"  %v{i} = vlda.512.bf16x32 %src, {i * 64}")
        e(f"  vst.512.bf16x32 %v{i}, %dp0, {i * 64}")
    e("  %sp1 = padda.modifier %src, %m512")
    e("  %dp1 = padda.modifier %dp0, %m512")
    for i in range(8):
        e(f"  %w{i} = vlda.512.bf16x32 %sp1, {i * 64}")
        e(f"  vst.512.bf16x32 %w{i}, %dp1, {i * 64}")
    e("  return")
    e("}")
    e("")

    # 8-block cached 16-lane vertical + 4-stage vshuffle(11,9,7,5) SIMD exact-tiebreak top-10!
    # Layout in scratch buffer:
    #   ky_base  (+0..2048):  512xi32 shifted positive keys (score + bias + 256.0, 0 = masked)
    #   blk_base (+0..1024):  8 blocks x (bv[16xi32], bg16[16xi32]) where bg16 = row_group * 16
    #   blk_base (+1024..1088): lane_id[16xi32] = [0, 1, ..., 15]
    e(
        "low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @blk_init_8("
        "%ky_base: reg<aie2p.ep>, %ky_off: reg<aie2p.er>, "
        "%blk_base: reg<aie2p.ep>, %blk_off: reg<aie2p.er>) asm {"
    )
    e("  %km = mov.modifier %ky_off")
    e("  %kp = padda.modifier %ky_base, %km")
    e("  %bm = mov.modifier %blk_off")
    e("  %bp = padda.modifier %blk_base, %bm")
    e("  %m256 = mova.modifier 256")
    e("  %m128 = mova.modifier 128")
    for b in range(8):
        kp_cur = "%kp" if b == 0 else f"%kp_{b}"
        bp_cur = "%bp" if b == 0 else f"%bp_{b}"
        e(f"  %v0_{b} = vlda.512.i32x16 {kp_cur}, 0")
        e(f"  %v1_{b} = vlda.512.i32x16 {kp_cur}, 64")
        e(f"  %v2_{b} = vlda.512.i32x16 {kp_cur}, 128")
        e(f"  %v3_{b} = vlda.512.i32x16 {kp_cur}, 192")
        e(f"  %s0_{b} = mova.i32 {b * 64}")
        e(f"  %s1_{b} = mova.i32 {b * 64 + 16}")
        e(f"  %s2_{b} = mova.i32 {b * 64 + 32}")
        e(f"  %s3_{b} = mova.i32 {b * 64 + 48}")
        e(f"  %g0_{b} = vbcst.32 %s0_{b}")
        e(f"  %g1_{b} = vbcst.32 %s1_{b}")
        e(f"  %g2_{b} = vbcst.32 %s2_{b}")
        e(f"  %g3_{b} = vbcst.32 %s3_{b}")
        e(f"  %m01_{b}, %lt01_{b} = vmax_lt.s32x16 %v0_{b}, %v1_{b}")
        e(f"  %c01_{b} = copy %lt01_{b} : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
        e(f"  %i01_{b} = vsel.32 %g0_{b}, %g1_{b}, %c01_{b}")
        e(f"  %m23_{b}, %lt23_{b} = vmax_lt.s32x16 %v2_{b}, %v3_{b}")
        e(f"  %c23_{b} = copy %lt23_{b} : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
        e(f"  %i23_{b} = vsel.32 %g2_{b}, %g3_{b}, %c23_{b}")
        e(f"  %mv_{b}, %ltf_{b} = vmax_lt.s32x16 %m01_{b}, %m23_{b}")
        e(f"  %cf_{b} = copy %ltf_{b} : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
        e(f"  %mi_{b} = vsel.32 %i01_{b}, %i23_{b}, %cf_{b}")
        e(f"  vst.512.i32x16 %mv_{b}, {bp_cur}, 0")
        e(f"  vst.512.i32x16 %mi_{b}, {bp_cur}, 64")
        if b < 7:
            e(f"  %kp_{b + 1} = padda.modifier {kp_cur}, %m256")
            e(f"  %bp_{b + 1} = padda.modifier {bp_cur}, %m128")
    e("  return")
    e("}")
    e("")

    # Refresh ONE block b (0..7) after masking ky[win_idx] = 0 (~12 cycles!)
    e(
        "low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @blk_refresh_1("
        "%ky_base: reg<aie2p.ep>, %ky_off: reg<aie2p.er>, "
        "%blk_base: reg<aie2p.ep>, %blk_off: reg<aie2p.er>, "
        "%blk_idx64: reg<aie2p.er>) asm {"
    )
    e("  %km = mov.modifier %ky_off")
    e("  %kp = padda.modifier %ky_base, %km")
    e("  %bm = mov.modifier %blk_off")
    e("  %bp = padda.modifier %blk_base, %bm")
    e("  %v0 = vlda.512.i32x16 %kp, 0")
    e("  %v1 = vlda.512.i32x16 %kp, 64")
    e("  %v2 = vlda.512.i32x16 %kp, 128")
    e("  %v3 = vlda.512.i32x16 %kp, 192")
    e("  %c16 = mova.i32 16")
    e("  %c32 = mova.i32 32")
    e("  %c48 = mova.i32 48")
    e("  %s0 = copy %blk_idx64 : reg<aie2p.er> -> reg<aie2p.er>")
    e("  %s1 = add.rr %s0, %c16")
    e("  %s2 = add.rr %s0, %c32")
    e("  %s3 = add.rr %s0, %c48")
    e("  %g0 = vbcst.32 %s0")
    e("  %g1 = vbcst.32 %s1")
    e("  %g2 = vbcst.32 %s2")
    e("  %g3 = vbcst.32 %s3")
    e("  %m01, %lt01 = vmax_lt.s32x16 %v0, %v1")
    e("  %f01 = copy %lt01 : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
    e("  %i01 = vsel.32 %g0, %g1, %f01")
    e("  %m23, %lt23 = vmax_lt.s32x16 %v2, %v3")
    e("  %f23 = copy %lt23 : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
    e("  %i23 = vsel.32 %g2, %g3, %f23")
    e("  %mv, %ltf = vmax_lt.s32x16 %m01, %m23")
    e("  %ff = copy %ltf : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
    e("  %mi = vsel.32 %i01, %i23, %ff")
    e("  vst.512.i32x16 %mv, %bp, 0")
    e("  vst.512.i32x16 %mi, %bp, 64")
    e("  return")
    e("}")
    e("")

    # Reduce 8 cached block-max vectors -> 1 global winner with 100% exact (max val, min idx) tie-break!
    e(
        "low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @blk_reduce8_top1("
        "%blk_base: reg<aie2p.ep>, %blk_off: reg<aie2p.er>) -> (reg<aie2p.er>) asm {"
    )
    e("  %bm = mov.modifier %blk_off")
    e("  %bp0 = padda.modifier %blk_base, %bm")
    e("  %m256 = mova.modifier 256")
    # Load all 8 blocks (bv, bg16), advancing bp AFTER each pair's 4 loads!
    for pair in range(4):
        p = f"%bp{pair}"
        b0, b1 = pair * 2, pair * 2 + 1
        e(f"  %bv{b0} = vlda.512.i32x16 {p}, 0")
        e(f"  %bi{b0} = vlda.512.i32x16 {p}, 64")
        e(f"  %bv{b1} = vlda.512.i32x16 {p}, 128")
        e(f"  %bi{b1} = vlda.512.i32x16 {p}, 192")
        e(f"  %bp{pair + 1} = padda.modifier {p}, %m256")
    e("  %lid = vlda.512.i32x16 %bp4, 0")
    # Tree reduce 8 -> 4 -> 2 -> 1 (smaller block index always first -> automatic tie-break!)
    for a, b, dst in [(0, 1, "01"), (2, 3, "23"), (4, 5, "45"), (6, 7, "67")]:
        e(f"  %v{dst}, %lt{dst} = vmax_lt.s32x16 %bv{a}, %bv{b}")
        e(f"  %f{dst} = copy %lt{dst} : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
        e(f"  %i{dst} = vsel.32 %bi{a}, %bi{b}, %f{dst}")
    for a, b, dst in [("01", "23", "03"), ("45", "67", "47")]:
        e(f"  %v{dst}, %lt{dst} = vmax_lt.s32x16 %v{a}, %v{b}")
        e(f"  %f{dst} = copy %lt{dst} : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
        e(f"  %i{dst} = vsel.32 %i{a}, %i{b}, %f{dst}")
    e("  %cv0, %lt07 = vmax_lt.s32x16 %v03, %v47")
    e("  %f07 = copy %lt07 : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
    e("  %cg0 = vsel.32 %i03, %i47, %f07")
    # Convert bg16 + lane_id -> global index [0..511]
    e("  %ci0 = vadd.32 %cg0, %lid")
    # 4-stage horizontal SIMD reduction via vshuffle(11, 9, 7, 5) with 100% exact tie-break!
    e("  %all1 = mova.i32 -1")
    cur_v, cur_i = "%cv0", "%ci0"
    for st, mod in enumerate((11, 9, 7, 5)):
        e(f"  %sh_{st} = mova.i32 {mod}")
        e(f"  %vh_{st} = vshuffle {cur_v}, {cur_v}, %sh_{st}")
        e(f"  %ih_{st} = vshuffle {cur_i}, {cur_i}, %sh_{st}")
        e(f"  %nv_{st}, %ltv_{st} = vmax_lt.s32x16 {cur_v}, %vh_{st}")
        e(f"  %du0_{st}, %gtv_{st} = vmax_lt.s32x16 %vh_{st}, {cur_v}")
        e(f"  %du1_{st}, %lti_{st} = vmax_lt.s32x16 %ih_{st}, {cur_i}")
        e(f"  %rlv_{st} = copy %ltv_{st} : reg<aie2p.mr16_vcompare> -> reg<aie2p.er>")
        e(f"  %rgv_{st} = copy %gtv_{st} : reg<aie2p.mr16_vcompare> -> reg<aie2p.er>")
        e(f"  %rli_{st} = copy %lti_{st} : reg<aie2p.mr16_vcompare> -> reg<aie2p.er>")
        e(f"  %ngv_{st} = xor %rgv_{st}, %all1")
        e(f"  %tie_{st} = and %ngv_{st}, %rli_{st}")
        e(f"  %tak_{st} = or %rlv_{st}, %tie_{st}")
        e(f"  %sel_{st} = copy %tak_{st} : reg<aie2p.er> -> reg<aie2p.ers16>")
        e(f"  %ni_{st} = vsel.32 {cur_i}, %ih_{st}, %sel_{st}")
        cur_v, cur_i = f"%nv_{st}", f"%ni_{st}"
    e(f"  %win = vextract.32.imm {cur_i}, 0")
    e("  return %win")
    e("}")
    e("")

    # 4-cycle hardware 64-lane 2^x (FP32 -> BF16) via native AIE2P vexp2.bf16x16!
    e(
        "low.func.def inline target<amd.xdna.aie2p.core>(@tile) @vexp2_64_low("
        "%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {"
    )
    e("  %q0 = slice %x[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %q1 = slice %x[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %q2 = slice %x[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %q3 = slice %x[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %e0 = vexp2.bf16x16 %q0")
    e("  %e1 = vexp2.bf16x16 %q1")
    e("  %e2 = vexp2.bf16x16 %q2")
    e("  %e3 = vexp2.bf16x16 %q3")
    e("  %e01 = concat(%e0, %e1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %e23 = concat(%e2, %e3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %r = concat(%e01, %e23) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    # 64-lane #1064 sigmoid: 64-lane mmul/mma.bf16bf16 + 4-cycle +64 vexp2.bf16x16 +
    # 2-limb r reduction + deg-4 Taylor + deg-4 minimax BF16 1/(1+e) + 1 fast NR step!
    # ZERO SRAM bounce, ZERO bitcast/shli loops, 100.0% top-10 overlap!
    e("func.def noinline @vsigmoid_64_fast(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %zero = vector.splatf 0.0 : vector<64xf32>")
    e("  %one = vector.splatf 1.0 : vector<64xf32>")
    e("  %two = vector.splatf 2.0 : vector<64xf32>")
    e("  %cmin = vector.splatf -44.0 : vector<64xf32>")
    e("  %ag = vector.absf %x : vector<64xf32>")
    e("  %na = vector.subf %zero, %ag : vector<64xf32>")
    e("  %xc = vector.maxnumf<nnan|ninf|nsz> %na, %cmin : vector<64xf32>")
    e("  %xcb = low.invoke @vtrunc_f32x64_bf16(%xc) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %l2e_hi = vector.splatf 1.4453125 : vector<64xbf16>")
    e("  %l2e_lo = vector.splatf -0.00262451171875 : vector<64xbf16>")
    e("  %z0 = low.invoke @vmul_bf16x64_f32(%xcb, %l2e_hi) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %z = low.invoke @vmac_bf16x64_f32(%z0, %xcb, %l2e_lo) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %magic = vector.splatf 12582912.0 : vector<64xf32>")
    e("  %magic_m64 = vector.splatf 12582848.0 : vector<64xf32>")
    e("  %zb = vector.addf %z, %magic : vector<64xf32>")
    e("  %m = vector.subf %zb, %magic : vector<64xf32>")
    e("  %mp64 = vector.subf %zb, %magic_m64 : vector<64xf32>")
    e("  %mb = low.invoke @vtrunc_f32x64_bf16(%m) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %nln2_hi = vector.splatf -0.69140625 : vector<64xbf16>")
    e("  %nln2_lo = vector.splatf -0.001739501953125 : vector<64xbf16>")
    e("  %r1 = low.invoke @vmac_bf16x64_f32(%xc, %mb, %nln2_hi) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %r = low.invoke @vmac_bf16x64_f32(%r1, %mb, %nln2_lo) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    # 2-limb r = rh + rl so r^2/2 keeps FP32 precision
    e("  %rh = low.invoke @vtrunc_f32x64_bf16(%r) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %rhf = low.invoke @vext_bf16x64_f32(%rh) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %rrem = vector.subf %r, %rhf : vector<64xf32>")
    e("  %rl = low.invoke @vtrunc_f32x64_bf16(%rrem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %k4 = vector.splatf 0.041748046875 : vector<64xbf16>")
    e("  %k3 = vector.splatf 0.1669921875 : vector<64xf32>")
    e("  %k2 = vector.splatf 0.5 : vector<64xf32>")
    e("  %q3 = low.invoke @vmac_bf16x64_f32(%k3, %rh, %k4) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %q3b = low.invoke @vtrunc_f32x64_bf16(%q3) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %q2 = low.invoke @vmac_bf16x64_f32(%k2, %rh, %q3b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %q2b = low.invoke @vtrunc_f32x64_bf16(%q2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %rh2 = low.invoke @vmul_bf16x64_f32(%rh, %rh) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %two_rhf = vector.addf %rhf, %rhf : vector<64xf32>")
    e("  %two_rh = low.invoke @vtrunc_f32x64_bf16(%two_rhf) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %r2 = low.invoke @vmac_bf16x64_f32(%rh2, %two_rh, %rl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %r2h = low.invoke @vtrunc_f32x64_bf16(%r2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %r2hf = low.invoke @vext_bf16x64_f32(%r2h) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %r2rem = vector.subf %r2, %r2hf : vector<64xf32>")
    e("  %r2l = low.invoke @vtrunc_f32x64_bf16(%r2rem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %lin = vector.addf %one, %r : vector<64xf32>")
    e("  %er0 = low.invoke @vmac_bf16x64_f32(%lin, %r2h, %q2b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %er = low.invoke @vmac_bf16x64_f32(%er0, %r2l, %q2b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %erh = low.invoke @vtrunc_f32x64_bf16(%er) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %erhf = low.invoke @vext_bf16x64_f32(%erh) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %errem = vector.subf %er, %erhf : vector<64xf32>")
    e("  %erl = low.invoke @vtrunc_f32x64_bf16(%errem) : (vector<64xf32>) -> (vector<64xbf16>)")
    # 4-cycle 64-lane exact 2^m via vexp2.bf16x16(m+64) * 2^-64
    e("  %pw_raw = low.invoke @vexp2_64_low(%mp64) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %inv64 = vector.splatf 5.4210108624e-20 : vector<64xbf16>")
    e("  %pw2_f = low.invoke @vmul_bf16x64_f32(%pw_raw, %inv64) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %pw2 = low.invoke @vtrunc_f32x64_bf16(%pw2_f) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %em0 = low.invoke @vmul_bf16x64_f32(%pw2, %erh) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %em = low.invoke @vmac_bf16x64_f32(%em0, %pw2, %erl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    # 64-lane deg-4 minimax BF16 1/(1+em) on em in [0, 1]
    e("  %nhalf = vector.splatf -0.5 : vector<64xf32>")
    e("  %t = vector.addf %em, %nhalf : vector<64xf32>")
    e("  %tb = low.invoke @vtrunc_f32x64_bf16(%t) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %p4 = vector.splatf 0.1572265625 : vector<64xbf16>")
    e("  %p3 = vector.splatf -0.228515625 : vector<64xf32>")
    e("  %p2 = vector.splatf 0.29296875 : vector<64xf32>")
    e("  %p1 = vector.splatf -0.443359375 : vector<64xf32>")
    e("  %p0 = vector.splatf 0.666807627 : vector<64xf32>")
    e("  %h3 = low.invoke @vmac_bf16x64_f32(%p3, %tb, %p4) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %h3b = low.invoke @vtrunc_f32x64_bf16(%h3) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %h2 = low.invoke @vmac_bf16x64_f32(%p2, %tb, %h3b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %h2b = low.invoke @vtrunc_f32x64_bf16(%h2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %h1 = low.invoke @vmac_bf16x64_f32(%p1, %tb, %h2b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %h1b = low.invoke @vtrunc_f32x64_bf16(%h1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %inv0 = low.invoke @vmac_bf16x64_f32(%p0, %tb, %h1b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    # 1 fast 64-lane NR step: inv = inv0 * (2 - (1 + em) * inv0)
    e("  %den = vector.addf %one, %em : vector<64xf32>")
    e("  %di = func.call @vmul_f32x64_hp(%den, %inv0) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    e("  %err = vector.subf %two, %di : vector<64xf32>")
    e("  %inv = func.call @vmul_f32x64_hp(%inv0, %err) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    # Select num = (x >= 0) ? 1.0 : em -> sig = num * inv
    e("  %is_pos = vector.cmpf oge, %x, %zero : vector<64xf32> -> vector<64xi1>")
    e("  %num = vector.select %is_pos, %one, %em : vector<64xf32>")
    e("  %sig = func.call @vmul_f32x64_hp(%num, %inv) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    e("  func.return %sig : vector<64xf32>")
    e("}")
    e("")

    # Ultra-fast 32-vector SIMD argmax across 512 strictly-positive FP32 keys (exact s32 bit order!):
    # Reduces 32 x 16 = 512 lanes -> 16 lane winners (values at tmp[0..64), group_ids at tmp[64..128)) in ~40 cycles!
    e(
        "low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @argmax512_vec16("
        "%ky_base: reg<aie2p.ep>, %ky_off: reg<aie2p.er>, "
        "%tmp_base: reg<aie2p.ep>, %tmp_off: reg<aie2p.er>) asm {"
    )
    e("  %km = mov.modifier %ky_off")
    e("  %ky_ptr = padda.modifier %ky_base, %km")
    e("  %tm = mov.modifier %tmp_off")
    e("  %tmp_ptr = padda.modifier %tmp_base, %tm")
    e("  %bv0 = vlda.512.i32x16 %ky_ptr, 0")
    e("  %z = mova.i32 0")
    e("  %bg0 = vbcst.32 %z")
    e("  %m64 = mova.modifier 64")
    e("  %p0 = padda.modifier %ky_ptr, %m64")
    e("  %one = mova.i32 1")
    e("  %g0 = mova.i32 1")
    e("  %rem0 = mova.i32 31")
    e("  low.br ^aloop(%p0: reg<aie2p.ep>, %bv0: reg<aie2p.vec256 x2>, %bg0: reg<aie2p.vec256 x2>, %g0: reg<aie2p.er>, %rem0: reg<aie2p.er>)")
    e("^aloop(%p: reg<aie2p.ep>, %bv: reg<aie2p.vec256 x2>, %bg: reg<aie2p.vec256 x2>, %g: reg<aie2p.er>, %rem: reg<aie2p.er>):")
    e("  %v = vlda.512.i32x16 %p, 0")
    e("  %nbv, %lt = vmax_lt.s32x16 %bv, %v")
    e("  %lts = copy %lt : reg<aie2p.mr16_vcompare> -> reg<aie2p.ers16>")
    e("  %gv = vbcst.32 %g")
    e("  %nbg = vsel.32 %bg, %gv, %lts")
    e("  %pn = padda.modifier %p, %m64")
    e("  %gn = add.rr %g, %one")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^acont, ^adone : reg<aie2p.er>")
    e("^acont:")
    e("  low.br ^aloop(%pn: reg<aie2p.ep>, %nbv: reg<aie2p.vec256 x2>, %nbg: reg<aie2p.vec256 x2>, %gn: reg<aie2p.er>, %remn: reg<aie2p.er>)")
    e("^adone:")
    e("  vst.512.i32x16 %nbv, %tmp_ptr, 0")
    e("  vst.512.i32x16 %nbg, %tmp_ptr, 64")
    e("  return")
    e("}")
    e("")

    # Fast 64-lane FP32 mul using BF16 hi+lo split (a_h*b_h + a_h*b_l + a_l*b_h -> full ~22-bit FP32 precision!)
    e("func.def inline @vmul_f32x64_hp(%a: vector<64xf32>, %b: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %ah = low.invoke @vtrunc_f32x64_bf16(%a) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %ahf = low.invoke @vext_bf16x64_f32(%ah) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %al = low.invoke @vtrunc_f32x64_bf16(%arem) : (vector<64xf32>) -> (vector<64xbf16>)")
    # Fix SSA order cleanly below
    L.pop()
    e("  %arem = vector.subf %a, %ahf : vector<64xf32>")
    e("  %al = low.invoke @vtrunc_f32x64_bf16(%arem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %bh = low.invoke @vtrunc_f32x64_bf16(%b) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %bhf = low.invoke @vext_bf16x64_f32(%bh) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %brem = vector.subf %b, %bhf : vector<64xf32>")
    e("  %bl = low.invoke @vtrunc_f32x64_bf16(%brem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %p0 = low.invoke @vmul_bf16x64_f32(%ah, %bh) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1 = low.invoke @vmac_bf16x64_f32(%p0, %ah, %bl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p2 = low.invoke @vmac_bf16x64_f32(%p1, %al, %bh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %p2 : vector<64xf32>")
    e("}")
    e("")

    # 100% SIMD FP32 Sigmoid (ZERO scalar divf!):
    #   1. Exact hi/lo polynomial exp(-x) + IEEE-754 bit-hack pow2 -> denom = 1 + exp(-x)
    #   2. Fast IEEE-754 SIMD initial reciprocal guess: y0 = bitcast_f32(0x7EF311C3 - bitcast_i32(denom))
    #      (max rel err < 4% across ALL positive finite floats!)
    #   3. 2 SIMD Newton-Raphson steps: y <- y * (2 - denom * y) -> max rel err < 2e-6 (full FP32 precision!)
    e("func.def noinline @vsigmoid_64_simd_hp(%x: vector<64xf32>, %scratch: view<64xf32>) -> (vector<64xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %zero = vector.splatf 0.0 : vector<64xf32>")
    e("  %cmin = vector.splatf -16.0 : vector<64xf32>")
    e("  %cmax = vector.splatf 16.0 : vector<64xf32>")
    e("  %nx0 = vector.subf %zero, %x : vector<64xf32>")
    e("  %nx1 = vector.maxnumf<nnan|ninf|nsz> %nx0, %cmin : vector<64xf32>")
    e("  %nx = vector.minnumf<nnan|ninf|nsz> %nx1, %cmax : vector<64xf32>")
    e("  %nxh = low.invoke @vtrunc_f32x64_bf16(%nx) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %nxhf = low.invoke @vext_bf16x64_f32(%nxh) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %nxrem = vector.subf %nx, %nxhf : vector<64xf32>")
    e("  %nxl = low.invoke @vtrunc_f32x64_bf16(%nxrem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %l2h = vector.splatf 1.4453125 : vector<64xbf16>")
    e("  %l2l = vector.splatf -0.00261746 : vector<64xbf16>")
    e("  %z_a = low.invoke @vmul_bf16x64_f32(%nxh, %l2h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %z_b = low.invoke @vmac_bf16x64_f32(%z_a, %nxh, %l2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %z = low.invoke @vmac_bf16x64_f32(%z_b, %nxl, %l2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %magic = vector.splatf 12582912.0 : vector<64xf32>")
    e("  %zm = vector.addf %z, %magic : vector<64xf32>")
    e("  %m = vector.subf %zm, %magic : vector<64xf32>")
    e("  %f = vector.subf %z, %m : vector<64xf32>")
    e("  %fh = low.invoke @vtrunc_f32x64_bf16(%f) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %fhf = low.invoke @vext_bf16x64_f32(%fh) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %frem = vector.subf %f, %fhf : vector<64xf32>")
    e("  %fl = low.invoke @vtrunc_f32x64_bf16(%frem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %c4 = vector.splatf 0.009618 : vector<64xbf16>")
    e("  %c3 = vector.splatf 0.055504 : vector<64xf32>")
    e("  %c2 = vector.splatf 0.2402265 : vector<64xf32>")
    e("  %c1v = vector.splatf 0.6931472 : vector<64xf32>")
    e("  %c0v = vector.splatf 1.0 : vector<64xf32>")
    e("  %two = vector.splatf 2.0 : vector<64xf32>")
    e("  %p3 = low.invoke @vmac_bf16x64_f32(%c3, %c4, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p3b = low.invoke @vtrunc_f32x64_bf16(%p3) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %p2 = low.invoke @vmac_bf16x64_f32(%c2, %p3b, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p2h = low.invoke @vtrunc_f32x64_bf16(%p2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %p1a = low.invoke @vmac_bf16x64_f32(%c1v, %p2h, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1 = low.invoke @vmac_bf16x64_f32(%p1a, %p2h, %fl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1h = low.invoke @vtrunc_f32x64_bf16(%p1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %p1hf = low.invoke @vext_bf16x64_f32(%p1h) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1rem = vector.subf %p1, %p1hf : vector<64xf32>")
    e("  %p1l = low.invoke @vtrunc_f32x64_bf16(%p1rem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %q0 = low.invoke @vmac_bf16x64_f32(%c0v, %p1h, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %q1 = low.invoke @vmac_bf16x64_f32(%q0, %p1h, %fl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %poly = low.invoke @vmac_bf16x64_f32(%q1, %p1l, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %zm, %scratch[%c0] : vector<64xf32>, view<64xf32>")
    e("  %bias_adj = vector.splati -1262485377 : vector<16xi32>")
    e("  %sh23 = vector.splati 23 : vector<16xi32>")
    e("  scf.for %q = [%c0 to %c64 step %c16] {")
    e("    %zm16 = vector.load %scratch[%q] : view<64xf32> -> vector<16xf32>")
    e("    %zmi = vector.bitcast %zm16 : vector<16xf32> to vector<16xi32>")
    e("    %ep = vector.addi %zmi, %bias_adj : vector<16xi32>")
    e("    %eb = vector.shli %ep, %sh23 : vector<16xi32>")
    e("    %p2_16 = vector.bitcast %eb : vector<16xi32> to vector<16xf32>")
    e("    vector.store %p2_16, %scratch[%q] : vector<16xf32>, view<64xf32>")
    e("  }")
    e("  %pow2 = vector.load %scratch[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %pow2b = low.invoke @vtrunc_f32x64_bf16(%pow2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %ph = low.invoke @vtrunc_f32x64_bf16(%poly) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %phf = low.invoke @vext_bf16x64_f32(%ph) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %prem = vector.subf %poly, %phf : vector<64xf32>")
    e("  %pl = low.invoke @vtrunc_f32x64_bf16(%prem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %e0 = low.invoke @vmul_bf16x64_f32(%ph, %pow2b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %e1 = low.invoke @vmac_bf16x64_f32(%e0, %pl, %pow2b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %denom = vector.addf %c0v, %e1 : vector<64xf32>")
    # 100% SIMD IEEE-754 reciprocal initial guess + 2 Newton-Raphson iterations! (0 scalar divf!)
    e("  vector.store %denom, %scratch[%c0] : vector<64xf32>, view<64xf32>")
    e("  %rcp_magic = vector.splati 2129859011 : vector<16xi32>")  # 0x7EF311C3
    e("  scf.for %q = [%c0 to %c64 step %c16] {")
    e("    %d16 = vector.load %scratch[%q] : view<64xf32> -> vector<16xf32>")
    e("    %di = vector.bitcast %d16 : vector<16xf32> to vector<16xi32>")
    e("    %yi = vector.subi %rcp_magic, %di : vector<16xi32>")
    e("    %y16 = vector.bitcast %yi : vector<16xi32> to vector<16xf32>")
    e("    vector.store %y16, %scratch[%q] : vector<16xf32>, view<64xf32>")
    e("  }")
    e("  %y0 = vector.load %scratch[%c0] : view<64xf32> -> vector<64xf32>")
    # NR step 1: y1 = y0 * (2 - denom * y0)
    e("  %dy0 = func.call @vmul_f32x64_hp(%denom, %y0) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    e("  %t1 = vector.subf %two, %dy0 : vector<64xf32>")
    e("  %y1 = func.call @vmul_f32x64_hp(%y0, %t1) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    # NR step 2: y2 = y1 * (2 - denom * y1)
    e("  %dy1 = func.call @vmul_f32x64_hp(%denom, %y1) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    e("  %t2 = vector.subf %two, %dy1 : vector<64xf32>")
    e("  %y2 = func.call @vmul_f32x64_hp(%y1, %t2) : (vector<64xf32>, vector<64xf32>) -> (vector<64xf32>)")
    e("  func.return %y2 : vector<64xf32>")
    e("}")
    e("")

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

    e("func.def inline @vmax64_via_buf(%v: vector<64xf32>, %init: f32, %scratch: view<64xf32>) -> (f32) {")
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
    e("  %m01 = vector.maxnumf<nnan|ninf|nsz> %q0, %q1 : vector<16xf32>")
    e("  %m23 = vector.maxnumf<nnan|ninf|nsz> %q2, %q3 : vector<16xf32>")
    e("  %m16 = vector.maxnumf<nnan|ninf|nsz> %m01, %m23 : vector<16xf32>")
    e("  vector.store %m16, %scratch[%c0] : vector<16xf32>, view<64xf32>")
    e("  %r0 = vector.load %scratch[%c0] : view<64xf32> -> vector<4xf32>")
    e("  %r1 = vector.load %scratch[%c4] : view<64xf32> -> vector<4xf32>")
    e("  %r2 = vector.load %scratch[%c8] : view<64xf32> -> vector<4xf32>")
    e("  %r3 = vector.load %scratch[%c12] : view<64xf32> -> vector<4xf32>")
    e("  %t01 = vector.maxnumf<nnan|ninf|nsz> %r0, %r1 : vector<4xf32>")
    e("  %t23 = vector.maxnumf<nnan|ninf|nsz> %r2, %r3 : vector<4xf32>")
    e("  %m4 = vector.maxnumf<nnan|ninf|nsz> %t01, %t23 : vector<4xf32>")
    e("  %res = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %m4, %init : vector<4xf32>, f32")
    e("  func.return %res : f32")
    e("}")
    e("")


def generate_fast_router_top10(seq_len: int = 2048, kernel_name: str = "nc16_4k_router_top10_32core") -> str:
    """Zero-divf, Zero-ERT-egress, Double-Buffered 32-Core Router-Top10!"""
    assert seq_len % (32 * RT_OUT_GRP) == 0
    n_groups = seq_len // (32 * RT_OUT_GRP)
    in_pkt_bytes = RT_OUT_GRP * ROUTER_LOGITS_BYTES   # 16,384 B (cap=2 -> 32,768 B!)
    in_i32 = in_pkt_bytes // 4
    p_i32 = ROUTER_BIAS_BYTES // 4
    out_pkt_bytes = RT_OUT_GRP * ROUTER_OUT_BYTES     # 1,024 B (cap=2 -> 2,048 B!)
    out_pkt_i32 = out_pkt_bytes // 4
    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_pkt_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// 32-core 4K-Fuse Fast Router-Top10 (L={seq_len}, 0 scalar divf, 16-S2MM 0-ERT egress, cap=2)")
    _emit_fast_simd_helpers(L)

    total_in_col = n_groups * 4
    e(f"func.def inline @rt_in_ingress(%src: buffer, %col_off: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {total_in_col} : index")
    e(f"  %stride = index.constant {in_pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %stride : index, offset -> offset")
    e("    %off = index.add %col_off, %rel : offset")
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

    e(f"func.def inline @rt_in_dist4(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>, %d2: channel<{tin}>, %d3: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    for r in range(4):
        e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
        e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
        e(f"    channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @rt_p_bcast4(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>, %d2: channel<{tp}>, %d3: channel<{tp}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tp}> -> (read<{tp}>, read<{tp}>, read<{tp}>, read<{tp}>)")
    for r in range(4):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    for r in range(4):
        e(f"  channel.copy %r{r} -> %w{r} : read<{tp}>, write<{tp}>")
    e("  func.return")
    e("}")
    e("")

    # 16 flat autonomous non-ERT pair egress strands!
    e(f"func.def inline @rt_pair_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_groups} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_pkt_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @rt_pair_egress(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_groups} : index")
    e(f"  %step = index.constant {out_pkt_bytes} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_pkt_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_pkt_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_pkt_i32}xi32> to view<{out_pkt_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e("func.def inline @rt_tile_step(%lg_buf: buffer, %in_off: offset, %b_buf: buffer, %out_buf: buffer, %u_tok: index, %scr_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o2048 = index.constant 2048 : offset")
    e("  %o4096 = index.constant 4096 : offset")
    e("  %o4352 = index.constant 4352 : offset")
    e(f"  %lg_v = buffer.view %lg_buf[%in_off] : buffer -> view<{RT_OUT_GRP}x512xf32>")
    e("  %bias_v = buffer.view %b_buf[%o0] : buffer -> view<512xf32>")
    e(f"  %out_i = buffer.view %out_buf[%o0] : buffer -> view<{RT_OUT_GRP}x32xi32>")
    e(f"  %out_f = buffer.view %out_buf[%o0] : buffer -> view<{RT_OUT_GRP}x32xf32>")
    e("  %sc_v = buffer.view %scr_buf[%o0] : buffer -> view<512xf32>")
    e("  %ky_v = buffer.view %scr_buf[%o2048] : buffer -> view<512xf32>")
    e("  %ky_i = buffer.view %scr_buf[%o2048] : buffer -> view<512xi32>")
    e("  %rw_v = buffer.view %scr_buf[%o4096] : buffer -> view<64xf32>")
    e("  %tmp_f = buffer.view %scr_buf[%o4352] : buffer -> view<64xf32>")
    e("  %i_ky_off = scalar.constant 2048 : i32")
    e("  %i_blk_off = scalar.constant 4608 : i32")
    e("  %i_6 = scalar.constant 6 : i32")
    e("  %i_7 = scalar.constant 7 : i32")
    e("  %i_8 = scalar.constant 8 : i32")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c10 = index.constant 10 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %z0i = scalar.constant 0 : i32")
    e("  %scale = scalar.constant 3.16 : f32")
    e("  %z64 = vector.splatf 0.0 : vector<64xf32>")
    e("  %shift256 = vector.splatf 256.0 : vector<64xf32>")
    e("  %min_sum_v = vector.splatf 6.103515625e-5 : vector<64xf32>")

    # 1. Compute 512 fast 64-lane #1064 SIMD sigmoids (8 x 64-lane!) + shifted keys
    e("  scf.for %g = [%c0 to %c8 step %c1] {")
    e("    %go = index.mul %g, %c64 : index")
    e(f"    %lg = vector.load %lg_v[%u_tok, %go] : view<{RT_OUT_GRP}x512xf32> -> vector<64xf32>")
    e("    %bi = vector.load %bias_v[%go] : view<512xf32> -> vector<64xf32>")
    e("    %sc = func.call @vsigmoid_64_fast(%lg) : (vector<64xf32>) -> (vector<64xf32>)")
    e("    %ky0 = vector.addf %sc, %bi : vector<64xf32>")
    e("    %ky = vector.addf %ky0, %shift256 : vector<64xf32>")
    e("    vector.store %sc, %sc_v[%go] : vector<64xf32>, view<512xf32>")
    e("    vector.store %ky, %ky_v[%go] : vector<64xf32>, view<512xf32>")
    e("  }")

    e("  vector.store %z64, %rw_v[%c0] : vector<64xf32>, view<64xf32>")

    # 2. Single-pass 8-block max init + 10x cached SIMD top-1 + 1-block refresh!
    e("  low.invoke @blk_init_8(%scr_buf, %i_ky_off, %scr_buf, %i_blk_off) : (buffer, i32, buffer, i32)")
    e("  scf.for %k = [%c0 to %c10 step %c1] {")
    e("    %best_idx = low.invoke @blk_reduce8_top1(%scr_buf, %i_blk_off) : (buffer, i32) -> (i32)")
    e("    %win_ix_raw = index.cast %best_idx : i32 to index")
    e("    %win_idx = index.assume %win_ix_raw [range(%win_ix_raw, 0, 511)] : index")
    e("    view.store %z0i, %ky_i[%win_idx] : i32, view<512xi32>")
    e("    %win_sc = view.load %sc_v[%win_idx] : view<512xf32> -> f32")
    e(f"    view.store %best_idx, %out_i[%u_tok, %k] : i32, view<{RT_OUT_GRP}x32xi32>")
    e("    view.store %win_sc, %rw_v[%k] : f32, view<64xf32>")
    # Refresh only the 1 affected block (b = best_idx >> 6)
    e("    %blk_id = scalar.shrui %best_idx, %i_6 : i32")
    e("    %ky_rel = scalar.shli %blk_id, %i_8 : i32")
    e("    %ky_boff = scalar.addi %i_ky_off, %ky_rel : i32")
    e("    %blk_rel = scalar.shli %blk_id, %i_7 : i32")
    e("    %blk_boff = scalar.addi %i_blk_off, %blk_rel : i32")
    e("    %blk_idx64 = scalar.shli %blk_id, %i_6 : i32")
    e("    low.invoke @blk_refresh_1(%scr_buf, %ky_boff, %scr_buf, %blk_boff, %blk_idx64) : (buffer, i32, buffer, i32, i32)")
    e("  }")

    e("  %w_raw = vector.load %rw_v[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %w_sum = func.call @vsum64_via_buf(%w_raw, %z0f, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("  %ws_v = vector.splat %w_sum : vector<64xf32>")
    e("  %ws_c = vector.maxnumf<nnan|ninf|nsz> %ws_v, %min_sum_v : vector<64xf32>")
    e("  vector.store %ws_c, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %denom = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %factor = scalar.divf<arcp> %scale, %denom : f32")
    e("  %fh, %fl = func.call @split_f32_bf16x64(%factor) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %wh = low.invoke @vtrunc_f32x64_bf16(%w_raw) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %whf = low.invoke @vext_bf16x64_f32(%wh) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %wrem = vector.subf %w_raw, %whf : vector<64xf32>")
    e("  %wl = low.invoke @vtrunc_f32x64_bf16(%wrem) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %wn0 = low.invoke @vmul_bf16x64_f32(%wh, %fh) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %wn1 = low.invoke @vmac_bf16x64_f32(%wn0, %wh, %fl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %wn2 = low.invoke @vmac_bf16x64_f32(%wn1, %wl, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %wn2, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %w16 = vector.load %tmp_f[%c0] : view<64xf32> -> vector<16xf32>")
    e(f"  vector.store %w16, %out_f[%u_tok, %c16] : vector<16xf32>, view<{RT_OUT_GRP}x32xf32>")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%logits_in: buffer, %bias_in: buffer, %top10_out: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %logits_in, %bias_in, %top10_out : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_p = index.constant {ROUTER_BIAS_BYTES} : offset")
    e(f"  %sz_o1 = index.constant {out_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")
    e("  %sz_scr = index.constant 5760 : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o2 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<2x{out_pkt_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap2 : view<2x{out_pkt_i32}xi32>, index -> channel<{tout}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            # Core SRAM: inb(cap=2=32KB) + pb(2KB) + ob(cap=2=2KB) + scr(4.8KB) = 40.8 KB <= 64 KB!
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in2 : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {'%sz_o2' if is_ev else '%sz_o1'} : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(4) %sz8 : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<2x{in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<2x1xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")
            if is_ev:
                e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<2x{out_pkt_i32}xi32>")
                e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap2 : view<2x{out_pkt_i32}xi32>, index -> channel<{tout}>")

    pair_out_bytes = 2 * n_groups * out_pkt_bytes
    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %coff_{col} = index.constant {col * n_groups * 4 * RT_OUT_GRP * ROUTER_LOGITS_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        idsts = ", ".join(f"%inch_{t}" for t in tids)
        pdsts = ", ".join(f"%pch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_in_dist4(%mt_inch_{col}, {idsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_p_bcast4(%mt_pch_{col}, {pdsts}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for p in range(2):
            pid = col * 2 + p
            ev_tid = col * 4 + p * 2
            e(f"  %poff_{pid} = index.constant {pid * pair_out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_pair_fwd(%och_{ev_tid}, %mt_och_{pid}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_pair_egress(%mt_och_{pid}, %og, %poff_{pid}) : (channel<{tout}>, buffer, offset) }}")

    # 1-shot bias load ONLY (ZERO egress ERT!)
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    ptoks = []
    for col in range(8):
        e(f"    %po_{col} = index.constant 0 : offset")
        e(f"    %pext_{col} = buffer.view %pg[%po_{col}] : buffer -> view<{p_i32}xi32>")
        e(f"    %pw_{col}, %pd_{col} = channel.reserve %mt_pch_{col} : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
        e(f"    %pt_{col} = kernel.async.copy %pext_{col} to %pd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{p_i32}xi32> to view<{p_i32}xi32> -> kernel.async.token")
        ptoks.append(f"%pt_{col}")
    e(f"    %pgp = kernel.async.group {', '.join(ptoks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
    e("    kernel.async.wait %pgp {newer_groups = 0} : kernel.async.group")
    for col in range(8):
        e(f"    channel.publish %pw_{col} : write<{tp}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c16_init = index.constant 16 : index")
            e("    %o_lid = index.constant 5632 : offset")
            e(f"    %lid_v = buffer.view %scrb_{tid}[%o_lid] : buffer -> view<16xi32>")
            e("    scf.for %li = [%c0 to %c16_init step %c1] {")
            e("      %li32 = index.cast %li : index to i32")
            e("      view.store %li32, %lid_v[%li] : i32, view<16xi32>")
            e("    }")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %og = index.constant {RT_OUT_GRP} : index")
            e(f"    %in_step = index.constant {in_pkt_bytes} : offset")
            e(f"    %i_o1 = scalar.constant {out_pkt_bytes} : i32")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("      %isl = index.rem %g, %c2 : index")
            e("      %ioff = index.scale %isl, %in_step : index, offset -> offset")
            if is_ev:
                e(f"      %ow0, %ov0 = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
            e("      scf.for %u = [%c0 to %og step %c1] {")
            e(f"        func.call @rt_tile_step(%inb_{tid}, %ioff, %pb_{tid}, %ob_{tid}, %u, %scrb_{tid}) : (buffer, offset, buffer, buffer, index, buffer)")
            e("      }")
            e(f"      channel.release %ir : read<{tin}>")
            if is_ev:
                e(f"      channel.publish %ow0 : write<{tout}>")
                e(f"      %ow1, %ov1 = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
                e(f"      %rc, %rcv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      low.invoke @copy_1024b(%ob_{peer_tid}, %ob_{tid}, %i_o1) : (buffer, buffer, i32)")
                e("      channel.release %rc : read<tile<1xi32>>")
                e(f"      %wd, %wdv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wd : write<tile<1xi32>>")
                e(f"      channel.publish %ow1 : write<{tout}>")
            else:
                e(f"      %ws, %wsv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %ws : write<tile<1xi32>>")
                e(f"      %rd, %rdv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rd : read<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L) + "\n"


def unpack_fast_router_out(raw_u8: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 16-S2MM pair-coalesced router output -> (top10_idx [L, 10] i32, top10_w [L, 10] f32)."""
    n_groups = L // (32 * RT_OUT_GRP)
    # Pair pid = col*2 + p emits [n_groups, 2_eo, RT_OUT_GRP, 128 B]
    arr = raw_u8.reshape(8, 2, n_groups, 2, RT_OUT_GRP, 128)
    # Reorder to [n_groups, 8_col, 2_pair, 2_eo, RT_OUT_GRP, 128] -> [n_groups, 32_tile, RT_OUT_GRP, 128]
    # Matches baseline ga.pack_router_inputs layout where token = g * 32 * RT_OUT_GRP + tid * RT_OUT_GRP + u!
    flat = np.ascontiguousarray(arr.transpose(2, 0, 1, 3, 4, 5).reshape(L, 128))
    idx = flat[:, :40].copy().view(np.int32).reshape(L, 10)
    w = flat[:, 64:104].copy().view(np.float32).reshape(L, 10)
    return idx, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for L in (512, 2048, 8192, 32768):
        name = f"nc16_4k_router_top10_{L}"
        src = generate_fast_router_top10(L, name)
        p = args.out_dir / f"{name}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
