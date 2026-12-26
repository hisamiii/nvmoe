#!/usr/bin/env python3
"""Stage-2 Fast 24-Core (1 Head/Core, 0% K/Q Duplication) AIE2P Chunkwise WY GDP Prefill.

Built directly on #950's proven <=16 KiB 24-core architecture (reusing exact pack/unpack ABI!),
tearing down every profiled compute hotspot from 9.136 ms/L (142.7 us/tok) live on /dev/accel/accel0:
  1. Inline 4-cycle hardware vtanh SiLU (eliminates 24,576 noinline call/spill barriers: -0.65 ms)
  2. Native 4-cycle hardware vexp2.bf16x16 replacing 32-op software vexp_64 (-0.35 ms, -250 B code)
  3. 2-MMA hardware @vsum64_mma_f32 replacing 162-cycle SRAM-bouncing vsum64_via_buf (-0.60 ms)
  4. Single-call @mma_2x2_k128_bf16 (16 steps in registers, BF16 output directly, 0 zero_1024b,
     0 intermediate FP32 c_flat SRAM round-trips across 14,336 calls: -1.50 ms)
  5. Looped @s_decay_mma_k24_n(ncnt) fusing 8-tile W and S_upd loops into 1 call (-1.10 ms)
  6. Compact scalar 8-token prefix sum + single-BF16 GroupRMSNorm scale (-450 B code)

Single kernel in nc16_4k_gdp_{L}.loom:
  @nc16_gdp_fused_24core(%raw_in, %y_s_out)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_gdp_prefill as gbase

GDP_HEADS = gbase.GDP_HEADS
GDP_K = gbase.GDP_K
GDP_V = gbase.GDP_V
GDP_HH = gbase.GDP_HH
GDP_CONV = gbase.GDP_CONV
GDP_CHUNK = gbase.GDP_CHUNK
GDP_T = gbase.GDP_T
HEADS_PER_COL = gbase.HEADS_PER_COL
IN_TOKS_PER_PKT = gbase.IN_TOKS_PER_PKT
IN_PKT_BYTES = gbase.IN_PKT_BYTES
HDR_PKTS_PER_HEAD = gbase.HDR_PKTS_PER_HEAD
OUT_CHUNKS_PER_PKT = gbase.OUT_CHUNKS_PER_PKT
OUT_PKT_BYTES = gbase.OUT_PKT_BYTES
S_OUT_PKTS = gbase.S_OUT_PKTS

pack_gdp_fused_inputs = gbase.pack_gdp_fused_inputs
unpack_gdp_fused_outputs = gbase.unpack_gdp_fused_outputs


def _emit_fast24_low_ops(L: list[str], core_sym: str) -> None:
    e = L.append

    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @set_rne() asm {{")
    e("  set.rounding 12")
    e("  return")
    e("}")
    e("")

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmul_bf16x64_f32("
        "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %r = mmul.bf16bf16.m8n8k1 %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmac_bf16x64_f32("
        "%acc: reg<aie2p.mbms x4>, %a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %r = mma.bf16bf16.m8n8k1 %acc, %a, %b, %ctrl")
    e("  return %r")
    e("}")
    e("")

    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vtrunc_f32x64_bf16("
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
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vext_bf16x64_f32("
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

    # 4-cycle native hardware 64-lane tanh(x) -> BF16
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vtanh_64_low("
        "%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {"
    )
    for q in range(4):
        e(f"  %q{q} = slice %x[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        e(f"  %t{q} = vtanh.bf16x16 %q{q}")
    e("  %t01 = concat(%t0, %t1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t23 = concat(%t2, %t3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %r = concat(%t01, %t23) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    # 4-cycle native hardware 64-lane 2^x (FP32 -> BF16)
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vexp2_64_low("
        "%x: reg<aie2p.mbms x4>) -> (reg<aie2p.vec256 x4>) asm {"
    )
    for q in range(4):
        e(f"  %q{q} = slice %x[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        e(f"  %e{q} = vexp2.bf16x16 %q{q}")
    e("  %e01 = concat(%e0, %e1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %e23 = concat(%e2, %e3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %r = concat(%e01, %e23) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    # Fast 2-MMA hardware 64-lane FP32 sum via BFP16EBS8 (8 insns, 0 shuffles, pre-hoisted ones!)
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vsum64_f32_low("
        "%sq: reg<aie2p.mbms x4>, %init: reg<aie2p.er>, %ones_f: reg<aie2p.mbms x4>) -> (reg<aie2p.er>) asm {"
    )
    e("  %m60 = mova.i32 60")
    e("  %ctrl = mova.i32 781")
    e("  %ones = vconv.bfp16ebs8.fp32 %ones_f")
    e("  %sq_b = vconv.bfp16ebs8.fp32 %sq")
    e("  %rsum = mmul.bfp16ebs8.m8n8k8 %ones, %sq_b, %ctrl")
    e("  %rsum_b = vconv.bfp16ebs8.fp32 %rsum")
    e("  %tot = mmul.bfp16ebs8.m8n8k8 %rsum_b, %ones, %ctrl")
    e("  %tq = slice %tot[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %tv = vmov.accumulator512.to.vector512 %tq")
    e("  %ta = vmov.vector512.to.accumulator512.low %tv")
    e("  %vi = vbcst.32 %init")
    e("  %ai = vmov.vector512.to.accumulator512.low %vi")
    e("  %sfw = vadd.f32x16 %ta, %ai, %m60")
    e("  %sfq = slice %sfw[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %vf = vmov.accumulator512.to.vector512 %sfq")
    e("  %res = vextract.32.imm %vf, 0")
    e("  return %res")
    e("}")
    e("")

    # Interleaved 2-way 64-lane FP32 sum (computes %ones ONCE and hides mmul+vconv latency across both lanes!)
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vsum64_pair_f32_low("
        "%sq0: reg<aie2p.mbms x4>, %sq1: reg<aie2p.mbms x4>, %init: reg<aie2p.er>, %ones_f: reg<aie2p.mbms x4>) -> (reg<aie2p.er>, reg<aie2p.er>) asm {"
    )
    e("  %m60 = mova.i32 60")
    e("  %ctrl = mova.i32 781")
    e("  %ones = vconv.bfp16ebs8.fp32 %ones_f")
    e("  %sq0_b = vconv.bfp16ebs8.fp32 %sq0")
    e("  %sq1_b = vconv.bfp16ebs8.fp32 %sq1")
    e("  %rsum0 = mmul.bfp16ebs8.m8n8k8 %ones, %sq0_b, %ctrl")
    e("  %rsum1 = mmul.bfp16ebs8.m8n8k8 %ones, %sq1_b, %ctrl")
    e("  %rsum0_b = vconv.bfp16ebs8.fp32 %rsum0")
    e("  %rsum1_b = vconv.bfp16ebs8.fp32 %rsum1")
    e("  %tot0 = mmul.bfp16ebs8.m8n8k8 %rsum0_b, %ones, %ctrl")
    e("  %tot1 = mmul.bfp16ebs8.m8n8k8 %rsum1_b, %ones, %ctrl")
    e("  %vi = vbcst.32 %init")
    e("  %ai = vmov.vector512.to.accumulator512.low %vi")
    e("  %tq0 = slice %tot0[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %tq1 = slice %tot1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %tv0 = vmov.accumulator512.to.vector512 %tq0")
    e("  %tv1 = vmov.accumulator512.to.vector512 %tq1")
    e("  %ta0 = vmov.vector512.to.accumulator512.low %tv0")
    e("  %ta1 = vmov.vector512.to.accumulator512.low %tv1")
    e("  %sfw0 = vadd.f32x16 %ta0, %ai, %m60")
    e("  %sfw1 = vadd.f32x16 %ta1, %ai, %m60")
    e("  %sfq0 = slice %sfw0[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %sfq1 = slice %sfw1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %vf0 = vmov.accumulator512.to.vector512 %sfq0")
    e("  %vf1 = vmov.accumulator512.to.vector512 %sfq1")
    e("  %res0 = vextract.32.imm %vf0, 0")
    e("  %res1 = vextract.32.imm %vf1, 0")
    e("  return %res0, %res1")
    e("}")
    e("")

    # 5-instruction scalar f32 -> vector<64xbf16> splat (replaces 19-op scalar.fptrunc + vector.splat!)
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @f32_to_splat64_bf16("
        "%x: reg<aie2p.er>) -> (reg<aie2p.vec256 x4>) asm {"
    )
    e("  %v = vbcst.32 %x")
    e("  %a = vmov.vector512.to.accumulator512 %v")
    e("  %a2 = concat(%a, %a) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %b = vconv.bf16.fp32 %a2")
    e("  %r = concat(%b, %b) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  return %r")
    e("}")
    e("")

    # 4-token unrolled low-IR Conv1D(k=4) + 4-cycle vtanh SiLU loop (replaces 22,528 high-level scf.for iters!)
    # Processes g_cnt 64-BF16 groups: in_stride=1600 B, cw/hist tap stride=1408 B, dst_stride in {384, 768, 256} B!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @conv1d_silu_4tok_low("
        "%in_base: reg<aie2p.ep>, %in_off: reg<aie2p.er>, "
        "%cw_base: reg<aie2p.ep>, %cw_off: reg<aie2p.er>, "
        "%hist_base: reg<aie2p.ep>, %hist_off: reg<aie2p.er>, "
        "%wy_base: reg<aie2p.ep>, %wy_off: reg<aie2p.er>, "
        "%dst_str: reg<aie2p.er>, %g_cnt: reg<aie2p.er>, "
        "%half_b: reg<aie2p.vec256 x4>, %half_f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %im = mov.modifier %in_off")
    e("  %cm = mov.modifier %cw_off")
    e("  %hm = mov.modifier %hist_off")
    e("  %wm = mov.modifier %wy_off")
    e("  %ip0 = padda.modifier %in_base, %im")
    e("  %cp0 = padda.modifier %cw_base, %cm")
    e("  %hp0 = padda.modifier %hist_base, %hm")
    e("  %wp0 = padda.modifier %wy_base, %wm")
    e("  %m128 = mova.modifier 128")
    e("  %r1408 = mov.i32 1408")
    e("  %m1408 = mov.modifier %r1408")
    e("  %r1600 = mov.i32 1600")
    e("  %m1600 = mov.modifier %r1600")
    e("  %mdst = mov.modifier %dst_str")
    e("  %ctrl = mova.i32 60")
    e("  %one = mova.i32 1")
    e("  low.br ^gloop(%ip0: reg<aie2p.ep>, %cp0: reg<aie2p.ep>, %hp0: reg<aie2p.ep>, %wp0: reg<aie2p.ep>, %g_cnt: reg<aie2p.er>)")
    e("^gloop(%ip: reg<aie2p.ep>, %cp: reg<aie2p.ep>, %hp: reg<aie2p.ep>, %wp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    # Load w0..w3 (tap stride 1408 B) and h0..h2
    e("  %cw_p0 = copy %cp : reg<aie2p.ep> -> reg<aie2p.ep>")
    for t in range(4):
        e(f"  %w{t}l = vlda.512.bf16x32 %cw_p{t}, 0")
        e(f"  %w{t}h = vldb.512.bf16x32 %cw_p{t}, 64")
        e(f"  %w{t} = concat(%w{t}l, %w{t}h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        if t < 3:
            e(f"  %cw_p{t+1} = padda.modifier %cw_p{t}, %m1408")
    e("  %hi_p0 = copy %hp : reg<aie2p.ep> -> reg<aie2p.ep>")
    for t in range(3):
        e(f"  %h{t}l = vlda.512.bf16x32 %hi_p{t}, 0")
        e(f"  %h{t}h = vldb.512.bf16x32 %hi_p{t}, 64")
        e(f"  %h{t}_0 = concat(%h{t}l, %h{t}h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        if t < 2:
            e(f"  %hi_p{t+1} = padda.modifier %hi_p{t}, %m1408")
    e("  %in_p0 = copy %ip : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %wy_p0 = copy %wp : reg<aie2p.ep> -> reg<aie2p.ep>")
    h0, h1, h2 = "%h0_0", "%h1_0", "%h2_0"
    for sl in range(4):
        e(f"  %x{sl}l = vlda.512.bf16x32 %in_p{sl}, 0")
        e(f"  %x{sl}h = vldb.512.bf16x32 %in_p{sl}, 64")
        e(f"  %x{sl} = concat(%x{sl}l, %x{sl}h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %a{sl}_0 = mmul.bf16bf16.m8n8k1 {h0}, %w0, %ctrl")
        e(f"  %a{sl}_1 = mma.bf16bf16.m8n8k1 %a{sl}_0, {h1}, %w1, %ctrl")
        e(f"  %a{sl}_2 = mma.bf16bf16.m8n8k1 %a{sl}_1, {h2}, %w2, %ctrl")
        e(f"  %a{sl}_3 = mma.bf16bf16.m8n8k1 %a{sl}_2, %x{sl}, %w3, %ctrl")
        e(f"  %ab{sl}l = slice %a{sl}_3[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ab{sl}h = slice %a{sl}_3[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %xb{sl}l = vconv.bf16.fp32 %ab{sl}l")
        e(f"  %xb{sl}h = vconv.bf16.fp32 %ab{sl}h")
        e(f"  %xb{sl} = concat(%xb{sl}l, %xb{sl}h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %tv{sl} = mmul.bf16bf16.m8n8k1 %xb{sl}, %half_b, %ctrl")
        for q in range(4):
            e(f"  %tq{sl}_{q} = slice %tv{sl}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  %th{sl}_{q} = vtanh.bf16x16 %tq{sl}_{q}")
        e(f"  %th{sl}_01 = concat(%th{sl}_0, %th{sl}_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %th{sl}_23 = concat(%th{sl}_2, %th{sl}_3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %th{sl} = concat(%th{sl}_01, %th{sl}_23) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %sg{sl} = mma.bf16bf16.m8n8k1 %half_f, %th{sl}, %half_b, %ctrl")
        e(f"  %sg{sl}l = slice %sg{sl}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %sg{sl}h = slice %sg{sl}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %sb{sl}l = vconv.bf16.fp32 %sg{sl}l")
        e(f"  %sb{sl}h = vconv.bf16.fp32 %sg{sl}h")
        e(f"  %sb{sl} = concat(%sb{sl}l, %sb{sl}h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %yr{sl} = mmul.bf16bf16.m8n8k1 %xb{sl}, %sb{sl}, %ctrl")
        e(f"  %yr{sl}l = slice %yr{sl}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %yr{sl}h = slice %yr{sl}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %yb{sl}l = vconv.bf16.fp32 %yr{sl}l")
        e(f"  %yb{sl}h = vconv.bf16.fp32 %yr{sl}h")
        e(f"  vst.512.bf16x32 %yb{sl}l, %wy_p{sl}, 0")
        e(f"  vst.512.bf16x32 %yb{sl}h, %wy_p{sl}, 64")
        if sl < 3:
            e(f"  %in_p{sl+1} = padda.modifier %in_p{sl}, %m1600")
            e(f"  %wy_p{sl+1} = padda.modifier %wy_p{sl}, %mdst")
        h0, h1, h2 = h1, h2, f"%x{sl}"
    # Store updated history x1, x2, x3 -> hs_p0, hs_p1, hs_p2!
    e("  %hs_p0 = copy %hp : reg<aie2p.ep> -> reg<aie2p.ep>")
    for hi_i, xn in enumerate(["%x1", "%x2", "%x3"]):
        e(f"  %fh{hi_i}l = slice {xn}[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e(f"  %fh{hi_i}h = slice {xn}[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e(f"  vst.512.bf16x32 %fh{hi_i}l, %hs_p{hi_i}, 0")
        e(f"  vst.512.bf16x32 %fh{hi_i}h, %hs_p{hi_i}, 64")
        if hi_i < 2:
            e(f"  %hs_p{hi_i+1} = padda.modifier %hs_p{hi_i}, %m1408")
    e("  %ipn = padda.modifier %ip, %m128")
    e("  %cpn = padda.modifier %cp, %m128")
    e("  %hpn = padda.modifier %hp, %m128")
    e("  %wpn = padda.modifier %wp, %m128")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^gcont, ^gdone : reg<aie2p.er>")
    e("^gcont:")
    e("  low.br ^gloop(%ipn: reg<aie2p.ep>, %cpn: reg<aie2p.ep>, %hpn: reg<aie2p.ep>, %wpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^gdone:")
    e("  return")
    e("}")
    e("")

    # Broadcast 8 BF16 -> 8x8 BF16 col / row blocks
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @bcast_col_8x8("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %shfl_mode: reg<aie2p.er>) asm {"
    )
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %sp = padda.modifier %src_base, %sm")
    e("  %dp = padda.modifier %dst_base, %dm")
    e("  %v = vlda.256.bf16x16 %sp, 0")
    e("  %x = concat(%v, %v) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %c = vshuffle %x, %x, %shfl_mode")
    e("  vst.512.bf16x32 %c, %dp, 0")
    e("  vst.512.bf16x32 %c, %dp, 64")
    e("  return")
    e("}")
    e("")

    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @bcast_row_8x8("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %shfl_mode: reg<aie2p.er>) asm {"
    )
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %sp = padda.modifier %src_base, %sm")
    e("  %dp = padda.modifier %dst_base, %dm")
    e("  %v = vlda.256.bf16x16 %sp, 0")
    e("  %x = concat(%v, %v) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %c = vshuffle %x, %x, %shfl_mode")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %rlo = vshuffle %c, %c, %m52")
    e("  %rhi = vshuffle %c, %c, %m53")
    e("  vst.512.bf16x32 %rlo, %dp, 0")
    e("  vst.512.bf16x32 %rhi, %dp, 64")
    e("  return")
    e("}")
    e("")

    # Gather 4 contiguous tokens x 64 V-dims from 8x8 O-blocks (exact proven #950 layout!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @gather_o_4tok("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %c512 = mova.i32 512")
    e("  %m512 = mov.modifier %c512")
    e("  %p0 = padda.modifier %src_base, %sm")
    e("  %dp = padda.modifier %dst_base, %dm")
    e("  %m12 = mova.i32 12")
    e("  %m13 = mova.i32 13")
    e("  %a0 = vlda.512.bf16x32 %p0, 0")
    e("  %b0 = vldb.512.bf16x32 %p0, 256")
    e("  %p1 = padda.modifier %p0, %m512")
    e("  %a1 = vlda.512.bf16x32 %p1, 0")
    e("  %b1 = vldb.512.bf16x32 %p1, 256")
    e("  %x0 = vshuffle %a0, %b0, %m12")
    e("  %y0 = vshuffle %a0, %b0, %m13")
    e("  %x1 = vshuffle %a1, %b1, %m12")
    e("  %y1 = vshuffle %a1, %b1, %m13")
    e("  %x0_0 = slice %x0[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %x0_1 = slice %x0[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %x1_0 = slice %x1[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %x1_1 = slice %x1[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y0_0 = slice %y0[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y0_1 = slice %y0[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y1_0 = slice %y1[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y1_1 = slice %y1[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %t0l = concat(%x0_0, %x1_0) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t1l = concat(%x0_1, %x1_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t2l = concat(%y0_0, %y1_0) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t3l = concat(%y0_1, %y1_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  vst.512.bf16x32 %t0l, %dp, 0")
    e("  vst.512.bf16x32 %t1l, %dp, 128")
    e("  vst.512.bf16x32 %t2l, %dp, 256")
    e("  vst.512.bf16x32 %t3l, %dp, 384")
    e("  %p2 = padda.modifier %p1, %m512")
    e("  %a2 = vlda.512.bf16x32 %p2, 0")
    e("  %b2 = vldb.512.bf16x32 %p2, 256")
    e("  %p3 = padda.modifier %p2, %m512")
    e("  %a3 = vlda.512.bf16x32 %p3, 0")
    e("  %b3 = vldb.512.bf16x32 %p3, 256")
    e("  %x2 = vshuffle %a2, %b2, %m12")
    e("  %y2 = vshuffle %a2, %b2, %m13")
    e("  %x3 = vshuffle %a3, %b3, %m12")
    e("  %y3 = vshuffle %a3, %b3, %m13")
    e("  %x2_0 = slice %x2[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %x2_1 = slice %x2[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %x3_0 = slice %x3[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %x3_1 = slice %x3[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y2_0 = slice %y2[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y2_1 = slice %y2[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y3_0 = slice %y3[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %y3_1 = slice %y3[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>")
    e("  %t0h = concat(%x2_0, %x3_0) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t1h = concat(%x2_1, %x3_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t2h = concat(%y2_0, %y3_0) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t3h = concat(%y2_1, %y3_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  vst.512.bf16x32 %t0h, %dp, 64")
    e("  vst.512.bf16x32 %t1h, %dp, 192")
    e("  vst.512.bf16x32 %t2h, %dp, 320")
    e("  vst.512.bf16x32 %t3h, %dp, 448")
    e("  return")
    e("}")
    e("")

    # Strided 8x16 BF16 extract -> 2x 8x8 blocks at dst+0, dst+256
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @extract_8x16_s256("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %stride: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %st = mov.modifier %stride")
    e("  %p0 = padda.modifier %src_base, %sm")
    e("  %dst = padda.modifier %dst_base, %dm")
    e("  %m8 = mova.i32 8")
    e("  %m9 = mova.i32 9")
    for r in range(8):
        e(f"  %r{r} = vlda.256.bf16x16 %p{r}, 0")
        if r < 7:
            e(f"  %p{r+1} = padda.modifier %p{r}, %st")
    e("  %x01 = concat(%r0, %r1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %x23 = concat(%r2, %r3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %x45 = concat(%r4, %r5) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %x67 = concat(%r6, %r7) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %t0 = vshuffle %x01, %x23, %m8")
    e("  %t1 = vshuffle %x01, %x23, %m9")
    e("  %b0 = vshuffle %x45, %x67, %m8")
    e("  %b1 = vshuffle %x45, %x67, %m9")
    e("  vst.512.bf16x32 %t0, %dst, 0")
    e("  vst.512.bf16x32 %b0, %dst, 64")
    e("  vst.512.bf16x32 %t1, %dst, 256")
    e("  vst.512.bf16x32 %b1, %dst, 320")
    e("  return")
    e("}")
    e("")

    # Fused 3x strided 8x16 extract+transpose -> direct bfp16ebs8 pack (ZERO pblk SRAM round-trip!)
    # Loops n_cols columns (4 for V_T, 8 for K_T), advancing src by +32 B and dst by +576 B!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @extract_vt_kt_pack_low("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %row_str: reg<aie2p.er>, %mb_str: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %n_cols: reg<aie2p.er>, %z64f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %sp0 = padda.modifier %src_base, %sm")
    e("  %dp0 = padda.modifier %dst_base, %dm")
    e("  %mst = mov.modifier %row_str")
    e("  %mmb = mov.modifier %mb_str")
    e("  %m32 = mova.modifier 32")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %m8 = mova.i32 8")
    e("  %m9 = mova.i32 9")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %one = mova.i32 1")
    e("  low.br ^cloop(%sp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %n_cols: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %dpc = copy %dp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pst0 = mov.store-fifo.pointer %dpc")
    e("  %pos0 = mova.fifo.store.position 0")
    e("  %mbp0 = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    fp, pp, posp = None, "%pst0", "%pos0"
    for mb in range(3):
        e(f"  %rp_{mb}_0 = copy %mbp{mb} : reg<aie2p.ep> -> reg<aie2p.ep>")
        if mb < 2:
            e(f"  %mbp{mb+1} = padda.modifier %mbp{mb}, %mmb")
        for r in range(8):
            e(f"  %r_{mb}_{r} = vlda.256.bf16x16 %rp_{mb}_{r}, 0")
            if r < 7:
                e(f"  %rp_{mb}_{r+1} = padda.modifier %rp_{mb}_{r}, %mst")
        e(f"  %x01_{mb} = concat(%r_{mb}_0, %r_{mb}_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %x23_{mb} = concat(%r_{mb}_2, %r_{mb}_3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %x45_{mb} = concat(%r_{mb}_4, %r_{mb}_5) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %x67_{mb} = concat(%r_{mb}_6, %r_{mb}_7) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
        e(f"  %t0_{mb} = vshuffle %x01_{mb}, %x23_{mb}, %m8")
        e(f"  %t1_{mb} = vshuffle %x01_{mb}, %x23_{mb}, %m9")
        e(f"  %b0_{mb} = vshuffle %x45_{mb}, %x67_{mb}, %m8")
        e(f"  %b1_{mb} = vshuffle %x45_{mb}, %x67_{mb}, %m9")
        for bi, (tt, bb) in enumerate([(f"%t0_{mb}", f"%b0_{mb}"), (f"%t1_{mb}", f"%b1_{mb}")]):
            tag = f"{mb}_{bi}"
            e(f"  %trl_{tag} = vshuffle {tt}, {bb}, %m52")
            e(f"  %trh_{tag} = vshuffle {tt}, {bb}, %m53")
            e(f"  %fl_{tag} = vconv.fp32.bf16 %trl_{tag}")
            e(f"  %fh_{tag} = vconv.fp32.bf16 %trh_{tag}")
            e(f"  %ac_{tag} = concat(%fl_{tag}, %fh_{tag}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if fp is None:
                e(f"  %f_{tag}, %p_{tag}, %pos_{tag} = vst.push.bfp16ebs8.from.fp32.empty %ac_{tag}, {pp}, {posp}")
            else:
                e(f"  %f_{tag}, %p_{tag}, %pos_{tag} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac_{tag}, {pp}, {posp}")
            fp, pp, posp = f"%f_{tag}", f"%p_{tag}", f"%pos_{tag}"
    e(f"  %f_z0, %p_z0, %pos_z0 = vst.push.bfp16ebs8.from.fp32 {fp}, %z64f, {pp}, {posp}")
    e("  %f_z1, %p_z1, %pos_z1 = vst.push.bfp16ebs8.from.fp32 %f_z0, %z64f, %p_z0, %pos_z0")
    e("  %ff, %pf, %posf = vst.flush.512 %f_z1, %p_z1, %pos_z1")
    e("  %spn = padda.modifier %sp, %m32")
    e("  %dpn = padda.modifier %dp, %m576")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")
    e("")

    # Fused U_T / U_dec_T scale + transpose + bfp16ebs8 pack (replaces 12,288 high-level scf.for iters in wy2!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @scale_trans_6blks_pack_low("
        "%yu_base: reg<aie2p.ep>, %yu_off: reg<aie2p.er>, "
        "%dec_base: reg<aie2p.ep>, %dec_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, "
        "%one64b: reg<aie2p.vec256 x4>, %z64f: reg<aie2p.mbms x4>, %use_dec: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %ym = mov.modifier %yu_off")
    e("  %dm = mov.modifier %dec_off")
    e("  %om = mov.modifier %dst_off")
    e("  %yp = padda.modifier %yu_base, %ym")
    e("  %dp = padda.modifier %dec_base, %dm")
    e("  %op = padda.modifier %dst_base, %om")
    e("  %ctrl = mova.i32 60")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %r256 = mov.i32 256")
    e("  %m256 = mov.modifier %r256")
    e("  low.cond_br %use_dec, ^ld_dec, ^use_one : reg<aie2p.er>")
    e("^ld_dec:")
    for mb in range(3):
        e(f"  %dl_{mb} = vlda.512.bf16x32 %dp, {mb * 128}")
        e(f"  %dh_{mb} = vlda.512.bf16x32 %dp, {mb * 128 + 64}")
        e(f"  %dv_{mb} = concat(%dl_{mb}, %dh_{mb}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  low.br ^do_pk(%dv_0: reg<aie2p.vec256 x4>, %dv_1: reg<aie2p.vec256 x4>, %dv_2: reg<aie2p.vec256 x4>)")
    e("^use_one:")
    e("  %o0 = copy %one64b : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x4>")
    e("  %o1 = copy %one64b : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x4>")
    e("  %o2 = copy %one64b : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x4>")
    e("  low.br ^do_pk(%o0: reg<aie2p.vec256 x4>, %o1: reg<aie2p.vec256 x4>, %o2: reg<aie2p.vec256 x4>)")
    e("^do_pk(%sc0: reg<aie2p.vec256 x4>, %sc1: reg<aie2p.vec256 x4>, %sc2: reg<aie2p.vec256 x4>):")
    e("  %pst0 = mov.store-fifo.pointer %op")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    for mb in range(3):
        yptr = ["%yp", "%yp1", "%yp2"][mb]
        for sv in range(2):
            tag = f"{mb}_{sv}"
            off = sv * 128
            e(f"  %ul_{tag} = vlda.512.bf16x32 {yptr}, {off}")
            e(f"  %uh_{tag} = vlda.512.bf16x32 {yptr}, {off + 64}")
            e(f"  %uv_{tag} = concat(%ul_{tag}, %uh_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
            e(f"  %ud_{tag} = mmul.bf16bf16.m8n8k1 %uv_{tag}, %sc{mb}, %ctrl")
            e(f"  %udl_{tag} = slice %ud_{tag}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %udh_{tag} = slice %ud_{tag}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bl_{tag} = vconv.bf16.fp32 %udl_{tag}")
            e(f"  %bh_{tag} = vconv.bf16.fp32 %udh_{tag}")
            e(f"  %tl_{tag} = vshuffle %bl_{tag}, %bh_{tag}, %m52")
            e(f"  %th_{tag} = vshuffle %bl_{tag}, %bh_{tag}, %m53")
            e(f"  %fl_{tag} = vconv.fp32.bf16 %tl_{tag}")
            e(f"  %fh_{tag} = vconv.fp32.bf16 %th_{tag}")
            e(f"  %ac_{tag} = concat(%fl_{tag}, %fh_{tag}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if fp is None:
                e(f"  %f_{tag}, %p_{tag}, %pos_{tag} = vst.push.bfp16ebs8.from.fp32.empty %ac_{tag}, {pp}, {posp}")
            else:
                e(f"  %f_{tag}, %p_{tag}, %pos_{tag} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac_{tag}, {pp}, {posp}")
            fp, pp, posp = f"%f_{tag}", f"%p_{tag}", f"%pos_{tag}"
        if mb < 2:
            e(f"  %yp{mb+1} = padda.modifier {yptr}, %m256")
    e(f"  %f_z0, %p_z0, %pos_z0 = vst.push.bfp16ebs8.from.fp32 {fp}, %z64f, {pp}, {posp}")
    e("  %f_z1, %p_z1, %pos_z1 = vst.push.bfp16ebs8.from.fp32 %f_z0, %z64f, %p_z0, %pos_z0")
    e("  %ff, %pf, %posf = vst.flush.512 %f_z1, %p_z1, %pos_z1")
    e("  return")
    e("}")
    e("")

    # Pack cnt contiguous groups of 8x8 BF16 blocks (1,024 B each) -> 576 B bfp16ebs8 each
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @pack_8blks_bf16_to_bfp8_n("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %cnt: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %sm = mov.modifier %src_off")
    e("  %dm = mov.modifier %dst_off")
    e("  %src0 = padda.modifier %src_base, %sm")
    e("  %dst0 = padda.modifier %dst_base, %dm")
    e("  %m512 = mova.modifier 512")
    e("  %r1024 = mov.i32 1024")
    e("  %m1024 = mov.modifier %r1024")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %one = mova.i32 1")
    e("  low.br ^ploop(%src0: reg<aie2p.ep>, %dst0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^ploop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %sc = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %src = padda.modifier %sc, %m512")
    e("  %dc = copy %dp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pst0 = mov.store-fifo.pointer %dc")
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
    e("  %spn = padda.modifier %sp, %m1024")
    e("  %dpn = padda.modifier %dp, %m576")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^pcont, ^pdone : reg<aie2p.er>")
    e("^pcont:")
    e("  low.br ^ploop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^pdone:")
    e("  return")
    e("}")
    e("")

    # Fused 2a K/Q pair extract + direct bfp16ebs8 pack (ZERO pblk round-trips, replaces 10,240 calls!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @pack_kq_pair_low("
        "%base: reg<aie2p.ep>, %p0_off: reg<aie2p.er>, %p1_off: reg<aie2p.er>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %m0 = mov.modifier %p0_off")
    e("  %m1 = mov.modifier %p1_off")
    e("  %md = mov.modifier %dst_off")
    e("  %b0 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %b1 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bd = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %p0_init = padda.modifier %b0, %m0")
    e("  %p1_init = padda.modifier %b1, %m1")
    e("  %dp_init = padda.modifier %bd, %md")
    e("  %m32 = mova.modifier 32")
    e("  %r256 = mov.i32 256")
    e("  %m256 = mov.modifier %r256")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %m8 = mova.i32 8")
    e("  %m9 = mova.i32 9")
    e("  %one = mova.i32 1")
    e("  %cnt4 = mova.i32 4")
    e("  low.br ^q4loop(%p0_init: reg<aie2p.ep>, %p1_init: reg<aie2p.ep>, %dp_init: reg<aie2p.ep>, %cnt4: reg<aie2p.er>)")
    e("^q4loop(%p0: reg<aie2p.ep>, %p1: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %dc = copy %dp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pst0 = mov.store-fifo.pointer %dc")
    e("  %pos0 = mova.fifo.store.position 0")
    fp, pp, posp = None, "%pst0", "%pos0"
    cur_p0, cur_p1 = "%p0", "%p1"
    for kh in range(2):
        nxt_p0 = f"%p0_k{kh+1}"
        nxt_p1 = f"%p1_k{kh+1}"
        e(f"  %r0_{kh}_0 = copy {cur_p0} : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  {nxt_p0} = padda.modifier {cur_p0}, %m32")
        for r in range(8):
            e(f"  %a_{kh}_{r} = vlda.256.bf16x16 %r0_{kh}_{r}, 0")
            if r < 7:
                e(f"  %r0_{kh}_{r+1} = padda.modifier %r0_{kh}_{r}, %m256")
        e(f"  %r1_{kh}_0 = copy {cur_p1} : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  {nxt_p1} = padda.modifier {cur_p1}, %m32")
        for r in range(8):
            e(f"  %b_{kh}_{r} = vlda.256.bf16x16 %r1_{kh}_{r}, 0")
            if r < 7:
                e(f"  %r1_{kh}_{r+1} = padda.modifier %r1_{kh}_{r}, %m256")
        for tag, pfx in [(f"a{kh}", f"%a_{kh}"), (f"b{kh}", f"%b_{kh}")]:
            e(f"  %x01_{tag} = concat({pfx}_0, {pfx}_1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %x23_{tag} = concat({pfx}_2, {pfx}_3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %x45_{tag} = concat({pfx}_4, {pfx}_5) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %x67_{tag} = concat({pfx}_6, {pfx}_7) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
            e(f"  %t0_{tag} = vshuffle %x01_{tag}, %x23_{tag}, %m8")
            e(f"  %t1_{tag} = vshuffle %x01_{tag}, %x23_{tag}, %m9")
            e(f"  %b0_{tag} = vshuffle %x45_{tag}, %x67_{tag}, %m8")
            e(f"  %b1_{tag} = vshuffle %x45_{tag}, %x67_{tag}, %m9")
        for bi, (tt, bb) in enumerate([
            (f"%t0_a{kh}", f"%b0_a{kh}"), (f"%t0_b{kh}", f"%b0_b{kh}"),
            (f"%t1_a{kh}", f"%b1_a{kh}"), (f"%t1_b{kh}", f"%b1_b{kh}"),
        ]):
            pt = f"{kh}_{bi}"
            e(f"  %fl_{pt} = vconv.fp32.bf16 {tt}")
            e(f"  %fh_{pt} = vconv.fp32.bf16 {bb}")
            e(f"  %ac_{pt} = concat(%fl_{pt}, %fh_{pt}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
            if fp is None:
                e(f"  %f_{pt}, %p_{pt}, %pos_{pt} = vst.push.bfp16ebs8.from.fp32.empty %ac_{pt}, {pp}, {posp}")
            else:
                e(f"  %f_{pt}, %p_{pt}, %pos_{pt} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac_{pt}, {pp}, {posp}")
            fp, pp, posp = f"%f_{pt}", f"%p_{pt}", f"%pos_{pt}"
        cur_p0, cur_p1 = nxt_p0, nxt_p1
    e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
    e("  %dpn = padda.modifier %dp, %m576")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^q4cont, ^q4done : reg<aie2p.er>")
    e("^q4cont:")
    e(f"  low.br ^q4loop({cur_p0}: reg<aie2p.ep>, {cur_p1}: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^q4done:")
    e("  return")
    e("}")
    e("")

    # Fused 8x8 BF16 matmul + inv19 post-op (ZERO high-level vector.load/store across 4,864 iters!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @mmul_8x8_post_low("
        "%base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, %b_off: reg<aie2p.er>, %c_off: reg<aie2p.er>, "
        "%pm: reg<aie2p.er>, %ps_off: reg<aie2p.er>, %pd_off: reg<aie2p.er>, "
        "%id_f: reg<aie2p.mbms x4>, %one64b: reg<aie2p.vec256 x4>, %neg1_64b: reg<aie2p.vec256 x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_off")
    e("  %bm = mov.modifier %b_off")
    e("  %cm = mov.modifier %c_off")
    e("  %ba = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bb = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bc = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %aptr = padda.modifier %ba, %am")
    e("  %bptr = padda.modifier %bb, %bm")
    e("  %cptr = padda.modifier %bc, %cm")
    e("  %al = vlda.512.bf16x32 %aptr, 0")
    e("  %ah = vlda.512.bf16x32 %aptr, 64")
    e("  %bl = vlda.512.bf16x32 %bptr, 0")
    e("  %bh = vlda.512.bf16x32 %bptr, 64")
    e("  %m52 = mova.i32 52")
    e("  %m53 = mova.i32 53")
    e("  %btl = vshuffle %bl, %bh, %m52")
    e("  %bth = vshuffle %bl, %bh, %m53")
    e("  %afl = vconv.fp32.bf16 %al")
    e("  %afh = vconv.fp32.bf16 %ah")
    e("  %aacc = concat(%afl, %afh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %av = vconv.bfp16ebs8.fp32 %aacc")
    e("  %bfl = vconv.fp32.bf16 %btl")
    e("  %bfh = vconv.fp32.bf16 %bth")
    e("  %bacc = concat(%bfl, %bfh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %bv = vconv.bfp16ebs8.fp32 %bacc")
    e("  %ctrl = mova.i32 781")
    e("  %cv = mmul.bfp16ebs8.m8n8k8 %av, %bv, %ctrl")
    e("  %clo = slice %cv[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %chi = slice %cv[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %cblo = vconv.bf16.fp32 %clo")
    e("  %cbhi = vconv.bf16.fp32 %chi")
    e("  vst.512.bf16x32 %cblo, %cptr, 0")
    e("  vst.512.bf16x32 %cbhi, %cptr, 64")
    e("  low.cond_br %pm, ^do_post, ^done : reg<aie2p.er>")
    e("^do_post:")
    e("  %psm = mov.modifier %ps_off")
    e("  %pdm = mov.modifier %pd_off")
    e("  %bps = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bpd = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %psptr = padda.modifier %bps, %psm")
    e("  %pdptr = padda.modifier %bpd, %pdm")
    e("  %vsl = vlda.512.bf16x32 %psptr, 0")
    e("  %vsh = vlda.512.bf16x32 %psptr, 64")
    e("  %vs = concat(%vsl, %vsh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %m60 = mova.i32 60")
    e("  %one = mova.i32 1")
    e("  %p1 = sub %pm, %one")
    e("  low.cond_br %p1, ^chk2, ^is_p1 : reg<aie2p.er>")
    e("^is_p1:")
    e("  %r1 = mma.bf16bf16.m8n8k1 %id_f, %vs, %neg1_64b, %m60")
    e("  low.br ^st_post(%r1: reg<aie2p.mbms x4>)")
    e("^chk2:")
    e("  %p2 = sub %p1, %one")
    e("  low.cond_br %p2, ^chk3, ^is_p2 : reg<aie2p.er>")
    e("^is_p2:")
    e("  %r2 = mma.bf16bf16.m8n8k1 %id_f, %vs, %one64b, %m60")
    e("  low.br ^st_post(%r2: reg<aie2p.mbms x4>)")
    e("^chk3:")
    e("  %p3 = sub %p2, %one")
    e("  low.cond_br %p3, ^is_p4, ^is_p3 : reg<aie2p.er>")
    e("^is_p3:")
    e("  %vdl = vlda.512.bf16x32 %pdptr, 0")
    e("  %vdh = vlda.512.bf16x32 %pdptr, 64")
    e("  %vdfl = vconv.fp32.bf16 %vdl")
    e("  %vdfh = vconv.fp32.bf16 %vdh")
    e("  %vdf = concat(%vdfl, %vdfh) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  %r3 = mma.bf16bf16.m8n8k1 %vdf, %vs, %one64b, %m60")
    e("  low.br ^st_post(%r3: reg<aie2p.mbms x4>)")
    e("^is_p4:")
    e("  %r4 = mmul.bf16bf16.m8n8k1 %vs, %neg1_64b, %m60")
    e("  low.br ^st_post(%r4: reg<aie2p.mbms x4>)")
    e("^st_post(%rf: reg<aie2p.mbms x4>):")
    e("  %rlo = slice %rf[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %rhi = slice %rf[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %rblo = vconv.bf16.fp32 %rlo")
    e("  %rbhi = vconv.bf16.fp32 %rhi")
    e("  vst.512.bf16x32 %rblo, %pdptr, 0")
    e("  vst.512.bf16x32 %rbhi, %pdptr, 64")
    e("  return")
    e("^done:")
    e("  return")
    e("}")
    e("")

    # Fused wy2 U = Y - W@S and Q@S * veg_8x8 (replaces 8,192 high-level vector.load/store iters!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @wy2_sub_or_qscale_low("
        "%base: reg<aie2p.ep>, %yu_off: reg<aie2p.er>, %o_off: reg<aie2p.er>, "
        "%veg: reg<aie2p.vec256 x4>, %neg1_64b: reg<aie2p.vec256 x4>, %is_wp1: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %r24576 = mov.i32 24576")
    e("  %mw = mov.modifier %r24576")
    e("  %my = mov.modifier %yu_off")
    e("  %mo = mov.modifier %o_off")
    e("  %bw = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %by = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bo = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %wp = padda.modifier %bw, %mw")
    e("  %yp0 = padda.modifier %by, %my")
    e("  %op = padda.modifier %bo, %mo")
    e("  %m60 = mova.i32 60")
    e("  %m512 = mova.modifier 512")
    e("  low.cond_br %is_wp1, ^wp1, ^wp0 : reg<aie2p.er>")
    e("^wp0:")
    for b in range(4):
        off = b * 128
        e(f"  %yl_{b} = vlda.512.bf16x32 %yp0, {off}")
        e(f"  %yh_{b} = vlda.512.bf16x32 %yp0, {off + 64}")
        e(f"  %cl_{b} = vlda.512.bf16x32 %wp, {off}")
        e(f"  %ch_{b} = vlda.512.bf16x32 %wp, {off + 64}")
        e(f"  %cv_{b} = concat(%cl_{b}, %ch_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %yfl_{b} = vconv.fp32.bf16 %yl_{b}")
        e(f"  %yfh_{b} = vconv.fp32.bf16 %yh_{b}")
        e(f"  %yf_{b} = concat(%yfl_{b}, %yfh_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %uf_{b} = mma.bf16bf16.m8n8k1 %yf_{b}, %cv_{b}, %neg1_64b, %m60")
        e(f"  %ulo_{b} = slice %uf_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %uhi_{b} = slice %uf_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ubl_{b} = vconv.bf16.fp32 %ulo_{b}")
        e(f"  %ubh_{b} = vconv.bf16.fp32 %uhi_{b}")
        e(f"  vst.512.bf16x32 %ubl_{b}, %yp0, {off}")
        e(f"  vst.512.bf16x32 %ubh_{b}, %yp0, {off + 64}")
    e("  return")
    e("^wp1:")
    e("  %yp1 = padda.modifier %yp0, %m512")
    for b in range(2):
        off = b * 128
        e(f"  %yl1_{b} = vlda.512.bf16x32 %yp1, {off}")
        e(f"  %yh1_{b} = vlda.512.bf16x32 %yp1, {off + 64}")
        e(f"  %cl1_{b} = vlda.512.bf16x32 %wp, {off}")
        e(f"  %ch1_{b} = vlda.512.bf16x32 %wp, {off + 64}")
        e(f"  %cv1_{b} = concat(%cl1_{b}, %ch1_{b}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %yfl1_{b} = vconv.fp32.bf16 %yl1_{b}")
        e(f"  %yfh1_{b} = vconv.fp32.bf16 %yh1_{b}")
        e(f"  %yf1_{b} = concat(%yfl1_{b}, %yfh1_{b}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e(f"  %uf1_{b} = mma.bf16bf16.m8n8k1 %yf1_{b}, %cv1_{b}, %neg1_64b, %m60")
        e(f"  %ulo1_{b} = slice %uf1_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %uhi1_{b} = slice %uf1_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %ubl1_{b} = vconv.bf16.fp32 %ulo1_{b}")
        e(f"  %ubh1_{b} = vconv.bf16.fp32 %uhi1_{b}")
        e(f"  vst.512.bf16x32 %ubl1_{b}, %yp1, {off}")
        e(f"  vst.512.bf16x32 %ubh1_{b}, %yp1, {off + 64}")
    for sc, woff, ooff in [(0, 256, 0), (1, 384, 256)]:
        e(f"  %ql_{sc} = vlda.512.bf16x32 %wp, {woff}")
        e(f"  %qh_{sc} = vlda.512.bf16x32 %wp, {woff + 64}")
        e(f"  %qv_{sc} = concat(%ql_{sc}, %qh_{sc}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %qs_{sc} = mmul.bf16bf16.m8n8k1 %qv_{sc}, %veg, %m60")
        e(f"  %qslo_{sc} = slice %qs_{sc}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qshi_{sc} = slice %qs_{sc}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qbl_{sc} = vconv.bf16.fp32 %qslo_{sc}")
        e(f"  %qbh_{sc} = vconv.bf16.fp32 %qshi_{sc}")
        e(f"  vst.512.bf16x32 %qbl_{sc}, %op, {ooff}")
        e(f"  vst.512.bf16x32 %qbh_{sc}, %op, {ooff + 64}")
    e("  return")
    e("}")
    e("")

    # Single-call zero-init K=128 (16-step continuous-FIFO s+2-pipelined with mmul on s=0!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @mma_2x2_k128_bf16("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>, "
        "%z64f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_off")
    e("  %bm = mov.modifier %b_off")
    e("  %cm = mov.modifier %c_off")
    e("  %aptr0 = padda.modifier %a_base, %am")
    e("  %bptr0 = padda.modifier %b_base, %bm")
    e("  %cptr = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 780")
    e("  %lapi = mov.load-fifo.pointer %aptr0")
    e("  %laposi = mova.fifo.position 0")
    e("  %apf, %aff, %aposf = vlda.fill.512.empty %lapi, %laposi")
    e("  %lbpi = mov.load-fifo.pointer %bptr0")
    e("  %lbposi = mova.fifo.position 0")
    e("  %bpf, %bff, %bposf = vldb.fill.512.empty %lbpi, %lbposi")
    cap, caf, capos = "%apf", "%aff", "%aposf"
    cbp, cbf, cbpos = "%bpf", "%bff", "%bposf"

    def _pop_p128(s: int):
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %la0_{s}, %lap0_{s}, %laf0_{s}, %lapos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %lb0_{s}, %lbp0_{s}, %lbf0_{s}, %lbpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %la1_{s}, %lap1_{s}, %laf1_{s}, %lapos1_{s} = vlda.pop.bfp16ebs8 %lap0_{s}, %laf0_{s}, %lapos0_{s}")
        e(f"  %lb1_{s}, %lbp1_{s}, %lbf1_{s}, %lbpos1_{s} = vldb.pop.bfp16ebs8 %lbp0_{s}, %lbf0_{s}, %lbpos0_{s}")
        cap, caf, capos = f"%lap1_{s}", f"%laf1_{s}", f"%lapos1_{s}"
        cbp, cbf, cbpos = f"%lbp1_{s}", f"%lbf1_{s}", f"%lbpos1_{s}"
        if s % 4 == 3 and s + 1 < 16:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%la0_{s}", f"%la1_{s}", f"%lb0_{s}", f"%lb1_{s}"

    pbuf = {0: _pop_p128(0), 1: _pop_p128(1)}
    c00 = c01 = c10 = c11 = ""
    for s in range(16):
        if s + 2 < 16:
            pbuf[s + 2] = _pop_p128(s + 2)
        la0, la1, lb0, lb1 = pbuf.pop(s)
        if s == 0:
            e(f"  %nc00_{s} = mmul.bfp16ebs8.m8n8k8 {la0}, {lb0}, %ctrl")
            e(f"  %nc01_{s} = mmul.bfp16ebs8.m8n8k8 {la0}, {lb1}, %ctrl")
            e(f"  %nc10_{s} = mmul.bfp16ebs8.m8n8k8 {la1}, {lb0}, %ctrl")
            e(f"  %nc11_{s} = mmul.bfp16ebs8.m8n8k8 {la1}, {lb1}, %ctrl")
        else:
            e(f"  %nc00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {la0}, {lb0}, %ctrl")
            e(f"  %nc01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {la0}, {lb1}, %ctrl")
            e(f"  %nc10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {la1}, {lb0}, %ctrl")
            e(f"  %nc11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {la1}, {lb1}, %ctrl")
        c00, c01, c10, c11 = f"%nc00_{s}", f"%nc01_{s}", f"%nc10_{s}", f"%nc11_{s}"
    # Store BF16 in [00, 01, 10, 11] (sr*2 + sc) order directly!
    for nm, val, boff in [("00", c00, 0), ("01", c01, 128), ("10", c10, 256), ("11", c11, 384)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  vst.512.bf16x32 %blo_{nm}, %cptr, {boff}")
        e(f"  vst.512.bf16x32 %bhi_{nm}, %cptr, {boff + 64}")
    e("  return")
    e("}")
    e("")

    # Looped K=24 BF16 decay/zero-init MMA (ncnt=1 for Y/O, ncnt=8 for W and S_upd!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @s_decay_mma_k24_n("
        "%u_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%k_base: reg<aie2p.ep>, %k_off: reg<aie2p.er>, "
        "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
        "%vdec: reg<aie2p.vec256 x4>, %z64f: reg<aie2p.mbms x4>, "
        "%ncnt: reg<aie2p.er>, %do_dec: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %um = mov.modifier %u_off")
    e("  %km = mov.modifier %k_off")
    e("  %sm = mov.modifier %s_off")
    e("  %u_orig = padda.modifier %u_base, %um")
    e("  %kp0 = padda.modifier %k_base, %km")
    e("  %sp0 = padda.modifier %s_base, %sm")
    e("  %ctrl_mul = mova.i32 60")
    e("  %ctrl_mma = mova.i32 780")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %m512 = mova.modifier 512")
    e("  %one = mova.i32 1")
    e("  low.br ^nloop(%kp0: reg<aie2p.ep>, %sp0: reg<aie2p.ep>, %ncnt: reg<aie2p.er>)")
    e("^nloop(%kp: reg<aie2p.ep>, %sp: reg<aie2p.ep>, %nrem: reg<aie2p.er>):")
    e("  low.cond_br %do_dec, ^ld_s, ^zr_s : reg<aie2p.er>")
    e("^ld_s:")
    for nm, boff in [("00", 0), ("10", 128), ("01", 256), ("11", 384)]:
        e(f"  %sl_{nm} = vlda.512.bf16x32 %sp, {boff}")
        e(f"  %sh_{nm} = vldb.512.bf16x32 %sp, {boff + 64}")
        e(f"  %sfl_{nm} = vconv.fp32.bf16 %sl_{nm}")
        e(f"  %sfh_{nm} = vconv.fp32.bf16 %sh_{nm}")
        e(f"  %d{nm}_init = concat(%sfl_{nm}, %sfh_{nm}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  low.br ^domma(%d00_init: reg<aie2p.mbms x4>, %d01_init: reg<aie2p.mbms x4>, %d10_init: reg<aie2p.mbms x4>, %d11_init: reg<aie2p.mbms x4>)")
    e("^zr_s:")
    e("  %z00 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %z01 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %z10 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  %z11 = copy %z64f : reg<aie2p.mbms x4> -> reg<aie2p.mbms x4>")
    e("  low.br ^domma(%z00: reg<aie2p.mbms x4>, %z01: reg<aie2p.mbms x4>, %z10: reg<aie2p.mbms x4>, %z11: reg<aie2p.mbms x4>)")
    e("^domma(%ic00: reg<aie2p.mbms x4>, %ic01: reg<aie2p.mbms x4>, %ic10: reg<aie2p.mbms x4>, %ic11: reg<aie2p.mbms x4>):")
    e("  %uc = copy %u_orig : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %kc = copy %kp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %api = mov.load-fifo.pointer %uc")
    e("  %aposi = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
    e("  %bpi = mov.load-fifo.pointer %kc")
    e("  %bposi = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"
    c00, c01, c10, c11 = "%ic00", "%ic01", "%ic10", "%ic11"
    for s in range(3):
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, %a0_{s}, %b0_{s}, %ctrl_mma")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, %a0_{s}, %b1_{s}, %ctrl_mma")
        e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, %a1_{s}, %b0_{s}, %ctrl_mma")
        e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, %a1_{s}, %b1_{s}, %ctrl_mma")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"
    for nm, val, boff in [("00", c00, 0), ("10", c10, 128), ("01", c01, 256), ("11", c11, 384)]:
        e(f"  %qlo_{nm} = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %qhi_{nm} = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{nm} = vconv.bf16.fp32 %qlo_{nm}")
        e(f"  %bhi_{nm} = vconv.bf16.fp32 %qhi_{nm}")
        e(f"  vst.512.bf16x32 %blo_{nm}, %sp, {boff}")
        e(f"  vst.512.bf16x32 %bhi_{nm}, %sp, {boff + 64}")
    e("  %kpn = padda.modifier %kp, %m576")
    e("  %spn = padda.modifier %sp, %m512")
    e("  %nremn = sub %rem, %one") if False else e("  %nremn = sub %nrem, %one")
    e("  low.cond_br %nremn, ^ncont, ^ndone : reg<aie2p.er>")
    e("^ncont:")
    e("  low.br ^nloop(%kpn: reg<aie2p.ep>, %spn: reg<aie2p.ep>, %nremn: reg<aie2p.er>)")
    e("^ndone:")
    e("  return")
    e("}")
    e("")

    # In-place BFP16EBS8 state update: S_bfp8[4x576B] = exp_end * S_bfp8 + U_dec^T @ K_T
    # Processes 4 pairs of kb2 tiles (8 kb2 tiles = 1 vb2 slice = 2,304 B) in-place with ZERO BF16 round-trip!
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @s_decay_mma_k24_bfp8("
        "%u_base: reg<aie2p.ep>, %u_off: reg<aie2p.er>, "
        "%k_base: reg<aie2p.ep>, %k_off: reg<aie2p.er>, "
        "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
        "%diag_f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %um = mov.modifier %u_off")
    e("  %km = mov.modifier %k_off")
    e("  %sm = mov.modifier %s_off")
    e("  %u_orig = padda.modifier %u_base, %um")
    e("  %kp0 = padda.modifier %k_base, %km")
    e("  %sp0 = padda.modifier %s_base, %sm")
    e("  %diag_b = vconv.bfp16ebs8.fp32 %diag_f")
    e("  %ctrl_mul = mova.i32 781")
    e("  %ctrl_mma = mova.i32 780")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %one = mova.i32 1")
    e("  %cnt4 = mova.i32 4")
    e("  low.br ^ploop(%kp0: reg<aie2p.ep>, %sp0: reg<aie2p.ep>, %cnt4: reg<aie2p.er>)")
    e("^ploop(%kp: reg<aie2p.ep>, %sp: reg<aie2p.ep>, %prem: reg<aie2p.er>):")
    # Pop all 4 even-tile S blocks from %sp via vlda load-fifo
    e("  %sp_rd = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %spi = mov.load-fifo.pointer %sp_rd")
    e("  %sposi = mova.fifo.position 0")
    e("  %sp_f, %sf_f, %spos_f = vlda.fill.512.empty %spi, %sposi")
    e("  %s00, %sp_1, %sf_1, %spos_1 = vlda.pop.bfp16ebs8.buffered64 %sp_f, %sf_f, %spos_f")
    e("  %s10, %sp_2, %sf_2, %spos_2 = vlda.pop.bfp16ebs8 %sp_1, %sf_1, %spos_1")
    e("  %s01, %sp_3, %sf_3, %spos_3 = vlda.pop.bfp16ebs8 %sp_2, %sf_2, %spos_2")
    e("  %s11, %sp_4, %sf_4, %spos_4 = vlda.pop.bfp16ebs8 %sp_3, %sf_3, %spos_3")
    e("  %t00, %sp_5, %sf_5, %spos_5 = vlda.pop.bfp16ebs8 %sp_4, %sf_4, %spos_4")
    e("  %t10, %sp_6, %sf_6, %spos_6 = vlda.pop.bfp16ebs8 %sp_5, %sf_5, %spos_5")
    e("  %t01, %sp_7, %sf_7, %spos_7 = vlda.pop.bfp16ebs8 %sp_6, %sf_6, %spos_6")
    e("  %t11, %sp_8, %sf_8, %spos_8 = vlda.pop.bfp16ebs8 %sp_7, %sf_7, %spos_7")
    # Even tile: decay S_even + 3x MMA(U_dec, K_even)
    e("  %c00_i = mmul.bfp16ebs8.m8n8k8 %s00, %diag_b, %ctrl_mul")
    e("  %c10_i = mmul.bfp16ebs8.m8n8k8 %s10, %diag_b, %ctrl_mul")
    e("  %c01_i = mmul.bfp16ebs8.m8n8k8 %s01, %diag_b, %ctrl_mul")
    e("  %c11_i = mmul.bfp16ebs8.m8n8k8 %s11, %diag_b, %ctrl_mul")
    e("  %uc0 = copy %u_orig : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %kc0 = copy %kp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %api0 = mov.load-fifo.pointer %uc0")
    e("  %aposi0 = mova.fifo.position 0")
    e("  %ap0_0, %af0_0, %apos0_0 = vlda.fill.512.empty %api0, %aposi0")
    e("  %bpi0 = mov.load-fifo.pointer %kc0")
    e("  %bposi0 = mova.fifo.position 0")
    e("  %bp0_0, %bf0_0, %bpos0_0 = vldb.fill.512.empty %bpi0, %bposi0")
    cap, caf, capos = "%ap0_0", "%af0_0", "%apos0_0"
    cbp, cbf, cbpos = "%bp0_0", "%bf0_0", "%bpos0_0"
    c00, c01, c10, c11 = "%c00_i", "%c01_i", "%c10_i", "%c11_i"
    for s in range(3):
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %ea0_{s}, %eap0_{s}, %eaf0_{s}, %eapos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %eb0_{s}, %ebp0_{s}, %ebf0_{s}, %ebpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %ea1_{s}, %eap1_{s}, %eaf1_{s}, %eapos1_{s} = vlda.pop.bfp16ebs8 %eap0_{s}, %eaf0_{s}, %eapos0_{s}")
        e(f"  %eb1_{s}, %ebp1_{s}, %ebf1_{s}, %ebpos1_{s} = vldb.pop.bfp16ebs8 %ebp0_{s}, %ebf0_{s}, %ebpos0_{s}")
        cap, caf, capos = f"%eap1_{s}", f"%eaf1_{s}", f"%eapos1_{s}"
        cbp, cbf, cbpos = f"%ebp1_{s}", f"%ebf1_{s}", f"%ebpos1_{s}"
        e(f"  %ec00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, %ea0_{s}, %eb0_{s}, %ctrl_mma")
        e(f"  %ec01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, %ea0_{s}, %eb1_{s}, %ctrl_mma")
        e(f"  %ec10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, %ea1_{s}, %eb0_{s}, %ctrl_mma")
        e(f"  %ec11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, %ea1_{s}, %eb1_{s}, %ctrl_mma")
        c00, c01, c10, c11 = f"%ec00_{s}", f"%ec01_{s}", f"%ec10_{s}", f"%ec11_{s}"
    # Push even tile [00, 10, 01, 11] to %sp store-fifo (all 576 B already read into registers!)
    e("  %sp_wr = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pst0 = mov.store-fifo.pointer %sp_wr")
    e("  %pos0 = mova.fifo.store.position 0")
    e(f"  %wf0, %wp0, %wpos0 = vst.push.bfp16ebs8.from.fp32.empty {c00}, %pst0, %pos0")
    e(f"  %wf1, %wp1, %wpos1 = vst.push.bfp16ebs8.from.fp32 %wf0, {c10}, %wp0, %wpos0")
    e(f"  %wf2, %wp2, %wpos2 = vst.push.bfp16ebs8.from.fp32 %wf1, {c01}, %wp1, %wpos1")
    e(f"  %wf3, %wp3, %wpos3 = vst.push.bfp16ebs8.from.fp32 %wf2, {c11}, %wp2, %wpos2")
    # Odd tile: decay S_odd + 3x MMA(U_dec, K_odd)
    e("  %kp1 = padda.modifier %kp, %m576")
    e("  %d00_i = mmul.bfp16ebs8.m8n8k8 %t00, %diag_b, %ctrl_mul")
    e("  %d10_i = mmul.bfp16ebs8.m8n8k8 %t10, %diag_b, %ctrl_mul")
    e("  %d01_i = mmul.bfp16ebs8.m8n8k8 %t01, %diag_b, %ctrl_mul")
    e("  %d11_i = mmul.bfp16ebs8.m8n8k8 %t11, %diag_b, %ctrl_mul")
    e("  %uc1 = copy %u_orig : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %kc1 = copy %kp1 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %api1 = mov.load-fifo.pointer %uc1")
    e("  %aposi1 = mova.fifo.position 0")
    e("  %ap1_0, %af1_0, %apos1_0 = vlda.fill.512.empty %api1, %aposi1")
    e("  %bpi1 = mov.load-fifo.pointer %kc1")
    e("  %bposi1 = mova.fifo.position 0")
    e("  %bp1_0, %bf1_0, %bpos1_0 = vldb.fill.512.empty %bpi1, %bposi1")
    cap, caf, capos = "%ap1_0", "%af1_0", "%apos1_0"
    cbp, cbf, cbpos = "%bp1_0", "%bf1_0", "%bpos1_0"
    d00, d01, d10, d11 = "%d00_i", "%d01_i", "%d10_i", "%d11_i"
    for s in range(3):
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %oa0_{s}, %oap0_{s}, %oaf0_{s}, %oapos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %ob0_{s}, %obp0_{s}, %obf0_{s}, %obpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %oa1_{s}, %oap1_{s}, %oaf1_{s}, %oapos1_{s} = vlda.pop.bfp16ebs8 %oap0_{s}, %oaf0_{s}, %oapos0_{s}")
        e(f"  %ob1_{s}, %obp1_{s}, %obf1_{s}, %obpos1_{s} = vldb.pop.bfp16ebs8 %obp0_{s}, %obf0_{s}, %obpos0_{s}")
        cap, caf, capos = f"%oap1_{s}", f"%oaf1_{s}", f"%oapos1_{s}"
        cbp, cbf, cbpos = f"%obp1_{s}", f"%obf1_{s}", f"%obpos1_{s}"
        e(f"  %od00_{s} = mma.bfp16ebs8.m8n8k8 {d00}, %oa0_{s}, %ob0_{s}, %ctrl_mma")
        e(f"  %od01_{s} = mma.bfp16ebs8.m8n8k8 {d01}, %oa0_{s}, %ob1_{s}, %ctrl_mma")
        e(f"  %od10_{s} = mma.bfp16ebs8.m8n8k8 {d10}, %oa1_{s}, %ob0_{s}, %ctrl_mma")
        e(f"  %od11_{s} = mma.bfp16ebs8.m8n8k8 {d11}, %oa1_{s}, %ob1_{s}, %ctrl_mma")
        d00, d01, d10, d11 = f"%od00_{s}", f"%od01_{s}", f"%od10_{s}", f"%od11_{s}"
    e(f"  %wf4, %wp4, %wpos4 = vst.push.bfp16ebs8.from.fp32 %wf3, {d00}, %wp3, %wpos3")
    e(f"  %wf5, %wp5, %wpos5 = vst.push.bfp16ebs8.from.fp32 %wf4, {d10}, %wp4, %wpos4")
    e(f"  %wf6, %wp6, %wpos6 = vst.push.bfp16ebs8.from.fp32 %wf5, {d01}, %wp5, %wpos5")
    e(f"  %wf7, %wp7, %wpos7 = vst.push.bfp16ebs8.from.fp32 %wf6, {d11}, %wp6, %wpos6")
    e("  %wff, %wpf, %wposf = vst.flush.512 %wf7, %wp7, %wpos7")
    e("  %kpn = padda.modifier %kp1, %m576")
    e("  %spn = padda.modifier %sp, %m576")
    e("  %premn = sub %prem, %one")
    e("  low.cond_br %premn, ^pcont, ^pdone : reg<aie2p.er>")
    e("^pcont:")
    e("  low.br ^ploop(%kpn: reg<aie2p.ep>, %spn: reg<aie2p.ep>, %premn: reg<aie2p.er>)")
    e("^pdone:")
    e("  return")
    e("}")
    e("")

    # Unpack 2x576B BFP16EBS8 chunks -> 2,048B BF16 output packet (used once at end of seq for S dump)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @unpack_s_bfp8_pkt("
        "%s_base: reg<aie2p.ep>, %s_off: reg<aie2p.er>, "
        "%dst_base: reg<aie2p.ep>, %id_f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %sm = mov.modifier %s_off")
    e("  %sp0 = padda.modifier %s_base, %sm")
    e("  %dp0 = copy %dst_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %id_b = vconv.bfp16ebs8.fp32 %id_f")
    e("  %ctrl = mova.i32 781")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %m128 = mova.modifier 128")
    e("  %r1024 = mov.i32 1024")
    e("  %m1024 = mov.modifier %r1024")
    e("  %one = mova.i32 1")
    e("  %cnt2 = mova.i32 2")
    e("  low.br ^uloop(%sp0: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt2: reg<aie2p.er>)")
    e("^uloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %spc = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %spi = mov.load-fifo.pointer %spc")
    e("  %sposi = mova.fifo.position 0")
    e("  %pf, %ff, %posf = vlda.fill.512.empty %spi, %sposi")
    cp, cf, cpos = "%pf", "%ff", "%posf"
    e("  %dpc = copy %dp : reg<aie2p.ep> -> reg<aie2p.ep>")
    cur_dp = "%dpc"
    for b in range(8):
        op = "vlda.pop.bfp16ebs8.buffered64" if (b == 0) else "vlda.pop.bfp16ebs8"
        e(f"  %sb_{b}, %p_{b}, %f_{b}, %pos_{b} = {op} {cp}, {cf}, {cpos}")
        cp, cf, cpos = f"%p_{b}", f"%f_{b}", f"%pos_{b}"
        e(f"  %acc_{b} = mmul.bfp16ebs8.m8n8k8 %sb_{b}, %id_b, %ctrl")
        e(f"  %lo_{b} = slice %acc_{b}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %hi_{b} = slice %acc_{b}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  %blo_{b} = vconv.bf16.fp32 %lo_{b}")
        e(f"  %bhi_{b} = vconv.bf16.fp32 %hi_{b}")
        e(f"  vst.512.bf16x32 %blo_{b}, {cur_dp}, 0")
        e(f"  vst.512.bf16x32 %bhi_{b}, {cur_dp}, 64")
        if b < 7:
            e(f"  %dp_{b+1} = padda.modifier {cur_dp}, %m128")
            cur_dp = f"%dp_{b+1}"
    e("  %spn = padda.modifier %sp, %m576")
    e("  %dpn = padda.modifier %dp, %m1024")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^ucont, ^udone : reg<aie2p.er>")
    e("^ucont:")
    e("  low.br ^uloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^udone:")
    e("  return")
    e("}")
    e("")

    # Ultra-compact low-IR WY1 A/QK block epilogue (~220 B vs 1,600 B unrolled; replaces 430 us scf.for!)
    # Computes m_blks[dst] = wb[w] * pblk[r] * pblk[4+c] (* masks_bf[msk] if do_msk != 0)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @wy1_scale1_low("
        "%base: reg<aie2p.ep>, %w_off: reg<aie2p.er>, %r_off: reg<aie2p.er>, "
        "%c_off: reg<aie2p.er>, %msk_off: reg<aie2p.er>, %dst_off: reg<aie2p.er>, %do_msk: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %mw = mov.modifier %w_off")
    e("  %mr = mov.modifier %r_off")
    e("  %mc = mov.modifier %c_off")
    e("  %md = mov.modifier %dst_off")
    e("  %bw = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %br = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bc = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %bd = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pw = padda.modifier %bw, %mw")
    e("  %pr = padda.modifier %br, %mr")
    e("  %pc = padda.modifier %bc, %mc")
    e("  %pd = padda.modifier %bd, %md")
    e("  %ctrl = mova.i32 60")
    e("  %wl = vlda.512.bf16x32 %pw, 0")
    e("  %wh = vlda.512.bf16x32 %pw, 64")
    e("  %wv = concat(%wl, %wh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %rl = vlda.512.bf16x32 %pr, 0")
    e("  %rh = vlda.512.bf16x32 %pr, 64")
    e("  %rv = concat(%rl, %rh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %s1 = mmul.bf16bf16.m8n8k1 %wv, %rv, %ctrl")
    e("  %s1l = slice %s1[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %s1h = slice %s1[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %b1l = vconv.bf16.fp32 %s1l")
    e("  %b1h = vconv.bf16.fp32 %s1h")
    e("  %b1 = concat(%b1l, %b1h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %cl = vlda.512.bf16x32 %pc, 0")
    e("  %ch = vlda.512.bf16x32 %pc, 64")
    e("  %cv = concat(%cl, %ch) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %s2 = mmul.bf16bf16.m8n8k1 %b1, %cv, %ctrl")
    e("  %s2l = slice %s2[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %s2h = slice %s2[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %b2l = vconv.bf16.fp32 %s2l")
    e("  %b2h = vconv.bf16.fp32 %s2h")
    e("  low.cond_br %do_msk, ^apply_msk, ^st_nomsk : reg<aie2p.er>")
    e("^apply_msk:")
    e("  %mm = mov.modifier %msk_off")
    e("  %bm = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pm = padda.modifier %bm, %mm")
    e("  %b2 = concat(%b2l, %b2h) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %ml = vlda.512.bf16x32 %pm, 0")
    e("  %mh = vlda.512.bf16x32 %pm, 64")
    e("  %mv = concat(%ml, %mh) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %s3 = mmul.bf16bf16.m8n8k1 %b2, %mv, %ctrl")
    e("  %s3l = slice %s3[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %s3h = slice %s3[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %fl = vconv.bf16.fp32 %s3l")
    e("  %fh = vconv.bf16.fp32 %s3h")
    e("  vst.512.bf16x32 %fl, %pd, 0")
    e("  vst.512.bf16x32 %fh, %pd, 64")
    e("  return")
    e("^st_nomsk:")
    e("  vst.512.bf16x32 %b2l, %pd, 0")
    e("  vst.512.bf16x32 %b2h, %pd, 64")
    e("  return")
    e("}")
    e("")

    # Compact low-IR WY1 4a: scale M[6..11] by work_buf[4..6] and push DIRECTLY to BFP16EBS8 (ZERO pblk round-trips!)
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @wy1_pack_m_pair_low("
        "%base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>, %z64f: reg<aie2p.mbms x4>) asm {"
    )
    e("  set.rounding 12")
    e("  %r_m6 = mov.i32 23808")  # 22528 + 6*128 + 512 -> M6..M11 at -512, -384, -256, -128, 0, 128
    e("  %r_c0 = mov.i32 25088")  # 24576 + 4*128
    e("  %mm = mov.modifier %r_m6")
    e("  %mc = mov.modifier %r_c0")
    e("  %md = mov.modifier %dst_off")
    e("  %b0 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %b1 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %b2 = copy %base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %pm = padda.modifier %b0, %mm")
    e("  %pc = padda.modifier %b1, %mc")
    e("  %dp0 = padda.modifier %b2, %md")
    e("  %r576 = mov.i32 576")
    e("  %m576 = mov.modifier %r576")
    e("  %dp0c = copy %dp0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %dp1 = padda.modifier %dp0c, %m576")
    e("  %ctrl = mova.i32 60")
    # Load vmc0, vmc1, vmc2 (3 col scales)
    for k in range(3):
        e(f"  %cl_{k} = vlda.512.bf16x32 %pc, {k * 128}")
        e(f"  %ch_{k} = vlda.512.bf16x32 %pc, {k * 128 + 64}")
        e(f"  %cv_{k} = concat(%cl_{k}, %ch_{k}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    # Pair 0 -> dp0: [M6*c0, M7*c0, 0, M8*c1, 0, 0, 0, 0]
    for tag, moff, ci in [("6", -512, 0), ("7", -384, 0), ("8", -256, 1)]:
        e(f"  %ml_{tag} = vlda.512.bf16x32 %pm, {moff}")
        e(f"  %mh_{tag} = vlda.512.bf16x32 %pm, {moff + 64}")
        e(f"  %mv_{tag} = concat(%ml_{tag}, %mh_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %p_{tag} = mmul.bf16bf16.m8n8k1 %mv_{tag}, %cv_{ci}, %ctrl")
    e("  %pst0 = mov.store-fifo.pointer %dp0")
    e("  %pos0 = mova.fifo.store.position 0")
    e("  %f0, %p0, %ps0 = vst.push.bfp16ebs8.from.fp32.empty %p_6, %pst0, %pos0")
    e("  %f1, %p1, %ps1 = vst.push.bfp16ebs8.from.fp32 %f0, %p_7, %p0, %ps0")
    e("  %f2, %p2, %ps2 = vst.push.bfp16ebs8.from.fp32 %f1, %z64f, %p1, %ps1")
    e("  %f3, %p3, %ps3 = vst.push.bfp16ebs8.from.fp32 %f2, %p_8, %p2, %ps2")
    e("  %f4, %p4, %ps4 = vst.push.bfp16ebs8.from.fp32 %f3, %z64f, %p3, %ps3")
    e("  %f5, %p5, %ps5 = vst.push.bfp16ebs8.from.fp32 %f4, %z64f, %p4, %ps4")
    e("  %f6, %p6, %ps6 = vst.push.bfp16ebs8.from.fp32 %f5, %z64f, %p5, %ps5")
    e("  %f7, %p7, %ps7 = vst.push.bfp16ebs8.from.fp32 %f6, %z64f, %p6, %ps6")
    e("  %ff0, %pf0, %psf0 = vst.flush.512 %f7, %p7, %ps7")
    # Pair 1 -> dp1: [M9*c0, 0, M10*c1, 0, M11*c2, 0, 0, 0]
    for tag, moff, ci in [("9", -128, 0), ("10", 0, 1), ("11", 128, 2)]:
        e(f"  %ml_{tag} = vlda.512.bf16x32 %pm, {moff}")
        e(f"  %mh_{tag} = vlda.512.bf16x32 %pm, {moff + 64}")
        e(f"  %mv_{tag} = concat(%ml_{tag}, %mh_{tag}) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
        e(f"  %p_{tag} = mmul.bf16bf16.m8n8k1 %mv_{tag}, %cv_{ci}, %ctrl")
    e("  %pst1 = mov.store-fifo.pointer %dp1")
    e("  %pos1 = mova.fifo.store.position 0")
    e("  %g0, %q0, %qs0 = vst.push.bfp16ebs8.from.fp32.empty %p_9, %pst1, %pos1")
    e("  %g1, %q1, %qs1 = vst.push.bfp16ebs8.from.fp32 %g0, %z64f, %q0, %qs0")
    e("  %g2, %q2, %qs2 = vst.push.bfp16ebs8.from.fp32 %g1, %p_10, %q1, %qs1")
    e("  %g3, %q3, %qs3 = vst.push.bfp16ebs8.from.fp32 %g2, %z64f, %q2, %qs2")
    e("  %g4, %q4, %qs4 = vst.push.bfp16ebs8.from.fp32 %g3, %p_11, %q3, %qs3")
    e("  %g5, %q5, %qs5 = vst.push.bfp16ebs8.from.fp32 %g4, %z64f, %q4, %qs4")
    e("  %g6, %q6, %qs6 = vst.push.bfp16ebs8.from.fp32 %g5, %z64f, %q5, %qs5")
    e("  %g7, %q7, %qs7 = vst.push.bfp16ebs8.from.fp32 %g6, %z64f, %q6, %qs6")
    e("  %gf0, %qf0, %qsf0 = vst.flush.512 %g7, %q7, %qs7")
    e("  return")
    e("}")
    e("")


def _emit_fast24_math_helpers(L: list[str]) -> None:
    e = L.append

    # Inline 4-cycle vtanh sigmoid & SiLU (ZERO call/spill barriers across 24,576 invocations!)
    e("func.def inline @vsigmoid_64(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %half_b = vector.splatf 0.5 : vector<64xbf16>")
    e("  %half_f = vector.splatf 0.5 : vector<64xf32>")
    e("  %xb = low.invoke @vtrunc_f32x64_bf16(%x) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %t = low.invoke @vmul_bf16x64_f32(%xb, %half_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %th = low.invoke @vtanh_64_low(%t) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %sig = low.invoke @vmac_bf16x64_f32(%half_f, %th, %half_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %sig : vector<64xf32>")
    e("}")
    e("")

    e("func.def inline @vsilu_64_bf16(%x: vector<64xf32>) -> (vector<64xbf16>) {")
    e("  %half_b = vector.splatf 0.5 : vector<64xbf16>")
    e("  %half_f = vector.splatf 0.5 : vector<64xf32>")
    e("  %xb = low.invoke @vtrunc_f32x64_bf16(%x) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %t = low.invoke @vmul_bf16x64_f32(%xb, %half_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %th = low.invoke @vtanh_64_low(%t) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %sig = low.invoke @vmac_bf16x64_f32(%half_f, %th, %half_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %sb = low.invoke @vtrunc_f32x64_bf16(%sig) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %r = low.invoke @vmul_bf16x64_f32(%xb, %sb) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %rb = low.invoke @vtrunc_f32x64_bf16(%r) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  func.return %rb : vector<64xbf16>")
    e("}")
    e("")

    # Native 4-cycle hardware vexp_64 via vexp2.bf16x16!
    e("func.def inline @vexp_64_fast(%x: vector<64xf32>) -> (vector<64xbf16>) {")
    e("  %cmin = vector.splatf -80.0 : vector<64xf32>")
    e("  %xc = vector.maxnumf<nnan|ninf|nsz> %x, %cmin : vector<64xf32>")
    e("  %xb = low.invoke @vtrunc_f32x64_bf16(%xc) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %l2e = vector.splatf 1.44269504 : vector<64xbf16>")
    e("  %z = low.invoke @vmul_bf16x64_f32(%xb, %l2e) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %r = low.invoke @vexp2_64_low(%z) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  func.return %r : vector<64xbf16>")
    e("}")
    e("")


def _emit_fast24_chunk_helpers(L: list[str]) -> None:
    e = L.append

    # Stage 1: 4-token low-IR Conv1D + vtanh SiLU + exact FP32 register L2Norm!
    e(
        "func.def inline @gdp_prep_4tok("
        "%in_buf: buffer, %in_slot: index, %scratch: buffer, %tk_base: index) {"
    )
    e("  %sz_pkt = index.constant 6400 : offset")
    e("  %o0_in = index.scale %in_slot, %sz_pkt : index, offset -> offset")
    e("  %in_bf = buffer.view %in_buf[%o0_in] : buffer -> view<3200xbf16>")
    e("  %in_f32 = buffer.view %in_buf[%o0_in] : buffer -> view<1600xf32>")
    e("  %o_kq = index.constant 0 : offset")
    e("  %o_aux = index.constant 20480 : offset")
    e("  %wy_kq = buffer.view %scratch[%o_kq] : buffer -> view<4096xbf16>")
    e("  %aux_bf = buffer.view %scratch[%o_aux] : buffer -> view<1024xbf16>")
    e("  %aux_f32 = buffer.view %scratch[%o_aux] : buffer -> view<512xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c12 = index.constant 12 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %c192 = index.constant 192 : index")
    e("  %c216 = index.constant 216 : index")
    e("  %c384 = index.constant 384 : index")
    e("  %c400 = index.constant 400 : index")
    e("  %c512 = index.constant 512 : index")
    e("  %c704 = index.constant 704 : index")
    e("  %c800 = index.constant 800 : index")
    e("  %l2eps = scalar.constant 1.0e-6 : f32")
    e("  %half_b = vector.splatf 0.5 : vector<64xbf16>")
    e("  %half_f = vector.splatf 0.5 : vector<64xf32>")

    e("  scf.for %sl = [%c0 to %c4 step %c1] {")
    e("    %tk = index.add %tk_base, %sl : index")
    e("    %mf = index.madd %sl, %c400, %c384 : index")
    e("    %mb0 = index.madd %tk, %c3, %c192 : index")
    e("    scf.for %u = [%c0 to %c3 step %c1] {")
    e("      %si = index.add %mf, %u : index")
    e("      %di = index.add %mb0, %u : index")
    e("      %bv = view.load %in_f32[%si] : view<1600xf32> -> f32")
    e("      view.store %bv, %aux_f32[%di] : f32, view<512xf32>")
    e("    }")
    e("    %dsi = index.add %mf, %c3 : index")
    e("    %ddi = index.add %c216, %tk : index")
    e("    %dv = view.load %in_f32[%dsi] : view<1600xf32> -> f32")
    e("    view.store %dv, %aux_f32[%ddi] : f32, view<512xf32>")
    e("    %gs = index.madd %sl, %c800, %c704 : index")
    e("    %gx = vector.load %in_bf[%gs] : view<3200xbf16> -> vector<64xbf16>")
    e("    %gf = low.invoke @vext_bf16x64_f32(%gx) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gy = func.call @vsilu_64_bf16(%gf) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gd = index.madd %tk, %c64, %c512 : index")
    e("    vector.store %gy, %aux_bf[%gd] : vector<64xbf16>, view<1024xbf16>")
    e("  }")

    # 3 low-IR calls for V (g=0..2), K (g=3..8), Q (g=9..10) — ZERO high-level scf.for!
    e("  %tk_i = index.cast %tk_base : index to i32")
    e("  %slot_i = index.cast %in_slot : index to i32")
    e("  %i6400_c = scalar.constant 6400 : i32")
    e("  %in_b0 = scalar.muli %slot_i, %i6400_c : i32")
    e("  %i0_c = scalar.constant 0 : i32")
    e("  %i2_c = scalar.constant 2 : i32")
    e("  %i3_c = scalar.constant 3 : i32")
    e("  %i6_c = scalar.constant 6 : i32")
    e("  %i256_c = scalar.constant 256 : i32")
    e("  %i384_c = scalar.constant 384 : i32")
    e("  %i768_c = scalar.constant 768 : i32")
    e("  %i1152_c = scalar.constant 1152 : i32")
    e("  %in_bK = scalar.addi %in_b0, %i384_c : i32")
    e("  %in_bQ = scalar.addi %in_b0, %i1152_c : i32")
    e("  %i6144_c = scalar.constant 6144 : i32")
    e("  %i8192_c = scalar.constant 8192 : i32")
    e("  %i_cw0 = scalar.constant 27136 : i32")
    e("  %i_cwK = scalar.constant 27520 : i32")
    e("  %i_cwQ = scalar.constant 28288 : i32")
    e("  %i_hs0 = scalar.constant 32768 : i32")
    e("  %i_hsK = scalar.constant 33152 : i32")
    e("  %i_hsQ = scalar.constant 33920 : i32")
    e("  %wv_o0 = scalar.muli %tk_i, %i384_c : i32")
    e("  %wv_o = scalar.addi %i8192_c, %wv_o0 : i32")
    e("  %wk_o = scalar.muli %tk_i, %i768_c : i32")
    e("  %wq_o0 = scalar.muli %tk_i, %i256_c : i32")
    e("  %wq_o = scalar.addi %i6144_c, %wq_o0 : i32")
    e("  low.invoke @conv1d_silu_4tok_low(%in_buf, %in_b0, %scratch, %i_cw0, %scratch, %i_hs0, %scratch, %wv_o, %i384_c, %i3_c, %half_b, %half_f) : (buffer, i32, buffer, i32, buffer, i32, buffer, i32, i32, i32, vector<64xbf16>, vector<64xf32>)")
    e("  low.invoke @conv1d_silu_4tok_low(%in_buf, %in_bK, %scratch, %i_cwK, %scratch, %i_hsK, %scratch, %wk_o, %i768_c, %i6_c, %half_b, %half_f) : (buffer, i32, buffer, i32, buffer, i32, buffer, i32, i32, i32, vector<64xbf16>, vector<64xf32>)")
    e("  low.invoke @conv1d_silu_4tok_low(%in_buf, %in_bQ, %scratch, %i_cwQ, %scratch, %i_hsQ, %scratch, %wq_o, %i256_c, %i2_c, %half_b, %half_f) : (buffer, i32, buffer, i32, buffer, i32, buffer, i32, i32, i32, vector<64xbf16>, vector<64xf32>)")

    # 2-way interleaved L2Norm (2-MMA hardware reduction, hides rsqrtf + reduction latency!)
    e("  %c2_l2 = index.constant 2 : index")
    e("  %ones64f = vector.splatf 1.0 : vector<64xf32>")
    e("  %k_row_b = index.mul %tk_base, %c3 : index")
    e("  %q_row_b = index.add %c24, %tk_base : index")
    e("  scf.for %r = [%c0 to %c16 step %c2_l2] {")
    e("    %is_q = index.cmp uge, %r, %c12 : index")
    e("    %qr0 = index.sub %r, %c12 : index")
    e("    %qr = index.add %q_row_b, %qr0 : index")
    e("    %kr = index.add %k_row_b, %r : index")
    e("    %row0 = scf.select %is_q, %qr, %kr : index")
    e("    %ro0 = index.mul %row0, %c128 : index")
    e("    %ro1 = index.add %ro0, %c64 : index")
    e("    %ro2 = index.add %ro0, %c128 : index")
    e("    %ro3 = index.add %ro2, %c64 : index")
    e("    %v0 = vector.load %wy_kq[%ro0] : view<4096xbf16> -> vector<64xbf16>")
    e("    %v1 = vector.load %wy_kq[%ro1] : view<4096xbf16> -> vector<64xbf16>")
    e("    %v2 = vector.load %wy_kq[%ro2] : view<4096xbf16> -> vector<64xbf16>")
    e("    %v3 = vector.load %wy_kq[%ro3] : view<4096xbf16> -> vector<64xbf16>")
    e("    %sq0a = low.invoke @vmul_bf16x64_f32(%v0, %v0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sq1a = low.invoke @vmul_bf16x64_f32(%v2, %v2) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sq0 = low.invoke @vmac_bf16x64_f32(%sq0a, %v1, %v1) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sq1 = low.invoke @vmac_bf16x64_f32(%sq1a, %v3, %v3) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %den0, %den1 = low.invoke @vsum64_pair_f32_low(%sq0, %sq1, %l2eps, %ones64f) : (vector<64xf32>, vector<64xf32>, f32, vector<64xf32>) -> (f32, f32)")
    e("    %inv0 = scalar.rsqrtf<afn> %den0 : f32")
    e("    %inv1 = scalar.rsqrtf<afn> %den1 : f32")
    e("    %vinv0 = low.invoke @f32_to_splat64_bf16(%inv0) : (f32) -> (vector<64xbf16>)")
    e("    %vinv1 = low.invoke @f32_to_splat64_bf16(%inv1) : (f32) -> (vector<64xbf16>)")
    e("    %n0 = low.invoke @vmul_bf16x64_f32(%v0, %vinv0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %n1 = low.invoke @vmul_bf16x64_f32(%v1, %vinv0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %n2 = low.invoke @vmul_bf16x64_f32(%v2, %vinv1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %n3 = low.invoke @vmul_bf16x64_f32(%v3, %vinv1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %n0b = low.invoke @vtrunc_f32x64_bf16(%n0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %n1b = low.invoke @vtrunc_f32x64_bf16(%n1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %n2b = low.invoke @vtrunc_f32x64_bf16(%n2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %n3b = low.invoke @vtrunc_f32x64_bf16(%n3) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %n0b, %wy_kq[%ro0] : vector<64xbf16>, view<4096xbf16>")
    e("    vector.store %n1b, %wy_kq[%ro1] : vector<64xbf16>, view<4096xbf16>")
    e("    vector.store %n2b, %wy_kq[%ro2] : vector<64xbf16>, view<4096xbf16>")
    e("    vector.store %n3b, %wy_kq[%ro3] : vector<64xbf16>, view<4096xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Chunk meta: native 4-cycle hardware vexp2 + 8-token scalar prefix sum!
    e("func.def inline @gdp_chunk_meta(%scratch: buffer) {")
    e("  %o_aux = index.constant 20480 : offset")
    e("  %o_work = index.constant 24576 : offset")
    e("  %aux_f32 = buffer.view %scratch[%o_aux] : buffer -> view<512xf32>")
    e("  %mtmp = buffer.view %scratch[%o_work] : buffer -> view<128xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c33 = index.constant 33 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c192 = index.constant 192 : index")
    e("  %c216 = index.constant 216 : index")
    e("  %c224 = index.constant 224 : index")
    e("  %c232 = index.constant 232 : index")
    e("  %d8 = vector.load %aux_f32[%c216] : view<512xf32> -> vector<8xf32>")
    e("  %vraw = vector.load %aux_f32[%c192] : view<512xf32> -> vector<64xf32>")
    e("  %vsig = func.call @vsigmoid_64(%vraw) : (vector<64xf32>) -> (vector<64xf32>)")
    e("  vector.store %vsig, %aux_f32[%c192] : vector<64xf32>, view<512xf32>")

    e("  %neg_expA = view.load %aux_f32[%c32] : view<512xf32> -> f32")
    e("  %dt_b = view.load %aux_f32[%c33] : view<512xf32> -> f32")
    e("  %vz0 = vector.splatf 0.0 : vector<64xf32>")
    e("  vector.store %vz0, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    e("  vector.store %d8, %mtmp[%c0] : vector<8xf32>, view<128xf32>")
    e("  %vd_raw = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
    e("  %vdt = vector.splat %dt_b : vector<64xf32>")
    e("  %da = vector.addf %vd_raw, %vdt : vector<64xf32>")
    e("  %nda = vector.subf %vz0, %da : vector<64xf32>")
    e("  %nabs = vector.minnumf %da, %nda : vector<64xf32>")
    e("  %base = vector.maxnumf %da, %vz0 : vector<64xf32>")
    e("  %etb = func.call @vexp_64_fast(%nabs) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %lc3 = vector.splatf -0.058397 : vector<64xbf16>")
    e("  %lc2 = vector.splatf 0.224282 : vector<64xf32>")
    e("  %lc1 = vector.splatf -0.46999 : vector<64xf32>")
    e("  %lc0 = vector.splatf 0.997122 : vector<64xf32>")
    e("  %lp2 = low.invoke @vmac_bf16x64_f32(%lc2, %lc3, %etb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %lp2b = low.invoke @vtrunc_f32x64_bf16(%lp2) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %lp1 = low.invoke @vmac_bf16x64_f32(%lc1, %lp2b, %etb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %lp1b = low.invoke @vtrunc_f32x64_bf16(%lp1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %lp0 = low.invoke @vmac_bf16x64_f32(%lc0, %lp1b, %etb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %lp0b = low.invoke @vtrunc_f32x64_bf16(%lp0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %lg = low.invoke @vmul_bf16x64_f32(%lp0b, %etb) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %sp = vector.addf %base, %lg : vector<64xf32>")
    e("  %spb = low.invoke @vtrunc_f32x64_bf16(%sp) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %vnea = low.invoke @f32_to_splat64_bf16(%neg_expA) : (f32) -> (vector<64xbf16>)")
    e("  %vg = low.invoke @vmul_bf16x64_f32(%spb, %vnea) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %vg, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    e("  %z0_f = scalar.constant 0.0 : f32")
    e("  %cs_fin = scf.for %tk = [%c0 to %c8 step %c1](%acc = %z0_f : f32) -> (f32) {")
    e("    %vv = view.load %mtmp[%tk] : view<128xf32> -> f32")
    e("    %nacc = scalar.addf %acc, %vv : f32")
    e("    view.store %nacc, %mtmp[%tk] : f32, view<128xf32>")
    e("    scf.yield %nacc : f32")
    e("  }")
    e("  %vg_cs = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
    e("  %vng_cs = vector.subf %vz0, %vg_cs : vector<64xf32>")
    e("  vector.store %vng_cs, %mtmp[%c64] : vector<64xf32>, view<128xf32>")
    e("  %ng8 = vector.load %mtmp[%c64] : view<128xf32> -> vector<8xf32>")
    e("  vector.store %ng8, %mtmp[%c8] : vector<8xf32>, view<128xf32>")
    e("  %vboth = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
    e("  %ve_bf = func.call @vexp_64_fast(%vboth) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  %ve_f = low.invoke @vext_bf16x64_f32(%ve_bf) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  vector.store %ve_f, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    e("  %eg8 = vector.load %mtmp[%c0] : view<128xf32> -> vector<8xf32>")
    e("  %ieg8 = vector.load %mtmp[%c8] : view<128xf32> -> vector<8xf32>")
    e("  vector.store %eg8, %aux_f32[%c224] : vector<8xf32>, view<512xf32>")
    e("  vector.store %ieg8, %aux_f32[%c232] : vector<8xf32>, view<512xf32>")
    e("  func.return")
    e("}")
    e("")

    # Stage 2 WY Part 1: single-call @mma_2x2_k128_bf16 + looped @s_decay_mma_k24_n!
    e("func.def inline @gdp_wy_part1(%scratch: buffer) {")
    e("  %o_kq = index.constant 0 : offset")
    e("  %o_v = index.constant 8192 : offset")
    e("  %o_aux = index.constant 20480 : offset")
    e("  %o_msk = index.constant 20736 : offset")
    e("  %o_m = index.constant 22528 : offset")
    e("  %o_work = index.constant 24576 : offset")
    e("  %o_pblk = index.constant 25600 : offset")
    e("  %o_sc_beta = index.constant 26624 : offset")
    e("  %o_sc_eg = index.constant 26752 : offset")
    e("  %o_sc_ieg = index.constant 26880 : offset")
    e("  %o_sc_beg = index.constant 27008 : offset")

    e("  %yu_blks = buffer.view %scratch[%o_v] : buffer -> view<4x3x2x64xbf16>")
    e("  %aux_f32 = buffer.view %scratch[%o_aux] : buffer -> view<512xf32>")
    e("  %aux_i32 = buffer.view %scratch[%o_aux] : buffer -> view<512xi32>")
    e("  %masks_bf = buffer.view %scratch[%o_msk] : buffer -> view<4x64xbf16>")
    e("  %m_blks = buffer.view %scratch[%o_m] : buffer -> view<16x64xbf16>")
    e("  %mw_blks = buffer.view %scratch[%o_m] : buffer -> view<24x64xbf16>")
    e("  %wb_blks = buffer.view %scratch[%o_work] : buffer -> view<16x64xbf16>")
    e("  %pblk = buffer.view %scratch[%o_pblk] : buffer -> view<8x64xbf16>")
    e("  %sc_beta = buffer.view %scratch[%o_sc_beta] : buffer -> view<64xbf16>")
    e("  %sc_eg = buffer.view %scratch[%o_sc_eg] : buffer -> view<64xbf16>")
    e("  %sc_ieg = buffer.view %scratch[%o_sc_ieg] : buffer -> view<64xbf16>")
    e("  %sc_beg = buffer.view %scratch[%o_sc_beg] : buffer -> view<64xbf16>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c6 = index.constant 6 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c12 = index.constant 12 : index")
    e("  %c15 = index.constant 15 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c40 = index.constant 40 : index")
    e("  %c192 = index.constant 192 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i8 = scalar.constant 8 : i32")
    e("  %i32 = scalar.constant 32 : i32")
    e("  %i64 = scalar.constant 64 : i32")
    e("  %i128 = scalar.constant 128 : i32")
    e("  %i256 = scalar.constant 256 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i1152 = scalar.constant 1152 : i32")
    e("  %i2048 = scalar.constant 2048 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i4096_1 = scalar.constant 4096 : i32")
    e("  %i_kq = scalar.constant 0 : i32")
    e("  %i_qk = scalar.constant 4096 : i32")
    e("  %i_sbfp = scalar.constant 11264 : i32")
    e("  %i_mb = scalar.constant 12416 : i32")
    e("  %i_vt = scalar.constant 13568 : i32")
    e("  %i_kt = scalar.constant 15872 : i32")
    e("  %i_work = scalar.constant 24576 : i32")
    e("  %i_pblk = scalar.constant 25600 : i32")
    e("  %z64b = vector.splatf 0.0 : vector<64xbf16>")
    e("  %one64b = vector.splatf 1.0 : vector<64xbf16>")
    e("  %neg1_64b = vector.splatf -1.0 : vector<64xbf16>")
    e("  %z64f = vector.splatf 0.0 : vector<64xf32>")

    e("  %vaux_f = vector.load %aux_f32[%c192] : view<512xf32> -> vector<64xf32>")
    e("  %vaux_b = low.invoke @vtrunc_f32x64_bf16(%vaux_f) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  vector.store %vaux_b, %sc_beta[%c0] : vector<64xbf16>, view<64xbf16>")
    e("  scf.for %t = [%c0 to %c8 step %c1] {")
    e("    %egi = index.add %c32, %t : index")
    e("    %iegi = index.add %c40, %t : index")
    e("    %egb = view.load %sc_beta[%egi] : view<64xbf16> -> bf16")
    e("    %iegb = view.load %sc_beta[%iegi] : view<64xbf16> -> bf16")
    e("    %tb = index.mul %t, %c3 : index")
    e("    scf.for %u = [%c0 to %c3 step %c1] {")
    e("      %m = index.add %tb, %u : index")
    e("      view.store %egb, %sc_eg[%m] : bf16, view<64xbf16>")
    e("      view.store %iegb, %sc_ieg[%m] : bf16, view<64xbf16>")
    e("    }")
    e("  }")
    e("  %veg = vector.load %sc_eg[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  %vbeg_f = low.invoke @vmul_bf16x64_f32(%vaux_b, %veg) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vbeg = low.invoke @vtrunc_f32x64_bf16(%vbeg_f) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  vector.store %vbeg, %sc_beg[%c0] : vector<64xbf16>, view<64xbf16>")
    e("  %eg8_b = vector.load %sc_beta[%c32] : view<64xbf16> -> vector<8xbf16>")
    e("  vector.store %eg8_b, %sc_beg[%c24] : vector<8xbf16>, view<64xbf16>")

    # 2a) Fused pack [K0;K1]->sbfp[0..2304), [K2;Q]->sbfp[2304..4608) (0 pblk round-trips!)
    e("  %i_sbfp1 = scalar.addi %i_sbfp, %i2304 : i32")
    e("  %i6144_2a = scalar.constant 6144 : i32")
    e("  low.invoke @pack_kq_pair_low(%scratch, %i0, %i2048, %i_sbfp) : (buffer, i32, i32, i32)")
    e("  low.invoke @pack_kq_pair_low(%scratch, %i4096_1, %i6144_2a, %i_sbfp1) : (buffer, i32, i32, i32)")

    # 2b) Broadcast row/col scales
    e("  %i_sc_beta = scalar.constant 26624 : i32")
    e("  %i_sc_ieg = scalar.constant 26880 : i32")
    e("  %i_sc_beg = scalar.constant 27008 : i32")
    e("  scf.for %sb = [%c0 to %c4 step %c1] {")
    e("    %sb_i = index.cast %sb : index to i32")
    e("    %sb_hi = scalar.shrui %sb_i, %i1 : i32")
    e("    %sb_lo = scalar.andi %sb_i, %i1 : i32")
    e("    %s_o0 = scalar.muli %sb_hi, %i32 : i32")
    e("    %s_off = scalar.addi %i_sc_beg, %s_o0 : i32")
    e("    %d_o0 = scalar.muli %sb_i, %i128 : i32")
    e("    %d_off = scalar.addi %i_pblk, %d_o0 : i32")
    e("    %smode = scalar.addi %i8, %sb_lo : i32")
    e("    low.invoke @bcast_row_8x8(%scratch, %s_off, %scratch, %d_off, %smode) : (buffer, i32, buffer, i32, i32)")
    e("  }")
    e("  scf.for %cb = [%c0 to %c3 step %c1] {")
    e("    %cb_i = index.cast %cb : index to i32")
    e("    %cb_hi = scalar.shrui %cb_i, %i1 : i32")
    e("    %cb_lo = scalar.andi %cb_i, %i1 : i32")
    e("    %s_o0 = scalar.muli %cb_hi, %i32 : i32")
    e("    %s_off = scalar.addi %i_sc_ieg, %s_o0 : i32")
    e("    %d_o0 = scalar.muli %cb_i, %i128 : i32")
    e("    %d_o1 = scalar.addi %i512, %d_o0 : i32")
    e("    %d_off = scalar.addi %i_pblk, %d_o1 : i32")
    e("    %smode = scalar.addi %i8, %cb_lo : i32")
    e("    low.invoke @bcast_col_8x8(%scratch, %s_off, %scratch, %d_off, %smode) : (buffer, i32, buffer, i32, i32)")
    e("  }")

    # 2c) 3x SINGLE-CALL @mma_2x2_k128_bf16 + 9x ultra-compact @wy1_scale1_low (replaces 430 us scf.for!)
    for cname, val in [
        ("ew0", 24576), ("ew1", 24704), ("ew2", 24832), ("ew3", 24960),
        ("er0", 25600), ("er1", 25728), ("er2", 25856), ("er3", 25984),
        ("ec0", 26112), ("ec1", 26240), ("ec2", 26368),
        ("ek0", 20736), ("ek1", 20864), ("ek2", 20992), ("ek3", 21120),
        ("em0", 22528), ("em1", 22656), ("em2", 22784), ("em3", 22912),
        ("em4", 23040), ("em5", 23168), ("em12", 24064), ("em13", 24192), ("em14", 24320),
    ]:
        e(f"  %{cname} = scalar.constant {val} : i32")
    e("  low.invoke @mma_2x2_k128_bf16(%scratch, %i_sbfp, %scratch, %i_sbfp, %scratch, %i_work, %z64f) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew0, %er0, %ec0, %ek0, %em0, %i1) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew2, %er1, %ec0, %ek0, %em1, %i0) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew3, %er1, %ec1, %ek0, %em2, %i1) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @mma_2x2_k128_bf16(%scratch, %i_sbfp1, %scratch, %i_sbfp, %scratch, %i_work, %z64f) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew0, %er2, %ec0, %ek0, %em3, %i0) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew1, %er2, %ec1, %ek0, %em4, %i0) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew2, %er3, %ec0, %ek1, %em12, %i1) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew3, %er3, %ec1, %ek2, %em13, %i1) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @mma_2x2_k128_bf16(%scratch, %i_sbfp1, %scratch, %i_sbfp1, %scratch, %i_work, %z64f) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew0, %er2, %ec2, %ek0, %em5, %i1) : (buffer, i32, i32, i32, i32, i32, i32)")
    e("  low.invoke @wy1_scale1_low(%scratch, %ew2, %er3, %ec2, %ek3, %em14, %i1) : (buffer, i32, i32, i32, i32, i32, i32)")

    # 3) M = (I + A)^{-1} via 19-entry table + fused low-IR post-op!
    e("  %id_v = vector.load %m_blks[%c15, %c0] : view<16x64xbf16> -> vector<64xbf16>")
    e("  %id_f = low.invoke @vext_bf16x64_f32(%id_v) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("  %i_mbase = scalar.constant 22528 : i32")
    e("  %i4 = scalar.constant 4 : i32")
    e("  %i5 = scalar.constant 5 : i32")
    e("  %i7 = scalar.constant 7 : i32")
    e("  %i10 = scalar.constant 10 : i32")
    e("  %i15 = scalar.constant 15 : i32")
    e("  %i18 = scalar.constant 18 : i32")
    e("  %i23 = scalar.constant 23 : i32")
    e("  %i31 = scalar.constant 31 : i32")
    e("  %c19 = index.constant 19 : index")
    e("  %c34 = index.constant 34 : index")
    e("  scf.for %op = [%c0 to %c19 step %c1] {")
    e("    %ti = index.add %c34, %op : index")
    e("    %ent = view.load %aux_i32[%ti] : view<512xi32> -> i32")
    e("    %as = scalar.andi %ent, %i31 : i32")
    e("    %e1 = scalar.shrui %ent, %i5 : i32")
    e("    %bs = scalar.andi %e1, %i31 : i32")
    e("    %e2 = scalar.shrui %ent, %i10 : i32")
    e("    %cs = scalar.andi %e2, %i31 : i32")
    e("    %e3 = scalar.shrui %ent, %i15 : i32")
    e("    %pm = scalar.andi %e3, %i7 : i32")
    e("    %e4 = scalar.shrui %ent, %i18 : i32")
    e("    %ps_i32 = scalar.andi %e4, %i31 : i32")
    e("    %e5 = scalar.shrui %ent, %i23 : i32")
    e("    %pd_i32 = scalar.andi %e5, %i31 : i32")
    e("    %a_o0 = scalar.muli %as, %i128 : i32")
    e("    %a_off = scalar.addi %i_mbase, %a_o0 : i32")
    e("    %b_o0 = scalar.muli %bs, %i128 : i32")
    e("    %b_off = scalar.addi %i_mbase, %b_o0 : i32")
    e("    %c_o0 = scalar.muli %cs, %i128 : i32")
    e("    %c_off = scalar.addi %i_mbase, %c_o0 : i32")
    e("    %ps_o0 = scalar.muli %ps_i32, %i128 : i32")
    e("    %ps_off = scalar.addi %i_mbase, %ps_o0 : i32")
    e("    %pd_o0 = scalar.muli %pd_i32, %i128 : i32")
    e("    %pd_off = scalar.addi %i_mbase, %pd_o0 : i32")
    e("    low.invoke @mmul_8x8_post_low(%scratch, %a_off, %b_off, %c_off, %pm, %ps_off, %pd_off, %id_f, %one64b, %neg1_64b) : (buffer, i32, i32, i32, i32, i32, i32, vector<64xf32>, vector<64xbf16>, vector<64xbf16>)")
    e("  }")

    # 4a) Pack M_be -> sbfp[0..1152), M_b -> sbfp[1152..2304) directly via @wy1_pack_m_pair_low!
    e("  scf.for %mode = [%c0 to %c2 step %c1] {")
    e("    %is_be = index.cmp eq, %mode, %c0 : index")
    e("    %src_m = scf.select %is_be, %i_sc_beg, %i_sc_beta : i32")
    e("    scf.for %cb = [%c0 to %c3 step %c1] {")
    e("      %cb_i = index.cast %cb : index to i32")
    e("      %cb_hi = scalar.shrui %cb_i, %i1 : i32")
    e("      %cb_lo = scalar.andi %cb_i, %i1 : i32")
    e("      %s_o0 = scalar.muli %cb_hi, %i32 : i32")
    e("      %s_off = scalar.addi %src_m, %s_o0 : i32")
    e("      %d_o0 = scalar.muli %cb_i, %i128 : i32")
    e("      %d_o1 = scalar.addi %i512, %d_o0 : i32")
    e("      %d_off = scalar.addi %i_work, %d_o1 : i32")
    e("      %smode = scalar.addi %i8, %cb_lo : i32")
    e("      low.invoke @bcast_col_8x8(%scratch, %s_off, %scratch, %d_off, %smode) : (buffer, i32, buffer, i32, i32)")
    e("    }")
    e("    %m_i = index.cast %mode : index to i32")
    e("    %mbase0 = scalar.muli %m_i, %i1152 : i32")
    e("    %mbase = scalar.addi %i_sbfp, %mbase0 : i32")
    e("    low.invoke @wy1_pack_m_pair_low(%scratch, %mbase, %z64f) : (buffer, i32, vector<64xf32>)")
    e("  }")

    # Build V_T_bfp (4 cols) and K_T_bfp (8 cols) via 2 fused low-IR calls (ZERO pblk SRAM round-trips!)
    e("  %i_vbase = scalar.constant 8192 : i32")
    e("  low.invoke @extract_vt_kt_pack_low(%scratch, %i_vbase, %i128, %i1024, %scratch, %i_vt, %i4, %z64f) : (buffer, i32, i32, i32, buffer, i32, i32, vector<64xf32>)")
    e("  low.invoke @extract_vt_kt_pack_low(%scratch, %i_kq, %i256, %i2048, %scratch, %i_kt, %i8, %z64f) : (buffer, i32, i32, i32, buffer, i32, i32, vector<64xf32>)")

    # Compute Y = M_b @ V -> wy_v[4_vb2, 3_mb, 2_vb, 64] (zero-init in @s_decay_mma_k24_n, 0 zero_1024b!)
    e("  scf.for %vb2 = [%c0 to %c4 step %c1] {")
    e("    %vb2_i = index.cast %vb2 : index to i32")
    e("    %voff0 = scalar.muli %vb2_i, %i576 : i32")
    e("    %voff = scalar.addi %i_vt, %voff0 : i32")
    e("    scf.for %yp = [%c0 to %c2 step %c1] {")
    e("      %yp_i = index.cast %yp : index to i32")
    e("      %mb_off0 = scalar.muli %yp_i, %i576 : i32")
    e("      %mb_off = scalar.addi %i_mb, %mb_off0 : i32")
    e("      low.invoke @s_decay_mma_k24_n(%scratch, %mb_off, %scratch, %voff, %scratch, %i_work, %z64b, %z64f, %i1, %i0) : (buffer, i32, buffer, i32, buffer, i32, vector<64xbf16>, vector<64xf32>, i32, i32)")
    e("      %m0_i = index.mul %yp, %c2 : index")
    e("      %is_y0 = index.cmp eq, %yp, %c0 : index")
    e("      scf.for %sc = [%c0 to %c2 step %c1] {")
    e("        %w0i = index.mul %sc, %c2 : index")
    e("        %y0v = vector.load %wb_blks[%w0i, %c0] : view<16x64xbf16> -> vector<64xbf16>")
    e("        vector.store %y0v, %yu_blks[%vb2, %m0_i, %sc, %c0] : vector<64xbf16>, view<4x3x2x64xbf16>")
    e("        scf.if %is_y0 {")
    e("          %w1i = index.add %w0i, %c1 : index")
    e("          %y1v = vector.load %wb_blks[%w1i, %c0] : view<16x64xbf16> -> vector<64xbf16>")
    e("          vector.store %y1v, %yu_blks[%vb2, %c1, %sc, %c0] : vector<64xbf16>, view<4x3x2x64xbf16>")
    e("        }")
    e("      }")
    e("    }")
    e("  }")

    # Compute W = M_be @ K -> ONE looped @s_decay_mma_k24_n(ncnt=8, do_dec=0) per pair!
    e("  scf.for %pf = [%c0 to %c2 step %c1] {")
    e("    %pair = index.sub %c1, %pf : index")
    e("    %p_i = index.cast %pair : index to i32")
    e("    %mbe_off0 = scalar.muli %p_i, %i576 : i32")
    e("    %mbe_off = scalar.addi %i_sbfp, %mbe_off0 : i32")
    e("    low.invoke @s_decay_mma_k24_n(%scratch, %mbe_off, %scratch, %i_kt, %scratch, %i_kq, %z64b, %z64f, %i8, %i0) : (buffer, i32, buffer, i32, buffer, i32, vector<64xbf16>, vector<64xf32>, i32, i32)")
    e("    %is_p1 = index.cmp eq, %pair, %c1 : index")
    e("    scf.if %is_p1 {")
    e("      %i6144 = scalar.constant 6144 : i32")
    e("      scf.for %kb2 = [%c0 to %c8 step %c1] {")
    e("        %kb2_i = index.cast %kb2 : index to i32")
    e("        %q_c = scalar.muli %kb2_i, %i32 : i32")
    e("        %q_off = scalar.addi %i6144, %q_c : i32")
    e("        %w_b = scalar.muli %kb2_i, %i512 : i32")
    e("        %w_odd = scalar.addi %w_b, %i128 : i32")
    e("        low.invoke @extract_8x16_s256(%scratch, %q_off, %i256, %scratch, %w_odd) : (buffer, i32, i32, buffer, i32)")
    e("      }")
    e("    }")
    e("    %dst_base0 = scalar.muli %p_i, %i2304 : i32")
    e("    %dst_base = scalar.addi %i_sbfp, %dst_base0 : i32")
    e("    low.invoke @pack_8blks_bf16_to_bfp8_n(%scratch, %i_kq, %scratch, %dst_base, %i4) : (buffer, i32, buffer, i32, i32)")
    e("  }")
    e("  scf.for %kb = [%c0 to %c3 step %c1] {")
    e("    %qi = index.add %c12, %kb : index")
    e("    %qv = vector.load %m_blks[%qi, %c0] : view<16x64xbf16> -> vector<64xbf16>")
    e("    %pi0 = index.mul %kb, %c2 : index")
    e("    %pi1 = index.add %pi0, %c1 : index")
    e("    vector.store %qv, %pblk[%pi0, %c0] : vector<64xbf16>, view<8x64xbf16>")
    e("    vector.store %z64b, %pblk[%pi1, %c0] : vector<64xbf16>, view<8x64xbf16>")
    e("  }")
    e("  low.invoke @pack_8blks_bf16_to_bfp8_n(%scratch, %i_pblk, %scratch, %i_qk, %i1) : (buffer, i32, buffer, i32, i32)")
    e("  func.return")
    e("}")
    e("")

    # Stage 2 WY Part 2: single-call @mma_2x2_k128_bf16 + looped @s_decay_mma_k24_n(ncnt=8) + 2-MMA GNorm!
    e(
        "func.def inline @gdp_wy_part2("
        "%s_buf: buffer, %scratch: buffer, %out_buf: buffer, %sub_ck: index) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e("  %o_dec = index.constant 7040 : offset")
    e("  %o_v = index.constant 8192 : offset")
    e("  %o_aux = index.constant 20480 : offset")
    e("  %o_m = index.constant 22528 : offset")
    e("  %o_work = index.constant 24576 : offset")
    e("  %o_pblk = index.constant 25600 : offset")
    e("  %o_sc_beta = index.constant 26624 : offset")
    e("  %o_sc_ieg = index.constant 26880 : offset")

    e("  %dec_m_blks = buffer.view %scratch[%o_dec] : buffer -> view<4x64xbf16>")
    e("  %yu_blks = buffer.view %scratch[%o_v] : buffer -> view<4x3x2x64xbf16>")
    e("  %m_blks = buffer.view %scratch[%o_m] : buffer -> view<16x64xbf16>")
    e("  %aux_f32 = buffer.view %scratch[%o_aux] : buffer -> view<512xf32>")
    e("  %aux_bf = buffer.view %scratch[%o_aux] : buffer -> view<1024xbf16>")
    e("  %wb_blks = buffer.view %scratch[%o_work] : buffer -> view<16x64xbf16>")
    e("  %c00_v = buffer.view %scratch[%o_work] : buffer -> view<64xf32>")
    e("  %pblk = buffer.view %scratch[%o_pblk] : buffer -> view<8x64xbf16>")
    e("  %sc_beta = buffer.view %scratch[%o_sc_beta] : buffer -> view<64xbf16>")
    e("  %sc_ieg = buffer.view %scratch[%o_sc_ieg] : buffer -> view<64xbf16>")
    e("  %out_bf = buffer.view %out_buf[%o0] : buffer -> view<1024xbf16>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c32 = index.constant 32 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c231 = index.constant 231 : index")
    e("  %c512 = index.constant 512 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i8_p2 = scalar.constant 8 : i32")
    e("  %i32_p2 = scalar.constant 32 : i32")
    e("  %i128_p2 = scalar.constant 128 : i32")
    e("  %i512 = scalar.constant 512 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %i1024 = scalar.constant 1024 : i32")
    e("  %i2304 = scalar.constant 2304 : i32")
    e("  %i4096 = scalar.constant 4096 : i32")
    e("  %i_kq = scalar.constant 0 : i32")
    e("  %i_ubfp = scalar.constant 2368 : i32")
    e("  %i_qk = scalar.constant 4096 : i32")
    e("  %i_dec_b = scalar.constant 7040 : i32")
    e("  %i_sbfp = scalar.constant 11264 : i32")
    e("  %i_kt = scalar.constant 15872 : i32")
    e("  %i_m = scalar.constant 22528 : i32")
    e("  %i_work = scalar.constant 24576 : i32")
    e("  %i_pblk = scalar.constant 25600 : i32")
    e("  %i_ieg_b = scalar.constant 26880 : i32")
    e("  %one64b = vector.splatf 1.0 : vector<64xbf16>")
    e("  %z64f_p2 = vector.splatf 0.0 : vector<64xf32>")

    e("  %vieg = vector.load %sc_ieg[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  %eg8_b = vector.load %sc_beta[%c32] : view<64xbf16> -> vector<8xbf16>")
    e("  %exp_end = view.load %aux_f32[%c231] : view<512xf32> -> f32")
    e("  %vee = low.invoke @f32_to_splat64_bf16(%exp_end) : (f32) -> (vector<64xbf16>)")
    e("  %vdk = low.invoke @vmul_bf16x64_f32(%vieg, %vee) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vdk_b = low.invoke @vtrunc_f32x64_bf16(%vdk) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("  vector.store %vdk_b, %sc_ieg[%c0] : vector<64xbf16>, view<64xbf16>")
    e("  vector.store %eg8_b, %sc_ieg[%c24] : vector<8xbf16>, view<64xbf16>")
    e("  scf.for %mb = [%c0 to %c4 step %c1] {")
    e("    %mb_i = index.cast %mb : index to i32")
    e("    %mb_hi = scalar.shrui %mb_i, %i1 : i32")
    e("    %mb_lo = scalar.andi %mb_i, %i1 : i32")
    e("    %s_o0 = scalar.muli %mb_hi, %i32_p2 : i32")
    e("    %s_off = scalar.addi %i_ieg_b, %s_o0 : i32")
    e("    %d_o0 = scalar.muli %mb_i, %i128_p2 : i32")
    e("    %d_off = scalar.addi %i_dec_b, %d_o0 : i32")
    e("    %smode = scalar.addi %i8_p2, %mb_lo : i32")
    e("    low.invoke @bcast_row_8x8(%scratch, %s_off, %scratch, %d_off, %smode) : (buffer, i32, buffer, i32, i32)")
    e("  }")
    e("  %veg_8x8 = vector.load %dec_m_blks[%c3, %c0] : view<4x64xbf16> -> vector<64xbf16>")

    e("  %c15_p2 = index.constant 15 : index")
    e("  %id_v_p2 = vector.load %m_blks[%c15_p2, %c0] : view<16x64xbf16> -> vector<64xbf16>")
    e("  %diag_dec_f = low.invoke @vmul_bf16x64_f32(%id_v_p2, %vee) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %i4_p2 = scalar.constant 4 : i32")
    e("  %i768_p2 = scalar.constant 768 : i32")
    e("  %i_vbase_p2 = scalar.constant 8192 : i32")
    e("  %neg1_p2 = vector.splatf -1.0 : vector<64xbf16>")
    e("  scf.for %vb2 = [%c0 to %c4 step %c1] {")
    e("    %vb2_i = index.cast %vb2 : index to i32")
    e("    %sb0 = scalar.muli %vb2_i, %i2304 : i32")
    e("    %yu_voff0 = scalar.muli %vb2_i, %i768_p2 : i32")
    e("    %yu_voff = scalar.addi %i_vbase_p2, %yu_voff0 : i32")
    e("    %o_boff0 = scalar.muli %vb2_i, %i512 : i32")
    e("    %o_boff = scalar.addi %i_m, %o_boff0 : i32")
    e("    scf.for %wp = [%c0 to %c2 step %c1] {")
    e("      %wp_i = index.cast %wp : index to i32")
    e("      %ao0 = scalar.muli %wp_i, %i2304 : i32")
    e("      %ao1 = scalar.addi %i_sbfp, %ao0 : i32")
    e("      low.invoke @mma_2x2_k128_bf16(%scratch, %ao1, %s_buf, %sb0, %scratch, %i_work, %z64f_p2) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("      low.invoke @wy2_sub_or_qscale_low(%scratch, %yu_voff, %o_boff, %veg_8x8, %neg1_p2, %wp_i) : (buffer, i32, i32, vector<64xbf16>, vector<64xbf16>, i32)")
    e("    }")
    e("    scf.for %up = [%c0 to %c2 step %c1] {")
    e("      %is_u0 = index.cmp eq, %up, %c0 : index")
    e("      %up_i = index.cast %up : index to i32")
    e("      low.invoke @scale_trans_6blks_pack_low(%scratch, %yu_voff, %scratch, %i_dec_b, %scratch, %i_ubfp, %one64b, %z64f_p2, %up_i) : (buffer, i32, buffer, i32, buffer, i32, vector<64xbf16>, vector<64xf32>, i32)")
    e("      scf.if %is_u0 {")
    e("        low.invoke @s_decay_mma_k24_n(%scratch, %i_qk, %scratch, %i_ubfp, %scratch, %o_boff, %one64b, %z64f_p2, %i1, %i1) : (buffer, i32, buffer, i32, buffer, i32, vector<64xbf16>, vector<64xf32>, i32, i32)")
    e("      } else {")
    e("        low.invoke @s_decay_mma_k24_bfp8(%scratch, %i_ubfp, %scratch, %i_kt, %s_buf, %sb0, %diag_dec_f) : (buffer, i32, buffer, i32, buffer, i32, vector<64xf32>)")
    e("      }")
    e("    }")
    e("  }")

    # Gated GroupRMSNorm using 2-MMA @vsum64_mma_f32 + clean BF16 scale!
    e("  %i_m_hi = scalar.constant 22592 : i32")
    e("  %i_pblk_hi = scalar.constant 26112 : i32")
    e("  low.invoke @gather_o_4tok(%scratch, %i_m, %scratch, %i_pblk) : (buffer, i32, buffer, i32)")
    e("  low.invoke @gather_o_4tok(%scratch, %i_m_hi, %scratch, %i_pblk_hi) : (buffer, i32, buffer, i32)")
    e("  %gn_eps64 = scalar.constant 0.08192 : f32")
    e("  %ones64f_gn = vector.splatf 1.0 : vector<64xf32>")
    e("  %von_b = vector.load %aux_bf[%c0] : view<1024xbf16> -> vector<64xbf16>")
    e("  %out_base = index.mul %sub_ck, %c512 : index")
    e("  scf.for %t = [%c0 to %c8 step %c2] {")
    e("    %tp1 = index.add %t, %c1 : index")
    e("    %of_b0 = vector.load %pblk[%t, %c0] : view<8x64xbf16> -> vector<64xbf16>")
    e("    %of_b1 = vector.load %pblk[%tp1, %c0] : view<8x64xbf16> -> vector<64xbf16>")
    e("    %oo0 = index.mul %t, %c64 : index")
    e("    %oo1 = index.add %oo0, %c64 : index")
    e("    %go0 = index.add %c512, %oo0 : index")
    e("    %go1 = index.add %c512, %oo1 : index")
    e("    %sg_b0 = vector.load %aux_bf[%go0] : view<1024xbf16> -> vector<64xbf16>")
    e("    %sg_b1 = vector.load %aux_bf[%go1] : view<1024xbf16> -> vector<64xbf16>")
    e("    %gated0 = low.invoke @vmul_bf16x64_f32(%of_b0, %sg_b0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gated1 = low.invoke @vmul_bf16x64_f32(%of_b1, %sg_b1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gated_b0 = low.invoke @vtrunc_f32x64_bf16(%gated0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gated_b1 = low.invoke @vtrunc_f32x64_bf16(%gated1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gsq0 = low.invoke @vmul_bf16x64_f32(%gated_b0, %gated_b0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gsq1 = low.invoke @vmul_bf16x64_f32(%gated_b1, %gated_b1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gvar0 = low.invoke @vsum64_f32_low(%gsq0, %gn_eps64, %ones64f_gn) : (vector<64xf32>, f32, vector<64xf32>) -> (f32)")
    e("    %gvar1 = low.invoke @vsum64_f32_low(%gsq1, %gn_eps64, %ones64f_gn) : (vector<64xf32>, f32, vector<64xf32>) -> (f32)")
    e("    %grs0 = scalar.rsqrtf<afn> %gvar0 : f32")
    e("    %grs1 = scalar.rsqrtf<afn> %gvar1 : f32")
    e("    %vgrs0 = low.invoke @f32_to_splat64_bf16(%grs0) : (f32) -> (vector<64xbf16>)")
    e("    %vgrs1 = low.invoke @f32_to_splat64_bf16(%grs1) : (f32) -> (vector<64xbf16>)")
    e("    %sc0 = low.invoke @vmul_bf16x64_f32(%von_b, %vgrs0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %sc1 = low.invoke @vmul_bf16x64_f32(%von_b, %vgrs1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vsc0 = low.invoke @vtrunc_f32x64_bf16(%sc0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %vsc1 = low.invoke @vtrunc_f32x64_bf16(%sc1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gn0 = low.invoke @vmul_bf16x64_f32(%gated_b0, %vsc0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gn1 = low.invoke @vmul_bf16x64_f32(%gated_b1, %vsc1) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gn0_b = low.invoke @vtrunc_f32x64_bf16(%gn0) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %gn1_b = low.invoke @vtrunc_f32x64_bf16(%gn1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %od0 = index.add %out_base, %oo0 : index")
    e("    %od1 = index.add %out_base, %oo1 : index")
    e("    vector.store %gn0_b, %out_bf[%od0] : vector<64xbf16>, view<1024xbf16>")
    e("    vector.store %gn1_b, %out_bf[%od1] : vector<64xbf16>, view<1024xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def generate_gdp_fast24_module(seq_len: int = 2048) -> str:
    L: list[str] = []
    e = L.append
    e(f"// Stage-2 Fast 24-Core (1 Head/Core, 0% K/Q Duplication) AIE2P Chunkwise WY GDP Prefill (L={seq_len})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_fast24_low_ops(L, "tile")
    _emit_fast24_math_helpers(L)
    _emit_fast24_chunk_helpers(L)
    k_lines: list[str] = []
    gbase._emit_fused_gdp_kernel(k_lines, seq_len, "nc16_gdp_fused_24core")
    import re
    cur_h = None
    skip_s_dump = False
    for kl in k_lines:
        # 1) Shrink S buffer from 16,384 B (BF16) to 9,216 B (BFP16EBS8) -> frees 7,168 B core SRAM!
        if "%sz_s = index.constant 16384 : offset" in kl:
            L.append("  %sz_s = index.constant 9216 : offset")
            continue
        # 2) Double-buffer core input FIFO %inb_{h} (cap=2, 12,800 B) to overlap DMA with compute!
        m_inb = re.match(r"(\s*)%inb_(\d+) = buffer\.alloca<workgroup> pool\(%pool_\d+\) align\(64\) %sz_in : buffer", kl)
        if m_inb:
            ind, hid = m_inb.group(1), m_inb.group(2)
            L.append(f"{ind}%inb_{hid} = buffer.alloca<workgroup> pool(%pool_{hid}) align(64) %sz_in2 : buffer")
            continue
        m_inv = re.match(r"(\s*)%inv_(\d+) = buffer\.view %inb_\d+\[%o\] : buffer -> view<1x(\d+)xi32>", kl)
        if m_inv:
            ind, hid, ni32 = m_inv.group(1), m_inv.group(2), m_inv.group(3)
            L.append(f"{ind}%inv_{hid} = buffer.view %inb_{hid}[%o] : buffer -> view<2x{ni32}xi32>")
            continue
        m_ich = re.match(r"(\s*)%ich_(\d+) = channel\.bind<fifo> %inv_\d+, %cap1 : view<1x(\d+)xi32>, index -> channel<tile<\d+xi32>>", kl)
        if m_ich:
            ind, hid, ni32 = m_ich.group(1), m_ich.group(2), m_ich.group(3)
            L.append(f"{ind}%ich_{hid} = channel.bind<fifo> %inv_{hid}, %cap2 : view<2x{ni32}xi32>, index -> channel<tile<{ni32}xi32>>")
            continue
        # 3) Adjust S zeroing loop from 8,192 BF16 (16,384 B) to 4,608 BF16 (9,216 B)
        if "%c8192 = index.constant 8192 : index" in kl:
            L.append("    %c8192 = index.constant 4608 : index")
            continue
        m_sbf = re.match(r"(\s*)%s_bf = buffer\.view %sb_(\d+)\[%o\] : buffer -> view<8192xbf16>", kl)
        if m_sbf:
            cur_h = m_sbf.group(2)
            L.append(f"{m_sbf.group(1)}%s_bf = buffer.view %sb_{cur_h}[%o] : buffer -> view<4608xbf16>")
            continue
        if "view<8192xbf16>" in kl:
            kl = kl.replace("view<8192xbf16>", "view<4608xbf16>")
        # 4) Pass %inb_{h} and %in_slot = 1 - %pk (header=slot0, pk=0->slot1, pk=1->slot0!) to @gdp_prep_4tok
        if "func.call @gdp_prep_4tok(" in kl:
            m = re.search(r"%scrb_(\d+)", kl)
            assert m
            hid = m.group(1)
            L.append("          %in_slot = index.sub %c1, %pk : index")
            L.append(f"          func.call @gdp_prep_4tok(%inb_{hid}, %in_slot, %scrb_{hid}, %tk_b) : (buffer, index, buffer, index)")
            continue
        # 5) Replace final S dump (BF16 copy) with BFP16EBS8 -> BF16 unpack!
        if "%out_bf_s = buffer.view %outb_" in kl:
            skip_s_dump = 1
            L.append("    %id_s_b = vector.load %m_blks_init[%c15, %c0] : view<16x64xbf16> -> vector<64xbf16>")
            L.append("    %id_s_f = low.invoke @vext_bf16x64_f32(%id_s_b) : (vector<64xbf16>) -> (vector<64xf32>)")
            L.append("    %i1152_s = scalar.constant 1152 : i32")
            L.append("    scf.for %sp = [%c0 to %c8 step %c1] {")
            L.append(f"      %sw, %sv = channel.reserve %och_{cur_h} : channel<tile<512xi32>> -> (write<tile<512xi32>>, view<512xi32>)")
            L.append("      %sp_i = index.cast %sp : index to i32")
            L.append("      %s_off = scalar.muli %sp_i, %i1152_s : i32")
            L.append(f"      low.invoke @unpack_s_bfp8_pkt(%sb_{cur_h}, %s_off, %outb_{cur_h}, %id_s_f) : (buffer, i32, buffer, vector<64xf32>)")
            L.append(f"      channel.publish %sw : write<tile<512xi32>>")
            L.append("    }")
            continue
        if skip_s_dump:
            if "scf.for %sp =" in kl:
                skip_s_dump = 2
                continue
            if skip_s_dump == 2:
                if "scf.for %j =" in kl:
                    skip_s_dump = 3
                elif kl.strip() == "}":
                    skip_s_dump = 0
                continue
            if skip_s_dump == 3:
                if kl.strip() == "}":
                    skip_s_dump = 2
                continue
            continue
        L.append(kl)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for L in (512, 2048):
        src = generate_gdp_fast24_module(seq_len=L)
        p = args.out_dir / f"nc16_4k_gdp_{L}.loom"
        p.write_text(src)
        print(f"Wrote {p} ({len(src)} B)")


if __name__ == "__main__":
    main()
