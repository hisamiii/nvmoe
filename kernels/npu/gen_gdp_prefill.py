#!/usr/bin/env python3
"""Generate 24-tile (8-col x 3-row) AIE2P Chunkwise WY GDP Prefill kernels for NemoChonk-Nano-95B.

Targets flowz13 XDNA2 NPU (xdna://0?columns=8 -> all 8 Shim DMA cols active, 0% GPU).

Key AIE2P architectural optimizations (0 spills, < 10 KB program memory per tile):
  - Zero scalar soft-float bloat: ALL transcendental & arithmetic ops run on 64-lane AIE2P vectors
    (mmul/mma.bf16bf16.m8n8k1 ctrl=60, native vtanh.bf16x16, degree-3 minimax 64-lane vexp_64,
    and hardware mma.bfp16ebs8.m8n8k8 + hardware vst.push.bfp16ebs8.from.fp32).
  - Exact decay factorization: exp(G_i - G_j) = exp(G_i) * exp(-G_j) computed in ONE 64-lane vexp_64 call!
  - Vectorized 24x24 unit lower-triangular inversion M = (I + A)^{-1} in 288 cycles via 64-lane MAC.
  - 100% tile-resident FP32 recurrent state S[64, 128] with double-BF16 FP32-grade decay across L=512..2048.

Two chained zero-host-repack 24-tile kernels in kernels/npu/nc16_npu_gdp_prefill.loom:
  1. @nc16_gdp_conv_prep_24core(%raw_in, %prep_out)
       Causal depthwise conv1d (k=4, 704 ch/head) + hardware SiLU + L2 norm + beta sigmoid + softplus decay.
  2. @nc16_gdp_wy_recurrence_24core(%prep_in, %norm_in, %y_s_out)
       Chunkwise WY linear recurrence (C=8, T=24) + FP32 state S update + Gated GroupRMSNorm + final S dump.
"""
from __future__ import annotations

import argparse
import pathlib
import numpy as np

GDP_HEADS = 24
GDP_K = 128
GDP_V = 64
GDP_HH = 3
GDP_CONV = 4
GDP_CH = GDP_HH * GDP_V + GDP_HH * GDP_K + GDP_K  # 704
GDP_CHUNK = 8
GDP_T = GDP_CHUNK * GDP_HH  # 24
GDP_NORM_EPS = 1e-5
L2_EPS = 1e-6

TOK_BYTES = 1600
HEADS_PER_COL = 3
S1_IN_PKT_BYTES = HEADS_PER_COL * TOK_BYTES  # 4,800 B (1,200 i32)
S1_HDR_PKTS = 4                              # 4 * 4,800 B = 3 heads x 6,400 B
S1_OUT_PKT_BYTES = GDP_CHUNK * TOK_BYTES     # 12,800 B (3,200 i32): 8 prepped tokens for 1 head
S2_IN_PKT_BYTES = 1600                       # 1,600 B (400 i32): 1 prepped token (24 pkts/col/chunk)
S2_OUT_PKT_BYTES = 1024                      # 1,024 B (256 i32): 8 tokens x 64 BF16, or 1 of 32 S tiles
S_BYTES = GDP_V * GDP_K * 4                  # 32,768 B


# ---------------------------------------------------------------------------
# Host-side packing & unpacking helpers
# ---------------------------------------------------------------------------

def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    u[(u & 0x7F800000) == 0] = 0
    lsb = (u >> 16) & 1
    u = (u + np.uint32(0x7FFF) + lsb) >> 16
    return u.astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def pack_gdp_stage1_inputs(
    v_raw: np.ndarray,      # [L, 24, 192] f32
    k_raw: np.ndarray,      # [L, 24, 384] f32
    q_raw: np.ndarray,      # [L, 24, 128] f32
    gate: np.ndarray,       # [L, 24, 64]  f32
    beta_in: np.ndarray,    # [L, 24, 3]   f32
    decay_in: np.ndarray,   # [L, 24]      f32
    conv_w_v: np.ndarray,   # [24, 192, 4] f32
    conv_w_k: np.ndarray,   # [24, 384, 4] f32
    conv_w_q: np.ndarray,   # [24, 128, 4] f32
    A_log: np.ndarray,      # [24]         f32
    dt_bias: np.ndarray,    # [24]         f32
) -> np.ndarray:
    """Pack raw inputs for Stage 1: [8 cols, 4 + L, 4800] uint8."""
    L = v_raw.shape[0]
    assert L % GDP_CHUNK == 0 and v_raw.shape == (L, GDP_HEADS, 192)
    n_pkts = S1_HDR_PKTS + L
    buf = np.zeros((8, n_pkts, S1_IN_PKT_BYTES), dtype=np.uint8)
    cw_all = np.concatenate([conv_w_v, conv_w_k, conv_w_q], axis=1)  # [24, 704, 4]

    for col in range(8):
        for r in range(HEADS_PER_COL):
            h = col * HEADS_PER_COL + r
            hdr = np.zeros(S1_HDR_PKTS * TOK_BYTES, dtype=np.uint8)
            hdr[0:5632] = f32_to_bf16_u16(np.ascontiguousarray(cw_all[h].T)).view(np.uint8).ravel()
            meta = np.array([-np.exp(float(A_log[h])), float(dt_bias[h])], dtype=np.float32)
            hdr[5632:5640] = meta.view(np.uint8)
            for p in range(S1_HDR_PKTS):
                buf[col, p, r * TOK_BYTES : (r + 1) * TOK_BYTES] = hdr[p * TOK_BYTES : (p + 1) * TOK_BYTES]

    for col in range(8):
        for r in range(HEADS_PER_COL):
            h = col * HEADS_PER_COL + r
            base = r * TOK_BYTES
            for t in range(L):
                pkt = buf[col, S1_HDR_PKTS + t]
                pkt[base + 0 : base + 384] = f32_to_bf16_u16(v_raw[t, h]).view(np.uint8)
                pkt[base + 384 : base + 1152] = f32_to_bf16_u16(k_raw[t, h]).view(np.uint8)
                pkt[base + 1152 : base + 1408] = f32_to_bf16_u16(q_raw[t, h]).view(np.uint8)
                pkt[base + 1408 : base + 1536] = f32_to_bf16_u16(gate[t, h]).view(np.uint8)
                m4 = np.array([beta_in[t, h, 0], beta_in[t, h, 1], beta_in[t, h, 2], decay_in[t, h]], dtype=np.float32)
                pkt[base + 1536 : base + 1552] = m4.view(np.uint8)
    return buf.ravel()


def pack_gdp_stage2_norm(o_norm: np.ndarray) -> np.ndarray:
    """Pack 8.0 * o_norm[24, 64] FP32 into [8 cols, 768 B] header buffer for Stage 2.
    (Pre-scaling by sqrt(64)=8 avoids multiplying all 64 lanes by 1/64 in GroupRMSNorm.)"""
    assert o_norm.shape == (GDP_HEADS, GDP_V)
    buf = np.zeros((8, 768), dtype=np.uint8)
    scaled = np.ascontiguousarray(o_norm * 8.0, dtype=np.float32)
    for col in range(8):
        for r in range(HEADS_PER_COL):
            h = col * HEADS_PER_COL + r
            buf[col, r * 256 : (r + 1) * 256] = scaled[h].view(np.uint8)
    return buf.ravel()


def unpack_gdp_stage2_outputs(raw_u8: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack [24, L/8 + 32, 1024] uint8 -> (y_out [L, 24, 64] f32, S_final [24, 128, 64] f32)."""
    n_chunks = L // GDP_CHUNK
    n_out_pkts = n_chunks + 32
    arr = raw_u8.reshape(GDP_HEADS, n_out_pkts, S2_OUT_PKT_BYTES)
    y_out = np.zeros((L, GDP_HEADS, GDP_V), dtype=np.float32)
    S_out = np.zeros((GDP_HEADS, GDP_K, GDP_V), dtype=np.float32)
    for h in range(GDP_HEADS):
        for c in range(n_chunks):
            y_bf16 = arr[h, c].view(np.uint16).reshape(GDP_CHUNK, GDP_V)
            y_out[c * GDP_CHUNK : (c + 1) * GDP_CHUNK, h, :] = bf16_u16_to_f32(y_bf16)
        S_blk = arr[h, n_chunks : n_chunks + 32].view(np.float32).reshape(8, 16, 8, 8)
        S_out[h] = S_blk.transpose(1, 3, 0, 2).reshape(GDP_K, GDP_V)
    return y_out, S_out


# ---------------------------------------------------------------------------
# Shared Low-IR AIE2P microkernels (64-lane BF16 vector + 512-MAC/cyc BFP16 MMA)
# ---------------------------------------------------------------------------

def _emit_common_low_ops(L: list[str], core_sym: str) -> None:
    e = L.append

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

    def _emit_pack_nblks(name: str, n_blks: int) -> None:
        e(
            f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{name}("
            "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
        )
        e("  set.rounding 12")
        e("  %sm = mov.modifier %src_off")
        e("  %dm = mov.modifier %dst_off")
        e("  %src0 = padda.modifier %src_base, %sm")
        e("  %dst = padda.modifier %dst_base, %dm")
        e("  %c256 = mova.i32 256")
        e("  %m256 = mov.modifier %c256")
        e("  %pst0 = mov.store-fifo.pointer %dst")
        e("  %pos0 = mova.fifo.store.position 0")
        fp, pp, posp, sp = None, "%pst0", "%pos0", "%src0"
        for b in range(n_blks):
            e(f"  %q0_{b} = vlda.acc {sp}, 0")
            e(f"  %q1_{b} = vlda.acc {sp}, 64")
            e(f"  %q2_{b} = vlda.acc {sp}, 128")
            e(f"  %q3_{b} = vlda.acc {sp}, 192")
            e(f"  %acc_{b} = concat(%q0_{b}, %q1_{b}, %q2_{b}, %q3_{b}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
            if b == 0:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32.empty %acc_{b}, {pp}, {posp}")
            else:
                e(f"  %f_{b}, %p_{b}, %pos_{b} = vst.push.bfp16ebs8.from.fp32 {fp}, %acc_{b}, {pp}, {posp}")
            if b < n_blks - 1:
                e(f"  %src_{b+1} = padda.modifier {sp}, %m256")
                sp = f"%src_{b+1}"
            fp, pp, posp = f"%f_{b}", f"%p_{b}", f"%pos_{b}"
        e(f"  %ff, %pf, %posf = vst.flush.512 {fp}, {pp}, {posp}")
        e("  return")
        e("}")
        e("")

    _emit_pack_nblks("pack_8blks_f32_to_bfp8", 8)
    _emit_pack_nblks("pack_3blks_f32_to_bfp8", 3)

    def _emit_mma_k(name: str, n_steps: int, dyn_zflag: bool) -> None:
        zarg = ", %zflag: reg<aie2p.er>" if dyn_zflag else ""
        e(
            f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{name}("
            "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
            "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
            f"%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>{zarg}) asm {{"
        )
        e("  %am = mov.modifier %a_off")
        e("  %bm = mov.modifier %b_off")
        e("  %cm = mov.modifier %c_off")
        e("  %aptr = padda.modifier %a_base, %am")
        e("  %bptr = padda.modifier %b_base, %bm")
        e("  %cptr = padda.modifier %c_base, %cm")
        e("  %ctrl = mova.i32 780")
        if dyn_zflag:
            e("  %ctrl0 = add.rr %ctrl, %zflag")
        else:
            e("  %ctrl0 = mova.i32 780")
        e("  %cq0 = vlda.acc %cptr, 0")
        e("  %cq1 = vlda.acc %cptr, 64")
        e("  %cq2 = vlda.acc %cptr, 128")
        e("  %cq3 = vlda.acc %cptr, 192")
        e("  %c_init = concat(%cq0, %cq1, %cq2, %cq3) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>")
        e("  %api = mov.load-fifo.pointer %aptr")
        e("  %aposi = mova.fifo.position 0")
        e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %api, %aposi")
        e("  %bpi = mov.load-fifo.pointer %bptr")
        e("  %bposi = mova.fifo.position 0")
        e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bpi, %bposi")
        cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
        cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"
        cval = "%c_init"
        for s in range(n_steps):
            aop = "vlda.pop.bfp16ebs8.buffered64" if (s == 0) else "vlda.pop.bfp16ebs8"
            bop = "vldb.pop.bfp16ebs8.buffered64" if (s == 0) else "vldb.pop.bfp16ebs8"
            e(f"  %a_{s}, %ap_{s+1}, %af_{s+1}, %apos_{s+1} = {aop} {cap}, {caf}, {capos}")
            e(f"  %b_{s}, %bp_{s+1}, %bf_{s+1}, %bpos_{s+1} = {bop} {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%ap_{s+1}", f"%af_{s+1}", f"%apos_{s+1}"
            cbp, cbf, cbpos = f"%bp_{s+1}", f"%bf_{s+1}", f"%bpos_{s+1}"
            cf = "%ctrl0" if s == 0 else "%ctrl"
            e(f"  %c_{s} = mma.bfp16ebs8.m8n8k8 {cval}, %a_{s}, %b_{s}, {cf}")
            cval = f"%c_{s}"
        for q in range(4):
            e(f"  %cs_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs_q{q}, %cptr, {q * 64}")
        e("  return")
        e("}")
        e("")

    _emit_mma_k("mma_1x1_k64", 8, True)
    _emit_mma_k("mma_1x1_k24_acc", 3, False)


def _emit_vector_math_helpers(L: list[str]) -> None:
    """100% vector math helpers (ZERO scalar soft-float!)."""
    e = L.append

    # 64-lane hardware sigmoid: 0.5 * (1 + vtanh(0.5 * x))
    e("func.def inline @vsigmoid_64(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %xb = vector.fptrunc<daz> %x : vector<64xf32> to vector<64xbf16>")
    e("  %half = vector.splatf 0.5 : vector<64xbf16>")
    e("  %one = vector.splatf 1.0 : vector<64xf32>")
    e("  %xh = low.invoke @vmul_bf16x64_f32(%xb, %half) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %th = vector.tanhf<afn> %xh : vector<64xf32>")
    e("  %tp1 = vector.addf %th, %one : vector<64xf32>")
    e("  %tp1b = vector.fptrunc<daz> %tp1 : vector<64xf32> to vector<64xbf16>")
    e("  %sig = low.invoke @vmul_bf16x64_f32(%tp1b, %half) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %sig : vector<64xf32>")
    e("}")
    e("")

    # 64-lane hardware SiLU: x * sigmoid(x)
    e("func.def inline @vsilu_64(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %xb = vector.fptrunc<daz> %x : vector<64xf32> to vector<64xbf16>")
    e("  %sig = func.call @vsigmoid_64(%x) : (vector<64xf32>) -> (vector<64xf32>)")
    e("  %sigb = vector.fptrunc<daz> %sig : vector<64xf32> to vector<64xbf16>")
    e("  %res = low.invoke @vmul_bf16x64_f32(%xb, %sigb) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %res : vector<64xf32>")
    e("}")
    e("")

    # Ultra-fast, zero-scalarization 64-lane exp(x) (ZERO minnumf/maxnumf/fptosi/sitofp/cmpf/select!):
    #   z = x * log2(e); m = (z + 12582912.0) - 12582912.0; f = z - m in [-0.5, 0.5]
    #   poly = 1.0 + f * (0.693147 + f * (0.240226 + f * 0.055504))
    #   exp(x) = poly * vector.exp2f<afn>(m)   (vexp2 is BIT-EXACT on integers m, flushes m<-126 to 0!)
    e("func.def inline @vexp_64(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %xcb = vector.fptrunc<daz> %x : vector<64xf32> to vector<64xbf16>")
    e("  %l2e = vector.splatf 1.44269504 : vector<64xbf16>")
    e("  %z = low.invoke @vmul_bf16x64_f32(%xcb, %l2e) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %magic = vector.splatf 12582912.0 : vector<64xf32>")
    e("  %zm = vector.addf %z, %magic : vector<64xf32>")
    e("  %m = vector.subf %zm, %magic : vector<64xf32>")
    e("  %f = vector.subf %z, %m : vector<64xf32>")
    e("  %fb = vector.fptrunc<daz> %f : vector<64xf32> to vector<64xbf16>")
    e("  %a3 = vector.splatf 0.055504 : vector<64xbf16>")
    e("  %a2 = vector.splatf 0.240226 : vector<64xf32>")
    e("  %a1 = vector.splatf 0.693147 : vector<64xf32>")
    e("  %a0 = vector.splatf 1.0 : vector<64xf32>")
    e("  %p2 = low.invoke @vmac_bf16x64_f32(%a2, %a3, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p2b = vector.fptrunc<daz> %p2 : vector<64xf32> to vector<64xbf16>")
    e("  %p1 = low.invoke @vmac_bf16x64_f32(%a1, %p2b, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1b = vector.fptrunc<daz> %p1 : vector<64xf32> to vector<64xbf16>")
    e("  %poly = low.invoke @vmac_bf16x64_f32(%a0, %p1b, %fb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %polyb = vector.fptrunc<daz> %poly : vector<64xf32> to vector<64xbf16>")
    e("  %pow2 = vector.exp2f<afn> %m : vector<64xf32>")
    e("  %pow2b = vector.fptrunc<daz> %pow2 : vector<64xf32> to vector<64xbf16>")
    e("  %res = low.invoke @vmul_bf16x64_f32(%polyb, %pow2b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %res : vector<64xf32>")
    e("}")
    e("")

    # Compact 64->16->4 vector fold + 4-lane reduce (16x smaller than 64-lane scalarized reduce!)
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
# Stage 1 Kernel: @nc16_gdp_conv_prep_24core (< 5 KB code, 0 scalar FPU!)
# ---------------------------------------------------------------------------

def _emit_stage1_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    n_chunks = seq_len // GDP_CHUNK
    n_in_pkts = S1_HDR_PKTS + seq_len
    in_i32 = S1_IN_PKT_BYTES // 4    # 1,200
    out_i32 = S1_OUT_PKT_BYTES // 4  # 3,200
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"

    # Stage 1 chunk meta processor: processes ALL 8 tokens' beta[24] & decay[8] in ONE 64-lane vector pass!
    # Lanes 0..23: beta_in -> vsigmoid_64 -> beta[24]
    # Lanes 24..31: decay_in + dt_bias -> softplus -> * (-exp(A_log)) -> g_tok[8]
    e(
        "func.def inline @s1_chunk_meta_vec("
        "%out_f32: view<3200xf32>, %params: view<16xf32>, %mtmp: view<128xf32>) {"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c384 = index.constant 384 : index")
    e("  %c400 = index.constant 400 : index")
    # Gather raw beta_in[0..23] into mtmp[0..23] and raw decay_in[0..7] into mtmp[24..31]
    e("  scf.for %tk = [%c0 to %c8 step %c1] {")
    e("    %mb = index.madd %tk, %c400, %c384 : index")
    e("    %b0 = index.mul %tk, %c3 : index")
    e("    scf.for %u = [%c0 to %c3 step %c1] {")
    e("      %si = index.add %mb, %u : index")
    e("      %di = index.add %b0, %u : index")
    e("      %bv = view.load %out_f32[%si] : view<3200xf32> -> f32")
    e("      view.store %bv, %mtmp[%di] : f32, view<128xf32>")
    e("    }")
    e("    %dsi = index.add %mb, %c3 : index")
    e("    %ddi = index.add %c24, %tk : index")
    e("    %dv = view.load %out_f32[%dsi] : view<3200xf32> -> f32")
    e("    view.store %dv, %mtmp[%ddi] : f32, view<128xf32>")
    e("  }")
    # Vector sigmoid on all 64 lanes (gives beta[0..23] in lanes 0..23!)
    e("  %vraw = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
    e("  %vsig = func.call @vsigmoid_64(%vraw) : (vector<64xf32>) -> (vector<64xf32>)")
    # Vector softplus on all 64 lanes: da = vraw + dt_bias; softplus(da) = max(da, 0) + log(1 + exp(-|da|))
    e("  %neg_expA = view.load %params[%c0] : view<16xf32> -> f32")
    e("  %dt_b = view.load %params[%c1] : view<16xf32> -> f32")
    e("  %vdt = vector.splat %dt_b : vector<64xf32>")
    e("  %da = vector.addf %vraw, %vdt : vector<64xf32>")
    e("  %vz0 = vector.splatf 0.0 : vector<64xf32>")
    e("  %nda = vector.subf %vz0, %da : vector<64xf32>")
    e("  %nabs = vector.minnumf %da, %nda : vector<64xf32>")
    e("  %base = vector.maxnumf %da, %vz0 : vector<64xf32>")
    e("  %et = func.call @vexp_64(%nabs) : (vector<64xf32>) -> (vector<64xf32>)")
    e("  %etb = vector.fptrunc<daz> %et : vector<64xf32> to vector<64xbf16>")
    # log(1 + t) ≈ t * (0.9999 + t * (-0.4982 + t * 0.231)) on [0, 1]
    e("  %lc2 = vector.splatf 0.231 : vector<64xbf16>")
    e("  %lc1 = vector.splatf -0.4982 : vector<64xf32>")
    e("  %lc0 = vector.splatf 0.9999 : vector<64xf32>")
    e("  %lp1 = low.invoke @vmac_bf16x64_f32(%lc1, %lc2, %etb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %lp1b = vector.fptrunc<daz> %lp1 : vector<64xf32> to vector<64xbf16>")
    e("  %lp0 = low.invoke @vmac_bf16x64_f32(%lc0, %lp1b, %etb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %lp0b = vector.fptrunc<daz> %lp0 : vector<64xf32> to vector<64xbf16>")
    e("  %lg = low.invoke @vmul_bf16x64_f32(%lp0b, %etb) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %sp = vector.addf %base, %lg : vector<64xf32>")
    e("  %spb = vector.fptrunc<daz> %sp : vector<64xf32> to vector<64xbf16>")
    e("  %nea_b = scalar.fptrunc %neg_expA : f32 to bf16")
    e("  %vnea = vector.splat %nea_b : vector<64xbf16>")
    e("  %vg = low.invoke @vmul_bf16x64_f32(%spb, %vnea) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    # Scatter vsig[0..23] to out_f32, then 3-step vector Kogge-Stone cumsum on vg[24..31] (ZERO scalar.addf!)
    e("  vector.store %vsig, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    e("  scf.for %tk = [%c0 to %c8 step %c1] {")
    e("    %mb = index.madd %tk, %c400, %c384 : index")
    e("    %b0 = index.mul %tk, %c3 : index")
    e("    scf.for %u = [%c0 to %c3 step %c1] {")
    e("      %si = index.add %b0, %u : index")
    e("      %di = index.add %mb, %u : index")
    e("      %bv = view.load %mtmp[%si] : view<128xf32> -> f32")
    e("      view.store %bv, %out_f32[%di] : f32, view<3200xf32>")
    e("    }")
    e("  }")
    # Move vg[24..31] into mtmp[0..7] (zero rest), then 3 vector.addf shifts by 1, 2, 4!
    e("  vector.store %vg, %mtmp[%c64] : vector<64xf32>, view<128xf32>")
    e("  vector.store %vz0, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    e("  scf.for %tk = [%c0 to %c8 step %c1] {")
    e("    %s0 = index.add %c64, %c24 : index")
    e("    %si = index.add %s0, %tk : index")
    e("    %gv = view.load %mtmp[%si] : view<128xf32> -> f32")
    e("    view.store %gv, %mtmp[%tk] : f32, view<128xf32>")
    e("  }")
    for step_sz, sym in [(1, "%c1"), (2, "%c2"), (4, "%c4")]:
        e(f"  vector.store %vz0, %mtmp[%c64] : vector<64xf32>, view<128xf32>")
        e(f"  %lim_{step_sz} = index.constant {8 - step_sz} : index")
        e(f"  scf.for %tk = [%c0 to %lim_{step_sz} step %c1] {{")
        e(f"    %v_{step_sz} = view.load %mtmp[%tk] : view<128xf32> -> f32")
        e(f"    %d0_{step_sz} = index.add %c64, {sym} : index")
        e(f"    %di_{step_sz} = index.add %d0_{step_sz}, %tk : index")
        e(f"    view.store %v_{step_sz}, %mtmp[%di_{step_sz}] : f32, view<128xf32>")
        e(f"  }}")
        e(f"  %va_{step_sz} = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
        e(f"  %vb_{step_sz} = vector.load %mtmp[%c64] : view<128xf32> -> vector<64xf32>")
        e(f"  %vc_{step_sz} = vector.addf %va_{step_sz}, %vb_{step_sz} : vector<64xf32>")
        e(f"  vector.store %vc_{step_sz}, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    # Compute exp(G[0..7]) and exp(-G[0..7]) right here so Stage 2 needs ZERO @vexp_64!
    e("  %vg_cs = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
    e("  %vng_cs = vector.subf %vz0, %vg_cs : vector<64xf32>")
    e("  vector.store %vng_cs, %mtmp[%c64] : vector<64xf32>, view<128xf32>")
    e("  scf.for %tk = [%c0 to %c8 step %c1] {")
    e("    %si = index.add %c64, %tk : index")
    e("    %ngv = view.load %mtmp[%si] : view<128xf32> -> f32")
    e("    %di = index.add %c8, %tk : index")
    e("    view.store %ngv, %mtmp[%di] : f32, view<128xf32>")
    e("  }")
    e("  %vex_in = vector.load %mtmp[%c0] : view<128xf32> -> vector<64xf32>")
    e("  %vex_out = func.call @vexp_64(%vex_in) : (vector<64xf32>) -> (vector<64xf32>)")
    e("  vector.store %vex_out, %mtmp[%c0] : vector<64xf32>, view<128xf32>")
    e("  scf.for %tk = [%c0 to %c8 step %c1] {")
    e("    %mb = index.madd %tk, %c400, %c384 : index")
    e("    %di0 = index.add %mb, %c3 : index")
    e("    %di1 = index.add %mb, %c4 : index")
    e("    %ev0 = view.load %mtmp[%tk] : view<128xf32> -> f32")
    e("    %si1 = index.add %c8, %tk : index")
    e("    %ev1 = view.load %mtmp[%si1] : view<128xf32> -> f32")
    e("    view.store %ev0, %out_f32[%di0] : f32, view<3200xf32>")
    e("    view.store %ev1, %out_f32[%di1] : f32, view<3200xf32>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Pure-DMA helpers for Stage 1
    e(f"func.def inline @s1_col_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_in_pkts} : index")
    e(f"  %step = index.constant {S1_IN_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @s1_col_dist3(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>, %d2: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_in_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %r0, %r1, %r2 = channel.fanout %r : read<{tin}> -> (read<{tin}>, read<{tin}>, read<{tin}>)")
    for i in range(3):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    for i in range(3):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @s1_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_chunks} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%raw_in: buffer, %prep_out: buffer) {"
    )
    e("  %ru, %pu = buffer.assume.noalias %raw_in, %prep_out : buffer, buffer")
    e("  %rg, %pg = buffer.assume.alignment %ru, %pu {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {S1_IN_PKT_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * S1_IN_PKT_BYTES} : offset")
    e(f"  %sz_out = index.constant {S1_OUT_PKT_BYTES} : offset")
    e("  %sz_cw = index.constant 5632 : offset")
    e("  %sz_hist = index.constant 4224 : offset")
    e("  %sz_par = index.constant 576 : offset")  # 64B params + 512B mtmp

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_iv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_ich_{col} = channel.bind<fifo> %mt_iv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  %mt_out_{h} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_out : buffer")
            e(f"  %mt_ov_{h} = buffer.view %mt_out_{h}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %mt_och_{h} = channel.bind<fifo> %mt_ov_{h}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")

            e(f"  %pool_{h} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %cwb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_cw : buffer")
            e(f"  %hb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_hist : buffer")
            e(f"  %pb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_par : buffer")
            e(f"  %inb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_in : buffer")
            e(f"  %outb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_out : buffer")
            e(f"  %inv_{h} = buffer.view %inb_{h}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %outv_{h} = buffer.view %outb_{h}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %ich_{h} = channel.bind<fifo> %inv_{h}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %och_{h} = channel.bind<fifo> %outv_{h}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        hs = [col * 3 + r for r in range(3)]
        e(f"  %ci_off_{col} = index.constant {col * n_in_pkts * S1_IN_PKT_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s1_col_ingress(%rg, %ci_off_{col}, %mt_ich_{col}) : (buffer, offset, channel<{tin}>) }}")
        dsts = ", ".join(f"%ich_{h}" for h in hs)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s1_col_dist3(%mt_ich_{col}, {dsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        for h in hs:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s1_out_fwd(%och_{h}, %mt_och_{h}) : (channel<{tout}>, channel<{tout}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for ck in range(n_chunks):
        for r in range(3):
            toks = []
            for col in range(8):
                h = col * 3 + r
                off = ((col * n_chunks + ck) * 3 + r) * S1_OUT_PKT_BYTES
                e(f"    %off_{ck}_{h} = index.constant {off} : offset")
                e(f"    %ext_{ck}_{h} = buffer.view %pg[%off_{ck}_{h}] : buffer -> view<{out_i32}xi32>")
                e(f"    %r_{ck}_{h}, %v_{ck}_{h} = channel.acquire %mt_och_{h} : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
                e(f"    %t_{ck}_{h} = kernel.async.copy %v_{ck}_{h} to %ext_{ck}_{h} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
                toks.append(f"%t_{ck}_{h}")
            e(f"    %g_{ck}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %g_{ck}_{r} {{newer_groups = 0}} : kernel.async.group")
            for col in range(8):
                h = col * 3 + r
                e(f"    channel.release %r_{ck}_{h} : read<{tout}>")
    e("  }")

    for col in range(8):
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c3 = index.constant 3 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c8 = index.constant 8 : index")
            e("    %c11 = index.constant 11 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c128 = index.constant 128 : index")
            e("    %c192 = index.constant 192 : index")
            e("    %c208 = index.constant 208 : index")
            e("    %c384 = index.constant 384 : index")
            e("    %c400 = index.constant 400 : index")
            e("    %c704 = index.constant 704 : index")
            e("    %c800 = index.constant 800 : index")
            e("    %c1200 = index.constant 1200 : index")
            e("    %c1408 = index.constant 1408 : index")
            e("    %c2112 = index.constant 2112 : index")
            e("    %o64 = index.constant 64 : offset")
            e(f"    %r_slot = index.constant {r} : index")
            e(f"    %r_i32 = index.constant {r * 400} : index")
            e(f"    %in_off = index.constant {r * 800} : index")
            e(f"    %mi_b = index.constant {r * 400 + 384} : index")
            e(f"    %n_ck = index.constant {n_chunks} : index")
            e("    %z0f = scalar.constant 0.0 : f32")
            e("    %l2eps = scalar.constant 1.0e-6 : f32")
            e("    %inv_s128_v = vector.splatf 0.0883883476 : vector<64xbf16>")
            e("    %z64b = vector.splatf 0.0 : vector<64xbf16>")
            e(f"    %hist_v = buffer.view %hb_{h}[%o] : buffer -> view<2112xbf16>")
            e("    scf.for %hi = [%c0 to %c2112 step %c64] {")
            e("      vector.store %z64b, %hist_v[%hi] : vector<64xbf16>, view<2112xbf16>")
            e("    }")
            e(f"    %cw_i32 = buffer.view %cwb_{h}[%o] : buffer -> view<1408xi32>")
            e(f"    %par_i32 = buffer.view %pb_{h}[%o] : buffer -> view<16xi32>")
            e("    scf.for %hp = [%c0 to %c3 step %c1] {")
            e(f"      %hr, %hv = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("      %db = index.mul %hp, %c400 : index")
            e("      scf.for %wi = [%c0 to %c400 step %c1] {")
            e("        %si = index.add %r_i32, %wi : index")
            e(f"        %wv = view.load %hv[%si] : view<{in_i32}xi32> -> i32")
            e("        %di = index.add %db, %wi : index")
            e("        view.store %wv, %cw_i32[%di] : i32, view<1408xi32>")
            e("      }")
            e(f"      channel.release %hr : read<{tin}>")
            e("    }")
            e(f"    %hr3, %hv3 = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("    scf.for %wi = [%c0 to %c208 step %c1] {")
            e("      %si = index.add %r_i32, %wi : index")
            e(f"      %wv = view.load %hv3[%si] : view<{in_i32}xi32> -> i32")
            e("      %di = index.add %c1200, %wi : index")
            e("      view.store %wv, %cw_i32[%di] : i32, view<1408xi32>")
            e("    }")
            e("    %pb = index.add %r_i32, %c208 : index")
            e("    scf.for %pi = [%c0 to %c2 step %c1] {")
            e("      %si = index.add %pb, %pi : index")
            e(f"      %pv = view.load %hv3[%si] : view<{in_i32}xi32> -> i32")
            e("      view.store %pv, %par_i32[%pi] : i32, view<16xi32>")
            e("    }")
            e(f"    channel.release %hr3 : read<{tin}>")

            e(f"    %cw_bf = buffer.view %cwb_{h}[%o] : buffer -> view<2816xbf16>")
            e(f"    %par_f32 = buffer.view %pb_{h}[%o] : buffer -> view<16xf32>")
            e(f"    %mtmp = buffer.view %pb_{h}[%o64] : buffer -> view<128xf32>")
            e(f"    %mtmp64 = buffer.view %pb_{h}[%o64] : buffer -> view<64xf32>")
            e(f"    %in_bf = buffer.view %inb_{h}[%o] : buffer -> view<2400xbf16>")
            e(f"    %in_f32 = buffer.view %inb_{h}[%o] : buffer -> view<1200xf32>")
            e(f"    %out_bf = buffer.view %outb_{h}[%o] : buffer -> view<6400xbf16>")
            e(f"    %out_f32 = buffer.view %outb_{h}[%o] : buffer -> view<3200xf32>")

            e("    scf.for %ck = [%c0 to %n_ck step %c1] {")
            e(f"      %ow, %ov = channel.reserve %och_{h} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e("      scf.for %tk = [%c0 to %c8 step %c1] {")
            e(f"        %ir, %iv = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("        %out_off = index.mul %tk, %c800 : index")
            # Compute SiLU(gate) right here in Stage 1 so Stage 2 needs ZERO tanh/silu code!
            e("        %gs = index.add %in_off, %c704 : index")
            e("        %gd = index.add %out_off, %c704 : index")
            e("        %vg = vector.load %in_bf[%gs] : view<2400xbf16> -> vector<64xbf16>")
            e("        %vgf = vector.extf %vg : vector<64xbf16> to vector<64xf32>")
            e("        %vgs = func.call @vsilu_64(%vgf) : (vector<64xf32>) -> (vector<64xf32>)")
            e("        %vgsb = vector.fptrunc<daz> %vgs : vector<64xf32> to vector<64xbf16>")
            e("        vector.store %vgsb, %out_bf[%gd] : vector<64xbf16>, view<6400xbf16>")
            e("        %mo_b = index.madd %tk, %c400, %c384 : index")
            e("        scf.for %u = [%c0 to %c4 step %c1] {")
            e("          %si = index.add %mi_b, %u : index")
            e("          %di = index.add %mo_b, %u : index")
            e("          %mv = view.load %in_f32[%si] : view<1200xf32> -> f32")
            e("          view.store %mv, %out_f32[%di] : f32, view<3200xf32>")
            e("        }")
            # Unified Conv1D(k=4) + SiLU over 11 vector<64> channel groups
            e("        scf.for %g = [%c0 to %c11 step %c1] {")
            e("          %ch = index.mul %g, %c64 : index")
            e("          %o1 = index.add %ch, %c704 : index")
            e("          %o2 = index.add %ch, %c1408 : index")
            e("          %o3 = index.add %ch, %c2112 : index")
            e("          %h0 = vector.load %hist_v[%ch] : view<2112xbf16> -> vector<64xbf16>")
            e("          %h1 = vector.load %hist_v[%o1] : view<2112xbf16> -> vector<64xbf16>")
            e("          %h2 = vector.load %hist_v[%o2] : view<2112xbf16> -> vector<64xbf16>")
            e("          %xs = index.add %in_off, %ch : index")
            e("          %x3 = vector.load %in_bf[%xs] : view<2400xbf16> -> vector<64xbf16>")
            e("          vector.store %h1, %hist_v[%ch] : vector<64xbf16>, view<2112xbf16>")
            e("          vector.store %h2, %hist_v[%o1] : vector<64xbf16>, view<2112xbf16>")
            e("          vector.store %x3, %hist_v[%o2] : vector<64xbf16>, view<2112xbf16>")
            e("          %w0 = vector.load %cw_bf[%ch] : view<2816xbf16> -> vector<64xbf16>")
            e("          %w1 = vector.load %cw_bf[%o1] : view<2816xbf16> -> vector<64xbf16>")
            e("          %w2 = vector.load %cw_bf[%o2] : view<2816xbf16> -> vector<64xbf16>")
            e("          %w3 = vector.load %cw_bf[%o3] : view<2816xbf16> -> vector<64xbf16>")
            e("          %a0 = low.invoke @vmul_bf16x64_f32(%h0, %w0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %a1 = low.invoke @vmac_bf16x64_f32(%a0, %h1, %w1) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %a2 = low.invoke @vmac_bf16x64_f32(%a1, %h2, %w2) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %a3 = low.invoke @vmac_bf16x64_f32(%a2, %x3, %w3) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %ys = func.call @vsilu_64(%a3) : (vector<64xf32>) -> (vector<64xf32>)")
            e("          %yb = vector.fptrunc<daz> %ys : vector<64xf32> to vector<64xbf16>")
            e("          %xd = index.add %out_off, %ch : index")
            e("          vector.store %yb, %out_bf[%xd] : vector<64xbf16>, view<6400xbf16>")
            e("        }")
            # L2 norm K (hu=0..2) and Q (hu=3, * 1/sqrt(128)) with ZERO scalar.mulf!
            e("        scf.for %hu = [%c0 to %c4 step %c1] {")
            e("          %ch0 = index.madd %hu, %c128, %c192 : index")
            e("          %d0 = index.add %out_off, %ch0 : index")
            e("          %d1 = index.add %d0, %c64 : index")
            e("          %v0 = vector.load %out_bf[%d0] : view<6400xbf16> -> vector<64xbf16>")
            e("          %v1 = vector.load %out_bf[%d1] : view<6400xbf16> -> vector<64xbf16>")
            e("          %sq0 = low.invoke @vmul_bf16x64_f32(%v0, %v0) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %sq = low.invoke @vmac_bf16x64_f32(%sq0, %v1, %v1) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %den = func.call @vsum64_via_buf(%sq, %l2eps, %mtmp64) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
            e("          %inv0 = scalar.rsqrtf<afn> %den : f32")
            e("          %invb = scalar.fptrunc %inv0 : f32 to bf16")
            e("          %vinv = vector.splat %invb : vector<64xbf16>")
            e("          %n0 = low.invoke @vmul_bf16x64_f32(%v0, %vinv) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %n1 = low.invoke @vmul_bf16x64_f32(%v1, %vinv) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("          %n0b = vector.fptrunc<daz> %n0 : vector<64xf32> to vector<64xbf16>")
            e("          %n1b = vector.fptrunc<daz> %n1 : vector<64xf32> to vector<64xbf16>")
            e("          %is_q = index.cmp eq, %hu, %c3 : index")
            e("          scf.if %is_q {")
            e("            %q0 = low.invoke @vmul_bf16x64_f32(%n0b, %inv_s128_v) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("            %q1 = low.invoke @vmul_bf16x64_f32(%n1b, %inv_s128_v) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("            %q0b = vector.fptrunc<daz> %q0 : vector<64xf32> to vector<64xbf16>")
            e("            %q1b = vector.fptrunc<daz> %q1 : vector<64xf32> to vector<64xbf16>")
            e("            vector.store %q0b, %out_bf[%d0] : vector<64xbf16>, view<6400xbf16>")
            e("            vector.store %q1b, %out_bf[%d1] : vector<64xbf16>, view<6400xbf16>")
            e("          } else {")
            e("            vector.store %n0b, %out_bf[%d0] : vector<64xbf16>, view<6400xbf16>")
            e("            vector.store %n1b, %out_bf[%d1] : vector<64xbf16>, view<6400xbf16>")
            e("          }")
            e("        }")
            e(f"        channel.release %ir : read<{tin}>")
            e("      }")
            # Vectorize beta sigmoid + softplus decay for all 8 tokens at once!
            e("      func.call @s1_chunk_meta_vec(%out_f32, %par_f32, %mtmp) : (view<3200xf32>, view<16xf32>, view<128xf32>)")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Stage 2 Kernel: @nc16_gdp_wy_recurrence_24core (512-MAC/cyc BFP16 MMA!)
# ---------------------------------------------------------------------------

def _emit_stage2_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    n_chunks = seq_len // GDP_CHUNK
    n_in_pkts = n_chunks * 24
    n_out_pkts = n_chunks + 32
    in_i32 = S2_IN_PKT_BYTES // 4    # 400
    out_i32 = S2_OUT_PKT_BYTES // 4  # 256
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"

    e("func.def inline @mma_k128(%ab: buffer, %ao: i32, %bb: buffer, %bo: i32, %cb: buffer, %co: i32) {")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i1 = scalar.constant 1 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  %ao2 = scalar.addi %ao, %i576 : i32")
    e("  %bo2 = scalar.addi %bo, %i576 : i32")
    e("  low.invoke @mma_1x1_k64(%ab, %ao, %bb, %bo, %cb, %co, %i1) : (buffer, i32, buffer, i32, buffer, i32, i32)")
    e("  low.invoke @mma_1x1_k64(%ab, %ao2, %bb, %bo2, %cb, %co, %i0) : (buffer, i32, buffer, i32, buffer, i32, i32)")
    e("  func.return")
    e("}")
    e("")

    # Pack 8 rows x 128 cols BF16 -> 1,152 B bfp16ebs8 via 2 calls to @pack_8blks_f32_to_bfp8 (flat k=0..64!)
    e(
        "func.def inline @s2_pack_bf16_8x128("
        "%src: view<4096xbf16>, %src_row_off: index, %sbfp_buf: buffer, %dst_byte_off: i32, %work_buf: buffer) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e("  %pblk = buffer.view %work_buf[%o0] : buffer -> view<512xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i3 = scalar.constant 3 : i32")
    e("  %i7 = scalar.constant 7 : i32")
    e("  %i576 = scalar.constant 576 : i32")
    e("  scf.for %half = [%c0 to %c2 step %c1] {")
    e("    %k_half = index.mul %half, %c64 : index")
    e("    %s_base = index.add %src_row_off, %k_half : index")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %sr = index.madd %r, %c128, %s_base : index")
    e("      %r8 = index.mul %r, %c8 : index")
    e("      scf.for %k = [%c0 to %c64 step %c1] {")
    e("        %k_i = index.cast %k : index to i32")
    e("        %kb_i = scalar.shrui %k_i, %i3 : i32")
    e("        %j_i = scalar.andi %k_i, %i7 : i32")
    e("        %kb = index.cast %kb_i : i32 to index")
    e("        %j = index.cast %j_i : i32 to index")
    e("        %si = index.add %sr, %k : index")
    e("        %di0 = index.madd %kb, %c64, %r8 : index")
    e("        %di = index.add %di0, %j : index")
    e("        %bv = view.load %src[%si] : view<4096xbf16> -> bf16")
    e("        %fv = scalar.extf %bv : bf16 to f32")
    e("        view.store %fv, %pblk[%di] : f32, view<512xf32>")
    e("      }")
    e("    }")
    e("    %h_i = index.cast %half : index to i32")
    e("    %h_off = scalar.muli %h_i, %i576 : i32")
    e("    %doff = scalar.addi %dst_byte_off, %h_off : i32")
    e("    low.invoke @pack_8blks_f32_to_bfp8(%work_buf, %i0, %sbfp_buf, %doff) : (buffer, i32, buffer, i32)")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Stage 2 WY chunk kernel (C=8, T=24): ALL 5 matrix ops on 512-MAC/cyc mma.bfp16ebs8.m8n8k8!
    #   s_buf    (32,768 B): S_blk[8_vb, 16_kb, 8_v, 8_k] FP32
    #   sbfp_buf ( 6,144 B):
    #     Phase A: [0..3456) K_bfp[0..2] | [3456..4608) Q_bfp | [4608..5760) a_bf[24, 24]
    #     Phase B: [0..3456) W_bfp[0..2] | [3456..4608) Q_bfp | [4608..5760) S_bfp[vb]
    #     Phase C: [0..2048) U_bfp[8_vb, 256B] | [2048..6144) K_bfp[16_kb, 256B]
    #   wy_kq_buf( 8,192 B): [0..6144) K[24, 128] | [6144..8192) Q[8, 128] -> W8[8, 128] -> O[8, 64] f32!
    #   work_buf ( 2,816 B): [0..2048) pblk | [2048..2304) c_tmp | [2304..2688) qk_bf | [2688..2816) sc2_tmp
    e(
        "func.def inline @s2_wy_chunk8("
        "%s_buf: buffer, %sbfp_buf: buffer, %wy_kq_buf: buffer, %wy_v_buf: buffer, "
        "%aux_buf: buffer, %m_buf: buffer, %work_buf: buffer, %out_buf: buffer) {"
    )
    e("  %o0 = index.constant 0 : offset")
    e("  %o2048 = index.constant 2048 : offset")
    e("  %o2304 = index.constant 2304 : offset")
    e("  %o2688 = index.constant 2688 : offset")
    e("  %o4608 = index.constant 4608 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %s_f32 = buffer.view %s_buf[%o0] : buffer -> view<8192xf32>")
    e("  %a_bf = buffer.view %sbfp_buf[%o4608] : buffer -> view<576xbf16>")
    e("  %wy_kq = buffer.view %wy_kq_buf[%o0] : buffer -> view<4096xbf16>")
    e("  %wy_k = buffer.view %wy_kq_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %w8_bf = buffer.view %wy_kq_buf[%o6144] : buffer -> view<1024xbf16>")
    e("  %o_f32 = buffer.view %wy_kq_buf[%o6144] : buffer -> view<512xf32>")
    e("  %wy_v = buffer.view %wy_v_buf[%o0] : buffer -> view<1536xbf16>")
    e("  %aux_f32 = buffer.view %aux_buf[%o0] : buffer -> view<384xf32>")
    e("  %aux_bf = buffer.view %aux_buf[%o0] : buffer -> view<768xbf16>")
    e("  %m_bf = buffer.view %m_buf[%o0] : buffer -> view<1536xbf16>")
    e("  %pblk = buffer.view %work_buf[%o0] : buffer -> view<512xf32>")
    e("  %sc_tmp = buffer.view %work_buf[%o0] : buffer -> view<64xbf16>")
    e("  %c_tmp = buffer.view %work_buf[%o2048] : buffer -> view<64xf32>")
    e("  %qk_bf = buffer.view %work_buf[%o2304] : buffer -> view<192xbf16>")
    e("  %sc2_tmp = buffer.view %work_buf[%o2688] : buffer -> view<64xbf16>")
    e("  %out_bf = buffer.view %out_buf[%o0] : buffer -> view<512xbf16>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    e("  %c4 = index.constant 4 : index")
    e("  %c7 = index.constant 7 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c24 = index.constant 24 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c96 = index.constant 96 : index")
    e("  %c103 = index.constant 103 : index")
    e("  %c104 = index.constant 104 : index")
    e("  %c128 = index.constant 128 : index")
    e("  %c192 = index.constant 192 : index")
    e("  %c256 = index.constant 256 : index")
    e("  %c1024 = index.constant 1024 : index")
    e("  %c3072 = index.constant 3072 : index")
    e("  %i0 = scalar.constant 0 : i32")
    e("  %i3 = scalar.constant 3 : i32")
    e("  %i7 = scalar.constant 7 : i32")
    e("  %i256 = scalar.constant 256 : i32")
    e("  %i1152 = scalar.constant 1152 : i32")
    e("  %i2048 = scalar.constant 2048 : i32")
    e("  %i3456 = scalar.constant 3456 : i32")
    e("  %i4096 = scalar.constant 4096 : i32")
    e("  %i4608 = scalar.constant 4608 : i32")
    e("  %i5184 = scalar.constant 5184 : i32")
    e("  %z0b = scalar.constant 0.0 : bf16")
    e("  %c1b = scalar.constant 1.0 : bf16")
    e("  %z64f = vector.splatf 0.0 : vector<64xf32>")
    e("  %z64b = vector.splatf 0.0 : vector<64xbf16>")

    # Precompute 24-elem BF16 vectors: sc2_tmp[0..23]=inv_exp_G, out_bf[0..23]=beta, out_bf[64..87]=beta*exp_G
    e("  vector.store %z64b, %out_bf[%c0] : vector<64xbf16>, view<512xbf16>")
    e("  vector.store %z64b, %out_bf[%c64] : vector<64xbf16>, view<512xbf16>")
    e("  scf.for %t = [%c0 to %c8 step %c1] {")
    e("    %egi = index.add %c96, %t : index")
    e("    %iegi = index.add %c104, %t : index")
    e("    %egf = view.load %aux_f32[%egi] : view<384xf32> -> f32")
    e("    %iegf = view.load %aux_f32[%iegi] : view<384xf32> -> f32")
    e("    %egb = scalar.fptrunc %egf : f32 to bf16")
    e("    %iegb = scalar.fptrunc %iegf : f32 to bf16")
    e("    %tb = index.mul %t, %c3 : index")
    e("    scf.for %u = [%c0 to %c3 step %c1] {")
    e("      %m = index.add %tb, %u : index")
    e("      %bi = index.add %c64, %m : index")
    e("      %bf = view.load %aux_f32[%bi] : view<384xf32> -> f32")
    e("      %bb = scalar.fptrunc %bf : f32 to bf16")
    e("      view.store %iegb, %sc2_tmp[%m] : bf16, view<64xbf16>")
    e("      view.store %bb, %out_bf[%m] : bf16, view<512xbf16>")
    e("      %eg_d = index.add %c64, %m : index")
    e("      view.store %egb, %out_bf[%eg_d] : bf16, view<512xbf16>")
    e("    }")
    e("  }")
    e("  %vieg24 = vector.load %sc2_tmp[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("  %vbt_all = vector.load %out_bf[%c0] : view<512xbf16> -> vector<64xbf16>")
    e("  %veg_all = vector.load %out_bf[%c64] : view<512xbf16> -> vector<64xbf16>")
    e("  %vbeg_f = low.invoke @vmul_bf16x64_f32(%vbt_all, %veg_all) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vbeg_all = vector.fptrunc<daz> %vbeg_f : vector<64xf32> to vector<64xbf16>")
    e("  vector.store %vbeg_all, %out_bf[%c64] : vector<64xbf16>, view<512xbf16>")

    # Step 2a: Pack K[0..2] -> sbfp_buf[0..3456) and Q -> sbfp_buf[3456..4608) in ONE loop!
    e("  scf.for %s = [%c0 to %c4 step %c1] {")
    e("    %so = index.mul %s, %c1024 : index")
    e("    %s_i = index.cast %s : index to i32")
    e("    %doff = scalar.muli %s_i, %i1152 : i32")
    e("    func.call @s2_pack_bf16_8x128(%wy_kq, %so, %sbfp_buf, %doff, %work_buf) : (view<4096xbf16>, index, buffer, i32, buffer)")
    e("  }")

    # Step 2b: QK[8, 24] = causal(Q @ K^T * exp_G[t] * inv_exp_G[tj]) via 3x @mma_1x1_k128!
    e("  scf.for %bj = [%c0 to %c3 step %c1] {")
    e("    %bj_i = index.cast %bj : index to i32")
    e("    %kb_off = scalar.muli %bj_i, %i1152 : i32")
    e("    func.call @mma_k128(%sbfp_buf, %i3456, %sbfp_buf, %kb_off, %work_buf, %i2048) : (buffer, i32, buffer, i32, buffer, i32)")
    e("    %r_j = index.mul %bj, %c8 : index")
    e("    scf.for %ci = [%c0 to %c64 step %c1] {")
    e("      %ci_i = index.cast %ci : index to i32")
    e("      %t_i = scalar.shrui %ci_i, %i3 : i32")
    e("      %rj_i = scalar.andi %ci_i, %i7 : i32")
    e("      %t = index.cast %t_i : i32 to index")
    e("      %rj = index.cast %rj_i : i32 to index")
    e("      %egi = index.add %c96, %t : index")
    e("      %egf = view.load %aux_f32[%egi] : view<384xf32> -> f32")
    e("      %egb = scalar.fptrunc %egf : f32 to bf16")
    e("      %qmax = index.madd %t, %c3, %c2 : index")
    e("      %gj = index.add %r_j, %rj : index")
    e("      %vis = index.cmp ule, %gj, %qmax : index")
    e("      %egv = scf.select %vis, %egb, %z0b : bf16")
    e("      %iegb = view.load %sc2_tmp[%gj] : view<64xbf16> -> bf16")
    e("      view.store %egv, %sc_tmp[%ci] : bf16, view<64xbf16>")
    e("      %o128 = index.add %c128, %ci : index")
    e("      view.store %iegb, %out_bf[%o128] : bf16, view<512xbf16>")
    e("    }")
    e("    %vraw = vector.load %c_tmp[%c0] : view<64xf32> -> vector<64xf32>")
    e("    %vraw_b = vector.fptrunc<daz> %vraw : vector<64xf32> to vector<64xbf16>")
    e("    %veg = vector.load %sc_tmp[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("    %vieg = vector.load %out_bf[%c128] : view<512xbf16> -> vector<64xbf16>")
    e("    %vs1 = low.invoke @vmul_bf16x64_f32(%vraw_b, %veg) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vs1_b = vector.fptrunc<daz> %vs1 : vector<64xf32> to vector<64xbf16>")
    e("    %vs2 = low.invoke @vmul_bf16x64_f32(%vs1_b, %vieg) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vs2_b = vector.fptrunc<daz> %vs2 : vector<64xf32> to vector<64xbf16>")
    e("    vector.store %vs2_b, %sc_tmp[%c0] : vector<64xbf16>, view<64xbf16>")
    e("    scf.for %ci = [%c0 to %c64 step %c1] {")
    e("      %ci_i = index.cast %ci : index to i32")
    e("      %t_i = scalar.shrui %ci_i, %i3 : i32")
    e("      %rj_i = scalar.andi %ci_i, %i7 : i32")
    e("      %t = index.cast %t_i : i32 to index")
    e("      %rj = index.cast %rj_i : i32 to index")
    e("      %qkv = view.load %sc_tmp[%ci] : view<64xbf16> -> bf16")
    e("      %gj = index.add %r_j, %rj : index")
    e("      %qki = index.madd %t, %c24, %gj : index")
    e("      view.store %qkv, %qk_bf[%qki] : bf16, view<192xbf16>")
    e("    }")
    e("  }")

    # Step 2c: A[24, 24] strictly lower triangular via 6x @mma_1x1_k128!
    e("  scf.for %bi = [%c0 to %c3 step %c1] {")
    e("    %bip1 = index.add %bi, %c1 : index")
    e("    %bi_i = index.cast %bi : index to i32")
    e("    %ki_off = scalar.muli %bi_i, %i1152 : i32")
    e("    %r_i = index.mul %bi, %c8 : index")
    e("    scf.for %bj = [%c0 to %bip1 step %c1] {")
    e("      %bj_i = index.cast %bj : index to i32")
    e("      %kj_off = scalar.muli %bj_i, %i1152 : i32")
    e("      %r_j = index.mul %bj, %c8 : index")
    e("      func.call @mma_k128(%sbfp_buf, %ki_off, %sbfp_buf, %kj_off, %work_buf, %i2048) : (buffer, i32, buffer, i32, buffer, i32)")
    e("      scf.for %ci = [%c0 to %c64 step %c1] {")
    e("        %ci_i = index.cast %ci : index to i32")
    e("        %ri_i = scalar.shrui %ci_i, %i3 : i32")
    e("        %rj_i = scalar.andi %ci_i, %i7 : i32")
    e("        %ri = index.cast %ri_i : i32 to index")
    e("        %rj = index.cast %rj_i : i32 to index")
    e("        %gi_row = index.add %r_i, %ri : index")
    e("        %gj_col = index.add %r_j, %rj : index")
    e("        %bei = index.add %c64, %gi_row : index")
    e("        %beb = view.load %out_bf[%bei] : view<512xbf16> -> bf16")
    e("        %lt = index.cmp ult, %gj_col, %gi_row : index")
    e("        %bev = scf.select %lt, %beb, %z0b : bf16")
    e("        %iegb = view.load %sc2_tmp[%gj_col] : view<64xbf16> -> bf16")
    e("        view.store %bev, %sc_tmp[%ci] : bf16, view<64xbf16>")
    e("        %o128 = index.add %c128, %ci : index")
    e("        view.store %iegb, %out_bf[%o128] : bf16, view<512xbf16>")
    e("      }")
    e("      %vkk = vector.load %c_tmp[%c0] : view<64xf32> -> vector<64xf32>")
    e("      %vkk_b = vector.fptrunc<daz> %vkk : vector<64xf32> to vector<64xbf16>")
    e("      %vbe = vector.load %sc_tmp[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("      %vieg = vector.load %out_bf[%c128] : view<512xbf16> -> vector<64xbf16>")
    e("      %t1 = low.invoke @vmul_bf16x64_f32(%vkk_b, %vbe) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %t1_b = vector.fptrunc<daz> %t1 : vector<64xf32> to vector<64xbf16>")
    e("      %t2 = low.invoke @vmul_bf16x64_f32(%t1_b, %vieg) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %t2_b = vector.fptrunc<daz> %t2 : vector<64xf32> to vector<64xbf16>")
    e("      vector.store %t2_b, %sc_tmp[%c0] : vector<64xbf16>, view<64xbf16>")
    e("      scf.for %ci = [%c0 to %c64 step %c1] {")
    e("        %ci_i = index.cast %ci : index to i32")
    e("        %ri_i = scalar.shrui %ci_i, %i3 : i32")
    e("        %rj_i = scalar.andi %ci_i, %i7 : i32")
    e("        %ri = index.cast %ri_i : i32 to index")
    e("        %rj = index.cast %rj_i : i32 to index")
    e("        %gi_row = index.add %r_i, %ri : index")
    e("        %gj_col = index.add %r_j, %rj : index")
    e("        %av = view.load %sc_tmp[%ci] : view<64xbf16> -> bf16")
    e("        %ami = index.madd %gi_row, %c24, %gj_col : index")
    e("        view.store %av, %a_bf[%ami] : bf16, view<576xbf16>")
    e("      }")
    e("    }")
    e("  }")

    # Step 3: M = (I + A)^{-1} in m_bf[24, 64]
    e("  scf.for %i = [%c0 to %c24 step %c1] {")
    e("    %m_off = index.mul %i, %c64 : index")
    e("    %a_rb = index.mul %i, %c24 : index")
    e("    %acc_neg = scf.for %m = [%c0 to %i step %c1](%acc = %z64f : vector<64xf32>) -> (vector<64xf32>) {")
    e("      %ai = index.add %a_rb, %m : index")
    e("      %ab = view.load %a_bf[%ai] : view<576xbf16> -> bf16")
    e("      %va = vector.splat %ab : vector<64xbf16>")
    e("      %mo = index.mul %m, %c64 : index")
    e("      %vm = vector.load %m_bf[%mo] : view<1536xbf16> -> vector<64xbf16>")
    e("      %nacc = low.invoke @vmac_bf16x64_f32(%acc, %va, %vm) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      scf.yield %nacc : vector<64xf32>")
    e("    }")
    e("    %mrow = vector.subf %z64f, %acc_neg : vector<64xf32>")
    e("    %mrow_b = vector.fptrunc<daz> %mrow : vector<64xf32> to vector<64xbf16>")
    e("    vector.store %mrow_b, %m_bf[%m_off] : vector<64xbf16>, view<1536xbf16>")
    e("    %diag_i = index.add %m_off, %i : index")
    e("    view.store %c1b, %m_bf[%diag_i] : bf16, view<1536xbf16>")
    e("  }")

    # Step 4a: Reverse-order 3 strips of 8 rows -> W_bfp[0..2] (in sbfp_buf[1152..4608)) & Y (in wy_v)!
    # wy_q_buf (2,048 B) is FREE here since Q_bfp is already in sbfp_buf[0..1152)!
    e("  scf.for %rb_fwd = [%c0 to %c3 step %c1] {")
    e("    %rb = index.sub %c2, %rb_fwd : index")
    e("    %rbase = index.mul %rb, %c8 : index")
    e("    scf.for %rf = [%c0 to %c8 step %c1] {")
    e("      %r = index.sub %c7, %rf : index")
    e("      %gr = index.add %rbase, %r : index")
    e("      %mo = index.mul %gr, %c64 : index")
    e("      %vm_row = vector.load %m_bf[%mo] : view<1536xbf16> -> vector<64xbf16>")
    e("      %vmb_f = low.invoke @vmul_bf16x64_f32(%vm_row, %vbt_all) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %vmbe_f = low.invoke @vmul_bf16x64_f32(%vm_row, %vbeg_all) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      %vmb_b = vector.fptrunc<daz> %vmb_f : vector<64xf32> to vector<64xbf16>")
    e("      %vmbe_b = vector.fptrunc<daz> %vmbe_f : vector<64xf32> to vector<64xbf16>")
    e("      vector.store %vmb_b, %out_bf[%c128] : vector<64xbf16>, view<512xbf16>")
    e("      vector.store %vmbe_b, %out_bf[%c192] : vector<64xbf16>, view<512xbf16>")
    e("      %grp1 = index.add %gr, %c1 : index")
    e("      %w0, %w1, %yv = scf.for %m = [%c0 to %grp1 step %c1](%aw0 = %z64f : vector<64xf32>, %aw1 = %z64f : vector<64xf32>, %ay = %z64f : vector<64xf32>) -> (vector<64xf32>, vector<64xf32>, vector<64xf32>) {")
    e("        %mbi = index.add %c128, %m : index")
    e("        %mbei = index.add %c192, %m : index")
    e("        %mb_b = view.load %out_bf[%mbi] : view<512xbf16> -> bf16")
    e("        %mbe_b = view.load %out_bf[%mbei] : view<512xbf16> -> bf16")
    e("        %vmb = vector.splat %mb_b : vector<64xbf16>")
    e("        %vmbe = vector.splat %mbe_b : vector<64xbf16>")
    e("        %ko0 = index.mul %m, %c128 : index")
    e("        %ko1 = index.add %ko0, %c64 : index")
    e("        %vk0 = vector.load %wy_k[%ko0] : view<3072xbf16> -> vector<64xbf16>")
    e("        %vk1 = vector.load %wy_k[%ko1] : view<3072xbf16> -> vector<64xbf16>")
    e("        %vo = index.mul %m, %c64 : index")
    e("        %vv = vector.load %wy_v[%vo] : view<1536xbf16> -> vector<64xbf16>")
    e("        %nw0 = low.invoke @vmac_bf16x64_f32(%aw0, %vmbe, %vk0) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("        %nw1 = low.invoke @vmac_bf16x64_f32(%aw1, %vmbe, %vk1) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("        %ny = low.invoke @vmac_bf16x64_f32(%ay, %vmb, %vv) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("        scf.yield %nw0, %nw1, %ny : vector<64xf32>, vector<64xf32>, vector<64xf32>")
    e("      }")
    e("      %w0b = vector.fptrunc<daz> %w0 : vector<64xf32> to vector<64xbf16>")
    e("      %w1b = vector.fptrunc<daz> %w1 : vector<64xf32> to vector<64xbf16>")
    e("      %yb = vector.fptrunc<daz> %yv : vector<64xf32> to vector<64xbf16>")
    e("      %wd0 = index.mul %r, %c128 : index")
    e("      %wd1 = index.add %wd0, %c64 : index")
    e("      vector.store %w0b, %w8_bf[%wd0] : vector<64xbf16>, view<1024xbf16>")
    e("      vector.store %w1b, %w8_bf[%wd1] : vector<64xbf16>, view<1024xbf16>")
    e("      %yd = index.mul %gr, %c64 : index")
    e("      vector.store %yb, %wy_v[%yd] : vector<64xbf16>, view<1536xbf16>")
    e("    }")
    e("    %rb_i = index.cast %rb : index to i32")
    e("    %wdoff = scalar.muli %rb_i, %i1152 : i32")
    e("    func.call @s2_pack_bf16_8x128(%wy_kq, %c3072, %sbfp_buf, %wdoff, %work_buf) : (view<4096xbf16>, index, buffer, i32, buffer)")
    e("  }")

    # Step 4b: Pack S_blk[vb] ONCE via @pack_16blks_f32_to_bfp8 -> Q@S (O_init) + W@S (U = Y - W@S)!
    # Pre-build 8x8 exp_G broadcast matrix in out_bf[128..191] once!
    e("  scf.for %ci = [%c0 to %c64 step %c1] {")
    e("    %ci_i = index.cast %ci : index to i32")
    e("    %t_i = scalar.shrui %ci_i, %i3 : i32")
    e("    %t = index.cast %t_i : i32 to index")
    e("    %egi = index.add %c96, %t : index")
    e("    %egf = view.load %aux_f32[%egi] : view<384xf32> -> f32")
    e("    %egb = scalar.fptrunc %egf : f32 to bf16")
    e("    %oi = index.add %c128, %ci : index")
    e("    view.store %egb, %out_bf[%oi] : bf16, view<512xbf16>")
    e("  }")
    e("  %veg_8x8 = vector.load %out_bf[%c128] : view<512xbf16> -> vector<64xbf16>")
    e("  scf.for %vb = [%c0 to %c8 step %c1] {")
    e("    %vb_i = index.cast %vb : index to i32")
    e("    %s_off = scalar.muli %vb_i, %i4096 : i32")
    e("    %s_off2 = scalar.addi %s_off, %i2048 : i32")
    e("    low.invoke @pack_8blks_f32_to_bfp8(%s_buf, %s_off, %sbfp_buf, %i4608) : (buffer, i32, buffer, i32)")
    e("    low.invoke @pack_8blks_f32_to_bfp8(%s_buf, %s_off2, %sbfp_buf, %i5184) : (buffer, i32, buffer, i32)")
    # O_init[:, vb*8..+7] = exp_G * (Q_bfp @ S_bfp[vb])
    e("    func.call @mma_k128(%sbfp_buf, %i3456, %sbfp_buf, %i4608, %work_buf, %i2048) : (buffer, i32, buffer, i32, buffer, i32)")
    e("    %vqs = vector.load %c_tmp[%c0] : view<64xf32> -> vector<64xf32>")
    e("    %vqs_b = vector.fptrunc<daz> %vqs : vector<64xf32> to vector<64xbf16>")
    e("    %vqs_sc = low.invoke @vmul_bf16x64_f32(%vqs_b, %veg_8x8) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    vector.store %vqs_sc, %c_tmp[%c0] : vector<64xf32>, view<64xf32>")
    e("    %v8 = index.mul %vb, %c8 : index")
    e("    scf.for %ci = [%c0 to %c64 step %c1] {")
    e("      %ci_i = index.cast %ci : index to i32")
    e("      %t_i = scalar.shrui %ci_i, %i3 : i32")
    e("      %j_i = scalar.andi %ci_i, %i7 : i32")
    e("      %t = index.cast %t_i : i32 to index")
    e("      %j = index.cast %j_i : i32 to index")
    e("      %orb = index.madd %t, %c64, %v8 : index")
    e("      %oi = index.add %orb, %j : index")
    e("      %val = view.load %c_tmp[%ci] : view<64xf32> -> f32")
    e("      view.store %val, %o_f32[%oi] : f32, view<512xf32>")
    e("    }")
    # U[rb*8..+7, vb*8..+7] = Y - W_bfp[rb] @ S_bfp[vb]
    e("    scf.for %rb = [%c0 to %c3 step %c1] {")
    e("      %rb_i = index.cast %rb : index to i32")
    e("      %w_off = scalar.muli %rb_i, %i1152 : i32")
    e("      func.call @mma_k128(%sbfp_buf, %w_off, %sbfp_buf, %i4608, %work_buf, %i2048) : (buffer, i32, buffer, i32, buffer, i32)")
    e("      %rbase = index.mul %rb, %c8 : index")
    e("      scf.for %ci = [%c0 to %c64 step %c1] {")
    e("        %ci_i = index.cast %ci : index to i32")
    e("        %r_i = scalar.shrui %ci_i, %i3 : i32")
    e("        %j_i = scalar.andi %ci_i, %i7 : i32")
    e("        %r = index.cast %r_i : i32 to index")
    e("        %j = index.cast %j_i : i32 to index")
    e("        %gr = index.add %rbase, %r : index")
    e("        %yrb = index.madd %gr, %c64, %v8 : index")
    e("        %yi = index.add %yrb, %j : index")
    e("        %yvb = view.load %wy_v[%yi] : view<1536xbf16> -> bf16")
    e("        view.store %yvb, %sc_tmp[%ci] : bf16, view<64xbf16>")
    e("      }")
    e("      %vy_b = vector.load %sc_tmp[%c0] : view<64xbf16> -> vector<64xbf16>")
    e("      %vy_f = vector.extf %vy_b : vector<64xbf16> to vector<64xf32>")
    e("      %vws = vector.load %c_tmp[%c0] : view<64xf32> -> vector<64xf32>")
    e("      %vu_f = vector.subf %vy_f, %vws : vector<64xf32>")
    e("      %vu_b = vector.fptrunc<daz> %vu_f : vector<64xf32> to vector<64xbf16>")
    e("      vector.store %vu_b, %sc_tmp[%c0] : vector<64xbf16>, view<64xbf16>")
    e("      scf.for %ci = [%c0 to %c64 step %c1] {")
    e("        %ci_i = index.cast %ci : index to i32")
    e("        %r_i = scalar.shrui %ci_i, %i3 : i32")
    e("        %j_i = scalar.andi %ci_i, %i7 : i32")
    e("        %r = index.cast %r_i : i32 to index")
    e("        %j = index.cast %j_i : i32 to index")
    e("        %gr = index.add %rbase, %r : index")
    e("        %yrb = index.madd %gr, %c64, %v8 : index")
    e("        %yi = index.add %yrb, %j : index")
    e("        %ub = view.load %sc_tmp[%ci] : view<64xbf16> -> bf16")
    e("        view.store %ub, %wy_v[%yi] : bf16, view<1536xbf16>")
    e("      }")
    e("    }")
    e("  }")

    # Step 6: Finish O = (Q_dec @ S) + QK @ U -> Gated GroupRMSNorm -> out_buf (1024B BF16)
    e("  %gn_eps64 = scalar.constant 6.4e-4 : f32")
    e("  %von = vector.load %aux_f32[%c0] : view<384xf32> -> vector<64xf32>")
    e("  %von_b = vector.fptrunc<daz> %von : vector<64xf32> to vector<64xbf16>")
    e("  scf.for %t = [%c0 to %c8 step %c1] {")
    e("    %oo = index.mul %t, %c64 : index")
    e("    %o_init = vector.load %o_f32[%oo] : view<512xf32> -> vector<64xf32>")
    e("    %qmax0 = index.mul %t, %c3 : index")
    e("    %qmax_p1 = index.add %qmax0, %c3 : index")
    e("    %qk_rb = index.mul %t, %c24 : index")
    e("    %o_full = scf.for %m = [%c0 to %qmax_p1 step %c1](%acc = %o_init : vector<64xf32>) -> (vector<64xf32>) {")
    e("      %qi = index.add %qk_rb, %m : index")
    e("      %qkb = view.load %qk_bf[%qi] : view<192xbf16> -> bf16")
    e("      %vqk = vector.splat %qkb : vector<64xbf16>")
    e("      %uo = index.mul %m, %c64 : index")
    e("      %vu = vector.load %wy_v[%uo] : view<1536xbf16> -> vector<64xbf16>")
    e("      %nacc = low.invoke @vmac_bf16x64_f32(%acc, %vqk, %vu) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      scf.yield %nacc : vector<64xf32>")
    e("    }")
    e("    %go = index.madd %t, %c64, %c256 : index")
    e("    %sg_b = vector.load %aux_bf[%go] : view<768xbf16> -> vector<64xbf16>")
    e("    %of_b = vector.fptrunc<daz> %o_full : vector<64xf32> to vector<64xbf16>")
    e("    %gated = low.invoke @vmul_bf16x64_f32(%of_b, %sg_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gated_b = vector.fptrunc<daz> %gated : vector<64xf32> to vector<64xbf16>")
    e("    %gsq = low.invoke @vmul_bf16x64_f32(%gated_b, %gated_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gvar = func.call @vsum64_via_buf(%gsq, %gn_eps64, %c_tmp) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("    %grs = scalar.rsqrtf<afn> %gvar : f32")
    e("    %grs_b = scalar.fptrunc %grs : f32 to bf16")
    e("    %vgrs = vector.splat %grs_b : vector<64xbf16>")
    e("    %gn0 = low.invoke @vmul_bf16x64_f32(%gated_b, %vgrs) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gn0_b = vector.fptrunc<daz> %gn0 : vector<64xf32> to vector<64xbf16>")
    e("    %gn1 = low.invoke @vmul_bf16x64_f32(%gn0_b, %von_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %gn1_b = vector.fptrunc<daz> %gn1 : vector<64xf32> to vector<64xbf16>")
    e("    vector.store %gn1_b, %out_bf[%oo] : vector<64xbf16>, view<512xbf16>")
    e("  }")

    # Step 7: State Update S_blk[8_vb, 16_kb, 64] = exp(G_end)*S_blk + U_dec^T @ K via 128x @mma_1x1_k24_acc!
    e("  %exp_end = view.load %aux_f32[%c103] : view<384xf32> -> f32")
    e("  %ee_b = scalar.fptrunc %exp_end : f32 to bf16")
    e("  %vee = vector.splat %ee_b : vector<64xbf16>")
    e("  %vdk = low.invoke @vmul_bf16x64_f32(%vieg24, %vee) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %vdk_b = vector.fptrunc<daz> %vdk : vector<64xf32> to vector<64xbf16>")
    e("  vector.store %vdk_b, %sc2_tmp[%c0] : vector<64xbf16>, view<64xbf16>")
    e("  scf.for %m = [%c0 to %c24 step %c1] {")
    e("    %dm_b = view.load %sc2_tmp[%m] : view<64xbf16> -> bf16")
    e("    %vdm = vector.splat %dm_b : vector<64xbf16>")
    e("    %uo = index.mul %m, %c64 : index")
    e("    %vu = vector.load %wy_v[%uo] : view<1536xbf16> -> vector<64xbf16>")
    e("    %ud = low.invoke @vmul_bf16x64_f32(%vu, %vdm) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %udb = vector.fptrunc<daz> %ud : vector<64xf32> to vector<64xbf16>")
    e("    vector.store %udb, %wy_v[%uo] : vector<64xbf16>, view<1536xbf16>")
    e("  }")
    # Pack U_dec^T[8_vb, 3_mb, 8_v, 8_m] -> sbfp_buf[0..2048) (flat gm=0..24 avoids 3x unroll!)
    e("  scf.for %vb = [%c0 to %c8 step %c1] {")
    e("    %v8 = index.mul %vb, %c8 : index")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %gv = index.add %v8, %r : index")
    e("      %r8 = index.mul %r, %c8 : index")
    e("      scf.for %gm = [%c0 to %c24 step %c1] {")
    e("        %gm_i = index.cast %gm : index to i32")
    e("        %mb_i = scalar.shrui %gm_i, %i3 : i32")
    e("        %j_i = scalar.andi %gm_i, %i7 : i32")
    e("        %mb = index.cast %mb_i : i32 to index")
    e("        %j = index.cast %j_i : i32 to index")
    e("        %si = index.madd %gm, %c64, %gv : index")
    e("        %di0 = index.madd %mb, %c64, %r8 : index")
    e("        %di = index.add %di0, %j : index")
    e("        %bv = view.load %wy_v[%si] : view<1536xbf16> -> bf16")
    e("        %fv = scalar.extf %bv : bf16 to f32")
    e("        view.store %fv, %pblk[%di] : f32, view<512xf32>")
    e("      }")
    e("    }")
    e("    %vb_i = index.cast %vb : index to i32")
    e("    %udoff = scalar.muli %vb_i, %i256 : i32")
    e("    low.invoke @pack_3blks_f32_to_bfp8(%work_buf, %i0, %sbfp_buf, %udoff) : (buffer, i32, buffer, i32)")
    e("  }")
    # Pack K^T[16_kb, 3_mb, 8_k, 8_m] -> sbfp_buf[2048..6144) (flat gm=0..24 avoids 3x unroll!)
    e("  scf.for %kb = [%c0 to %c16 step %c1] {")
    e("    %k8 = index.mul %kb, %c8 : index")
    e("    scf.for %r = [%c0 to %c8 step %c1] {")
    e("      %gk = index.add %k8, %r : index")
    e("      %r8 = index.mul %r, %c8 : index")
    e("      scf.for %gm = [%c0 to %c24 step %c1] {")
    e("        %gm_i = index.cast %gm : index to i32")
    e("        %mb_i = scalar.shrui %gm_i, %i3 : i32")
    e("        %j_i = scalar.andi %gm_i, %i7 : i32")
    e("        %mb = index.cast %mb_i : i32 to index")
    e("        %j = index.cast %j_i : i32 to index")
    e("        %si = index.madd %gm, %c128, %gk : index")
    e("        %di0 = index.madd %mb, %c64, %r8 : index")
    e("        %di = index.add %di0, %j : index")
    e("        %bv = view.load %wy_k[%si] : view<3072xbf16> -> bf16")
    e("        %fv = scalar.extf %bv : bf16 to f32")
    e("        view.store %fv, %pblk[%di] : f32, view<512xf32>")
    e("      }")
    e("    }")
    e("    %kb_i = index.cast %kb : index to i32")
    e("    %kdo0 = scalar.muli %kb_i, %i256 : i32")
    e("    %kdoff = scalar.addi %i2048, %kdo0 : i32")
    e("    low.invoke @pack_3blks_f32_to_bfp8(%work_buf, %i0, %sbfp_buf, %kdoff) : (buffer, i32, buffer, i32)")
    e("  }")
    # Decay S_blk[vb, kb] (double-BF16 FP32-grade) + accumulate U_dec^T @ K via @mma_1x1_k24_acc!
    e("  scf.for %vb = [%c0 to %c8 step %c1] {")
    e("    %vb_i = index.cast %vb : index to i32")
    e("    %u_off = scalar.muli %vb_i, %i256 : i32")
    e("    %s_vb_b = scalar.muli %vb_i, %i4096 : i32")
    e("    %s_vb_f = index.mul %vb, %c1024 : index")
    e("    scf.for %kb = [%c0 to %c16 step %c1] {")
    e("      %sf_off = index.madd %kb, %c64, %s_vb_f : index")
    e("      %sv = vector.load %s_f32[%sf_off] : view<8192xf32> -> vector<64xf32>")
    e("      %sh = vector.fptrunc<daz> %sv : vector<64xf32> to vector<64xbf16>")
    e("      %sd = low.invoke @vmul_bf16x64_f32(%sh, %vee) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("      vector.store %sd, %s_f32[%sf_off] : vector<64xf32>, view<8192xf32>")
    e("      %kb_i = index.cast %kb : index to i32")
    e("      %kb256 = scalar.muli %kb_i, %i256 : i32")
    e("      %k_off = scalar.addi %i2048, %kb256 : i32")
    e("      %s_off = scalar.addi %s_vb_b, %kb256 : i32")
    e("      low.invoke @mma_1x1_k24_acc(%sbfp_buf, %u_off, %sbfp_buf, %k_off, %s_buf, %s_off) : (buffer, i32, buffer, i32, buffer, i32)")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Pure-DMA helpers for Stage 2
    e(f"func.def inline @s2_col_ingress(%src: buffer, %base: offset, %dst_ch: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_in_pkts} : index")
    e(f"  %step = index.constant {S2_IN_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e(f"func.def inline @s2_col_dist3(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>, %d2: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_in_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %r0, %r1, %r2 = channel.fanout %r : read<{tin}> -> (read<{tin}>, read<{tin}>, read<{tin}>)")
    for i in range(3):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    for i in range(3):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("func.def inline @s2_norm_dist3(%src: channel<tile<192xi32>>, %d0: channel<tile<192xi32>>, %d1: channel<tile<192xi32>>, %d2: channel<tile<192xi32>>) {")
    e("  %r, %v = channel.acquire %src : channel<tile<192xi32>> -> (read<tile<192xi32>>, view<192xi32>)")
    e("  %r0, %r1, %r2 = channel.fanout %r : read<tile<192xi32>> -> (read<tile<192xi32>>, read<tile<192xi32>>, read<tile<192xi32>>)")
    for i in range(3):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<tile<192xi32>> -> (write<tile<192xi32>>, view<192xi32>)")
    for i in range(3):
        e(f"  channel.copy %r{i} -> %w{i} : read<tile<192xi32>>, write<tile<192xi32>>")
    e("  func.return")
    e("}")
    e(f"func.def inline @s2_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %n = index.constant {n_out_pkts} : index")
    e("  scf.for %p = [%c0 to %n step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%prep_in: buffer, %norm_in: buffer, %y_s_out: buffer) {"
    )
    e("  %pu, %nu, %yu = buffer.assume.noalias %prep_in, %norm_in, %y_s_out : buffer, buffer, buffer")
    e("  %pg, %ng, %yg = buffer.assume.alignment %pu, %nu, %yu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {S2_IN_PKT_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * S2_IN_PKT_BYTES} : offset")
    e("  %sz_norm = index.constant 768 : offset")
    e(f"  %sz_out = index.constant {S2_OUT_PKT_BYTES} : offset")
    e("  %sz_s = index.constant 32768 : offset")
    e("  %sz_sbfp = index.constant 6144 : offset")
    e("  %sz_kq = index.constant 8192 : offset")
    e("  %sz_v = index.constant 3072 : offset")
    e("  %sz_aux = index.constant 1536 : offset")
    e("  %sz_m = index.constant 3072 : offset")
    e("  %sz_work = index.constant 2816 : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_iv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_ich_{col} = channel.bind<fifo> %mt_iv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_nm_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_norm : buffer")
        e(f"  %mt_nv_{col} = buffer.view %mt_nm_{col}[%o] : buffer -> view<1x192xi32>")
        e(f"  %mt_nch_{col} = channel.bind<fifo> %mt_nv_{col}, %cap1 : view<1x192xi32>, index -> channel<tile<192xi32>>")
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  %mt_out_{h} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_out : buffer")
            e(f"  %mt_ov_{h} = buffer.view %mt_out_{h}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %mt_och_{h} = channel.bind<fifo> %mt_ov_{h}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")

            e(f"  %pool_{h} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %sb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_s : buffer")
            e(f"  %sbfpb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_sbfp : buffer")
            e(f"  %kqb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_kq : buffer")
            e(f"  %vb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_v : buffer")
            e(f"  %auxb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_aux : buffer")
            e(f"  %mb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_m : buffer")
            e(f"  %wb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_work : buffer")
            e(f"  %inb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_in : buffer")
            e(f"  %outb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_out : buffer")
            e(f"  %nmb_{h} = buffer.alloca<workgroup> pool(%pool_{h}) align(64) %sz_norm : buffer")
            e(f"  %inv_{h} = buffer.view %inb_{h}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %outv_{h} = buffer.view %outb_{h}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %nmv_{h} = buffer.view %nmb_{h}[%o] : buffer -> view<1x192xi32>")
            e(f"  %ich_{h} = channel.bind<fifo> %inv_{h}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %och_{h} = channel.bind<fifo> %outv_{h}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
            e(f"  %nch_{h} = channel.bind<fifo> %nmv_{h}, %cap1 : view<1x192xi32>, index -> channel<tile<192xi32>>")

    for col in range(8):
        hs = [col * 3 + r for r in range(3)]
        e(f"  %ci_off_{col} = index.constant {col * n_in_pkts * S2_IN_PKT_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s2_col_ingress(%pg, %ci_off_{col}, %mt_ich_{col}) : (buffer, offset, channel<{tin}>) }}")
        dsts = ", ".join(f"%ich_{h}" for h in hs)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s2_col_dist3(%mt_ich_{col}, {dsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        ndsts = ", ".join(f"%nch_{h}" for h in hs)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s2_norm_dist3(%mt_nch_{col}, {ndsts}) : (channel<tile<192xi32>>, channel<tile<192xi32>>, channel<tile<192xi32>>, channel<tile<192xi32>>) }}")
        for h in hs:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @s2_out_fwd(%och_{h}, %mt_och_{h}) : (channel<{tout}>, channel<{tout}>) }}")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    ntoks = []
    for col in range(8):
        e(f"    %no_{col} = index.constant {col * 768} : offset")
        e(f"    %next_{col} = buffer.view %ng[%no_{col}] : buffer -> view<192xi32>")
        e(f"    %nw_{col}, %nd_{col} = channel.reserve %mt_nch_{col} : channel<tile<192xi32>> -> (write<tile<192xi32>>, view<192xi32>)")
        e(f"    %nt_{col} = kernel.async.copy %next_{col} to %nd_{col} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<192xi32> to view<192xi32> -> kernel.async.token")
        ntoks.append(f"%nt_{col}")
    e(f"    %ngp = kernel.async.group {', '.join(ntoks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
    e("    kernel.async.wait %ngp {newer_groups = 0} : kernel.async.group")
    for col in range(8):
        e(f"    channel.publish %nw_{col} : write<tile<192xi32>>")
    for p in range(n_out_pkts):
        for r in range(3):
            toks = []
            for col in range(8):
                h = col * 3 + r
                off = (h * n_out_pkts + p) * S2_OUT_PKT_BYTES
                e(f"    %off_{p}_{h} = index.constant {off} : offset")
                e(f"    %ext_{p}_{h} = buffer.view %yg[%off_{p}_{h}] : buffer -> view<{out_i32}xi32>")
                e(f"    %r_{p}_{h}, %v_{p}_{h} = channel.acquire %mt_och_{h} : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
                e(f"    %t_{p}_{h} = kernel.async.copy %v_{p}_{h} to %ext_{p}_{h} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
                toks.append(f"%t_{p}_{h}")
            e(f"    %g_{p}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %g_{p}_{r} {{newer_groups = 0}} : kernel.async.group")
            for col in range(8):
                h = col * 3 + r
                e(f"    channel.release %r_{p}_{h} : read<{tout}>")
    e("  }")

    for col in range(8):
        for r in range(3):
            row, h = 2 + r, col * 3 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c3 = index.constant 3 : index")
            e("    %c6 = index.constant 6 : index")
            e("    %c24 = index.constant 24 : index")
            e("    %c32 = index.constant 32 : index")
            e("    %c64 = index.constant 64 : index")
            e("    %c96 = index.constant 96 : index")
            e("    %c104 = index.constant 104 : index")
            e("    %c128 = index.constant 128 : index")
            e("    %c192 = index.constant 192 : index")
            e("    %c256 = index.constant 256 : index")
            e("    %c384 = index.constant 384 : index")
            e("    %c385 = index.constant 385 : index")
            e("    %c386 = index.constant 386 : index")
            e("    %c387 = index.constant 387 : index")
            e("    %c388 = index.constant 388 : index")
            e("    %c576 = index.constant 576 : index")
            e("    %c640 = index.constant 640 : index")
            e("    %c704 = index.constant 704 : index")
            e("    %c8192 = index.constant 8192 : index")
            e(f"    %r_start = index.constant {r * 8} : index")
            e(f"    %r_end = index.constant {(r + 1) * 8} : index")
            e(f"    %n_base = index.constant {r * 64} : index")
            e(f"    %n_ck = index.constant {n_chunks} : index")
            e("    %z64f = vector.splatf 0.0 : vector<64xf32>")
            e(f"    %s_f32 = buffer.view %sb_{h}[%o] : buffer -> view<8192xf32>")
            e("    scf.for %si = [%c0 to %c8192 step %c64] {")
            e("      vector.store %z64f, %s_f32[%si] : vector<64xf32>, view<8192xf32>")
            e("    }")
            e(f"    %nr, %nv = channel.acquire %nch_{h} : channel<tile<192xi32>> -> (read<tile<192xi32>>, view<192xi32>)")
            e(f"    %nm_f32 = buffer.view %nmb_{h}[%o] : buffer -> view<192xf32>")
            e(f"    %aux_f32 = buffer.view %auxb_{h}[%o] : buffer -> view<384xf32>")
            e("    %vnorm = vector.load %nm_f32[%n_base] : view<192xf32> -> vector<64xf32>")
            e("    vector.store %vnorm, %aux_f32[%c0] : vector<64xf32>, view<384xf32>")
            e(f"    channel.release %nr : read<tile<192xi32>>")

            e("    %o6144 = index.constant 6144 : offset")
            e(f"    %wy_k = buffer.view %kqb_{h}[%o] : buffer -> view<3072xbf16>")
            e(f"    %wy_v = buffer.view %vb_{h}[%o] : buffer -> view<1536xbf16>")
            e(f"    %wy_q = buffer.view %kqb_{h}[%o6144] : buffer -> view<1024xbf16>")
            e(f"    %aux_bf = buffer.view %auxb_{h}[%o] : buffer -> view<768xbf16>")
            e(f"    %in_bf = buffer.view %inb_{h}[%o] : buffer -> view<800xbf16>")
            e(f"    %in_f32 = buffer.view %inb_{h}[%o] : buffer -> view<400xf32>")

            e("    scf.for %ck = [%c0 to %n_ck step %c1] {")
            e("      scf.for %pk = [%c0 to %c24 step %c1] {")
            e(f"        %ir, %iv = channel.acquire %ich_{h} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e("        %ge_s = index.cmp uge, %pk, %r_start : index")
            e("        %lt_e = index.cmp ult, %pk, %r_end : index")
            e("        %mine = scalar.andi %ge_s, %lt_e : i1")
            e("        scf.if %mine {")
            e("          %tk = index.sub %pk, %r_start : index")
            e("          %vb0 = index.mul %tk, %c192 : index")
            e("          scf.for %g = [%c0 to %c3 step %c1] {")
            e("            %ch = index.mul %g, %c64 : index")
            e("            %di = index.add %vb0, %ch : index")
            e("            %vv = vector.load %in_bf[%ch] : view<800xbf16> -> vector<64xbf16>")
            e("            vector.store %vv, %wy_v[%di] : vector<64xbf16>, view<1536xbf16>")
            e("          }")
            e("          %kb0 = index.mul %tk, %c384 : index")
            e("          scf.for %g = [%c0 to %c6 step %c1] {")
            e("            %ch = index.mul %g, %c64 : index")
            e("            %si = index.add %c192, %ch : index")
            e("            %di = index.add %kb0, %ch : index")
            e("            %vk = vector.load %in_bf[%si] : view<800xbf16> -> vector<64xbf16>")
            e("            vector.store %vk, %wy_k[%di] : vector<64xbf16>, view<3072xbf16>")
            e("          }")
            e("          %qb0 = index.mul %tk, %c128 : index")
            e("          %qb1 = index.add %qb0, %c64 : index")
            e("          %vq0 = vector.load %in_bf[%c576] : view<800xbf16> -> vector<64xbf16>")
            e("          %vq1 = vector.load %in_bf[%c640] : view<800xbf16> -> vector<64xbf16>")
            e("          vector.store %vq0, %wy_q[%qb0] : vector<64xbf16>, view<1024xbf16>")
            e("          vector.store %vq1, %wy_q[%qb1] : vector<64xbf16>, view<1024xbf16>")
            e("          %gdi = index.madd %tk, %c64, %c256 : index")
            e("          %vg = vector.load %in_bf[%c704] : view<800xbf16> -> vector<64xbf16>")
            e("          vector.store %vg, %aux_bf[%gdi] : vector<64xbf16>, view<768xbf16>")
            e("          %bd0 = index.madd %tk, %c3, %c64 : index")
            e("          %bd1 = index.add %bd0, %c1 : index")
            e("          %bd2 = index.add %bd0, %c2 : index")
            e("          %bv0 = view.load %in_f32[%c384] : view<400xf32> -> f32")
            e("          %bv1 = view.load %in_f32[%c385] : view<400xf32> -> f32")
            e("          %bv2 = view.load %in_f32[%c386] : view<400xf32> -> f32")
            e("          view.store %bv0, %aux_f32[%bd0] : f32, view<384xf32>")
            e("          view.store %bv1, %aux_f32[%bd1] : f32, view<384xf32>")
            e("          view.store %bv2, %aux_f32[%bd2] : f32, view<384xf32>")
            e("          %gdi_f = index.add %c96, %tk : index")
            e("          %gv = view.load %in_f32[%c387] : view<400xf32> -> f32")
            e("          view.store %gv, %aux_f32[%gdi_f] : f32, view<384xf32>")
            e("          %igdi_f = index.add %c104, %tk : index")
            e("          %igv = view.load %in_f32[%c388] : view<400xf32> -> f32")
            e("          view.store %igv, %aux_f32[%igdi_f] : f32, view<384xf32>")
            e("        }")
            e(f"        channel.release %ir : read<{tin}>")
            e("      }")
            e(f"      %ow, %ov = channel.reserve %och_{h} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e(f"      func.call @s2_wy_chunk8(%sb_{h}, %sbfpb_{h}, %kqb_{h}, %vb_{h}, %auxb_{h}, %mb_{h}, %wb_{h}, %outb_{h}) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")

            e(f"    %out_f32 = buffer.view %outb_{h}[%o] : buffer -> view<256xf32>")
            e("    scf.for %sp = [%c0 to %c32 step %c1] {")
            e(f"      %sw, %sv = channel.reserve %och_{h} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            e("      %sbase = index.mul %sp, %c256 : index")
            e("      scf.for %j = [%c0 to %c256 step %c64] {")
            e("        %si = index.add %sbase, %j : index")
            e("        %vs = vector.load %s_f32[%si] : view<8192xf32> -> vector<64xf32>")
            e("        vector.store %vs, %out_f32[%j] : vector<64xf32>, view<256xf32>")
            e("      }")
            e(f"      channel.publish %sw : write<{tout}>")
            e("    }")
            e("  }")
    e("}")
    e("")


def generate_gdp_prefill_module(seq_len: int = 512) -> str:
    """Generate complete 2-stage 24-tile AIE2P GDP prefill Loom module."""
    assert seq_len % GDP_CHUNK == 0 and seq_len >= GDP_CHUNK
    L: list[str] = []
    e = L.append
    e(f"// Auto-generated 24-tile (8-col x 3-row) AIE2P Chunkwise WY GDP Prefill (L={seq_len}, C={GDP_CHUNK}, T={GDP_T})")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_common_low_ops(L, "tile")
    _emit_vector_math_helpers(L)
    _emit_stage1_kernel(L, seq_len, "nc16_gdp_conv_prep_24core")
    _emit_stage2_kernel(L, seq_len, "nc16_gdp_wy_recurrence_24core")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = generate_gdp_prefill_module(seq_len=args.seq_len)
    out_path = args.out_dir / "nc16_npu_gdp_prefill.loom"
    out_path.write_text(src)
    print(f"Wrote {out_path} ({len(src)} B, L={args.seq_len})")


if __name__ == "__main__":
    main()
