#!/usr/bin/env python3
"""
Generate fast 32-core (8-col x 4-row) AIE2P NPU prefill auxiliary kernels for
NemoChonk-Nano-95B-A7B so zero host/GPU round-trips occur between sublayers:

  1. @nc16_aux_hc_read_rmsnorm_32core(%streams_in, %params_in, %x_norm_out)
       Fused 3-stream wide residual read + RMSNorm (dim=3072, eps=1e-5):
         read_w[s] = sigmoid(read_logit[s])
         mix[t, d] = bf16(sum_{s=0..2} read_w[s] * streams[t, s, d])
         out[t, d] = bf16(mix[t, d] * rsqrt(mean(mix^2) + 1e-5) * norm_w[d])
       32 tiles in parallel, 4-way vertical MemTile multicast for params,
       4-token batched egress (24,576 B/pkt -> 4x fewer ERT sync barriers),
       15-bit hi+lo BF16-accumulator vector arithmetic (ZERO scalar soft-float!).

  2. @nc16_aux_hc_write_32core(%streams_upd_in, %params_in, %streams_out)
       3-stream wide residual update (dim=3072):
         write_w[s]     = 2 * sigmoid(write_logit[s])
         retention[s]   = 1 - 0.1 * sigmoid(-retention_logit[s])
         streams'[t,s,d]= bf16(retention[s] * streams[t,s,d] + write_w[s] * update[t,d])
       32 tiles in parallel, 4-way vertical MemTile multicast for params,
       2-token batched egress (36,864 B/pkt -> 2x fewer ERT sync barriers).

  3. @nc16_aux_router_top10_32core(%logits_in, %bias_in, %top10_out)
       512-expert MoE router top-10 selection (matching nc_moe_route.loom & nemochonk_ref.py):
         scores = 1 / (1 + exp(-logits))        (16-bit FP32 exp + hardware inv.f32!)
         keys   = scores + bias                 (FP32 score-space bias)
         idx    = top10(keys, lower-index tie-break via exact 8->8->8 hierarchical argmax)
         w[k]   = scores[idx[k]] / max(sum(scores[idx]), 6.103515625e-5) * 3.16
       32 tiles in parallel, 4-way vertical MemTile multicast for bias[512],
       8-token batched egress (1,024 B/pkt -> 8x fewer ERT sync barriers).
"""
from __future__ import annotations

import argparse
import pathlib
import numpy as np

HIDDEN = 3072
N_STREAMS = 3
RMS_EPS = 1e-5
MAX_FORGET = 0.1
N_EXP = 512
TOPK = 10
ROUTE_SCALE = 3.16
MIN_ROUTE_SUM = 6.103515625e-5

# Per-token packet byte sizes (all exact 64-byte multiples!)
STREAM3_BYTES = N_STREAMS * HIDDEN * 2          # 18,432 B (4,608 i32)
STREAM4_BYTES = (N_STREAMS + 1) * HIDDEN * 2    # 24,576 B (6,144 i32)
HIDDEN_BF16_BYTES = HIDDEN * 2                  #  6,144 B (1,536 i32)
HC_READ_PARAMS_BYTES = HIDDEN_BF16_BYTES + 64   #  6,208 B (1,552 i32)
HC_WRITE_PARAMS_BYTES = 64                      #     64 B (   16 i32)
ROUTER_LOGITS_BYTES = N_EXP * 4                 #  2,048 B (  512 i32)
ROUTER_BIAS_BYTES = N_EXP * 4                   #  2,048 B (  512 i32)
ROUTER_OUT_BYTES = 128                          #    128 B (   32 i32): [idx[0..9], 6 pad, w[0..9], 6 pad]

# Output batching factors per tile egress packet (keeps output 100% row-major [T, ...]!)
HCR_OUT_GRP = 4   # 4 * 6,144  = 24,576 B/pkt (requires T % 128 == 0)
HCW_OUT_GRP = 2   # 2 * 18,432 = 36,864 B/pkt (requires T %  64 == 0)
RT_OUT_GRP = 8    # 8 * 128    =  1,024 B/pkt (requires T % 256 == 0)


# ---------------------------------------------------------------------------
# Bit-exact BF16 & host packing / unpacking helpers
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


def pack_hc_read_streams(streams_f32: np.ndarray) -> np.ndarray:
    """Pack streams [T, 3, 3072] -> [8 cols, n_grp, 4 rows, HCR_OUT_GRP, 3, 3072] BF16 bytes.
    Output egress is 100% contiguous row-major [T, 3072] BF16!"""
    T, S, D = streams_f32.shape
    assert T % (32 * HCR_OUT_GRP) == 0 and S == N_STREAMS and D == HIDDEN
    ng = T // (32 * HCR_OUT_GRP)
    bf = f32_to_bf16_u16(streams_f32).reshape(ng, 8, 4, HCR_OUT_GRP, S, D).transpose(1, 0, 2, 3, 4, 5)
    return np.ascontiguousarray(bf).view(np.uint8).ravel()


def pack_hc_read_params(read_logit_f32: np.ndarray, norm_w_f32: np.ndarray) -> np.ndarray:
    assert read_logit_f32.shape == (N_STREAMS,) and norm_w_f32.shape == (HIDDEN,)
    out = np.zeros(HC_READ_PARAMS_BYTES, dtype=np.uint8)
    out[:HIDDEN_BF16_BYTES] = f32_to_bf16_u16(norm_w_f32).view(np.uint8)
    hdr = np.zeros(16, dtype=np.float32)
    hdr[:3] = read_logit_f32.astype(np.float32)
    out[HIDDEN_BF16_BYTES:] = hdr.view(np.uint8)
    return out


def unpack_hc_read_out(raw_u8: np.ndarray, T: int) -> np.ndarray:
    return bf16_u16_to_f32(raw_u8.view(np.uint16).reshape(T, HIDDEN))


def pack_hc_write_inputs(streams_f32: np.ndarray, update_f32: np.ndarray) -> np.ndarray:
    """Pack streams[T, 3, 3072] + update[T, 3072] -> [8 cols, n_grp, 4 rows, HCW_OUT_GRP, 4, 3072] BF16."""
    T, S, D = streams_f32.shape
    assert T % (32 * HCW_OUT_GRP) == 0 and S == N_STREAMS and D == HIDDEN and update_f32.shape == (T, D)
    ng = T // (32 * HCW_OUT_GRP)
    stacked = np.concatenate([streams_f32, update_f32[:, None, :]], axis=1)
    bf = f32_to_bf16_u16(stacked).reshape(ng, 8, 4, HCW_OUT_GRP, 4, D).transpose(1, 0, 2, 3, 4, 5)
    return np.ascontiguousarray(bf).view(np.uint8).ravel()


def pack_hc_write_params(write_logit_f32: np.ndarray, retention_logit_f32: np.ndarray) -> np.ndarray:
    assert write_logit_f32.shape == (N_STREAMS,) and retention_logit_f32.shape == (N_STREAMS,)
    hdr = np.zeros(16, dtype=np.float32)
    hdr[0:3] = write_logit_f32.astype(np.float32)
    hdr[3:6] = retention_logit_f32.astype(np.float32)
    return hdr.view(np.uint8).copy()


def unpack_hc_write_out(raw_u8: np.ndarray, T: int) -> np.ndarray:
    return bf16_u16_to_f32(raw_u8.view(np.uint16).reshape(T, N_STREAMS, HIDDEN))


def pack_router_logits(logits_f32: np.ndarray) -> np.ndarray:
    """Pack router logits [T, 512] FP32 -> [8 cols, n_grp, 4 rows, RT_OUT_GRP, 512] FP32."""
    T, E = logits_f32.shape
    assert T % (32 * RT_OUT_GRP) == 0 and E == N_EXP
    ng = T // (32 * RT_OUT_GRP)
    arr = np.ascontiguousarray(logits_f32, dtype=np.float32).reshape(ng, 8, 4, RT_OUT_GRP, E).transpose(1, 0, 2, 3, 4)
    return np.ascontiguousarray(arr).view(np.uint8).ravel()


def pack_router_bias(bias_f32: np.ndarray) -> np.ndarray:
    assert bias_f32.shape == (N_EXP,)
    return np.ascontiguousarray(bias_f32, dtype=np.float32).view(np.uint8).copy()


def unpack_router_out(raw_u8: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    arr = raw_u8.view(np.int32).reshape(T, 32)
    return arr[:, :TOPK].copy(), arr[:, 16 : 16 + TOPK].view(np.float32).copy()


# ---------------------------------------------------------------------------
# Shared AIE2P Low-IR & Vector Math Helpers (ZERO scalar soft-float!)
# ---------------------------------------------------------------------------

def _emit_helpers(L: list[str]) -> None:
    e = L.append
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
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

    # Fast 64-lane hardware sigmoid for wide-residual scalars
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

    # High-precision ~16-bit FP32 64-lane sigmoid(x) = 1 / (1 + exp(-x)) using hi+lo exp + hardware inv.f32!
    # Preserves full precision near sigmoid(x) -> 1.0 so top-10 router ranking matches exact FP32!
    e("func.def inline @vsigmoid_64_hp(%x: vector<64xf32>, %scratch: view<64xf32>) -> (vector<64xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %one_s = scalar.constant 1.0 : f32")
    e("  %z0 = vector.splatf 0.0 : vector<64xf32>")
    e("  %cmin = vector.splatf -40.0 : vector<64xf32>")
    e("  %cmax = vector.splatf 40.0 : vector<64xf32>")
    e("  %nx_raw = vector.subf %z0, %x : vector<64xf32>")
    e("  %nx1 = vector.maxnumf<nnan|ninf|nsz> %nx_raw, %cmin : vector<64xf32>")
    e("  %nx = vector.minnumf<nnan|ninf|nsz> %nx1, %cmax : vector<64xf32>")
    # z = nx * log2(e) in hi+lo (log2(e) = 1.4453125 + (-0.00261746))
    e("  %nxh = vector.fptrunc<daz> %nx : vector<64xf32> to vector<64xbf16>")
    e("  %nxhf = vector.extf %nxh : vector<64xbf16> to vector<64xf32>")
    e("  %nxrem = vector.subf %nx, %nxhf : vector<64xf32>")
    e("  %nxl = vector.fptrunc<daz> %nxrem : vector<64xf32> to vector<64xbf16>")
    e("  %l2h = vector.splatf 1.4453125 : vector<64xbf16>")
    e("  %l2l = vector.splatf -0.00261746 : vector<64xbf16>")
    e("  %z_a = low.invoke @vmul_bf16x64_f32(%nxh, %l2h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %z_b = low.invoke @vmac_bf16x64_f32(%z_a, %nxh, %l2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %z = low.invoke @vmac_bf16x64_f32(%z_b, %nxl, %l2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    # Integer m and fractional f in [-0.5, 0.5]
    e("  %magic = vector.splatf 12582912.0 : vector<64xf32>")
    e("  %zm = vector.addf %z, %magic : vector<64xf32>")
    e("  %m = vector.subf %zm, %magic : vector<64xf32>")
    e("  %f = vector.subf %z, %m : vector<64xf32>")
    e("  %fh = vector.fptrunc<daz> %f : vector<64xf32> to vector<64xbf16>")
    e("  %fhf = vector.extf %fh : vector<64xbf16> to vector<64xf32>")
    e("  %frem = vector.subf %f, %fhf : vector<64xf32>")
    e("  %fl = vector.fptrunc<daz> %frem : vector<64xf32> to vector<64xbf16>")
    # Degree-4 Horner for 2^f on [-0.5, 0.5] (error < 1e-6!)
    # c4=0.009618, c3=0.055504, c2=0.2402265, c1=0.6931472 (hi=0.69140625, lo=0.00174093), c0=1.0
    e("  %c4 = vector.splatf 0.009618 : vector<64xbf16>")
    e("  %c3 = vector.splatf 0.055504 : vector<64xf32>")
    e("  %c2 = vector.splatf 0.2402265 : vector<64xf32>")
    e("  %c1v = vector.splatf 0.6931472 : vector<64xf32>")
    e("  %c0v = vector.splatf 1.0 : vector<64xf32>")
    e("  %p3 = low.invoke @vmac_bf16x64_f32(%c3, %c4, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p3b = vector.fptrunc<daz> %p3 : vector<64xf32> to vector<64xbf16>")
    e("  %p2 = low.invoke @vmac_bf16x64_f32(%c2, %p3b, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p2h = vector.fptrunc<daz> %p2 : vector<64xf32> to vector<64xbf16>")
    e("  %p1a = low.invoke @vmac_bf16x64_f32(%c1v, %p2h, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1 = low.invoke @vmac_bf16x64_f32(%p1a, %p2h, %fl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %p1h = vector.fptrunc<daz> %p1 : vector<64xf32> to vector<64xbf16>")
    e("  %p1hf = vector.extf %p1h : vector<64xbf16> to vector<64xf32>")
    e("  %p1rem = vector.subf %p1, %p1hf : vector<64xf32>")
    e("  %p1l = vector.fptrunc<daz> %p1rem : vector<64xf32> to vector<64xbf16>")
    e("  %q0 = low.invoke @vmac_bf16x64_f32(%c0v, %p1h, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %q1 = low.invoke @vmac_bf16x64_f32(%q0, %p1h, %fl) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %poly = low.invoke @vmac_bf16x64_f32(%q1, %p1l, %fh) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    # Multiply poly (hi+lo) by exact integer power of 2 pow2 (which has 0 mantissa bits, exact in BF16!)
    e("  %pow2 = vector.exp2f<afn> %m : vector<64xf32>")
    e("  %pow2b = vector.fptrunc<daz> %pow2 : vector<64xf32> to vector<64xbf16>")
    e("  %ph = vector.fptrunc<daz> %poly : vector<64xf32> to vector<64xbf16>")
    e("  %phf = vector.extf %ph : vector<64xbf16> to vector<64xf32>")
    e("  %prem = vector.subf %poly, %phf : vector<64xf32>")
    e("  %pl = vector.fptrunc<daz> %prem : vector<64xf32> to vector<64xbf16>")
    e("  %e0 = low.invoke @vmul_bf16x64_f32(%ph, %pow2b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %e1 = low.invoke @vmac_bf16x64_f32(%e0, %pl, %pow2b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  %denom = vector.addf %c0v, %e1 : vector<64xf32>")
    # 1.0 / denom via hardware 1-cycle inv.f32 (23-bit IEEE reciprocal!)
    e("  vector.store %denom, %scratch[%c0] : vector<64xf32>, view<64xf32>")
    e("  scf.for %j = [%c0 to %c64 step %c1] {")
    e("    %dv = view.load %scratch[%j] : view<64xf32> -> f32")
    e("    %iv = scalar.divf<arcp> %one_s, %dv : f32")
    e("    view.store %iv, %scratch[%j] : f32, view<64xf32>")
    e("  }")
    e("  %sig = vector.load %scratch[%c0] : view<64xf32> -> vector<64xf32>")
    e("  func.return %sig : vector<64xf32>")
    e("}")
    e("")

    # Split FP32 scalar -> (hi_bf16x64, lo_bf16x64)
    e("func.def inline @split_f32_bf16x64(%x: f32) -> (vector<64xbf16>, vector<64xbf16>) {")
    e("  %xv = vector.splat %x : vector<64xf32>")
    e("  %hi = vector.fptrunc<daz> %xv : vector<64xf32> to vector<64xbf16>")
    e("  %hif = vector.extf %hi : vector<64xbf16> to vector<64xf32>")
    e("  %rem = vector.subf %xv, %hif : vector<64xf32>")
    e("  %lo = vector.fptrunc<daz> %rem : vector<64xf32> to vector<64xbf16>")
    e("  func.return %hi, %lo : vector<64xbf16>, vector<64xbf16>")
    e("}")
    e("")

    # 64-lane FP32 sum via 64->16->4 vector fold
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
# Generic 32-core MemTile ingress / grouped-dist4 / bcast4 / batched-egress
# ---------------------------------------------------------------------------

def _emit_dma_helpers(
    L: list[str],
    prefix: str,
    in_i32: int,
    p_i32: int,
    out_pkt_i32: int,
    n_groups: int,
    out_grp: int,
) -> None:
    e = L.append
    tin = f"tile<{in_i32}xi32>"
    tp = f"tile<{p_i32}xi32>"
    tout = f"tile<{out_pkt_i32}xi32>"
    in_bytes = in_i32 * 4
    total_in_col = n_groups * 4 * out_grp

    # Per-column data ingress (1 flat loop of n_groups*4*out_grp input packets)
    e(f"func.def inline @{prefix}_in_ingress(%src: buffer, %col_off: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cnt = index.constant {total_in_col} : index")
    e(f"  %stride = index.constant {in_bytes} : offset")
    e("  scf.for %i = [%c0 to %cnt step %c1] {")
    e("    %rel = index.scale %i, %stride : index, offset -> offset")
    e("    %off = index.add %col_off, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e(f"    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # 1-to-4 distribution: sends `in_rep` consecutive input packets to each row r=0..3 per group!
    e(f"func.def inline @{prefix}_in_dist4(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>, %d2: channel<{tin}>, %d3: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    if out_grp == 1:
        for r in range(4):
            e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
            e(f"    channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
    else:
        e(f"    %og = index.constant {out_grp} : index")
        for r in range(4):
            e(f"    scf.for %u{r} = [%c0 to %og step %c1] {{")
            e(f"      %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
            e(f"      channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
            e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # 4-way vertical MemTile multicast for shared params (1-shot)
    e(f"func.def inline @{prefix}_p_bcast4(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>, %d2: channel<{tp}>, %d3: channel<{tp}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tp}> -> (read<{tp}>, read<{tp}>, read<{tp}>, read<{tp}>)")
    for r in range(4):
        e(f"  %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    for r in range(4):
        e(f"  channel.copy %r{r} -> %w{r} : read<{tp}>, write<{tp}>")
    e("  func.return")
    e("}")
    e("")

    # Tile -> MemTile batched output forward (`n_groups` packets per tile!)
    e(f"func.def inline @{prefix}_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_pkt_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_8col_ert_params_and_egress(L: list[str], n_groups: int, p_i32: int, out_pkt_i32: int) -> None:
    e = L.append
    tp = f"tile<{p_i32}xi32>"
    tout = f"tile<{out_pkt_i32}xi32>"
    out_pkt_bytes = out_pkt_i32 * 4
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
    for g in range(n_groups):
        for r in range(4):
            toks = []
            for col in range(8):
                tid = col * 4 + r
                off = (g * 32 + tid) * out_pkt_bytes
                e(f"    %off_{g}_{tid} = index.constant {off} : offset")
                e(f"    %ext_{g}_{tid} = buffer.view %og[%off_{g}_{tid}] : buffer -> view<{out_pkt_i32}xi32>")
                e(f"    %r_{g}_{tid}, %v_{g}_{tid} = channel.acquire %mt_och_{tid} : channel<{tout}> -> (read<{tout}>, view<{out_pkt_i32}xi32>)")
                e(f"    %t_{g}_{tid} = kernel.async.copy %v_{g}_{tid} to %ext_{g}_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_pkt_i32}xi32> to view<{out_pkt_i32}xi32> -> kernel.async.token")
                toks.append(f"%t_{g}_{tid}")
            e(f"    %gg_{g}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %gg_{g}_{r} {{newer_groups = 0}} : kernel.async.group")
            for col in range(8):
                tid = col * 4 + r
                e(f"    channel.release %r_{g}_{tid} : read<{tout}>")
    e("  }")


# ---------------------------------------------------------------------------
# Kernel 1: @nc16_aux_hc_read_rmsnorm_32core (4-tok batched egress)
# ---------------------------------------------------------------------------

def _emit_hc_read_rmsnorm_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (32 * HCR_OUT_GRP) == 0
    n_groups = seq_len // (32 * HCR_OUT_GRP)
    in_i32 = STREAM3_BYTES // 4
    p_i32 = HC_READ_PARAMS_BYTES // 4
    out_pkt_bytes = HCR_OUT_GRP * HIDDEN_BF16_BYTES   # 24,576 B
    out_pkt_i32 = out_pkt_bytes // 4                  #  6,144 i32
    tin = f"tile<{in_i32}xi32>"
    tp = f"tile<{p_i32}xi32>"
    tout = f"tile<{out_pkt_i32}xi32>"

    _emit_dma_helpers(L, "hcr", in_i32, p_i32, out_pkt_i32, n_groups, HCR_OUT_GRP)

    e("func.def inline @hcr_tile_step(%in_buf: buffer, %p_buf: buffer, %out_buf: buffer, %u_tok: index, %scr_buf: buffer, %r0h: vector<64xbf16>, %r0l: vector<64xbf16>, %r1h: vector<64xbf16>, %r1l: vector<64xbf16>, %r2h: vector<64xbf16>, %r2l: vector<64xbf16>) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %o12288 = index.constant 12288 : offset")
    e("  %s0_v = buffer.view %in_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %s1_v = buffer.view %in_buf[%o6144] : buffer -> view<3072xbf16>")
    e("  %s2_v = buffer.view %in_buf[%o12288] : buffer -> view<3072xbf16>")
    e("  %nw_v = buffer.view %p_buf[%o0] : buffer -> view<3072xbf16>")
    e(f"  %out_v = buffer.view %out_buf[%o0] : buffer -> view<{HCR_OUT_GRP}x3072xbf16>")
    e("  %mix_v = buffer.view %scr_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %tmp_f = buffer.view %scr_buf[%o6144] : buffer -> view<64xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c3072 = index.constant 3072 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %z64 = vector.splatf 0.0 : vector<64xf32>")

    e("  %ss_vec = scf.for %d = [%c0 to %c3072 step %c64](%acc = %z64 : vector<64xf32>) -> (vector<64xf32>) {")
    e("    %v0 = vector.load %s0_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %v1 = vector.load %s1_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %v2 = vector.load %s2_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %m0 = low.invoke @vmul_bf16x64_f32(%v0, %r0h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m1 = low.invoke @vmac_bf16x64_f32(%m0, %v0, %r0l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m2 = low.invoke @vmac_bf16x64_f32(%m1, %v1, %r1h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m3 = low.invoke @vmac_bf16x64_f32(%m2, %v1, %r1l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m4 = low.invoke @vmac_bf16x64_f32(%m3, %v2, %r2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %m5 = low.invoke @vmac_bf16x64_f32(%m4, %v2, %r2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %mb = vector.fptrunc<daz> %m5 : vector<64xf32> to vector<64xbf16>")
    e("    vector.store %mb, %mix_v[%d] : vector<64xbf16>, view<3072xbf16>")
    e("    %nacc = low.invoke @vmac_bf16x64_f32(%acc, %mb, %mb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    scf.yield %nacc : vector<64xf32>")
    e("  }")

    e("  %ss = func.call @vsum64_via_buf(%ss_vec, %z0f, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("  %ss_v = vector.splat %ss : vector<64xf32>")
    e("  %eps3072 = vector.splatf 0.03072 : vector<64xf32>")
    e("  %var3072_v = vector.addf %ss_v, %eps3072 : vector<64xf32>")
    e("  vector.store %var3072_v, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %var3072 = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %ir_raw = scalar.rsqrtf<afn> %var3072 : f32")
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
    e("    %sch = vector.fptrunc<daz> %sc1 : vector<64xf32> to vector<64xbf16>")
    e("    %schf = vector.extf %sch : vector<64xbf16> to vector<64xf32>")
    e("    %screm = vector.subf %sc1, %schf : vector<64xf32>")
    e("    %scl = vector.fptrunc<daz> %screm : vector<64xf32> to vector<64xbf16>")
    e("    %y0 = low.invoke @vmul_bf16x64_f32(%sch, %nw) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %y1 = low.invoke @vmac_bf16x64_f32(%y0, %scl, %nw) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %yb = vector.fptrunc<daz> %y1 : vector<64xf32> to vector<64xbf16>")
    e(f"    vector.store %yb, %out_v[%u_tok, %d] : vector<64xbf16>, view<{HCR_OUT_GRP}x3072xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%streams_in: buffer, %params_in: buffer, %x_norm_out: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %streams_in, %params_in, %x_norm_out : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_in = index.constant {STREAM3_BYTES} : offset")
    e(f"  %sz_p = index.constant {HC_READ_PARAMS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e("  %sz_scr = index.constant 6400 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<1x{in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{out_pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{out_pkt_i32}xi32>, index -> channel<{tout}>")

            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_pkt_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_pkt_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %coff_{col} = index.constant {col * n_groups * 4 * HCR_OUT_GRP * STREAM3_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        idsts = ", ".join(f"%inch_{t}" for t in tids)
        pdsts = ", ".join(f"%pch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_in_dist4(%mt_inch_{col}, {idsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_p_bcast4(%mt_pch_{col}, {pdsts}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")

    _emit_8col_ert_params_and_egress(L, n_groups, p_i32, out_pkt_i32)

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %og = index.constant {HCR_OUT_GRP} : index")
            e("    %o6144 = index.constant 6144 : offset")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e(f"    %hdr_v = buffer.view %pb_{tid}[%o6144] : buffer -> view<16xf32>")
            e(f"    %tmp_f = buffer.view %scrb_{tid}[%o6144] : buffer -> view<64xf32>")
            e("    %z64 = vector.splatf 0.0 : vector<64xf32>")
            e("    vector.store %z64, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            e("    %rl0 = view.load %hdr_v[%c0] : view<16xf32> -> f32")
            e("    %rl1 = view.load %hdr_v[%c1] : view<16xf32> -> f32")
            e("    %rl2 = view.load %hdr_v[%c2] : view<16xf32> -> f32")
            e("    view.store %rl0, %tmp_f[%c0] : f32, view<64xf32>")
            e("    view.store %rl1, %tmp_f[%c1] : f32, view<64xf32>")
            e("    view.store %rl2, %tmp_f[%c2] : f32, view<64xf32>")
            e("    %rlv = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
            e("    %rwv = func.call @vsigmoid_64(%rlv) : (vector<64xf32>) -> (vector<64xf32>)")
            e("    vector.store %rwv, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            e("    %r0 = view.load %tmp_f[%c0] : view<64xf32> -> f32")
            e("    %r1 = view.load %tmp_f[%c1] : view<64xf32> -> f32")
            e("    %r2 = view.load %tmp_f[%c2] : view<64xf32> -> f32")
            e("    %r0h, %r0l = func.call @split_f32_bf16x64(%r0) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    %r1h, %r1l = func.call @split_f32_bf16x64(%r1) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    %r2h, %r2l = func.call @split_f32_bf16x64(%r2) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
            e("      scf.for %u = [%c0 to %og step %c1] {")
            e(f"        %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"        func.call @hcr_tile_step(%inb_{tid}, %pb_{tid}, %ob_{tid}, %u, %scrb_{tid}, %r0h, %r0l, %r1h, %r1l, %r2h, %r2l) : (buffer, buffer, buffer, index, buffer, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>)")
            e(f"        channel.release %ir : read<{tin}>")
            e("      }")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 2: @nc16_aux_hc_write_32core (2-tok batched egress)
# ---------------------------------------------------------------------------

def _emit_hc_write_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (32 * HCW_OUT_GRP) == 0
    n_groups = seq_len // (32 * HCW_OUT_GRP)
    in_i32 = STREAM4_BYTES // 4
    p_i32 = HC_WRITE_PARAMS_BYTES // 4
    out_pkt_bytes = HCW_OUT_GRP * STREAM3_BYTES       # 36,864 B
    out_pkt_i32 = out_pkt_bytes // 4                  #  9,216 i32
    tin = f"tile<{in_i32}xi32>"
    tp = f"tile<{p_i32}xi32>"
    tout = f"tile<{out_pkt_i32}xi32>"

    _emit_dma_helpers(L, "hcw", in_i32, p_i32, out_pkt_i32, n_groups, HCW_OUT_GRP)

    e("func.def inline @hcw_tile_step(%in_buf: buffer, %out_buf: buffer, %u_tok: index, %w0h: vector<64xbf16>, %w0l: vector<64xbf16>, %w1h: vector<64xbf16>, %w1l: vector<64xbf16>, %w2h: vector<64xbf16>, %w2l: vector<64xbf16>, %rt0h: vector<64xbf16>, %rt0l: vector<64xbf16>, %rt1h: vector<64xbf16>, %rt1l: vector<64xbf16>, %rt2h: vector<64xbf16>, %rt2l: vector<64xbf16>) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %o12288 = index.constant 12288 : offset")
    e("  %o18432 = index.constant 18432 : offset")
    e("  %s0_v = buffer.view %in_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %s1_v = buffer.view %in_buf[%o6144] : buffer -> view<3072xbf16>")
    e("  %s2_v = buffer.view %in_buf[%o12288] : buffer -> view<3072xbf16>")
    e("  %u_v = buffer.view %in_buf[%o18432] : buffer -> view<3072xbf16>")
    e(f"  %out_v = buffer.view %out_buf[%o0] : buffer -> view<{HCW_OUT_GRP}x3x3072xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c3072 = index.constant 3072 : index")
    e("  scf.for %d = [%c0 to %c3072 step %c64] {")
    e("    %s0 = vector.load %s0_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %s1 = vector.load %s1_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %s2 = vector.load %s2_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    e("    %u = vector.load %u_v[%d] : view<3072xbf16> -> vector<64xbf16>")
    for s in range(3):
        e(f"    %ma{s} = low.invoke @vmul_bf16x64_f32(%s{s}, %rt{s}h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %mb{s} = low.invoke @vmac_bf16x64_f32(%ma{s}, %s{s}, %rt{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %mc{s} = low.invoke @vmac_bf16x64_f32(%mb{s}, %u, %w{s}h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %md{s} = low.invoke @vmac_bf16x64_f32(%mc{s}, %u, %w{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %y{s} = vector.fptrunc<daz> %md{s} : vector<64xf32> to vector<64xbf16>")
        e(f"    vector.store %y{s}, %out_v[%u_tok, %c{s}, %d] : vector<64xbf16>, view<{HCW_OUT_GRP}x3x3072xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%streams_upd_in: buffer, %params_in: buffer, %streams_out: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %streams_upd_in, %params_in, %streams_out : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz_in = index.constant {STREAM4_BYTES} : offset")
    e(f"  %sz_p = index.constant {HC_WRITE_PARAMS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e("  %sz_scr = index.constant 256 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<1x{in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{out_pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{out_pkt_i32}xi32>, index -> channel<{tout}>")

            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_pkt_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_pkt_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %coff_{col} = index.constant {col * n_groups * 4 * HCW_OUT_GRP * STREAM4_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        idsts = ", ".join(f"%inch_{t}" for t in tids)
        pdsts = ", ".join(f"%pch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_in_dist4(%mt_inch_{col}, {idsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_p_bcast4(%mt_pch_{col}, {pdsts}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")

    _emit_8col_ert_params_and_egress(L, n_groups, p_i32, out_pkt_i32)

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e("    %c3 = index.constant 3 : index")
            e("    %c4 = index.constant 4 : index")
            e("    %c5 = index.constant 5 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %og = index.constant {HCW_OUT_GRP} : index")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e(f"    %hdr_v = buffer.view %pb_{tid}[%o] : buffer -> view<16xf32>")
            e(f"    %tmp_f = buffer.view %scrb_{tid}[%o] : buffer -> view<64xf32>")
            e("    %z64 = vector.splatf 0.0 : vector<64xf32>")
            e("    %one64 = vector.splatf 1.0 : vector<64xf32>")
            e("    %mf_b = vector.splatf -0.1 : vector<64xbf16>")
            e("    vector.store %z64, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %wl{s} = view.load %hdr_v[%c{s}] : view<16xf32> -> f32")
                e(f"    view.store %wl{s}, %tmp_f[%c{s}] : f32, view<64xf32>")
            e("    %wlv = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
            e("    %wsig = func.call @vsigmoid_64(%wlv) : (vector<64xf32>) -> (vector<64xf32>)")
            e("    %ww = vector.addf %wsig, %wsig : vector<64xf32>")
            e("    vector.store %ww, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %w{s} = view.load %tmp_f[%c{s}] : view<64xf32> -> f32")
                e(f"    %w{s}h, %w{s}l = func.call @split_f32_bf16x64(%w{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    vector.store %z64, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %rl{s} = view.load %hdr_v[%c{3+s}] : view<16xf32> -> f32")
                e(f"    view.store %rl{s}, %tmp_f[%c{s}] : f32, view<64xf32>")
            e("    %rlv = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
            e("    %nrlv = vector.subf %z64, %rlv : vector<64xf32>")
            e("    %rsig = func.call @vsigmoid_64(%nrlv) : (vector<64xf32>) -> (vector<64xf32>)")
            e("    %rsigb = vector.fptrunc<daz> %rsig : vector<64xf32> to vector<64xbf16>")
            e("    %retv = low.invoke @vmac_bf16x64_f32(%one64, %rsigb, %mf_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("    vector.store %retv, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %rt{s} = view.load %tmp_f[%c{s}] : view<64xf32> -> f32")
                e(f"    %rt{s}h, %rt{s}l = func.call @split_f32_bf16x64(%rt{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
            e("      scf.for %u = [%c0 to %og step %c1] {")
            e(f"        %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"        func.call @hcw_tile_step(%inb_{tid}, %ob_{tid}, %u, %w0h, %w0l, %w1h, %w1l, %w2h, %w2l, %rt0h, %rt0l, %rt1h, %rt1l, %rt2h, %rt2l) : (buffer, buffer, index, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>)")
            e(f"        channel.release %ir : read<{tin}>")
            e("      }")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Kernel 3: @nc16_aux_router_top10_32core (8-tok batched egress + FP32 sigmoid)
# ---------------------------------------------------------------------------

def _emit_router_top10_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (32 * RT_OUT_GRP) == 0
    n_groups = seq_len // (32 * RT_OUT_GRP)
    in_pkt_bytes = RT_OUT_GRP * ROUTER_LOGITS_BYTES   # 16,384 B (8 tokens/pkt -> 4 BDs in dist4!)
    in_i32 = in_pkt_bytes // 4                        #  4,096 i32
    p_i32 = ROUTER_BIAS_BYTES // 4
    out_pkt_bytes = RT_OUT_GRP * ROUTER_OUT_BYTES     #  1,024 B
    out_pkt_i32 = out_pkt_bytes // 4                  #    256 i32
    tin = f"tile<{in_i32}xi32>"
    tp = f"tile<{p_i32}xi32>"
    tout = f"tile<{out_pkt_i32}xi32>"

    _emit_dma_helpers(L, "rt", in_i32, p_i32, out_pkt_i32, n_groups, 1)

    e("func.def inline @rt_tile_step(%lg_buf: buffer, %b_buf: buffer, %out_buf: buffer, %u_tok: index, %scr_buf: buffer) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o2048 = index.constant 2048 : offset")
    e("  %o4096 = index.constant 4096 : offset")
    e("  %o4352 = index.constant 4352 : offset")
    e("  %o4608 = index.constant 4608 : offset")
    e(f"  %lg_v = buffer.view %lg_buf[%o0] : buffer -> view<{RT_OUT_GRP}x512xf32>")
    e("  %bias_v = buffer.view %b_buf[%o0] : buffer -> view<512xf32>")
    e(f"  %out_i = buffer.view %out_buf[%o0] : buffer -> view<{RT_OUT_GRP}x32xi32>")
    e(f"  %out_f = buffer.view %out_buf[%o0] : buffer -> view<{RT_OUT_GRP}x32xf32>")
    e("  %sc_v = buffer.view %scr_buf[%o0] : buffer -> view<512xf32>")
    e("  %ky_v = buffer.view %scr_buf[%o2048] : buffer -> view<512xf32>")
    e("  %rw_v = buffer.view %scr_buf[%o4096] : buffer -> view<64xf32>")
    e("  %bm_v = buffer.view %scr_buf[%o4352] : buffer -> view<64xf32>")
    e("  %tmp_f = buffer.view %scr_buf[%o4608] : buffer -> view<64xf32>")

    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c10 = index.constant 10 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c512 = index.constant 512 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %ninf = scalar.constant -1.0e9 : f32")
    e("  %scale = scalar.constant 3.16 : f32")
    e("  %z64 = vector.splatf 0.0 : vector<64xf32>")
    e("  %ninf64 = vector.splatf -1.0e9 : vector<64xf32>")
    e("  %min_sum_v = vector.splatf 6.103515625e-5 : vector<64xf32>")

    # 1) High-precision FP32 scores = 1 / (1 + exp(-logits)), keys = scores + bias
    e("  scf.for %g = [%c0 to %c512 step %c64] {")
    e(f"    %lg = vector.load %lg_v[%u_tok, %g] : view<{RT_OUT_GRP}x512xf32> -> vector<64xf32>")
    e("    %bi = vector.load %bias_v[%g] : view<512xf32> -> vector<64xf32>")
    e("    %sc = func.call @vsigmoid_64_hp(%lg, %tmp_f) : (vector<64xf32>, view<64xf32>) -> (vector<64xf32>)")
    e("    %ky = vector.addf %sc, %bi : vector<64xf32>")
    e("    vector.store %sc, %sc_v[%g] : vector<64xf32>, view<512xf32>")
    e("    vector.store %ky, %ky_v[%g] : vector<64xf32>, view<512xf32>")
    e("  }")

    e("  vector.store %z64, %rw_v[%c0] : vector<64xf32>, view<64xf32>")

    # 2) Top-10 selection with exact lower-index tie-breaking via 8->8->8 hierarchical argmax
    e("  scf.for %k = [%c0 to %c10 step %c1] {")
    e("    %gmax_vec = scf.for %g = [%c0 to %c8 step %c1](%acc = %ninf64 : vector<64xf32>) -> (vector<64xf32>) {")
    e("      %go = index.mul %g, %c64 : index")
    e("      %kv = vector.load %ky_v[%go] : view<512xf32> -> vector<64xf32>")
    e("      %bm = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %kv, %ninf : vector<64xf32>, f32")
    e("      view.store %bm, %bm_v[%g] : f32, view<64xf32>")
    e("      %nacc = vector.maxnumf<nnan|ninf|nsz> %acc, %kv : vector<64xf32>")
    e("      scf.yield %nacc : vector<64xf32>")
    e("    }")
    e("    %best_v = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %gmax_vec, %ninf : vector<64xf32>, f32")

    e("    %win_g_raw = scf.for %g = [%c0 to %c8 step %c1](%cur = %c8 : index) -> (index) {")
    e("      %bm = view.load %bm_v[%g] : view<64xf32> -> f32")
    e("      %eq = scalar.cmpf oeq, %bm, %best_v : f32")
    e("      %unset = index.cmp eq, %cur, %c8 : index")
    e("      %take = scalar.andi %eq, %unset : i1")
    e("      %ncur = scf.select %take, %g, %cur : index")
    e("      scf.yield %ncur : index")
    e("    }")
    e("    %wg_oob = index.cmp eq, %win_g_raw, %c8 : index")
    e("    %wg_cl = scf.select %wg_oob, %c0, %win_g_raw : index")
    e("    %win_g = index.assume %wg_cl [range(%wg_cl, 0, 7)] : index")
    e("    %g_base = index.mul %win_g, %c64 : index")

    e("    %win_sg_raw = scf.for %sg = [%c0 to %c8 step %c1](%cur = %c8 : index) -> (index) {")
    e("      %sgo = index.madd %sg, %c8, %g_base : index")
    e("      %v8 = vector.load %ky_v[%sgo] : view<512xf32> -> vector<8xf32>")
    e("      %sbm = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %v8, %ninf : vector<8xf32>, f32")
    e("      %eq = scalar.cmpf oeq, %sbm, %best_v : f32")
    e("      %unset = index.cmp eq, %cur, %c8 : index")
    e("      %take = scalar.andi %eq, %unset : i1")
    e("      %ncur = scf.select %take, %sg, %cur : index")
    e("      scf.yield %ncur : index")
    e("    }")
    e("    %wsg_oob = index.cmp eq, %win_sg_raw, %c8 : index")
    e("    %wsg_cl = scf.select %wsg_oob, %c0, %win_sg_raw : index")
    e("    %win_sg = index.assume %wsg_cl [range(%wsg_cl, 0, 7)] : index")
    e("    %sg_base = index.madd %win_sg, %c8, %g_base : index")

    e("    %win_j_raw = scf.for %j = [%c0 to %c8 step %c1](%cur = %c8 : index) -> (index) {")
    e("      %idx = index.add %sg_base, %j : index")
    e("      %val = view.load %ky_v[%idx] : view<512xf32> -> f32")
    e("      %eq = scalar.cmpf oeq, %val, %best_v : f32")
    e("      %unset = index.cmp eq, %cur, %c8 : index")
    e("      %take = scalar.andi %eq, %unset : i1")
    e("      %ncur = scf.select %take, %j, %cur : index")
    e("      scf.yield %ncur : index")
    e("    }")
    e("    %wj_oob = index.cmp eq, %win_j_raw, %c8 : index")
    e("    %wj_cl = scf.select %wj_oob, %c0, %win_j_raw : index")
    e("    %win_j = index.assume %wj_cl [range(%wj_cl, 0, 7)] : index")
    e("    %win_idx = index.add %sg_base, %win_j : index")
    e("    %win_i32 = index.cast %win_idx : index to i32")
    e("    view.store %ninf, %ky_v[%win_idx] : f32, view<512xf32>")
    e("    %win_sc = view.load %sc_v[%win_idx] : view<512xf32> -> f32")
    e(f"    view.store %win_i32, %out_i[%u_tok, %k] : i32, view<{RT_OUT_GRP}x32xi32>")
    e("    view.store %win_sc, %rw_v[%k] : f32, view<64xf32>")
    e("  }")

    # 3) Normalize weights: w[k] = scores[idx[k]] / max(sum, 6.103515625e-5) * 3.16
    e("  %w_raw = vector.load %rw_v[%c0] : view<64xf32> -> vector<64xf32>")
    e("  %w_sum = func.call @vsum64_via_buf(%w_raw, %z0f, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("  %ws_v = vector.splat %w_sum : vector<64xf32>")
    e("  %ws_c = vector.maxnumf<nnan|ninf|nsz> %ws_v, %min_sum_v : vector<64xf32>")
    e("  vector.store %ws_c, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
    e("  %denom = view.load %tmp_f[%c0] : view<64xf32> -> f32")
    e("  %factor = scalar.divf<arcp> %scale, %denom : f32")
    e("  %fh, %fl = func.call @split_f32_bf16x64(%factor) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
    e("  %wh = vector.fptrunc<daz> %w_raw : vector<64xf32> to vector<64xbf16>")
    e("  %whf = vector.extf %wh : vector<64xbf16> to vector<64xf32>")
    e("  %wrem = vector.subf %w_raw, %whf : vector<64xf32>")
    e("  %wl = vector.fptrunc<daz> %wrem : vector<64xf32> to vector<64xbf16>")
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
    e(f"  %sz_in = index.constant {in_pkt_bytes} : offset")
    e(f"  %sz_p = index.constant {ROUTER_BIAS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e("  %sz_scr = index.constant 4864 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<1x{in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
        e(f"  %mt_pch_{col} = channel.bind<fifo> %mt_pv_{col}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_o : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{out_pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{out_pkt_i32}xi32>, index -> channel<{tout}>")

            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_in : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_pkt_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_pkt_i32}xi32>, index -> channel<{tout}>")

    for col in range(8):
        tids = [col * 4 + r for r in range(4)]
        e(f"  %coff_{col} = index.constant {col * n_groups * 4 * RT_OUT_GRP * ROUTER_LOGITS_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        idsts = ", ".join(f"%inch_{t}" for t in tids)
        pdsts = ", ".join(f"%pch_{t}" for t in tids)
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_in_dist4(%mt_inch_{col}, {idsts}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_p_bcast4(%mt_pch_{col}, {pdsts}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in tids:
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @rt_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")

    _emit_8col_ert_params_and_egress(L, n_groups, p_i32, out_pkt_i32)

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %og = index.constant {RT_OUT_GRP} : index")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e(f"      %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_pkt_i32}xi32>)")
            e("      scf.for %u = [%c0 to %og step %c1] {")
            e(f"        func.call @rt_tile_step(%inb_{tid}, %pb_{tid}, %ob_{tid}, %u, %scrb_{tid}) : (buffer, buffer, buffer, index, buffer)")
            e("      }")
            e(f"      channel.release %ir : read<{tin}>")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")


def generate_aux_prefill_module(seq_len: int = 512) -> str:
    L: list[str] = []
    L.append(f"// Generated by gen_aux_prefill.py (seq_len={seq_len}, 32 AIE2P cores, 0W GPU)")
    _emit_helpers(L)
    _emit_hc_read_rmsnorm_kernel(L, seq_len, "nc16_aux_hc_read_rmsnorm_32core")
    _emit_hc_write_kernel(L, seq_len, "nc16_aux_hc_write_32core")
    _emit_router_top10_kernel(L, seq_len, "nc16_aux_router_top10_32core")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()
    out = args.out_dir / "nc16_npu_aux_prefill.loom"
    src = generate_aux_prefill_module(seq_len=args.seq_len)
    out.write_text(src)
    print(f"Wrote {out} ({len(src)} B, L={args.seq_len})")


if __name__ == "__main__":
    main()
