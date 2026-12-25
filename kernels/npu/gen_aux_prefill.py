#!/usr/bin/env python3
"""
Generate ultra-fast AIE2P NPU prefill auxiliary kernels for NemoChonk-Nano-95B-A7B
so zero host/GPU round-trips occur between sublayers:

  1. @nc16_aux_hc_read_rmsnorm_32core(%streams_in, %params_in, %x_norm_out)
       Standalone 3-stream wide residual read + RMSNorm (sublayer 0 entry, dim=3072, eps=1e-5).
       16-core (8-col x 2-row) zero-ERT-barrier 16-S2MM streaming (cap=2 MemTile ingress+egress).

  2. @nc16_aux_hc_write_32core(%streams_upd_in, %params_in, %streams_out)
       Standalone 3-stream wide residual write (final sublayer 71 exit, dim=3072).
       16-core (8-col x 2-row) zero-ERT-barrier 16-S2MM streaming.

  3. @nc16_aux_router_top10_32core(%logits_in, %bias_in, %top10_out)
       32-core 512-expert MoE router top-10 with exact lower-index tie-break, IEEE-754 bit-hack
       pow2 + degree-4 Horner FP32 sigmoid + cached 8-group max (17 vs 80 reductions, 100% exact).

  4. @nc16_aux_hc_write_read_rmsnorm_32core(%streams_upd_in, %params_in, %fused_out)
       Fused 3-stream write + next-sublayer read + RMSNorm (43 transitions, -27.3% DRAM, 1 dispatch!):
       16-core (8-col x 2-row) zero-ERT-barrier 16-S2MM streaming, 2-half cap=2 input, 54.3 KB SRAM.

  5. @nc16_aux_hc_write_dual_read_rmsnorm_32core(%streams_upd_in, %params_in, %fused_out)
       Fused 3-stream write + MoE dual read + RMSNorm (x_norm_moe & x_norm_shortcut, 28 transitions,
       -40.0% DRAM, 1 dispatch instead of 3!), 16-core zero-ERT-barrier 16-S2MM streaming, 54.3 KB SRAM.

Why 8-col x 2-row (16 cores) for memory-bound HC kernels:
  - A single AIE2P core computes HCWR at 0.83 us/tok -> 16 cores = 0.052 us/tok (13x faster than
    the 0.70 us/tok 70 GB/s DRAM floor!).
  - 2 compute rows per column match the 2 hardware Shim S2MM channels per column 1-to-1, enabling
    16 independent flat `scf.for` streaming Shim egress DMAs with cap=2 double-buffered MemTile
    FIFOs and ZERO unrolled ERT barriers (scales cleanly to L=512, 2048, 16384+ with constant code!).
"""
from __future__ import annotations

import argparse
import pathlib
import numpy as np

HIDDEN = 3072
HALF_HIDDEN = HIDDEN // 2                       # 1,536
N_STREAMS = 3
RMS_EPS = 1e-5
MAX_FORGET = 0.1
N_EXP = 512
TOPK = 10
ROUTE_SCALE = 3.16
MIN_ROUTE_SUM = 6.103515625e-5

# Per-token packet byte sizes (all exact 64-byte multiples!)
STREAM3_BYTES = N_STREAMS * HIDDEN * 2                  # 18,432 B (4,608 i32)
STREAM4_BYTES = (N_STREAMS + 1) * HIDDEN * 2            # 24,576 B (6,144 i32)
HALF_STREAM4_BYTES = (N_STREAMS + 1) * HALF_HIDDEN * 2  # 12,288 B (3,072 i32)
HIDDEN_BF16_BYTES = HIDDEN * 2                          #  6,144 B (1,536 i32)
HC_READ_PARAMS_BYTES = HIDDEN_BF16_BYTES + 64           #  6,208 B (1,552 i32)
HC_WRITE_PARAMS_BYTES = 64                              #     64 B (   16 i32)
HCWR_PARAMS_BYTES = HIDDEN_BF16_BYTES + 64              #  6,208 B (1,552 i32)
HCW2R_PARAMS_BYTES = 2 * HIDDEN_BF16_BYTES + 64         # 12,352 B (3,088 i32)
ROUTER_LOGITS_BYTES = N_EXP * 4                         #  2,048 B (  512 i32)
ROUTER_BIAS_BYTES = N_EXP * 4                           #  2,048 B (  512 i32)
ROUTER_OUT_BYTES = 128                                  #    128 B (   32 i32)

# Output batching factors per tile egress packet
HCR_OUT_GRP = 4   # 4 * 6,144  = 24,576 B/pkt (16 tiles -> requires T %  64 == 0)
HCW_OUT_GRP = 2   # 2 * 18,432 = 36,864 B/pkt (16 tiles -> requires T %  32 == 0)
RT_OUT_GRP = 8    # 8 * 128    =  1,024 B/pkt (32 tiles -> requires T % 256 == 0)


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
    """Pack streams [T, 3, 3072] -> [8 cols, n_grp, 2 rows, HCR_OUT_GRP, 3, 3072] BF16 bytes."""
    T, S, D = streams_f32.shape
    assert T % (16 * HCR_OUT_GRP) == 0 and S == N_STREAMS and D == HIDDEN
    ng = T // (16 * HCR_OUT_GRP)
    bf = f32_to_bf16_u16(streams_f32).reshape(ng, 8, 2, HCR_OUT_GRP, S, D).transpose(1, 0, 2, 3, 4, 5)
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
    """Unpack [16 tiles, n_grp, HCR_OUT_GRP, 3072] BF16 -> [T, 3072] f32."""
    ng = T // (16 * HCR_OUT_GRP)
    arr = raw_u8.view(np.uint16).reshape(16, ng, HCR_OUT_GRP, HIDDEN).transpose(1, 0, 2, 3)
    return bf16_u16_to_f32(arr.reshape(T, HIDDEN))


def pack_hc_write_inputs(streams_f32: np.ndarray, update_f32: np.ndarray) -> np.ndarray:
    """Pack streams[T, 3, 3072] + update[T, 3072] -> [8 cols, n_grp, 2 rows, HCW_OUT_GRP, 4, 3072] BF16."""
    T, S, D = streams_f32.shape
    assert T % (16 * HCW_OUT_GRP) == 0 and S == N_STREAMS and D == HIDDEN and update_f32.shape == (T, D)
    ng = T // (16 * HCW_OUT_GRP)
    stacked = np.concatenate([streams_f32, update_f32[:, None, :]], axis=1)
    bf = f32_to_bf16_u16(stacked).reshape(ng, 8, 2, HCW_OUT_GRP, 4, D).transpose(1, 0, 2, 3, 4, 5)
    return np.ascontiguousarray(bf).view(np.uint8).ravel()


def pack_hc_write_params(write_logit_f32: np.ndarray, retention_logit_f32: np.ndarray) -> np.ndarray:
    assert write_logit_f32.shape == (N_STREAMS,) and retention_logit_f32.shape == (N_STREAMS,)
    hdr = np.zeros(16, dtype=np.float32)
    hdr[0:3] = write_logit_f32.astype(np.float32)
    hdr[3:6] = retention_logit_f32.astype(np.float32)
    return hdr.view(np.uint8).copy()


def unpack_hc_write_out(raw_u8: np.ndarray, T: int) -> np.ndarray:
    """Unpack [16 tiles, n_grp, HCW_OUT_GRP, 3, 3072] BF16 -> [T, 3, 3072] f32."""
    ng = T // (16 * HCW_OUT_GRP)
    arr = raw_u8.view(np.uint16).reshape(16, ng, HCW_OUT_GRP, N_STREAMS, HIDDEN).transpose(1, 0, 2, 3, 4)
    return bf16_u16_to_f32(arr.reshape(T, N_STREAMS, HIDDEN))


def pack_hc_fused_inputs(streams_f32: np.ndarray, update_f32: np.ndarray) -> np.ndarray:
    """Pack streams[T, 3, 3072] + update[T, 3072] -> [8 cols, T/16, 2 rows, 2 halves, 4, 1536] BF16."""
    T, S, D = streams_f32.shape
    assert T % 16 == 0 and S == N_STREAMS and D == HIDDEN and update_f32.shape == (T, D)
    ng = T // 16
    stacked = np.concatenate([streams_f32, update_f32[:, None, :]], axis=1)
    bf = f32_to_bf16_u16(stacked).reshape(ng, 8, 2, 4, 2, HALF_HIDDEN).transpose(1, 0, 2, 4, 3, 5)
    return np.ascontiguousarray(bf).view(np.uint8).ravel()


def pack_hcwr_params(
    write_logit_f32: np.ndarray,
    retention_logit_f32: np.ndarray,
    read_logit_f32: np.ndarray,
    norm_w_f32: np.ndarray,
) -> np.ndarray:
    assert write_logit_f32.shape == (3,) and retention_logit_f32.shape == (3,)
    assert read_logit_f32.shape == (3,) and norm_w_f32.shape == (HIDDEN,)
    out = np.zeros(HCWR_PARAMS_BYTES, dtype=np.uint8)
    out[:HIDDEN_BF16_BYTES] = f32_to_bf16_u16(norm_w_f32).view(np.uint8)
    hdr = np.zeros(16, dtype=np.float32)
    hdr[0:3] = write_logit_f32.astype(np.float32)
    hdr[3:6] = retention_logit_f32.astype(np.float32)
    hdr[6:9] = read_logit_f32.astype(np.float32)
    out[HIDDEN_BF16_BYTES:] = hdr.view(np.uint8)
    return out


def pack_hcw2r_params(
    write_logit_f32: np.ndarray,
    retention_logit_f32: np.ndarray,
    read_logit_a_f32: np.ndarray,
    norm_w_a_f32: np.ndarray,
    read_logit_b_f32: np.ndarray,
    norm_w_b_f32: np.ndarray,
) -> np.ndarray:
    assert write_logit_f32.shape == (3,) and retention_logit_f32.shape == (3,)
    assert read_logit_a_f32.shape == (3,) and read_logit_b_f32.shape == (3,)
    assert norm_w_a_f32.shape == (HIDDEN,) and norm_w_b_f32.shape == (HIDDEN,)
    out = np.zeros(HCW2R_PARAMS_BYTES, dtype=np.uint8)
    out[:HIDDEN_BF16_BYTES] = f32_to_bf16_u16(norm_w_a_f32).view(np.uint8)
    out[HIDDEN_BF16_BYTES : 2 * HIDDEN_BF16_BYTES] = f32_to_bf16_u16(norm_w_b_f32).view(np.uint8)
    hdr = np.zeros(16, dtype=np.float32)
    hdr[0:3] = write_logit_f32.astype(np.float32)
    hdr[3:6] = retention_logit_f32.astype(np.float32)
    hdr[6:9] = read_logit_a_f32.astype(np.float32)
    hdr[9:12] = read_logit_b_f32.astype(np.float32)
    out[2 * HIDDEN_BF16_BYTES :] = hdr.view(np.uint8)
    return out


def unpack_hcwr_out(raw_u8: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack [16 tiles, T/16, 4, 3072] BF16 -> (streams' [T, 3, 3072], x_norm [T, 3072]) f32."""
    ng = T // 16
    arr = bf16_u16_to_f32(raw_u8.view(np.uint16).reshape(16, ng, 4, HIDDEN).transpose(1, 0, 2, 3).reshape(T, 4, HIDDEN))
    return arr[:, :3, :].copy(), arr[:, 3, :].copy()


def unpack_hcw2r_out(raw_u8: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack [16 tiles, T/16, 5, 3072] BF16 -> (streams' [T, 3, 3072], x_norm_a, x_norm_b) f32."""
    ng = T // 16
    arr = bf16_u16_to_f32(raw_u8.view(np.uint16).reshape(16, ng, 5, HIDDEN).transpose(1, 0, 2, 3).reshape(T, 5, HIDDEN))
    return arr[:, :3, :].copy(), arr[:, 3, :].copy(), arr[:, 4, :].copy()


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
# Shared AIE2P Low-IR & Fast Vector Math Helpers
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
    e("low.func.def inline target<amd.xdna.aie2p.core>(@tile) @set_rne() asm {")
    e("  set.rounding 12")
    e("  return")
    e("}")
    e("")
    e("low.func.def noinline target<amd.xdna.aie2p.core>(@tile) @vsigmoid_64_low(%x: reg<aie2p.mbms x4>, %half: reg<aie2p.vec256 x4>, %one: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {")
    e("  set.rounding 12")
    e("  %xlo = slice %x[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %xhi = slice %x[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %xblo = vconv.bf16.fp32 %xlo")
    e("  %xbhi = vconv.bf16.fp32 %xhi")
    e("  %xb = concat(%xblo, %xbhi) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %ctrl = mova.i32 60")
    e("  %xh = mmul.bf16bf16.m8n8k1 %xb, %half, %ctrl")
    e("  %q0 = slice %xh[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %q1 = slice %xh[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %q2 = slice %xh[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %q3 = slice %xh[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
    e("  %t0 = vtanh.bf16x16 %q0")
    e("  %t1 = vtanh.bf16x16 %q1")
    e("  %t2 = vtanh.bf16x16 %q2")
    e("  %t3 = vtanh.bf16x16 %q3")
    e("  %th01 = concat(%t0, %t1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %th23 = concat(%t2, %t3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>")
    e("  %th = concat(%th01, %th23) : (reg<aie2p.vec256 x2>, reg<aie2p.vec256 x2>) -> reg<aie2p.vec256 x4>")
    e("  %acc0 = mmul.bf16bf16.m8n8k1 %one, %half, %ctrl")
    e("  %sig = mma.bf16bf16.m8n8k1 %acc0, %th, %half, %ctrl")
    e("  return %sig")
    e("}")
    e("")

    e("func.def inline @vsigmoid_64(%x: vector<64xf32>) -> (vector<64xf32>) {")
    e("  %half = vector.splatf 0.5 : vector<64xbf16>")
    e("  %one = vector.splatf 1.0 : vector<64xbf16>")
    e("  %sig = low.invoke @vsigmoid_64_low(%x, %half, %one) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("  func.return %sig : vector<64xf32>")
    e("}")
    e("")

    e("func.def inline @vsigmoid_64_hp(%x: vector<64xf32>, %scratch: view<64xf32>) -> (vector<64xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c16 = index.constant 16 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %one_s = scalar.constant 1.0 : f32")
    e("  %z0 = vector.splatf 0.0 : vector<64xf32>")
    e("  %cmin = vector.splatf -40.0 : vector<64xf32>")
    e("  %cmax = vector.splatf 40.0 : vector<64xf32>")
    e("  %nx_raw = vector.subf %z0, %x : vector<64xf32>")
    e("  %nx1 = vector.maxnumf<nnan|ninf|nsz> %nx_raw, %cmin : vector<64xf32>")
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
    e("  %s01 = vector.maxnumf<nnan|ninf|nsz> %q0, %q1 : vector<16xf32>")
    e("  %s23 = vector.maxnumf<nnan|ninf|nsz> %q2, %q3 : vector<16xf32>")
    e("  %s16 = vector.maxnumf<nnan|ninf|nsz> %s01, %s23 : vector<16xf32>")
    e("  vector.store %s16, %scratch[%c0] : vector<16xf32>, view<64xf32>")
    e("  %r0 = vector.load %scratch[%c0] : view<64xf32> -> vector<4xf32>")
    e("  %r1 = vector.load %scratch[%c4] : view<64xf32> -> vector<4xf32>")
    e("  %r2 = vector.load %scratch[%c8] : view<64xf32> -> vector<4xf32>")
    e("  %r3 = vector.load %scratch[%c12] : view<64xf32> -> vector<4xf32>")
    e("  %t01 = vector.maxnumf<nnan|ninf|nsz> %r0, %r1 : vector<4xf32>")
    e("  %t23 = vector.maxnumf<nnan|ninf|nsz> %r2, %r3 : vector<4xf32>")
    e("  %s4 = vector.maxnumf<nnan|ninf|nsz> %t01, %t23 : vector<4xf32>")
    e("  %res = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %s4, %init : vector<4xf32>, f32")
    e("  func.return %res : f32")
    e("}")
    e("")

    e("func.def noinline @rmsnorm_inplace_3072(%mix_v: view<3072xbf16>, %nw_v: view<3072xbf16>, %ss_vec: vector<64xf32>, %tmp_f: view<64xf32>) {")
    e("  %c0 = index.constant 0 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c3072 = index.constant 3072 : index")
    e("  %z0f = scalar.constant 0.0 : f32")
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
    e("    %sch = low.invoke @vtrunc_f32x64_bf16(%sc1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %schf = low.invoke @vext_bf16x64_f32(%sch) : (vector<64xbf16>) -> (vector<64xf32>)")
    e("    %screm = vector.subf %sc1, %schf : vector<64xf32>")
    e("    %scl = low.invoke @vtrunc_f32x64_bf16(%screm) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    %y0 = low.invoke @vmul_bf16x64_f32(%sch, %nw) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %y1 = low.invoke @vmac_bf16x64_f32(%y0, %scl, %nw) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %yb = low.invoke @vtrunc_f32x64_bf16(%y1) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %yb, %mix_v[%d] : vector<64xbf16>, view<3072xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Zero-ERT-Barrier 16-Core (8-Col x 2-Row) 16-S2MM Streaming DMA Helpers
# ---------------------------------------------------------------------------

def _emit_dma_helpers_16core(
    L: list[str],
    prefix: str,
    in_i32: int,
    p_i32: int,
    out_pkt_i32: int,
    n_groups: int,
    in_rep: int,
) -> None:
    e = L.append
    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_pkt_i32}xi32>"
    in_bytes = in_i32 * 4
    out_bytes = out_pkt_i32 * 4
    total_in_col = n_groups * 2 * in_rep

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
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{prefix}_in_dist2(%src: channel<{tin}>, %d0: channel<{tin}>, %d1: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_groups} : index")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    if in_rep == 1:
        for r in range(2):
            e(f"    %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"    %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
            e(f"    channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
    else:
        e(f"    %ir = index.constant {in_rep} : index")
        for r in range(2):
            e(f"    scf.for %u{r} = [%c0 to %ir step %c1] {{")
            e(f"      %r{r}, %sv{r} = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            e(f"      %w{r}, %dv{r} = channel.reserve %d{r} : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
            e(f"      channel.copy %r{r} -> %w{r} : read<{tin}>, write<{tin}>")
            e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{prefix}_p_bcast2(%src: channel<{tp}>, %d0: channel<{tp}>, %d1: channel<{tp}>) {{")
    e(f"  %r, %sv = channel.acquire %src : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
    e(f"  %r0, %r1 = channel.fanout %r : read<{tp}> -> (read<{tp}>, read<{tp}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tp}> -> (write<{tp}>, view<{p_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tp}>, write<{tp}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tp}>, write<{tp}>")
    e("  func.return")
    e("}")
    e("")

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

    # Independent streaming per-row Shim S2MM egress (16 concurrent DMAs across 8 cols x 2 S2MM!)
    e(f"func.def inline @{prefix}_out_egress(%dst: buffer, %base: offset, %src: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %ng = index.constant {n_groups} : index")
    e(f"  %stride = index.constant {out_bytes} : offset")
    e("  scf.for %g = [%c0 to %ng step %c1] {")
    e("    %rel = index.scale %g, %stride : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_pkt_i32}xi32>)")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_pkt_i32}xi32>")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_pkt_i32}xi32> to view<{out_pkt_i32}xi32> -> kernel.async.token")
    e("    %grp = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def _emit_1shot_params_ert(L: list[str], p_i32: int) -> None:
    """Tiny 1-shot 8-col params ingress (8 BDs total regardless of seq_len -> ZERO ERT overflow!)."""
    e = L.append
    tp = f"tile<{p_i32}xi32>"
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


# ---------------------------------------------------------------------------
# Kernel 1: @nc16_aux_hc_read_rmsnorm_32core (16-core zero-ERT streaming)
# ---------------------------------------------------------------------------

def _emit_hc_read_rmsnorm_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (16 * HCR_OUT_GRP) == 0
    n_groups = seq_len // (16 * HCR_OUT_GRP)
    in_i32 = STREAM3_BYTES // 4
    p_i32 = HC_READ_PARAMS_BYTES // 4
    out_pkt_bytes = HCR_OUT_GRP * HIDDEN_BF16_BYTES
    out_pkt_i32 = out_pkt_bytes // 4
    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_pkt_i32}xi32>"

    _emit_dma_helpers_16core(L, "hcr", in_i32, p_i32, out_pkt_i32, n_groups, HCR_OUT_GRP)

    e("func.def inline @hcr_tile_step(%in_buf: buffer, %p_buf: buffer, %out_buf: buffer, %u_tok: index, %scr_buf: buffer, %r0h: vector<64xbf16>, %r0l: vector<64xbf16>, %r1h: vector<64xbf16>, %r1l: vector<64xbf16>, %r2h: vector<64xbf16>, %r2l: vector<64xbf16>) {")
    e("  %o0 = index.constant 0 : offset")
    e("  %o6144 = index.constant 6144 : offset")
    e("  %o12288 = index.constant 12288 : offset")
    e("  %s0_v = buffer.view %in_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %s1_v = buffer.view %in_buf[%o6144] : buffer -> view<3072xbf16>")
    e("  %s2_v = buffer.view %in_buf[%o12288] : buffer -> view<3072xbf16>")
    e("  %nw_v = buffer.view %p_buf[%o0] : buffer -> view<3072xbf16>")
    e("  %u_off = index.scale %u_tok, %o6144 : index, offset -> offset")
    e("  %mix_v = buffer.view %out_buf[%u_off] : buffer -> view<3072xbf16>")
    e("  %tmp_f = buffer.view %scr_buf[%o0] : buffer -> view<64xf32>")
    e("  %c0 = index.constant 0 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c3072 = index.constant 3072 : index")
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
    e("    %mb = low.invoke @vtrunc_f32x64_bf16(%m5) : (vector<64xf32>) -> (vector<64xbf16>)")
    e("    vector.store %mb, %mix_v[%d] : vector<64xbf16>, view<3072xbf16>")
    e("    %nacc = low.invoke @vmac_bf16x64_f32(%acc, %mb, %mb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    scf.yield %nacc : vector<64xf32>")
    e("  }")
    e("  func.call @rmsnorm_inplace_3072(%mix_v, %nw_v, %ss_vec, %tmp_f) : (view<3072xbf16>, view<3072xbf16>, vector<64xf32>, view<64xf32>)")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%streams_in: buffer, %params_in: buffer, %x_norm_out: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %streams_in, %params_in, %x_norm_out : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {STREAM3_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * STREAM3_BYTES} : offset")
    e(f"  %sz_p = index.constant {HC_READ_PARAMS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")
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
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_pkt_i32}xi32>, index -> channel<{tout}>")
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

    _emit_1shot_params_ert(L, p_i32)

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * n_groups * 2 * HCR_OUT_GRP * STREAM3_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_in_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_p_bcast2(%mt_pch_{col}, %pch_{t0}, %pch_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_groups * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcr_out_egress(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %og = index.constant {HCR_OUT_GRP} : index")
            e("    %o6144 = index.constant 6144 : offset")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e(f"    %hdr_v = buffer.view %pb_{tid}[%o6144] : buffer -> view<16xf32>")
            e(f"    %tmp_f = buffer.view %scrb_{tid}[%o] : buffer -> view<64xf32>")
            e("    %z64 = vector.splatf 0.0 : vector<64xf32>")
            e("    vector.store %z64, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %rl{s} = view.load %hdr_v[%c{s}] : view<16xf32> -> f32")
                e(f"    view.store %rl{s}, %tmp_f[%c{s}] : f32, view<64xf32>")
            e("    %rlv = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
            e("    %rwv = func.call @vsigmoid_64(%rlv) : (vector<64xf32>) -> (vector<64xf32>)")
            e("    vector.store %rwv, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %r{s} = view.load %tmp_f[%c{s}] : view<64xf32> -> f32")
                e(f"    %r{s}h, %r{s}l = func.call @split_f32_bf16x64(%r{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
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
# Kernel 2: @nc16_aux_hc_write_32core (16-core zero-ERT streaming)
# ---------------------------------------------------------------------------

def _emit_hc_write_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (16 * HCW_OUT_GRP) == 0
    n_groups = seq_len // (16 * HCW_OUT_GRP)
    in_i32 = STREAM4_BYTES // 4
    p_i32 = HC_WRITE_PARAMS_BYTES // 4
    out_pkt_bytes = HCW_OUT_GRP * STREAM3_BYTES
    out_pkt_i32 = out_pkt_bytes // 4
    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_pkt_i32}xi32>"

    _emit_dma_helpers_16core(L, "hcw", in_i32, p_i32, out_pkt_i32, n_groups, HCW_OUT_GRP)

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
        e(f"    %y{s} = low.invoke @vtrunc_f32x64_bf16(%md{s}) : (vector<64xf32>) -> (vector<64xbf16>)")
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
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {STREAM4_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * STREAM4_BYTES} : offset")
    e(f"  %sz_p = index.constant {HC_WRITE_PARAMS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_pkt_bytes} : offset")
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
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<2x{out_pkt_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap2 : view<2x{out_pkt_i32}xi32>, index -> channel<{tout}>")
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

    _emit_1shot_params_ert(L, p_i32)

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * n_groups * 2 * HCW_OUT_GRP * STREAM4_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_in_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_p_bcast2(%mt_pch_{col}, %pch_{t0}, %pch_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_groups * out_pkt_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @hcw_out_egress(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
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
            e("    %rsig_b = low.invoke @vtrunc_f32x64_bf16(%rsig) : (vector<64xf32>) -> (vector<64xbf16>)")
            e("    %retv = low.invoke @vmac_bf16x64_f32(%one64, %rsig_b, %mf_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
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
# Kernel 3: @nc16_aux_router_top10_32core (32-core, cached 8-group max!)
# ---------------------------------------------------------------------------

def _emit_router_top10_kernel(L: list[str], seq_len: int, kernel_name: str) -> None:
    e = L.append
    assert seq_len % (32 * RT_OUT_GRP) == 0
    n_groups = seq_len // (32 * RT_OUT_GRP)
    in_pkt_bytes = RT_OUT_GRP * ROUTER_LOGITS_BYTES   # 16,384 B
    in_i32 = in_pkt_bytes // 4
    p_i32 = ROUTER_BIAS_BYTES // 4
    out_pkt_bytes = RT_OUT_GRP * ROUTER_OUT_BYTES     # 1,024 B
    out_pkt_i32 = out_pkt_bytes // 4
    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_pkt_i32}xi32>"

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

    e(f"func.def inline @rt_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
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
    e("  %z0f = scalar.constant 0.0 : f32")
    e("  %ninf = scalar.constant -1.0e9 : f32")
    e("  %scale = scalar.constant 3.16 : f32")
    e("  %z64 = vector.splatf 0.0 : vector<64xf32>")
    e("  %min_sum_v = vector.splatf 6.103515625e-5 : vector<64xf32>")

    e("  scf.for %g = [%c0 to %c8 step %c1] {")
    e("    %go = index.mul %g, %c64 : index")
    e(f"    %lg = vector.load %lg_v[%u_tok, %go] : view<{RT_OUT_GRP}x512xf32> -> vector<64xf32>")
    e("    %bi = vector.load %bias_v[%go] : view<512xf32> -> vector<64xf32>")
    e("    %sc = func.call @vsigmoid_64_hp(%lg, %tmp_f) : (vector<64xf32>, view<64xf32>) -> (vector<64xf32>)")
    e("    %ky = vector.addf %sc, %bi : vector<64xf32>")
    e("    vector.store %sc, %sc_v[%go] : vector<64xf32>, view<512xf32>")
    e("    vector.store %ky, %ky_v[%go] : vector<64xf32>, view<512xf32>")
    e("    %bm = func.call @vmax64_via_buf(%ky, %ninf, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("    view.store %bm, %bm_v[%g] : f32, view<64xf32>")
    e("  }")

    e("  vector.store %z64, %rw_v[%c0] : vector<64xf32>, view<64xf32>")

    e("  scf.for %k = [%c0 to %c10 step %c1] {")
    e("    %bm8 = vector.load %bm_v[%c0] : view<64xf32> -> vector<8xf32>")
    e("    %best_v = vector.reduce<maxnumf, reassoc|nnan|ninf|nsz> %bm8, %ninf : vector<8xf32>, f32")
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
    e("    %kv_upd = vector.load %ky_v[%g_base] : view<512xf32> -> vector<64xf32>")
    e("    %bm_upd = func.call @vmax64_via_buf(%kv_upd, %ninf, %tmp_f) : (vector<64xf32>, f32, view<64xf32>) -> (f32)")
    e("    view.store %bm_upd, %bm_v[%win_g] : f32, view<64xf32>")
    e("    %win_sc = view.load %sc_v[%win_idx] : view<512xf32> -> f32")
    e(f"    view.store %win_i32, %out_i[%u_tok, %k] : i32, view<{RT_OUT_GRP}x32xi32>")
    e("    view.store %win_sc, %rw_v[%k] : f32, view<64xf32>")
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
    e(f"  %sz_in = index.constant {in_pkt_bytes} : offset")
    e(f"  %sz_in2 = index.constant {2 * in_pkt_bytes} : offset")
    e(f"  %sz_p = index.constant {ROUTER_BIAS_BYTES} : offset")
    e(f"  %sz_o = index.constant {out_pkt_bytes} : offset")
    e("  %sz_scr = index.constant 4864 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_in_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in2 : buffer")
        e(f"  %mt_p_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_p : buffer")
        e(f"  %mt_inv_{col} = buffer.view %mt_in_{col}[%o] : buffer -> view<2x{in_i32}xi32>")
        e(f"  %mt_pv_{col} = buffer.view %mt_p_{col}[%o] : buffer -> view<1x{p_i32}xi32>")
        e(f"  %mt_inch_{col} = channel.bind<fifo> %mt_inv_{col}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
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

    # RT has n_groups=2 (L=512) or 8 (L=2048) -> only 8-32 ERT barriers total!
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
            toks, rels = [], []
            for col in range(8):
                tid = col * 4 + r
                off = (g * 32 + tid) * out_pkt_bytes
                e(f"    %off_{g}_{tid} = index.constant {off} : offset")
                e(f"    %ext_{g}_{tid} = buffer.view %og[%off_{g}_{tid}] : buffer -> view<{out_pkt_i32}xi32>")
                e(f"    %r_{g}_{tid}, %v_{g}_{tid} = channel.acquire %mt_och_{tid} : channel<{tout}> -> (read<{tout}>, view<{out_pkt_i32}xi32>)")
                e(f"    %t_{g}_{tid} = kernel.async.copy %v_{g}_{tid} to %ext_{g}_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_pkt_i32}xi32> to view<{out_pkt_i32}xi32> -> kernel.async.token")
                toks.append(f"%t_{g}_{tid}")
                rels.append(f"%r_{g}_{tid}")
            e(f"    %gg_{g}_{r} = kernel.async.group {', '.join(toks)} : {', '.join(['kernel.async.token']*8)} -> kernel.async.group")
            e(f"    kernel.async.wait %gg_{g}_{r} {{newer_groups = 0}} : kernel.async.group")
            for rs in rels:
                e(f"    channel.release {rs} : read<{tout}>")
    e("  }")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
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


# ---------------------------------------------------------------------------
# Kernel 4 & 5: Fused HC_WRITE + READ_RMSNORM (16-core zero-ERT 16-S2MM streaming!)
#   HCWR : [s0', s1', s2', x_norm]           = 24,576 B/tok (43 transitions, -27.3% DRAM!)
#   HCW2R: [s0', s1', s2', x_norm_a, x_norm_b] = 30,720 B/tok (28 transitions, -40.0% DRAM!)
# ---------------------------------------------------------------------------

def _emit_fused_hc_write_read_kernel(
    L: list[str],
    seq_len: int,
    kernel_name: str,
    prefix: str,
    dual: bool,
) -> None:
    e = L.append
    assert seq_len % 16 == 0
    n_groups = seq_len // 16
    in_i32 = HALF_STREAM4_BYTES // 4
    out_planes = 5 if dual else 4
    out_bytes = out_planes * HIDDEN_BF16_BYTES
    out_i32 = out_bytes // 4
    p_bytes = HCW2R_PARAMS_BYTES if dual else HCWR_PARAMS_BYTES
    p_i32 = p_bytes // 4
    hdr_off = 2 * HIDDEN_BF16_BYTES if dual else HIDDEN_BF16_BYTES
    in_tile_cap = 1 if dual else 2
    in_tile_sz = "%sz_in" if dual else "%sz_in2"
    in_tile_cap_sym = "%cap1" if dual else "%cap2"

    tin, tp, tout = f"tile<{in_i32}xi32>", f"tile<{p_i32}xi32>", f"tile<{out_i32}xi32>"

    _emit_dma_helpers_16core(L, prefix, in_i32, p_i32, out_i32, n_groups, in_rep=2)

    extra_sig = ", %rb0h: vector<64xbf16>, %rb0l: vector<64xbf16>, %rb1h: vector<64xbf16>, %rb1l: vector<64xbf16>, %rb2h: vector<64xbf16>, %rb2l: vector<64xbf16>, %ss_b_in: vector<64xf32>" if dual else ""
    extra_ret = ", vector<64xf32>" if dual else ""
    e(
        f"func.def inline @{prefix}_half_step("
        f"%in_i32: view<{in_i32}xi32>, %out_buf: buffer, %h_idx: index, "
        "%w0h: vector<64xbf16>, %w0l: vector<64xbf16>, %w1h: vector<64xbf16>, %w1l: vector<64xbf16>, %w2h: vector<64xbf16>, %w2l: vector<64xbf16>, "
        "%rt0h: vector<64xbf16>, %rt0l: vector<64xbf16>, %rt1h: vector<64xbf16>, %rt1l: vector<64xbf16>, %rt2h: vector<64xbf16>, %rt2l: vector<64xbf16>, "
        "%ra0h: vector<64xbf16>, %ra0l: vector<64xbf16>, %ra1h: vector<64xbf16>, %ra1l: vector<64xbf16>, %ra2h: vector<64xbf16>, %ra2l: vector<64xbf16>, "
        f"%ss_a_in: vector<64xf32>{extra_sig}) -> (vector<64xf32>{extra_ret}) {{"
    )
    e(f"  %in_bf = view.bitcast %in_i32 : view<{in_i32}xi32> -> view<4x1536xbf16>")
    e("  %o0 = index.constant 0 : offset")
    e(f"  %out_h = buffer.view %out_buf[%o0] : buffer -> view<{out_planes}x2x1536xbf16>")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %c3 = index.constant 3 : index")
    if dual:
        e("  %c4 = index.constant 4 : index")
    e("  %c64 = index.constant 64 : index")
    e("  %c1536 = index.constant 1536 : index")

    if dual:
        e("  %ss_a, %ss_b = scf.for %d = [%c0 to %c1536 step %c64](%aa = %ss_a_in : vector<64xf32>, %ab = %ss_b_in : vector<64xf32>) -> (vector<64xf32>, vector<64xf32>) {")
    else:
        e("  %ss_a = scf.for %d = [%c0 to %c1536 step %c64](%aa = %ss_a_in : vector<64xf32>) -> (vector<64xf32>) {")
    e("    %s0 = vector.load %in_bf[%c0, %d] : view<4x1536xbf16> -> vector<64xbf16>")
    e("    %s1 = vector.load %in_bf[%c1, %d] : view<4x1536xbf16> -> vector<64xbf16>")
    e("    %s2 = vector.load %in_bf[%c2, %d] : view<4x1536xbf16> -> vector<64xbf16>")
    e("    %u = vector.load %in_bf[%c3, %d] : view<4x1536xbf16> -> vector<64xbf16>")
    for s in range(3):
        e(f"    %ma{s} = low.invoke @vmul_bf16x64_f32(%s{s}, %rt{s}h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %mb{s} = low.invoke @vmac_bf16x64_f32(%ma{s}, %s{s}, %rt{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %mc{s} = low.invoke @vmac_bf16x64_f32(%mb{s}, %u, %w{s}h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %md{s} = low.invoke @vmac_bf16x64_f32(%mc{s}, %u, %w{s}l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e(f"    %ns{s} = low.invoke @vtrunc_f32x64_bf16(%md{s}) : (vector<64xf32>) -> (vector<64xbf16>)")
        e(f"    vector.store %ns{s}, %out_h[%c{s}, %h_idx, %d] : vector<64xbf16>, view<{out_planes}x2x1536xbf16>")
    e("    %xa0 = low.invoke @vmul_bf16x64_f32(%ns0, %ra0h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %xa1 = low.invoke @vmac_bf16x64_f32(%xa0, %ns0, %ra0l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %xa2 = low.invoke @vmac_bf16x64_f32(%xa1, %ns1, %ra1h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %xa3 = low.invoke @vmac_bf16x64_f32(%xa2, %ns1, %ra1l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %xa4 = low.invoke @vmac_bf16x64_f32(%xa3, %ns2, %ra2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %xa5 = low.invoke @vmac_bf16x64_f32(%xa4, %ns2, %ra2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %xab = low.invoke @vtrunc_f32x64_bf16(%xa5) : (vector<64xf32>) -> (vector<64xbf16>)")
    e(f"    vector.store %xab, %out_h[%c3, %h_idx, %d] : vector<64xbf16>, view<{out_planes}x2x1536xbf16>")
    e("    %naa = low.invoke @vmac_bf16x64_f32(%aa, %xab, %xab) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    if dual:
        e("    %xb0 = low.invoke @vmul_bf16x64_f32(%ns0, %rb0h) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %xb1 = low.invoke @vmac_bf16x64_f32(%xb0, %ns0, %rb0l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %xb2 = low.invoke @vmac_bf16x64_f32(%xb1, %ns1, %rb1h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %xb3 = low.invoke @vmac_bf16x64_f32(%xb2, %ns1, %rb1l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %xb4 = low.invoke @vmac_bf16x64_f32(%xb3, %ns2, %rb2h) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %xb5 = low.invoke @vmac_bf16x64_f32(%xb4, %ns2, %rb2l) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %xbb = low.invoke @vtrunc_f32x64_bf16(%xb5) : (vector<64xf32>) -> (vector<64xbf16>)")
        e(f"    vector.store %xbb, %out_h[%c4, %h_idx, %d] : vector<64xbf16>, view<{out_planes}x2x1536xbf16>")
        e("    %nab = low.invoke @vmac_bf16x64_f32(%ab, %xbb, %xbb) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    scf.yield %naa, %nab : vector<64xf32>, vector<64xf32>")
        e("  }")
        e("  func.return %ss_a, %ss_b : vector<64xf32>, vector<64xf32>")
    else:
        e("    scf.yield %naa : vector<64xf32>")
        e("  }")
        e("  func.return %ss_a : vector<64xf32>")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%streams_upd_in: buffer, %params_in: buffer, %fused_out: buffer) {{")
    e("  %iu, %pu, %ou = buffer.assume.noalias %streams_upd_in, %params_in, %fused_out : buffer, buffer, buffer")
    e("  %ig, %pg, %og = buffer.assume.alignment %iu, %pu, %ou {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %sz_in = index.constant {HALF_STREAM4_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * HALF_STREAM4_BYTES} : offset")
    e(f"  %sz_p = index.constant {p_bytes} : offset")
    e(f"  %sz_o = index.constant {out_bytes} : offset")
    e(f"  %sz_o2 = index.constant {2 * out_bytes} : offset")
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
            e(f"  %inb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) {in_tile_sz} : buffer")
            e(f"  %pb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_p : buffer")
            e(f"  %ob_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_o : buffer")
            e(f"  %scrb_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_scr : buffer")
            e(f"  %inv_{tid} = buffer.view %inb_{tid}[%o] : buffer -> view<{in_tile_cap}x{in_i32}xi32>")
            e(f"  %pv_{tid} = buffer.view %pb_{tid}[%o] : buffer -> view<1x{p_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ob_{tid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %inch_{tid} = channel.bind<fifo> %inv_{tid}, {in_tile_cap_sym} : view<{in_tile_cap}x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %pch_{tid} = channel.bind<fifo> %pv_{tid}, %cap1 : view<1x{p_i32}xi32>, index -> channel<{tp}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")

    _emit_1shot_params_ert(L, p_i32)

    for col in range(8):
        t0, t1 = col * 2, col * 2 + 1
        e(f"  %coff_{col} = index.constant {col * n_groups * 2 * 2 * HALF_STREAM4_BYTES} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_in_ingress(%ig, %coff_{col}, %mt_inch_{col}) : (buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_in_dist2(%mt_inch_{col}, %inch_{t0}, %inch_{t1}) : (channel<{tin}>, channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_p_bcast2(%mt_pch_{col}, %pch_{t0}, %pch_{t1}) : (channel<{tp}>, channel<{tp}>, channel<{tp}>) }}")
        for t in (t0, t1):
            e(f"  %ooff_{t} = index.constant {t * n_groups * out_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_out_fwd(%och_{t}, %mt_och_{t}) : (channel<{tout}>, channel<{tout}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{prefix}_out_egress(%og, %ooff_{t}, %mt_och_{t}) : (buffer, offset, channel<{tout}>) }}")

    for col in range(8):
        for r in range(2):
            row, tid = 2 + r, col * 2 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    low.invoke @set_rne() : () -> ()")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            for k in range(3, 12 if dual else 9):
                e(f"    %c{k} = index.constant {k} : index")
            e(f"    %ng = index.constant {n_groups} : index")
            e(f"    %ohdr = index.constant {hdr_off} : offset")
            e("    %o18432 = index.constant 18432 : offset")
            if dual:
                e("    %o6144 = index.constant 6144 : offset")
                e("    %o24576 = index.constant 24576 : offset")
            e(f"    %pr, %pv = channel.acquire %pch_{tid} : channel<{tp}> -> (read<{tp}>, view<{p_i32}xi32>)")
            e(f"    %hdr_v = buffer.view %pb_{tid}[%ohdr] : buffer -> view<16xf32>")
            e(f"    %nw_a = buffer.view %pb_{tid}[%o] : buffer -> view<3072xbf16>")
            e(f"    %mix_a_full = buffer.view %ob_{tid}[%o18432] : buffer -> view<3072xbf16>")
            if dual:
                e(f"    %nw_b = buffer.view %pb_{tid}[%o6144] : buffer -> view<3072xbf16>")
                e(f"    %mix_b_full = buffer.view %ob_{tid}[%o24576] : buffer -> view<3072xbf16>")
            e(f"    %tmp_f = buffer.view %scrb_{tid}[%o] : buffer -> view<64xf32>")
            e("    %z64 = vector.splatf 0.0 : vector<64xf32>")
            e("    %one64 = vector.splatf 1.0 : vector<64xf32>")
            e("    %mf_b = vector.splatf -0.1 : vector<64xbf16>")

            e("    vector.store %z64, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %wl{s} = view.load %hdr_v[%c{s}] : view<16xf32> -> f32")
                e(f"    view.store %wl{s}, %tmp_f[%c{s}] : f32, view<64xf32>")
            for s in range(3):
                e(f"    %rtl{s} = view.load %hdr_v[%c{3+s}] : view<16xf32> -> f32")
                e(f"    %nrtl{s} = scalar.negf %rtl{s} : f32")
                e(f"    view.store %nrtl{s}, %tmp_f[%c{3+s}] : f32, view<64xf32>")
            for s in range(3):
                e(f"    %ral{s} = view.load %hdr_v[%c{6+s}] : view<16xf32> -> f32")
                e(f"    view.store %ral{s}, %tmp_f[%c{6+s}] : f32, view<64xf32>")
            if dual:
                for s in range(3):
                    e(f"    %rbl{s} = view.load %hdr_v[%c{9+s}] : view<16xf32> -> f32")
                    e(f"    view.store %rbl{s}, %tmp_f[%c{9+s}] : f32, view<64xf32>")
            e("    %all_in = vector.load %tmp_f[%c0] : view<64xf32> -> vector<64xf32>")
            e("    %all_sig = func.call @vsigmoid_64(%all_in) : (vector<64xf32>) -> (vector<64xf32>)")
            e("    %ww_all = vector.addf %all_sig, %all_sig : vector<64xf32>")
            e("    vector.store %ww_all, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %w{s} = view.load %tmp_f[%c{s}] : view<64xf32> -> f32")
                e(f"    %w{s}h, %w{s}l = func.call @split_f32_bf16x64(%w{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    %sig_b = low.invoke @vtrunc_f32x64_bf16(%all_sig) : (vector<64xf32>) -> (vector<64xbf16>)")
            e("    %ret_all = low.invoke @vmac_bf16x64_f32(%one64, %sig_b, %mf_b) : (vector<64xf32>, vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
            e("    vector.store %ret_all, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %rt{s} = view.load %tmp_f[%c{3+s}] : view<64xf32> -> f32")
                e(f"    %rt{s}h, %rt{s}l = func.call @split_f32_bf16x64(%rt{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            e("    vector.store %all_sig, %tmp_f[%c0] : vector<64xf32>, view<64xf32>")
            for s in range(3):
                e(f"    %ra{s} = view.load %tmp_f[%c{6+s}] : view<64xf32> -> f32")
                e(f"    %ra{s}h, %ra{s}l = func.call @split_f32_bf16x64(%ra{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")
            if dual:
                for s in range(3):
                    e(f"    %rb{s} = view.load %tmp_f[%c{9+s}] : view<64xf32> -> f32")
                    e(f"    %rb{s}h, %rb{s}l = func.call @split_f32_bf16x64(%rb{s}) : (f32) -> (vector<64xbf16>, vector<64xbf16>)")

            e("    scf.for %g = [%c0 to %ng step %c1] {")
            e(f"      %ow, %ov = channel.reserve %och_{tid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            if dual:
                e("      %ss_a, %ss_b = scf.for %h = [%c0 to %c2 step %c1](%aa = %z64 : vector<64xf32>, %ab = %z64 : vector<64xf32>) -> (vector<64xf32>, vector<64xf32>) {")
            else:
                e("      %ss_a = scf.for %h = [%c0 to %c2 step %c1](%aa = %z64 : vector<64xf32>) -> (vector<64xf32>) {")
            e(f"        %ir, %iv = channel.acquire %inch_{tid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
            if dual:
                e(f"        %naa, %nab = func.call @{prefix}_half_step(%iv, %ob_{tid}, %h, %w0h, %w0l, %w1h, %w1l, %w2h, %w2l, %rt0h, %rt0l, %rt1h, %rt1l, %rt2h, %rt2l, %ra0h, %ra0l, %ra1h, %ra1l, %ra2h, %ra2l, %aa, %rb0h, %rb0l, %rb1h, %rb1l, %rb2h, %rb2l, %ab) : (view<{in_i32}xi32>, buffer, index, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xf32>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xf32>) -> (vector<64xf32>, vector<64xf32>)")
            else:
                e(f"        %naa = func.call @{prefix}_half_step(%iv, %ob_{tid}, %h, %w0h, %w0l, %w1h, %w1l, %w2h, %w2l, %rt0h, %rt0l, %rt1h, %rt1l, %rt2h, %rt2l, %ra0h, %ra0l, %ra1h, %ra1l, %ra2h, %ra2l, %aa) : (view<{in_i32}xi32>, buffer, index, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xf32>) -> (vector<64xf32>)")
            e(f"        channel.release %ir : read<{tin}>")
            if dual:
                e("        scf.yield %naa, %nab : vector<64xf32>, vector<64xf32>")
            else:
                e("        scf.yield %naa : vector<64xf32>")
            e("      }")
            e("      func.call @rmsnorm_inplace_3072(%mix_a_full, %nw_a, %ss_a, %tmp_f) : (view<3072xbf16>, view<3072xbf16>, vector<64xf32>, view<64xf32>)")
            if dual:
                e("      func.call @rmsnorm_inplace_3072(%mix_b_full, %nw_b, %ss_b, %tmp_f) : (view<3072xbf16>, view<3072xbf16>, vector<64xf32>, view<64xf32>)")
            e(f"      channel.publish %ow : write<{tout}>")
            e("    }")
            e(f"    channel.release %pr : read<{tp}>")
            e("  }")
    e("}")
    e("")


def generate_aux_prefill_module(seq_len: int = 512) -> str:
    L: list[str] = []
    L.append(f"// Generated by gen_aux_prefill.py (seq_len={seq_len}, 16-S2MM zero-ERT streaming HC + 32-core Router, 0W GPU)")
    _emit_helpers(L)
    _emit_hc_read_rmsnorm_kernel(L, seq_len, "nc16_aux_hc_read_rmsnorm_32core")
    _emit_hc_write_kernel(L, seq_len, "nc16_aux_hc_write_32core")
    _emit_router_top10_kernel(L, seq_len, "nc16_aux_router_top10_32core")
    _emit_fused_hc_write_read_kernel(L, seq_len, "nc16_aux_hc_write_read_rmsnorm_32core", "hcwr", dual=False)
    _emit_fused_hc_write_read_kernel(L, seq_len, "nc16_aux_hc_write_dual_read_rmsnorm_32core", "hcw2r", dual=True)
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
