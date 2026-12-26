#!/usr/bin/env python3
"""v7 Lossless b128 Wide-Bitstream Codec (BF16 SHK2_4W + MXFP4 HUF_PAIR).

Zero extra information bits, 100% strictly lossless (0.0 ULP / 0 bit flips),
and <= v6 byte size by construction:
  - SHK2_4W s1 (dense BF16): splits each 64-row v6 group into two 32-row
    wave32 lockstep sub-groups. Each wave32 stores n_full = ml // 4 coalesced
    16-byte (b128) records [rec k][lane 0..31][4 u32] (512 B/wave32/insn),
    followed by rem = ml % 4 (0..3) coalesced b32 tail planes [t][lane 0..31]
    (128 B/plane), plus a 128 B zero sentinel at EOF.
  - SHK2_4W sm6 (dense BF16): transposes v6's [n_grp64][k16][3][64] u32 planes
    into wave32 k64 b128 blocks [n_waves][k16//4][3][32][4] u32 (3 coalesced
    512 B b128 loads per 64 cols, bank-staggered 1536 B stride, <= v6 bytes,
    0 extra bits) plus optional rem_k16 = k16 % 4 coalesced b32 tail tiles.
  - HUF_PAIR W1 (MoE MXFP4): splits each 64-row group into wave32 sub-groups.
    Each wave32 stores n_full = ml_u16 // 8 coalesced b128 records
    [rec k][lane 0..31][4 u32] (8 u16 = 16 B/lane = 512 B/wave32/insn),
    followed by rem_u32 = (ml_u16 % 8) // 2 coalesced b32 tail planes (128 B)
    and optional odd u16 plane packed as 16 u32s (64 B, loaded via b32 with
    0 global_load_u16 anywhere), plus a 64 B zero sentinel at EOF.
  - HUF_PAIR W2_ZSKIP (MoE MXFP4): zero-copy column-contiguous bitstream with
    16 B EOF zero sentinel. GPU reads 4-byte-aligned global_load_b128 at
    aligned_off = (off_u16 & ~1) * 2 with a one-time 16-bit odd-start shift.
  - HUF_PAIR W2_RM (MoE MXFP4): same wave32 b128 record transposition as W1.

Pure Python 3 stdlib + ctypes bindings to packer/libshannon_fast_codec.so.
"""

from __future__ import annotations

import array
import ctypes
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SFC_SO_PATH = REPO_ROOT / "packer" / "libshannon_fast_codec.so"

# Constants matching include/nc16_format.h and shannon_fast_codec.h
NC16_MAGIC_BYTES = b"NC16\x00\x00\x00\x01"
NC16_VERSION_V6 = 6
NC16_VERSION_V7 = 7
NC16_PAGE_ALIGN = 4096
NC16_STREAM_ALIGN = 64
NC16_V7_SLAB_ALIGN = 512
NC16_V7_TABLE_ALIGN = 64
NC16_V7_W2_STREAM_ALIGN = 64

# SHK2 constants
SFC_SHK2_ALPHA = 64
SFC_SHK2_ESC = 63
SFC_SHK2_L = 2048
SFC_SHK2_TBL_BYTES = 64 * 2 + 64 * 2 + 2048 * 2 + 2048 * 4  # 12544 B
SFC_SHK2_META_BYTES = 64 * 2 + 64 * 2 + 2048 * 2            # 4352 B
SFC_SHK2_LUT_BYTES = 2048 * 4                               # 8192 B
V6_SHK2_SENTINEL_U32 = 128
V7_SHK2_SENTINEL_U32 = 32   # 128 B

# HUF_PAIR constants
SFC_HUF_TBL_BYTES = 2 * 64 + 2 * 64 * 2 + 2048 * 2          # 4480 B
SFC_HUF_META_BYTES = 2 * 64 + 2 * 64 * 2                    # 384 B
SFC_HUF_LUT_BYTES = 2048 * 2                                # 4096 B
V6_HUF_W1_SENTINEL_U16 = 256
V7_HUF_W1_SENTINEL_U16 = 32  # 64 B
V6_HUF_W2Z_SENTINEL_U16 = 4
V7_HUF_W2Z_SENTINEL_U16 = 8  # 16 B (guarantees 4B-aligned b128 in-bounds)

# v7 Header & extension flags (upper bits in hdr.flags & v6_ext.v6_flags)
NC16_HDR_FLAG_V6_ORDER_TABLE = 0x00020000
NC16_HDR_FLAG_V6_CRC32C = 0x00040000
NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL = 0x00800000  # matches include/nc16_format.h
NC16_HDR_FLAG_V7_WIDE_B128 = 0x01000000
NC16_HDR_FLAG_V7_SLAB_ALIGN512 = 0x02000000
NC16_HDR_FLAG_V7_TBL_ALIGN64 = 0x04000000
NC16_HDR_FLAG_V7_PER_LAYER_SHK2 = 0x08000000
NC16_HDR_FLAG_V7_ZIPF_ORDER = 0x10000000

# v7 slab flags (high bits of u16 slab flags)
NC16_SLAB_FLAG_V7_W1_B128 = 0x0100
NC16_SLAB_FLAG_V7_W2Z_B128 = 0x0200
NC16_SLAB_FLAG_V7_ALIGN512 = 0x0400

# v7 tensor descriptor flags (high bits of u16 td.flags)
NC16_TD_FLAG_V7_SHK2_B128 = 0x0100
NC16_TD_FLAG_V7_SM6_B128 = 0x0200

_SFC_LIB: Optional[ctypes.CDLL] = None


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def load_sfc() -> ctypes.CDLL:
    """Lazily load packer/libshannon_fast_codec.so with exact ctypes signatures."""
    global _SFC_LIB
    if _SFC_LIB is not None:
        return _SFC_LIB
    if not SFC_SO_PATH.exists():
        raise FileNotFoundError(
            f"missing {SFC_SO_PATH}; build via `make -C packer libshannon_fast_codec.so`"
        )
    lib = ctypes.CDLL(str(SFC_SO_PATH))

    c_vp = ctypes.c_void_p
    c_sz = ctypes.c_size_t
    c_u32 = ctypes.c_uint32
    c_u16 = ctypes.c_uint16
    c_u8 = ctypes.c_uint8
    c_int = ctypes.c_int

    lib.nc16_crc32c.argtypes = [c_vp, c_sz, c_u32]
    lib.nc16_crc32c.restype = c_u32

    lib.sfc_compute_bfk2_base.argtypes = [c_vp, c_sz, c_sz, c_int, c_vp]
    lib.sfc_compute_bfk2_base.restype = None

    lib.sfc_bf16_shk2_count.argtypes = [c_vp, c_sz, c_sz, c_int, c_vp, c_vp]
    lib.sfc_bf16_shk2_count.restype = None

    lib.sfc_bf16_shk2_build.argtypes = [c_vp, c_vp]
    lib.sfc_bf16_shk2_build.restype = c_int

    lib.sfc_bf16_shk2_stream_bound.argtypes = [c_sz, c_sz]
    lib.sfc_bf16_shk2_stream_bound.restype = c_sz

    lib.sfc_bf16_shk2_pack.argtypes = [
        c_vp, c_vp, c_sz, c_sz, c_int, c_vp, c_int,
        c_vp, c_vp, c_vp, c_vp, c_sz, ctypes.POINTER(c_sz), c_vp, c_vp,
    ]
    lib.sfc_bf16_shk2_pack.restype = c_int

    lib.sfc_bf16_shk2_decode.argtypes = [
        c_vp, c_sz, c_sz, c_int, c_vp, c_vp, c_vp, c_vp, c_vp, c_sz, c_vp, c_vp,
    ]
    lib.sfc_bf16_shk2_decode.restype = c_int

    lib.sfc_mx4_huf_pair_count.argtypes = [
        c_vp, c_vp, c_sz, c_sz, c_u8, c_int, c_vp, c_sz, c_int, c_vp,
    ]
    lib.sfc_mx4_huf_pair_count.restype = None

    lib.sfc_mx4_huf_pair_build.argtypes = [c_vp, c_vp]
    lib.sfc_mx4_huf_pair_build.restype = c_int

    lib.sfc_mx4_huf_pair_stream_bound.argtypes = [c_sz, c_sz]
    lib.sfc_mx4_huf_pair_stream_bound.restype = c_sz

    lib.sfc_mx4_huf_pair_pack_w1.argtypes = [
        c_vp, c_vp, c_vp, c_sz, c_sz, c_u8, c_vp,
        c_vp, c_vp, c_vp, c_sz, ctypes.POINTER(c_sz), c_vp,
    ]
    lib.sfc_mx4_huf_pair_pack_w1.restype = c_int

    lib.sfc_mx4_huf_pair_decode_w1.argtypes = [
        c_vp, c_sz, c_sz, c_u8, c_vp, c_vp, c_vp, c_sz, c_vp,
    ]
    lib.sfc_mx4_huf_pair_decode_w1.restype = c_int

    lib.sfc_mx4_huf_pair_pack_w2_zskip.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_u16, c_u8,
        c_vp, c_vp, c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.sfc_mx4_huf_pair_pack_w2_zskip.restype = c_int

    lib.sfc_mx4_huf_pair_decode_w2_zskip.argtypes = [
        c_vp, c_vp, c_vp, c_u16, c_u8, c_vp, c_vp, c_vp, c_sz, c_vp,
    ]
    lib.sfc_mx4_huf_pair_decode_w2_zskip.restype = c_int

    lib.sfc_mx4_huf_pair_pack_w2_rm.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_u16, c_u8, c_u32,
        c_vp, c_vp, c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.sfc_mx4_huf_pair_pack_w2_rm.restype = c_int

    lib.sfc_mx4_huf_pair_decode_w2_rm.argtypes = [
        c_vp, c_vp, c_vp, c_u16, c_u8, c_u32,
        c_vp, c_vp, c_vp, c_sz, c_vp,
    ]
    lib.sfc_mx4_huf_pair_decode_w2_rm.restype = c_int

    _SFC_LIB = lib
    return lib


def crc32c(data: bytes, seed: int = 0) -> int:
    """Compute Castagnoli CRC32C via libshannon_fast_codec.so."""
    if not data:
        return seed & 0xFFFFFFFF
    lib = load_sfc()
    buf = ctypes.create_string_buffer(data, len(data))
    return int(lib.nc16_crc32c(buf, len(data), seed))


# =========================================================================
# 1. BF16 SHK2_4W -> v7 b128 Wide-Bitstream Transposition & Codec
# =========================================================================

@dataclass
class V7Shk2Payload:
    n: int
    k: int
    shift_mode: int
    tbl_bytes: bytes          # 12544 B sfc_bf16_shk2_tbl_t
    init_st: bytes            # n * 6 B (3 u16/row)
    orig_row: bytes           # n * 4 B (u32/row)
    wave_off: bytes           # (n_waves + 1) * 4 B (u32 word offsets into s1_v7)
    base_sorted: bytes        # 1 | n | k B
    s1_v7: bytes              # wave32 b128 records + exact b32 tail + 128B sentinel
    sm6: bytes                # wave32 k64 b128 blocks [n_waves][k64][3][32][4] u32 + rem_k16 tail
    v6_s1_bytes: int = 0      # reference v6 s1 size for audit
    v6_sm6_bytes: int = 0     # reference v6 sm6 size for audit

    @property
    def n_waves(self) -> int:
        return (self.n + 31) // 32

    @property
    def n_grp64(self) -> int:
        return (self.n + 63) // 64

    def pack_stream0(self) -> bytes:
        """Pack v7 stream0 (64B-aligned sub-streams matching GPU ABI)."""
        parts = [self.init_st, self.orig_row, self.wave_off, self.base_sorted]
        out = bytearray()
        for p in parts:
            out.extend(p)
            pad = align_up(len(out), NC16_STREAM_ALIGN) - len(out)
            if pad:
                out.extend(b"\x00" * pad)
        return bytes(out)

    def total_packed_bytes(self) -> int:
        s0 = len(self.pack_stream0())
        s1_off = align_up(s0, NC16_STREAM_ALIGN)
        s2_off = align_up(s1_off + len(self.s1_v7), NC16_STREAM_ALIGN)
        return s2_off + len(self.sm6)


def transpose_shk2_s1_v6_to_v7(
    v6_s1: bytes,
    v6_grp_base: Sequence[int],
    n: int,
    sentinel_u32: int = V7_SHK2_SENTINEL_U32,
) -> Tuple[bytes, List[int]]:
    """Losslessly transpose v6 wave64-interleaved SHK2 s1 into v7 wave32 b128 records.

    For each 64-row group g, wave0 = lanes 0..31, wave1 = lanes 32..63 (if present).
    Trailing all-zero u32 planes in each wave32 are trimmed (lossless: decoder pads
    with 0 past ml_w, and rows are sorted descending so ml_w1 <= ml_w0).
    Within wave32 w of length ml_w u32/lane:
      - n_full = ml_w // 4 records of [lane 0..31][4 u32] (512 B each, b128-coalesced)
      - rem = ml_w % 4 tail planes of [lane 0..31] u32 (128 B each, b32-coalesced)
    Returns (v7_s1_bytes, wave_off_u32_list) with len(wave_off) == n_waves + 1.
    Guaranteed len(v7_s1_bytes) <= len(v6_s1) when sentinel_u32 <= 128.
    """
    n_grp64 = (n + 63) // 64
    n_waves = (n + 31) // 32
    assert len(v6_grp_base) == n_grp64, f"grp_base len {len(v6_grp_base)} != {n_grp64}"

    src = array.array("I")
    src.frombytes(v6_s1)
    if sys.byteorder != "little":
        src.byteswap()
    total_u32 = len(src)
    body_u32 = total_u32 - V6_SHK2_SENTINEL_U32
    assert body_u32 >= 0

    dst = array.array("I")
    wave_off: List[int] = [0]

    for g in range(n_grp64):
        g_start = v6_grp_base[g]
        g_end = v6_grp_base[g + 1] if g + 1 < n_grp64 else body_u32
        ml64 = (g_end - g_start) // 64

        for half in range(2):
            w_idx = g * 2 + half
            if w_idx >= n_waves:
                break
            lane_off = half * 32

            # Find exact trimmed length ml_w (trailing all-zero planes are lossless to omit)
            ml_w = ml64
            while ml_w > 0:
                pbase = g_start + (ml_w - 1) * 64 + lane_off
                if any(src[pbase:pbase + 32]):
                    break
                ml_w -= 1

            n_full = ml_w >> 2
            rem = ml_w & 3

            # Full b128 records: [rec k][lane 0..31][4 u32]
            for k in range(n_full):
                p0 = g_start + (4 * k + 0) * 64 + lane_off
                p1 = p0 + 64
                p2 = p1 + 64
                p3 = p2 + 64
                rec = [0] * 128
                for l in range(32):
                    b = l * 4
                    rec[b] = src[p0 + l]
                    rec[b + 1] = src[p1 + l]
                    rec[b + 2] = src[p2 + l]
                    rec[b + 3] = src[p3 + l]
                dst.extend(rec)

            # Exact b32 tail planes: [t in 0..rem-1][lane 0..31]
            for t in range(rem):
                pt = g_start + (4 * n_full + t) * 64 + lane_off
                dst.extend(src[pt:pt + 32])

            wave_off.append(len(dst))

    if sentinel_u32 > 0:
        dst.extend([0] * sentinel_u32)

    if sys.byteorder != "little":
        dst.byteswap()
    return dst.tobytes(), wave_off


def untranspose_shk2_s1_v7_to_v6(
    v7_s1: bytes,
    wave_off: Sequence[int],
    n: int,
) -> Tuple[bytes, List[int]]:
    """Inverse of transpose_shk2_s1_v6_to_v7: reconstructs bit-exact v6 SHK2 s1."""
    n_grp64 = (n + 63) // 64
    n_waves = (n + 31) // 32
    assert len(wave_off) == n_waves + 1

    src = array.array("I")
    src.frombytes(v7_s1)
    if sys.byteorder != "little":
        src.byteswap()

    dst = array.array("I")
    grp_base: List[int] = []

    for g in range(n_grp64):
        grp_base.append(len(dst))
        w0 = g * 2
        w1 = w0 + 1
        ml0 = (wave_off[w0 + 1] - wave_off[w0]) >> 5
        ml1 = ((wave_off[w1 + 1] - wave_off[w1]) >> 5) if w1 < n_waves else 0
        ml64 = max(ml0, ml1)

        g_buf = [0] * (ml64 * 64)
        for half, w_idx, ml_w in ((0, w0, ml0), (1, w1, ml1)):
            if w_idx >= n_waves or ml_w == 0:
                continue
            base = wave_off[w_idx]
            lane_off = half * 32
            n_full = ml_w >> 2
            rem = ml_w & 3
            for k in range(n_full):
                rbase = base + k * 128
                for l in range(32):
                    b = rbase + l * 4
                    g_buf[(4 * k + 0) * 64 + lane_off + l] = src[b]
                    g_buf[(4 * k + 1) * 64 + lane_off + l] = src[b + 1]
                    g_buf[(4 * k + 2) * 64 + lane_off + l] = src[b + 2]
                    g_buf[(4 * k + 3) * 64 + lane_off + l] = src[b + 3]
            tbase = base + n_full * 128
            for t in range(rem):
                p = tbase + t * 32
                row_base = (4 * n_full + t) * 64 + lane_off
                for l in range(32):
                    g_buf[row_base + l] = src[p + l]
        dst.extend(g_buf)

    dst.extend([0] * V6_SHK2_SENTINEL_U32)
    if sys.byteorder != "little":
        dst.byteswap()
    return dst.tobytes(), grp_base


def transpose_shk2_sm6_v6_to_v7(v6_sm6: bytes, n: int, k: int) -> bytes:
    """Losslessly transpose v6 [n_grp64][k16][3][64] u32 sm6 into v7 wave32 k64 b128 blocks.

    For each wave32 w (0..n_waves-1, stride k16 * 96 u32 = k16 * 384 B):
      - n_k64 = k16 // 4 blocks of 3 coalesced 512 B b128 slabs (1536 B/block):
          slab 0 (+0 B):    [lane 0..31][t0_p0, t0_p1, t0_p2, t1_p0]
          slab 1 (+512 B):  [lane 0..31][t1_p1, t1_p2, t2_p0, t2_p1]
          slab 2 (+1024 B): [lane 0..31][t2_p2, t3_p0, t3_p1, t3_p2]
        Tile 0 is immediately ready when slab 0 returns (partial vmcnt overlap!).
      - rem_k16 = k16 % 4 remainder tiles of [3][32] u32 (384 B/tile).
    Guaranteed len(v7_sm6) <= len(v6_sm6) ALWAYS (0 extra bytes; strictly smaller
    whenever 1 <= n % 64 <= 32).
    """
    n_grp64 = (n + 63) // 64
    n_waves = (n + 31) // 32
    k16 = k >> 4
    n_k64 = k16 >> 2
    rem_k16 = k16 & 3
    expected_u32 = n_grp64 * k16 * 192
    src = array.array("I")
    src.frombytes(v6_sm6)
    if sys.byteorder != "little":
        src.byteswap()
    assert len(src) == expected_u32, f"sm6 u32 len {len(src)} != {expected_u32}"

    dst = array.array("I", [0]) * (n_waves * k16 * 96)
    w_stride = k16 * 96

    for w in range(n_waves):
        g64 = w >> 1
        lane_off = (w & 1) * 32
        w_out = w * w_stride
        g_in = g64 * k16 * 192

        for b in range(n_k64):
            t0 = g_in + (4 * b + 0) * 192 + lane_off
            t1 = t0 + 192
            t2 = t1 + 192
            t3 = t2 + 192
            bo = w_out + b * 384
            s0 = bo
            s1 = bo + 128
            s2 = bo + 256
            for l in range(32):
                l4 = l * 4
                dst[s0 + l4 + 0] = src[t0 + l]
                dst[s0 + l4 + 1] = src[t0 + 64 + l]
                dst[s0 + l4 + 2] = src[t0 + 128 + l]
                dst[s0 + l4 + 3] = src[t1 + l]

                dst[s1 + l4 + 0] = src[t1 + 64 + l]
                dst[s1 + l4 + 1] = src[t1 + 128 + l]
                dst[s1 + l4 + 2] = src[t2 + l]
                dst[s1 + l4 + 3] = src[t2 + 64 + l]

                dst[s2 + l4 + 0] = src[t2 + 128 + l]
                dst[s2 + l4 + 1] = src[t3 + l]
                dst[s2 + l4 + 2] = src[t3 + 64 + l]
                dst[s2 + l4 + 3] = src[t3 + 128 + l]

        rem_out = w_out + n_k64 * 384
        for r in range(rem_k16):
            ti = g_in + (4 * n_k64 + r) * 192 + lane_off
            ro = rem_out + r * 96
            for l in range(32):
                dst[ro + l] = src[ti + l]
                dst[ro + 32 + l] = src[ti + 64 + l]
                dst[ro + 64 + l] = src[ti + 128 + l]

    if sys.byteorder != "little":
        dst.byteswap()
    return dst.tobytes()


def untranspose_shk2_sm6_v7_to_v6(v7_sm6: bytes, n: int, k: int) -> bytes:
    """Inverse of transpose_shk2_sm6_v6_to_v7: reconstructs bit-exact v6 sm6."""
    n_grp64 = (n + 63) // 64
    n_waves = (n + 31) // 32
    k16 = k >> 4
    n_k64 = k16 >> 2
    rem_k16 = k16 & 3
    src = array.array("I")
    src.frombytes(v7_sm6)
    if sys.byteorder != "little":
        src.byteswap()
    assert len(src) == n_waves * k16 * 96

    dst = array.array("I", [0]) * (n_grp64 * k16 * 192)
    w_stride = k16 * 96

    for w in range(n_waves):
        g64 = w >> 1
        lane_off = (w & 1) * 32
        w_in = w * w_stride
        g_out = g64 * k16 * 192

        for b in range(n_k64):
            t0 = g_out + (4 * b + 0) * 192 + lane_off
            t1 = t0 + 192
            t2 = t1 + 192
            t3 = t2 + 192
            bi = w_in + b * 384
            s0 = bi
            s1 = bi + 128
            s2 = bi + 256
            for l in range(32):
                l4 = l * 4
                dst[t0 + l] = src[s0 + l4 + 0]
                dst[t0 + 64 + l] = src[s0 + l4 + 1]
                dst[t0 + 128 + l] = src[s0 + l4 + 2]
                dst[t1 + l] = src[s0 + l4 + 3]

                dst[t1 + 64 + l] = src[s1 + l4 + 0]
                dst[t1 + 128 + l] = src[s1 + l4 + 1]
                dst[t2 + l] = src[s1 + l4 + 2]
                dst[t2 + 64 + l] = src[s1 + l4 + 3]

                dst[t2 + 128 + l] = src[s2 + l4 + 0]
                dst[t3 + l] = src[s2 + l4 + 1]
                dst[t3 + 64 + l] = src[s2 + l4 + 2]
                dst[t3 + 128 + l] = src[s2 + l4 + 3]

        rem_in = w_in + n_k64 * 384
        for r in range(rem_k16):
            to = g_out + (4 * n_k64 + r) * 192 + lane_off
            ri = rem_in + r * 96
            for l in range(32):
                dst[to + l] = src[ri + l]
                dst[to + 64 + l] = src[ri + 32 + l]
                dst[to + 128 + l] = src[ri + 64 + l]

    if sys.byteorder != "little":
        dst.byteswap()
    return dst.tobytes()


def build_shk2_table(
    tensors_bf16: Sequence[Tuple[bytes, int, int, int, Optional[bytes]]],
) -> bytes:
    """Build a per-layer or per-tensor sfc_bf16_shk2_tbl_t (12544 B) from BF16 tensors.

    Each item is (bf16_bytes, n, k, shift_mode, base_arr_or_None).
    """
    lib = load_sfc()
    counts = (ctypes.c_uint64 * SFC_SHK2_ALPHA)()
    for bf16_bytes, n, k, shift_mode, base_arr in tensors_bf16:
        w_buf = ctypes.create_string_buffer(bf16_bytes, len(bf16_bytes))
        if base_arr is None:
            blen = 1 if shift_mode == 0 else (n if shift_mode == 1 else k)
            b_buf = ctypes.create_string_buffer(blen)
            lib.sfc_compute_bfk2_base(w_buf, n, k, shift_mode, b_buf)
        else:
            b_buf = ctypes.create_string_buffer(base_arr, len(base_arr))
        lib.sfc_bf16_shk2_count(w_buf, n, k, shift_mode, b_buf, counts)

    tbl_buf = ctypes.create_string_buffer(SFC_SHK2_TBL_BYTES)
    rc = lib.sfc_bf16_shk2_build(tbl_buf, counts)
    if rc != 0:
        raise RuntimeError(f"sfc_bf16_shk2_build failed rc={rc}")
    return tbl_buf.raw


def encode_shk2_v7(
    bf16_bytes: bytes,
    n: int,
    k: int,
    shift_mode: int = 1,
    base_arr: Optional[bytes] = None,
    tbl_bytes: Optional[bytes] = None,
    sort_rows: bool = True,
) -> V7Shk2Payload:
    """Encode a BF16 [n, k] tensor directly into v7 b128 wide-bitstream format."""
    if k % 16 != 0:
        raise ValueError(f"SHK2 requires k % 16 == 0, got k={k}")
    if len(bf16_bytes) != n * k * 2:
        raise ValueError(f"expected {n * k * 2} BF16 bytes, got {len(bf16_bytes)}")

    lib = load_sfc()
    w_buf = ctypes.create_string_buffer(bf16_bytes, len(bf16_bytes))
    blen = 1 if shift_mode == 0 else (n if shift_mode == 1 else k)
    if base_arr is None:
        b_buf = ctypes.create_string_buffer(blen)
        lib.sfc_compute_bfk2_base(w_buf, n, k, shift_mode, b_buf)
        base_bytes = b_buf.raw
    else:
        base_bytes = base_arr
        b_buf = ctypes.create_string_buffer(base_bytes, len(base_bytes))

    if tbl_bytes is None:
        tbl_bytes = build_shk2_table([(bf16_bytes, n, k, shift_mode, base_bytes)])
    tbl_buf = ctypes.create_string_buffer(tbl_bytes, SFC_SHK2_TBL_BYTES)

    n_grp64 = (n + 63) // 64
    k16 = k >> 4
    cap_u32 = int(lib.sfc_bf16_shk2_stream_bound(n, k))
    init_st_buf = ctypes.create_string_buffer(n * 6)
    orig_row_buf = ctypes.create_string_buffer(n * 4)
    grp_base_buf = ctypes.create_string_buffer(n_grp64 * 4)
    s1_v6_buf = ctypes.create_string_buffer(cap_u32 * 4)
    words_out = ctypes.c_size_t(0)
    sm6_buf = ctypes.create_string_buffer(n_grp64 * k16 * 192 * 4)
    base_sorted_buf = ctypes.create_string_buffer(blen)

    rc = lib.sfc_bf16_shk2_pack(
        tbl_buf, w_buf, n, k, shift_mode, b_buf, 1 if sort_rows else 0,
        init_st_buf, orig_row_buf, grp_base_buf,
        s1_v6_buf, cap_u32, ctypes.byref(words_out), sm6_buf, base_sorted_buf,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_bf16_shk2_pack failed rc={rc}")

    v6_s1_bytes = s1_v6_buf.raw[: words_out.value * 4]
    grp_base = list(struct.unpack(f"<{n_grp64}I", grp_base_buf.raw))
    v7_s1_bytes, wave_off = transpose_shk2_s1_v6_to_v7(v6_s1_bytes, grp_base, n)
    wave_off_bytes = struct.pack(f"<{len(wave_off)}I", *wave_off)
    v7_sm6_bytes = transpose_shk2_sm6_v6_to_v7(sm6_buf.raw, n, k)

    return V7Shk2Payload(
        n=n,
        k=k,
        shift_mode=shift_mode,
        tbl_bytes=tbl_bytes,
        init_st=init_st_buf.raw,
        orig_row=orig_row_buf.raw,
        wave_off=wave_off_bytes,
        base_sorted=base_sorted_buf.raw,
        s1_v7=v7_s1_bytes,
        sm6=v7_sm6_bytes,
        v6_s1_bytes=len(v6_s1_bytes),
        v6_sm6_bytes=len(sm6_buf.raw),
    )


def decode_shk2_v7(payload: V7Shk2Payload, verify_direct_b128: bool = False) -> bytes:
    """Decode v7 SHK2 b128 payload back to bit-exact BF16 uint16 bytes.

    By default untransposes to v6 and decodes via libshannon_fast_codec.so.
    When verify_direct_b128=True, also runs the direct Python v7 b128 record
    decoder (mirroring nc16_v7_shk2_multi_b128) and asserts 0 bit flips!
    """
    n, k = payload.n, payload.k
    n_waves = payload.n_waves
    wave_off = list(struct.unpack(f"<{n_waves + 1}I", payload.wave_off))
    v6_s1, grp_base = untranspose_shk2_s1_v7_to_v6(payload.s1_v7, wave_off, n)
    v6_sm6 = untranspose_shk2_sm6_v7_to_v6(payload.sm6, n, k)

    lib = load_sfc()
    tbl_buf = ctypes.create_string_buffer(payload.tbl_bytes, SFC_SHK2_TBL_BYTES)
    bs_buf = ctypes.create_string_buffer(payload.base_sorted, len(payload.base_sorted))
    ist_buf = ctypes.create_string_buffer(payload.init_st, len(payload.init_st))
    or_buf = ctypes.create_string_buffer(payload.orig_row, len(payload.orig_row))
    gb_bytes = struct.pack(f"<{len(grp_base)}I", *grp_base)
    gb_buf = ctypes.create_string_buffer(gb_bytes, len(gb_bytes))
    s1_buf = ctypes.create_string_buffer(v6_s1, len(v6_s1))
    sm6_buf = ctypes.create_string_buffer(v6_sm6, len(v6_sm6))
    dst_buf = ctypes.create_string_buffer(n * k * 2)

    rc = lib.sfc_bf16_shk2_decode(
        tbl_buf, n, k, payload.shift_mode, bs_buf, ist_buf, or_buf, gb_buf,
        s1_buf, len(v6_s1) // 4, sm6_buf, dst_buf,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_bf16_shk2_decode failed rc={rc}")
    out = dst_buf.raw

    if verify_direct_b128:
        direct = decode_shk2_v7_direct_b128(payload)
        if direct != out:
            raise AssertionError("direct v7 b128 SHK2 decoder diverged from C reference")
    return out


def _read_sm6_v7_tile(sm6: array.array, w_idx: int, k16: int, j: int, lane32: int) -> Tuple[int, int, int]:
    """Read (p0, p1, p2) for tile j from v7 wave32 k64 b128 sm6 layout."""
    n_k64 = k16 >> 2
    w_base = w_idx * k16 * 96
    b = j >> 2
    if b < n_k64:
        bi = w_base + b * 384
        l4 = lane32 * 4
        sub = j & 3
        if sub == 0:
            s0 = bi + l4
            return sm6[s0], sm6[s0 + 1], sm6[s0 + 2]
        if sub == 1:
            s0 = bi + l4
            s1 = bi + 128 + l4
            return sm6[s0 + 3], sm6[s1], sm6[s1 + 1]
        if sub == 2:
            s1 = bi + 128 + l4
            s2 = bi + 256 + l4
            return sm6[s1 + 2], sm6[s1 + 3], sm6[s2]
        s2 = bi + 256 + l4
        return sm6[s2 + 1], sm6[s2 + 2], sm6[s2 + 3]
    r = j - (n_k64 << 2)
    ro = w_base + n_k64 * 384 + r * 96
    return sm6[ro + lane32], sm6[ro + 32 + lane32], sm6[ro + 64 + lane32]


def decode_shk2_v7_direct_b128(payload: V7Shk2Payload) -> bytes:
    """Pure-Python direct v7 b128 wave-lockstep SHK2 decoder (mirrors GPU kernel ABI)."""
    n, k = payload.n, payload.k
    k16 = k >> 4
    n_waves = payload.n_waves
    lut = struct.unpack_from(f"<{SFC_SHK2_L}I", payload.tbl_bytes, SFC_SHK2_META_BYTES)
    init_st = struct.unpack(f"<{n * 3}H", payload.init_st)
    orig_row = struct.unpack(f"<{n}I", payload.orig_row)
    wave_off = struct.unpack(f"<{n_waves + 1}I", payload.wave_off)
    s1 = array.array("I")
    s1.frombytes(payload.s1_v7)
    sm6 = array.array("I")
    sm6.frombytes(payload.sm6)
    base_arr = payload.base_sorted

    out = array.array("H", [0]) * (n * k)

    def read_wave_word(w_base: int, n_full: int, rem: int, lane32: int, wi: int) -> int:
        rec = wi >> 2
        if rec < n_full:
            return s1[w_base + rec * 128 + lane32 * 4 + (wi & 3)]
        t = wi - (n_full << 2)
        if t < rem:
            return s1[w_base + n_full * 128 + t * 32 + lane32]
        return 0

    for w_idx in range(n_waves):
        w_base = wave_off[w_idx]
        ml_w = (wave_off[w_idx + 1] - w_base) >> 5
        n_full = ml_w >> 2
        rem = ml_w & 3
        for lane32 in range(32):
            row = w_idx * 32 + lane32
            if row >= n:
                break
            orow = orig_row[row]

            # Unpack 4 x 11-bit tANS states
            uw0 = init_st[row * 3 + 0]
            uw1 = init_st[row * 3 + 1]
            uw2 = init_st[row * 3 + 2]
            st = [
                uw0 & 0x7FF,
                ((uw0 >> 11) | ((uw1 & 0x3F) << 5)) & 0x7FF,
                ((uw1 >> 6) | ((uw2 & 0x1) << 10)) & 0x7FF,
                (uw2 >> 1) & 0x7FF,
            ]
            e = [lut[s] for s in st]

            # 128-bit b128-fed MSB-first bit buffer
            buf = 0
            ba = 0
            wi = 0

            def ensure(need: int) -> None:
                nonlocal buf, ba, wi
                while ba < need:
                    w = read_wave_word(w_base, n_full, rem, lane32, wi)
                    wi += 1
                    buf = (buf << 32) | w
                    ba += 32

            ensure(64)
            rb = base_arr[row] if payload.shift_mode == 1 else base_arr[0]

            for j in range(k16):
                p0, p1, p2 = _read_sm6_v7_tile(sm6, w_idx, k16, j, lane32)
                q24s = [
                    p0 & 0xFFFFFF,
                    ((p0 >> 24) | (p1 << 8)) & 0xFFFFFF,
                    ((p1 >> 16) | (p2 << 16)) & 0xFFFFFF,
                    (p2 >> 8) & 0xFFFFFF,
                ]
                for qi in range(4):
                    q24 = q24s[qi]
                    col0 = j * 16 + qi * 4
                    ensure(44)
                    # Advance 4 tANS states
                    old_e = e[:]
                    for l4 in range(4):
                        ent = old_e[l4]
                        nb = (ent >> 16) & 0xF
                        bs = (ent >> 5) & 0x7FF
                        ba -= nb
                        kv = (buf >> ba) & ((1 << nb) - 1)
                        e[l4] = lut[bs + kv]
                    # Resolve escapes (in lane order 0..3)
                    ensure(40)
                    for l4 in range(4):
                        ent = old_e[l4]
                        col = col0 + l4
                        b_exp = base_arr[col] if payload.shift_mode == 2 else rb
                        if ent & 0x80000000:
                            ba -= 10
                            raw10 = (buf >> ba) & 0x3FF
                            de_u8 = (raw10 >> 2) & 0xFF
                            m2 = raw10 & 3
                            exp = (b_exp + de_u8) & 0xFF
                        else:
                            sym = (ent >> 21) & 0x3F
                            de = (sym >> 2) - 12
                            m2 = sym & 3
                            exp = (b_exp + de) & 0xFF
                        s6 = (q24 >> (l4 * 6)) & 0x3F
                        sign = (s6 >> 5) & 1
                        m5 = s6 & 0x1F
                        bf16 = (sign << 15) | (exp << 7) | (m2 << 5) | m5
                        out[orow * k + col] = bf16
                    buf &= (1 << ba) - 1

    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def build_shk2_v7_ksplit_checkpoints(payload: V7Shk2Payload, k_split: int) -> bytes:
    """Build exact 8-byte (ck0, ck1) checkpoints[k_split][n] for nc16_v7_shk2_ksplit_b128.

    Matches v6/v7 checkpoint bit layout:
      ck0 = st0[10:0] | (st1[10:0] << 11) | ((st2 & 0x3FF) << 22)
      ck1 = (st2 >> 10) | (st3[10:0] << 1) | (bit_rem[4:0] << 12) | (word_idx[14:0] << 17)
    Splits k16 across k_split chunks on k64 (4-tile) boundaries when k16 % 4 == 0,
    matching nc16_v7_shk2_ksplit_b128's k64 b128 loop.
    """
    n, k = payload.n, payload.k
    k16 = k >> 4
    n_k64 = k16 >> 2
    n_waves = payload.n_waves
    lut = struct.unpack_from(f"<{SFC_SHK2_L}I", payload.tbl_bytes, SFC_SHK2_META_BYTES)
    init_st = struct.unpack(f"<{n * 3}H", payload.init_st)
    wave_off = struct.unpack(f"<{n_waves + 1}I", payload.wave_off)
    s1 = array.array("I")
    s1.frombytes(payload.s1_v7)

    # Split schedule (matches GPU ksplit kernel): split k64 blocks across k_split
    if n_k64 > 0 and (k16 & 3) == 0:
        b_per = (n_k64 + k_split - 1) // k_split
        split_j_starts = [min(ks * b_per, n_k64) * 4 for ks in range(k_split)]
    else:
        j_per = (k16 + k_split - 1) // k_split
        split_j_starts = [min(ks * j_per, k16) for ks in range(k_split)]

    def read_wave_word(w_base: int, n_full: int, rem: int, lane32: int, wi: int) -> int:
        rec = wi >> 2
        if rec < n_full:
            return s1[w_base + rec * 128 + lane32 * 4 + (wi & 3)]
        t = wi - (n_full << 2)
        if t < rem:
            return s1[w_base + n_full * 128 + t * 32 + lane32]
        return 0

    chk = array.array("I", [0]) * (k_split * n * 2)
    for w_idx in range(n_waves):
        w_base = wave_off[w_idx]
        ml_w = (wave_off[w_idx + 1] - w_base) >> 5
        n_full = ml_w >> 2
        rem = ml_w & 3
        for lane32 in range(32):
            row = w_idx * 32 + lane32
            if row >= n:
                break
            uw0, uw1, uw2 = init_st[row * 3 : row * 3 + 3]
            st = [
                uw0 & 0x7FF,
                ((uw0 >> 11) | ((uw1 & 0x3F) << 5)) & 0x7FF,
                ((uw1 >> 6) | ((uw2 & 0x1) << 10)) & 0x7FF,
                (uw2 >> 1) & 0x7FF,
            ]
            e = [lut[s] for s in st]
            buf = 0
            ba = 0
            wi = 0
            bits_consumed = 0

            def ensure(need: int) -> None:
                nonlocal buf, ba, wi
                while ba < need:
                    w = read_wave_word(w_base, n_full, rem, lane32, wi)
                    wi += 1
                    buf = (buf << 32) | w
                    ba += 32

            ensure(64)
            next_ks = 0
            for j in range(k16 + 1):
                while next_ks < k_split and split_j_starts[next_ks] == j:
                    word_idx = bits_consumed >> 5
                    bit_rem = bits_consumed & 31
                    ck0 = (st[0] & 0x7FF) | ((st[1] & 0x7FF) << 11) | ((st[2] & 0x3FF) << 22)
                    ck1 = ((st[2] >> 10) & 1) | ((st[3] & 0x7FF) << 1) | (bit_rem << 12) | (word_idx << 17)
                    off = (next_ks * n + row) * 2
                    chk[off] = ck0 & 0xFFFFFFFF
                    chk[off + 1] = ck1 & 0xFFFFFFFF
                    next_ks += 1
                if j == k16:
                    break
                for _qi in range(4):
                    ensure(44)
                    old_e = e[:]
                    for l4 in range(4):
                        ent = old_e[l4]
                        nb = (ent >> 16) & 0xF
                        bs = (ent >> 5) & 0x7FF
                        ba -= nb
                        bits_consumed += nb
                        kv = (buf >> ba) & ((1 << nb) - 1)
                        st[l4] = bs + kv
                        e[l4] = lut[st[l4]]
                    ensure(40)
                    for l4 in range(4):
                        if old_e[l4] & 0x80000000:
                            ba -= 10
                            bits_consumed += 10
                    buf &= (1 << ba) - 1

    if sys.byteorder != "little":
        chk.byteswap()
    return chk.tobytes()


def decode_shk2_v7_ksplit_direct_b128(
    payload: V7Shk2Payload, k_split: int, checkpoints: bytes,
) -> bytes:
    """Direct Python verifier for nc16_v7_shk2_ksplit_b128 across all k_split slices."""
    n, k = payload.n, payload.k
    k16 = k >> 4
    n_k64 = k16 >> 2
    n_waves = payload.n_waves
    lut = struct.unpack_from(f"<{SFC_SHK2_L}I", payload.tbl_bytes, SFC_SHK2_META_BYTES)
    orig_row = struct.unpack(f"<{n}I", payload.orig_row)
    wave_off = struct.unpack(f"<{n_waves + 1}I", payload.wave_off)
    s1 = array.array("I")
    s1.frombytes(payload.s1_v7)
    sm6 = array.array("I")
    sm6.frombytes(payload.sm6)
    chk = array.array("I")
    chk.frombytes(checkpoints)
    base_arr = payload.base_sorted

    if n_k64 > 0 and (k16 & 3) == 0:
        b_per = (n_k64 + k_split - 1) // k_split
        ranges = [(min(ks * b_per, n_k64) * 4, min((ks + 1) * b_per, n_k64) * 4) for ks in range(k_split)]
    else:
        j_per = (k16 + k_split - 1) // k_split
        ranges = [(min(ks * j_per, k16), min((ks + 1) * j_per, k16)) for ks in range(k_split)]

    def read_wave_word(w_base: int, n_full: int, rem: int, lane32: int, wi: int) -> int:
        rec = wi >> 2
        if rec < n_full:
            return s1[w_base + rec * 128 + lane32 * 4 + (wi & 3)]
        t = wi - (n_full << 2)
        if t < rem:
            return s1[w_base + n_full * 128 + t * 32 + lane32]
        return 0

    out = array.array("H", [0]) * (n * k)
    for ks, (j_s, j_e) in enumerate(ranges):
        if j_s >= j_e:
            continue
        for w_idx in range(n_waves):
            w_base = wave_off[w_idx]
            ml_w = (wave_off[w_idx + 1] - w_base) >> 5
            n_full = ml_w >> 2
            rem = ml_w & 3
            for lane32 in range(32):
                row = w_idx * 32 + lane32
                if row >= n:
                    break
                orow = orig_row[row]
                off = (ks * n + row) * 2
                ck0, ck1 = chk[off], chk[off + 1]
                st = [
                    ck0 & 0x7FF,
                    (ck0 >> 11) & 0x7FF,
                    ((ck0 >> 22) & 0x3FF) | ((ck1 & 1) << 10),
                    (ck1 >> 1) & 0x7FF,
                ]
                bit_rem = (ck1 >> 12) & 31
                word_idx = ck1 >> 17
                e = [lut[s] for s in st]

                # Reconstruct exact reservoir from (word_idx, bit_rem) via b128 word reads
                w0 = read_wave_word(w_base, n_full, rem, lane32, word_idx)
                w1 = read_wave_word(w_base, n_full, rem, lane32, word_idx + 1)
                if bit_rem:
                    w2 = read_wave_word(w_base, n_full, rem, lane32, word_idx + 2)
                    buf = ((w0 << 64) | (w1 << 32) | w2) & ((1 << (96 - bit_rem)) - 1)
                    ba = 96 - bit_rem
                    wi = word_idx + 3
                else:
                    buf = (w0 << 32) | w1
                    ba = 64
                    wi = word_idx + 2

                def ensure(need: int) -> None:
                    nonlocal buf, ba, wi
                    while ba < need:
                        w = read_wave_word(w_base, n_full, rem, lane32, wi)
                        wi += 1
                        buf = (buf << 32) | w
                        ba += 32

                rb = base_arr[row] if payload.shift_mode == 1 else base_arr[0]
                for j in range(j_s, j_e):
                    p0, p1, p2 = _read_sm6_v7_tile(sm6, w_idx, k16, j, lane32)
                    q24s = [
                        p0 & 0xFFFFFF,
                        ((p0 >> 24) | (p1 << 8)) & 0xFFFFFF,
                        ((p1 >> 16) | (p2 << 16)) & 0xFFFFFF,
                        (p2 >> 8) & 0xFFFFFF,
                    ]
                    for qi in range(4):
                        q24 = q24s[qi]
                        col0 = j * 16 + qi * 4
                        ensure(44)
                        old_e = e[:]
                        for l4 in range(4):
                            ent = old_e[l4]
                            nb = (ent >> 16) & 0xF
                            bs = (ent >> 5) & 0x7FF
                            ba -= nb
                            kv = (buf >> ba) & ((1 << nb) - 1)
                            e[l4] = lut[bs + kv]
                        ensure(40)
                        for l4 in range(4):
                            ent = old_e[l4]
                            col = col0 + l4
                            b_exp = base_arr[col] if payload.shift_mode == 2 else rb
                            if ent & 0x80000000:
                                ba -= 10
                                raw10 = (buf >> ba) & 0x3FF
                                de_u8 = (raw10 >> 2) & 0xFF
                                m2 = raw10 & 3
                                exp = (b_exp + de_u8) & 0xFF
                            else:
                                sym = (ent >> 21) & 0x3F
                                de = (sym >> 2) - 12
                                m2 = sym & 3
                                exp = (b_exp + de) & 0xFF
                            s6 = (q24 >> (l4 * 6)) & 0x3F
                            sign = (s6 >> 5) & 1
                            m5 = s6 & 0x1F
                            out[orow * k + col] = (sign << 15) | (exp << 7) | (m2 << 5) | m5
                        buf &= (1 << ba) - 1

    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


# =========================================================================
# 2. MXFP4 HUF_PAIR (W1, W2_ZSKIP, W2_RM) -> v7 b128 Codec
# =========================================================================

@dataclass
class V7HufW1Payload:
    n_rows: int
    n_blocks: int
    base_e8m0: int
    tbl_bytes: bytes          # 4480 B sfc_mx4_huf_pair_tbl_t
    orig_col: bytes           # n_rows * 2 B (u16)
    wave_off_u16: bytes       # (n_waves + 1) * 4 B (u32, u16 word offsets into stream_v7)
    stream_v7: bytes          # wave32 b128 records + exact b32 tail + optional odd 64B plane + 64B sentinel
    scales_sorted: bytes      # n_rows * n_blocks B
    v6_stream_bytes: int = 0

    @property
    def n_waves(self) -> int:
        return (self.n_rows + 31) // 32


@dataclass
class V7HufW2ZskipPayload:
    n_alive: int
    base_e8m0: int
    tbl_bytes: bytes          # 4480 B
    grp64_off: bytes          # 64 * 4 B (u32 u16-word offsets)
    col_u16len: bytes         # 4096 B (u8 u16-word lengths)
    stream_v7: bytes          # exact column-contiguous u16 stream + 16 B EOF sentinel
    v6_stream_bytes: int = 0


def transpose_huf_w1_v6_to_v7(
    v6_w1: bytes,
    v6_grp_base: Sequence[int],
    n_rows: int,
    sentinel_u16: int = V7_HUF_W1_SENTINEL_U16,
) -> Tuple[bytes, List[int]]:
    """Losslessly transpose v6 u16 wave64-interleaved HUF_PAIR W1 into v7 wave32 b128 records.

    For each wave32 w of trimmed length ml_u16 u16 words/lane:
      - n_full = ml_u16 // 8 records of [lane 0..31][4 u32] = 512 B (b128 coalesced!)
      - rem_u32 = (ml_u16 % 8) // 2 tail planes of [lane 0..31] u32 = 128 B (b32 coalesced!)
      - has_odd = ml_u16 & 1: if 1, 16 u32s = 64 B packing (lane 2p, lane 2p+1)
        so GPU reads via coalesced global_load_b32 (ZERO global_load_u16 anywhere!)
    Guaranteed len(v7_w1) <= len(v6_w1) ALWAYS (0 extra padding bytes!).
    """
    n_grp64 = (n_rows + 63) // 64
    n_waves = (n_rows + 31) // 32
    assert len(v6_grp_base) == n_grp64

    src = array.array("H")
    src.frombytes(v6_w1)
    if sys.byteorder != "little":
        src.byteswap()
    body_u16 = len(src) - V6_HUF_W1_SENTINEL_U16
    assert body_u16 >= 0

    dst_u32 = array.array("I")
    wave_off_u16: List[int] = [0]

    for g in range(n_grp64):
        g_start = v6_grp_base[g]
        g_end = v6_grp_base[g + 1] if g + 1 < n_grp64 else body_u16
        ml64 = (g_end - g_start) // 64

        for half in range(2):
            w_idx = g * 2 + half
            if w_idx >= n_waves:
                break
            lane_off = half * 32

            # Trim trailing all-zero u16 planes (100% lossless)
            ml_w = ml64
            while ml_w > 0:
                pbase = g_start + (ml_w - 1) * 64 + lane_off
                if any(src[pbase:pbase + 32]):
                    break
                ml_w -= 1

            n_full = ml_w >> 3
            rem_u16 = ml_w & 7
            rem_u32 = rem_u16 >> 1
            has_odd = rem_u16 & 1

            # Full b128 records: 8 u16s = 4 u32s per lane -> 128 u32s (512 B)
            for k in range(n_full):
                rec = [0] * 128
                for j in range(4):
                    p_lo = g_start + (8 * k + 2 * j) * 64 + lane_off
                    p_hi = p_lo + 64
                    for l in range(32):
                        rec[l * 4 + j] = src[p_lo + l] | (src[p_hi + l] << 16)
                dst_u32.extend(rec)

            # Tail b32 planes: 2 u16s = 1 u32 per lane -> 32 u32s (128 B)
            for t in range(rem_u32):
                p_lo = g_start + (8 * n_full + 2 * t) * 64 + lane_off
                p_hi = p_lo + 64
                dst_u32.extend(src[p_lo + l] | (src[p_hi + l] << 16) for l in range(32))

            # Optional final odd u16 plane: 32 u16s packed as 16 u32s (64 B)
            if has_odd:
                p_odd = g_start + (8 * n_full + 2 * rem_u32) * 64 + lane_off
                dst_u32.extend(
                    src[p_odd + 2 * p] | (src[p_odd + 2 * p + 1] << 16)
                    for p in range(16)
                )

            wave_off_u16.append(len(dst_u32) * 2)

    if sentinel_u16 > 0:
        assert sentinel_u16 % 2 == 0
        dst_u32.extend([0] * (sentinel_u16 // 2))

    if sys.byteorder != "little":
        dst_u32.byteswap()
    return dst_u32.tobytes(), wave_off_u16


def untranspose_huf_w1_v7_to_v6(
    v7_w1: bytes,
    wave_off_u16: Sequence[int],
    n_rows: int,
) -> Tuple[bytes, List[int]]:
    """Inverse of transpose_huf_w1_v6_to_v7: reconstructs bit-exact v6 HUF_PAIR W1."""
    n_grp64 = (n_rows + 63) // 64
    n_waves = (n_rows + 31) // 32
    assert len(wave_off_u16) == n_waves + 1

    src_u32 = array.array("I")
    src_u32.frombytes(v7_w1)
    if sys.byteorder != "little":
        src_u32.byteswap()

    dst = array.array("H")
    grp_base: List[int] = []

    for g in range(n_grp64):
        grp_base.append(len(dst))
        w0 = g * 2
        w1 = w0 + 1
        ml0 = (wave_off_u16[w0 + 1] - wave_off_u16[w0]) >> 5
        ml1 = ((wave_off_u16[w1 + 1] - wave_off_u16[w1]) >> 5) if w1 < n_waves else 0
        ml64 = max(ml0, ml1)

        g_buf = [0] * (ml64 * 64)
        for half, w_idx, ml_w in ((0, w0, ml0), (1, w1, ml1)):
            if w_idx >= n_waves or ml_w == 0:
                continue
            u32_base = wave_off_u16[w_idx] >> 1
            lane_off = half * 32
            n_full = ml_w >> 3
            rem_u16 = ml_w & 7
            rem_u32 = rem_u16 >> 1
            has_odd = rem_u16 & 1

            for k in range(n_full):
                rbase = u32_base + k * 128
                for l in range(32):
                    for j in range(4):
                        val = src_u32[rbase + l * 4 + j]
                        g_buf[(8 * k + 2 * j) * 64 + lane_off + l] = val & 0xFFFF
                        g_buf[(8 * k + 2 * j + 1) * 64 + lane_off + l] = (val >> 16) & 0xFFFF

            tbase = u32_base + n_full * 128
            for t in range(rem_u32):
                p = tbase + t * 32
                for l in range(32):
                    val = src_u32[p + l]
                    g_buf[(8 * n_full + 2 * t) * 64 + lane_off + l] = val & 0xFFFF
                    g_buf[(8 * n_full + 2 * t + 1) * 64 + lane_off + l] = (val >> 16) & 0xFFFF

            if has_odd:
                obase = tbase + rem_u32 * 32
                row_base = (8 * n_full + 2 * rem_u32) * 64 + lane_off
                for p in range(16):
                    val = src_u32[obase + p]
                    g_buf[row_base + 2 * p] = val & 0xFFFF
                    g_buf[row_base + 2 * p + 1] = (val >> 16) & 0xFFFF

        dst.extend(g_buf)

    dst.extend([0] * V6_HUF_W1_SENTINEL_U16)
    if sys.byteorder != "little":
        dst.byteswap()
    return dst.tobytes(), grp_base


def transpose_huf_w2_rm_v6_to_v7(
    v6_w2_rm: bytes,
    v6_grp_base: Sequence[int],
    n_rows_per_chunk: int = 768,
    ksplit: int = 1,
    sentinel_u16: int = V7_HUF_W1_SENTINEL_U16,
) -> Tuple[bytes, List[int]]:
    """Losslessly transpose v6 u32-pair wave64 HUF_PAIR W2_RM into v7 wave32 b128 records."""
    ng_per_ks = (n_rows_per_chunk + 63) // 64
    n_grp64 = ng_per_ks * ksplit
    assert len(v6_grp_base) == n_grp64

    src = array.array("H")
    src.frombytes(v6_w2_rm)
    if sys.byteorder != "little":
        src.byteswap()
    body_u16 = len(src) - V6_HUF_W1_SENTINEL_U16

    dst_u32 = array.array("I")
    wave_off_u16: List[int] = [0]

    for g in range(n_grp64):
        g_start = v6_grp_base[g]
        g_end = v6_grp_base[g + 1] if g + 1 < n_grp64 else body_u16
        # v6 w2_rm stores 2 u16s per lane at tile[((wi>>1)*64 + l)*2 + (wi&1)]
        ml_u32 = (g_end - g_start) // 128

        for half in range(2):
            lane_off = half * 32
            # Trim trailing zero u32 planes
            ml_w = ml_u32
            while ml_w > 0:
                pbase = g_start + (ml_w - 1) * 128 + lane_off * 2
                if any(src[pbase:pbase + 64]):
                    break
                ml_w -= 1

            n_full = ml_w >> 2
            rem = ml_w & 3

            for k in range(n_full):
                rec = [0] * 128
                for j in range(4):
                    p = g_start + (4 * k + j) * 128 + lane_off * 2
                    for l in range(32):
                        rec[l * 4 + j] = src[p + l * 2] | (src[p + l * 2 + 1] << 16)
                dst_u32.extend(rec)

            for t in range(rem):
                p = g_start + (4 * n_full + t) * 128 + lane_off * 2
                dst_u32.extend(src[p + l * 2] | (src[p + l * 2 + 1] << 16) for l in range(32))

            wave_off_u16.append(len(dst_u32) * 2)

    if sentinel_u16 > 0:
        dst_u32.extend([0] * (sentinel_u16 // 2))
    if sys.byteorder != "little":
        dst_u32.byteswap()
    return dst_u32.tobytes(), wave_off_u16


def build_huf_pair_table(
    nib_bytes: bytes,
    scales_bytes: bytes,
    n_rows: int,
    n_blocks: int,
    base_e8m0: int,
    is_w2: int = 0,
    alive_idx: Optional[Sequence[int]] = None,
    pair_mode: int = 0,
) -> bytes:
    """Build a 4480 B sfc_mx4_huf_pair_tbl_t from MXFP4 nibbles and e8m0 scales."""
    lib = load_sfc()
    counts = (ctypes.c_uint64 * 128)()
    n_buf = ctypes.create_string_buffer(nib_bytes, len(nib_bytes))
    s_buf = ctypes.create_string_buffer(scales_bytes, len(scales_bytes))
    if alive_idx is not None:
        ab = struct.pack(f"<{len(alive_idx)}H", *alive_idx)
        a_buf = ctypes.create_string_buffer(ab, len(ab))
        na = len(alive_idx)
    else:
        a_buf = None
        na = 0
    lib.sfc_mx4_huf_pair_count(
        n_buf, s_buf, n_rows, n_blocks, base_e8m0, is_w2, a_buf, na, pair_mode, counts,
    )
    tbl_buf = ctypes.create_string_buffer(SFC_HUF_TBL_BYTES)
    rc = lib.sfc_mx4_huf_pair_build(tbl_buf, counts)
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_build failed rc={rc}")
    return tbl_buf.raw


def encode_huf_w1_v7(
    nib_bytes: bytes,
    scales_bytes: bytes,
    n_rows: int,
    n_blocks: int,
    base_e8m0: int,
    orig_col_map: Optional[Sequence[int]] = None,
    tbl_bytes: Optional[bytes] = None,
) -> V7HufW1Payload:
    """Encode MXFP4 W1 [n_rows, n_blocks*16] packed nibbles into v7 b128 format."""
    lib = load_sfc()
    if tbl_bytes is None:
        tbl_bytes = build_huf_pair_table(nib_bytes, scales_bytes, n_rows, n_blocks, base_e8m0)
    tbl_buf = ctypes.create_string_buffer(tbl_bytes, SFC_HUF_TBL_BYTES)
    n_buf = ctypes.create_string_buffer(nib_bytes, len(nib_bytes))
    s_buf = ctypes.create_string_buffer(scales_bytes, len(scales_bytes))
    if orig_col_map is None:
        orig_col_map = list(range(n_rows))
    oc_in = struct.pack(f"<{n_rows}H", *orig_col_map)
    oc_in_buf = ctypes.create_string_buffer(oc_in, len(oc_in))

    n_grp64 = (n_rows + 63) // 64
    cap_u16 = int(lib.sfc_mx4_huf_pair_stream_bound(n_rows, n_blocks * 32))
    oc_out_buf = ctypes.create_string_buffer(n_rows * 2)
    gb_buf = ctypes.create_string_buffer(n_grp64 * 4)
    st_v6_buf = ctypes.create_string_buffer(cap_u16 * 2)
    u16_out = ctypes.c_size_t(0)
    sort_ord_buf = ctypes.create_string_buffer(n_rows * 4)

    rc = lib.sfc_mx4_huf_pair_pack_w1(
        tbl_buf, n_buf, s_buf, n_rows, n_blocks, base_e8m0, oc_in_buf,
        oc_out_buf, gb_buf, st_v6_buf, cap_u16, ctypes.byref(u16_out), sort_ord_buf,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_pack_w1 failed rc={rc}")

    sort_ord = struct.unpack(f"<{n_rows}I", sort_ord_buf.raw)
    scales_sorted = bytearray(n_rows * n_blocks)
    for dst_r, src_r in enumerate(sort_ord):
        scales_sorted[dst_r * n_blocks:(dst_r + 1) * n_blocks] = (
            scales_bytes[src_r * n_blocks:(src_r + 1) * n_blocks]
        )

    v6_bytes = st_v6_buf.raw[: u16_out.value * 2]
    grp_base = list(struct.unpack(f"<{n_grp64}I", gb_buf.raw))
    v7_bytes, wave_off_u16 = transpose_huf_w1_v6_to_v7(v6_bytes, grp_base, n_rows)
    wo_bytes = struct.pack(f"<{len(wave_off_u16)}I", *wave_off_u16)

    return V7HufW1Payload(
        n_rows=n_rows,
        n_blocks=n_blocks,
        base_e8m0=base_e8m0,
        tbl_bytes=tbl_bytes,
        orig_col=oc_out_buf.raw,
        wave_off_u16=wo_bytes,
        stream_v7=v7_bytes,
        scales_sorted=bytes(scales_sorted),
        v6_stream_bytes=len(v6_bytes),
    )


def decode_huf_w1_v7_direct_b128(payload: V7HufW1Payload) -> bytes:
    """Direct Python v7 b128 wave-lockstep HUF_PAIR W1 decoder (mirrors GPU kernel)."""
    n_rows = payload.n_rows
    n_blocks = payload.n_blocks
    n_waves = payload.n_waves
    lut = struct.unpack_from("<2048H", payload.tbl_bytes, SFC_HUF_META_BYTES)
    wave_off_u16 = struct.unpack(f"<{n_waves + 1}I", payload.wave_off_u16)
    s_u32 = array.array("I")
    s_u32.frombytes(payload.stream_v7)
    out = bytearray(n_rows * n_blocks * 32)

    def read_u32(w_u32_base: int, n_full: int, rem_u32: int, has_odd: int, lane32: int, wi32: int) -> int:
        rec = wi32 >> 2
        if rec < n_full:
            return s_u32[w_u32_base + rec * 128 + lane32 * 4 + (wi32 & 3)]
        t = wi32 - (n_full << 2)
        if t < rem_u32:
            return s_u32[w_u32_base + n_full * 128 + t * 32 + lane32]
        if t == rem_u32 and has_odd:
            word = s_u32[w_u32_base + n_full * 128 + rem_u32 * 32 + (lane32 >> 1)]
            return (word >> ((lane32 & 1) * 16)) & 0xFFFF
        return 0

    for w_idx in range(n_waves):
        w_u32_base = wave_off_u16[w_idx] >> 1
        ml_u16 = (wave_off_u16[w_idx + 1] - wave_off_u16[w_idx]) >> 5
        n_full = ml_u16 >> 3
        rem_u16 = ml_u16 & 7
        rem_u32 = rem_u16 >> 1
        has_odd = rem_u16 & 1

        for lane32 in range(32):
            row = w_idx * 32 + lane32
            if row >= n_rows:
                break
            buf = 0
            ba = 0
            wi32 = 0

            def ensure(need: int) -> None:
                nonlocal buf, ba, wi32
                while ba < need:
                    w = read_u32(w_u32_base, n_full, rem_u32, has_odd, lane32, wi32)
                    wi32 += 1
                    buf |= w << ba
                    ba += 32

            for b in range(n_blocks):
                sc = payload.scales_sorted[row * n_blocks + b]
                bkt = 1024 if sc > payload.base_e8m0 else 0
                row_off = row * n_blocks * 32 + b * 32
                for p in range(16):
                    ensure(16)
                    ent = lut[bkt + (buf & 0x3FF)]
                    clen = ent & 0xF
                    m0 = (ent >> 4) & 7
                    m1 = (ent >> 7) & 7
                    nz0 = (ent >> 10) & 1
                    nz1 = (ent >> 11) & 1
                    tot = (ent >> 12) & 0xF
                    s0 = ((buf >> clen) & 1) if nz0 else 0
                    s1 = ((buf >> (clen + nz0)) & 1) if nz1 else 0
                    out[row_off + 2 * p] = (s0 << 3) | m0
                    out[row_off + 2 * p + 1] = (s1 << 3) | m1
                    buf >>= tot
                    ba -= tot
    return bytes(out)


def decode_huf_w1_v7(payload: V7HufW1Payload, verify_direct_b128: bool = False) -> bytes:
    """Decode v7 HUF_PAIR W1 payload back to bit-exact sorted-row MXFP4 nibbles."""
    n_waves = payload.n_waves
    wave_off_u16 = list(struct.unpack(f"<{n_waves + 1}I", payload.wave_off_u16))
    v6_bytes, grp_base = untranspose_huf_w1_v7_to_v6(
        payload.stream_v7, wave_off_u16, payload.n_rows,
    )
    lib = load_sfc()
    tbl_buf = ctypes.create_string_buffer(payload.tbl_bytes, SFC_HUF_TBL_BYTES)
    sc_buf = ctypes.create_string_buffer(payload.scales_sorted, len(payload.scales_sorted))
    gb_bytes = struct.pack(f"<{len(grp_base)}I", *grp_base)
    gb_buf = ctypes.create_string_buffer(gb_bytes, len(gb_bytes))
    st_buf = ctypes.create_string_buffer(v6_bytes, len(v6_bytes))
    out_buf = ctypes.create_string_buffer(payload.n_rows * payload.n_blocks * 32)

    rc = lib.sfc_mx4_huf_pair_decode_w1(
        tbl_buf, payload.n_rows, payload.n_blocks, payload.base_e8m0,
        sc_buf, gb_buf, st_buf, len(v6_bytes) // 2, out_buf,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_decode_w1 failed rc={rc}")
    out = out_buf.raw

    if verify_direct_b128:
        direct = decode_huf_w1_v7_direct_b128(payload)
        if direct != out:
            raise AssertionError("direct v7 b128 HUF W1 decoder diverged from C reference")
    return out


def transpose_huf_w2_zskip_v6_to_v7(v6_w2_stream: bytes) -> bytes:
    """Zero-copy v7 W2_ZSKIP stream with 16B EOF sentinel for 4B-aligned b128 loads."""
    # v6 appends 4 u16 (8 B) sentinel; v7 ensures >= 16 B (8 u16) sentinel at EOF
    return v6_w2_stream + b"\x00" * ((V7_HUF_W2Z_SENTINEL_U16 - V6_HUF_W2Z_SENTINEL_U16) * 2)


def encode_huf_w2_zskip_v7(
    w2_nib_bytes: bytes,
    w2_scales_bytes: bytes,
    alive_idx: Sequence[int],
    base_e8m0: int,
    tbl_bytes: Optional[bytes] = None,
) -> V7HufW2ZskipPayload:
    """Encode MXFP4 W2 [768, 4096] nibbles (2048 bytes/row) into v7 b128 W2_ZSKIP."""
    lib = load_sfc()
    n_alive = len(alive_idx)
    if tbl_bytes is None:
        tbl_bytes = build_huf_pair_table(
            w2_nib_bytes, w2_scales_bytes, 768, 128, base_e8m0,
            is_w2=1, alive_idx=alive_idx, pair_mode=1,
        )
    tbl_buf = ctypes.create_string_buffer(tbl_bytes, SFC_HUF_TBL_BYTES)
    n_buf = ctypes.create_string_buffer(w2_nib_bytes, len(w2_nib_bytes))
    s_buf = ctypes.create_string_buffer(w2_scales_bytes, len(w2_scales_bytes))
    ai_bytes = struct.pack(f"<{n_alive}H", *alive_idx)
    ai_buf = ctypes.create_string_buffer(ai_bytes, len(ai_bytes))
    grp64_buf = ctypes.create_string_buffer(64 * 4)
    clen_buf = ctypes.create_string_buffer(4096)

    cap_u16 = int(lib.sfc_mx4_huf_pair_stream_bound(768, 4096))
    st_buf = ctypes.create_string_buffer(cap_u16 * 2)
    u16_out = ctypes.c_size_t(0)

    rc = lib.sfc_mx4_huf_pair_pack_w2_zskip(
        tbl_buf, n_buf, s_buf, ai_buf, n_alive, base_e8m0,
        grp64_buf, clen_buf, st_buf, cap_u16, ctypes.byref(u16_out),
    )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_pack_w2_zskip failed rc={rc}")

    v6_bytes = st_buf.raw[: u16_out.value * 2]
    v7_bytes = transpose_huf_w2_zskip_v6_to_v7(v6_bytes)
    return V7HufW2ZskipPayload(
        n_alive=n_alive,
        base_e8m0=base_e8m0,
        tbl_bytes=tbl_bytes,
        grp64_off=grp64_buf.raw,
        col_u16len=clen_buf.raw,
        stream_v7=v7_bytes,
        v6_stream_bytes=len(v6_bytes),
    )


def decode_huf_w2_zskip_v7_direct_b128(
    payload: V7HufW2ZskipPayload,
    w2_scales_bytes: bytes,
    alive_idx: Sequence[int],
) -> bytes:
    """Direct v7 b128 W2_ZSKIP decoder using 4B-aligned b128 loads + 16b odd-start shift."""
    lut = struct.unpack_from("<2048H", payload.tbl_bytes, SFC_HUF_META_BYTES)
    grp64_off = struct.unpack("<64I", payload.grp64_off)
    col_u16len = payload.col_u16len
    stream_len_b = len(payload.stream_v7)
    stream_b = payload.stream_v7

    # Precompute abs u16 offset for each column
    col_off_u16 = [0] * 4096
    for g in range(64):
        acc = grp64_off[g]
        for l in range(64):
            c = g * 64 + l
            col_off_u16[c] = acc
            acc += col_u16len[c]

    n_alive = len(alive_idx)
    out = bytearray(768 * n_alive)

    def load_b128_aligned(byte_off: int) -> Tuple[int, int, int, int]:
        assert (byte_off & 3) == 0, f"unaligned b128 load at {byte_off}"
        clamped = min(byte_off, stream_len_b - 16)
        return struct.unpack_from("<4I", stream_b, clamped)

    for ai, c in enumerate(alive_idx):
        if col_u16len[c] == 0:
            continue
        off_u16 = col_off_u16[c]
        odd = off_u16 & 1
        aligned_byte_off = (off_u16 & ~1) * 2
        sb = c >> 5

        # Initial 128-bit b128 load + one-time 16-bit odd-start shift
        w0, w1, w2, w3 = load_b128_aligned(aligned_byte_off)
        buf = w0 | (w1 << 32) | (w2 << 64) | (w3 << 96)
        ba = 128
        if odd:
            buf >>= 16
            ba = 112
        cur_off = aligned_byte_off + 16

        for r in range(0, 768, 2):
            if ba < 32:
                q0, q1, q2, q3 = load_b128_aligned(cur_off)
                cur_off += 16
                chunk = q0 | (q1 << 32) | (q2 << 64) | (q3 << 96)
                buf |= chunk << ba
                ba += 128
            sc0 = w2_scales_bytes[r * 128 + sb]
            bkt = 1024 if sc0 > payload.base_e8m0 else 0
            ent = lut[bkt + (buf & 0x3FF)]
            clen = ent & 0xF
            m0 = (ent >> 4) & 7
            m1 = (ent >> 7) & 7
            nz0 = (ent >> 10) & 1
            nz1 = (ent >> 11) & 1
            tot = (ent >> 12) & 0xF
            s0 = ((buf >> clen) & 1) if nz0 else 0
            s1 = ((buf >> (clen + nz0)) & 1) if nz1 else 0
            out[r * n_alive + ai] = (s0 << 3) | m0
            out[(r + 1) * n_alive + ai] = (s1 << 3) | m1
            buf >>= tot
            ba -= tot

    return bytes(out)


def decode_huf_w2_zskip_v7(
    payload: V7HufW2ZskipPayload,
    w2_scales_bytes: bytes,
    alive_idx: Sequence[int],
    verify_direct_b128: bool = False,
) -> bytes:
    """Decode v7 HUF_PAIR W2_ZSKIP payload back to bit-exact [768, 4096] MXFP4 nibbles."""
    lib = load_sfc()
    tbl_buf = ctypes.create_string_buffer(payload.tbl_bytes, SFC_HUF_TBL_BYTES)
    sc_buf = ctypes.create_string_buffer(w2_scales_bytes, len(w2_scales_bytes))
    ai_bytes = struct.pack(f"<{len(alive_idx)}H", *alive_idx)
    ai_buf = ctypes.create_string_buffer(ai_bytes, len(ai_bytes))
    g64_buf = ctypes.create_string_buffer(payload.grp64_off, 64 * 4)
    cl_buf = ctypes.create_string_buffer(payload.col_u16len, 4096)
    st_buf = ctypes.create_string_buffer(payload.stream_v7, len(payload.stream_v7))
    out_buf = ctypes.create_string_buffer(768 * len(alive_idx))

    rc = lib.sfc_mx4_huf_pair_decode_w2_zskip(
        tbl_buf, sc_buf, ai_buf, len(alive_idx), payload.base_e8m0,
        g64_buf, cl_buf, st_buf, len(payload.stream_v7) // 2, out_buf,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_decode_w2_zskip failed rc={rc}")
    out = out_buf.raw

    if verify_direct_b128:
        direct = decode_huf_w2_zskip_v7_direct_b128(payload, w2_scales_bytes, alive_idx)
        if direct != out:
            raise AssertionError("direct v7 b128 W2_ZSKIP decoder diverged from C reference")
    return out


# =========================================================================
# 3. Real Zipf order_table Builder (Replaces v6 Identity Fallback #1062)
# =========================================================================

def build_zipf_order_table(
    n_moe_layers: int,
    n_experts: int,
    trace_counts: Optional[Sequence[Sequence[float]]] = None,
    expert_hotness_proxy: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
) -> bytes:
    """Build a verified per-layer Zipf hotness order_table[n_moe_layers * n_experts] u16.

    Replaces v6's identity fallback (#1062):
      - If trace_counts[mi][e] is provided, sorts experts descending by activation count
        (tie-break by expert_id ascending).
      - Else if expert_hotness_proxy[mi][e] = (n_alive, stream_bytes) is provided,
        sorts descending by structural density proxy (n_alive, stream_bytes) so hot
        information-dense experts land in low ranks (deterministic, non-identity
        whenever experts vary).
      - Validates every layer row is an exact bijection over 0..n_experts-1.
    """
    order: List[int] = []
    for mi in range(n_moe_layers):
        if trace_counts is not None:
            scores = trace_counts[mi]
            if len(scores) != n_experts:
                raise ValueError(f"layer {mi} trace len {len(scores)} != {n_experts}")
            perm = sorted(range(n_experts), key=lambda e: (-scores[e], e))
        elif expert_hotness_proxy is not None:
            prox = expert_hotness_proxy[mi]
            if len(prox) != n_experts:
                raise ValueError(f"layer {mi} proxy len {len(prox)} != {n_experts}")
            perm = sorted(range(n_experts), key=lambda e: (-prox[e][0], -prox[e][1], e))
        else:
            raise ValueError("must supply trace_counts or expert_hotness_proxy for Zipf order_table")
        if sorted(perm) != list(range(n_experts)):
            raise AssertionError(f"layer {mi} order_table is not a valid bijection")
        order.extend(perm)
    return struct.pack(f"<{len(order)}H", *order)


def verify_order_table(order_bytes: bytes, n_moe_layers: int, n_experts: int) -> Tuple[bool, int]:
    """Verify order_table bijection across all layers and count non-identity layers."""
    expected_len = n_moe_layers * n_experts * 2
    if len(order_bytes) < expected_len:
        return False, 0
    vals = struct.unpack_from(f"<{n_moe_layers * n_experts}H", order_bytes, 0)
    ident = list(range(n_experts))
    non_ident = 0
    for mi in range(n_moe_layers):
        row = list(vals[mi * n_experts:(mi + 1) * n_experts])
        if sorted(row) != ident:
            return False, non_ident
        if row != ident:
            non_ident += 1
    return True, non_ident
