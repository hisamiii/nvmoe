#!/usr/bin/env python3
"""Offline 100% bit-exact .nc16 packer (unified v3, table_log=10 GPU wire format).

Converts NemoChonk-Nano-95B-A7B-MXFP4 safetensors shards into a 4K-aligned .nc16
binary archive directly consumable by hrx-loom 0.3.0 gfx1151 wave64 .loom kernels:
  - Unified table_log=10 (exact 4096 B LDS LUTs, min_freq>=4, precomputed mask)
  - Drops unused ~147 MiB F32 qscale_weight tensors from dense packing
  - Dense BF16:
      * shared_experts.w2 / ffn.ffn.w2 (N % 768 == 0): K-major zero-skip tANS
      * other 2D BF16 (K % 16 == 0): 4-way wave64 row-major tANS + 128-bit sm
      * 1D / small / F32 router_biases: raw contiguous bytes
      * per-class min_freq in {4, 8} chosen by simulated stream size (v3)
  - Routed MXFP4 experts (4K-aligned contiguous slabs, parallel --workers):
      * Joint dead_w2+w1 exact-zero neuron strip + -0.0 -> +0.0 canonicalization
      * w1: 4-way wave64 tANS nibbles + 1-bit+escape E8M0 scales + orig_col scatter
      * w2: RAW K-major column-contiguous MXFP4 (v3 W2_RAW_KM): 384 B nibbles per
        alive column + u16 alive-rank table + [128,12,64] i8 K-major E8M0 scales.
        Replaces the v2 per-column tANS tiles that expanded 1.92x (765.4 B/col
        vs 384 B/col raw from 20-bit (st0,st1) init state per lane + wave64
        row rounding). Bit-exact, dead-column stripping intact.
  - Zero-RAM tok_embeddings section (4K-aligned, O_DIRECT 8 KiB row lookup)
  - On-demand vision_mm section (4K-aligned, same BF16 tANS format)
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import json
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Unified format constants (must match include/nc16_format.h exactly)
# ---------------------------------------------------------------------------

NC16_MAGIC = b"NC16\x00\x00\x00\x01"
NC16_VERSION = 3
NC16_VERSION_V4 = 4
NC16_VERSION_V5 = 5
NC16_PAGE_ALIGN = 4096
NC16_STREAM_ALIGN = 64
NC16_TABLE_LOG = 10
NC16_TABLE_SIZE = 1 << NC16_TABLE_LOG  # 1024
NC16_MIN_FREQ = 4
NC16_N_WAYS = 4
NC16_LUT_BYTES = NC16_TABLE_SIZE * 4  # exact 4096 B
NC16_MAX_ALPHA = 256
NC16_MAX_TABLES = 192

NC16_V4_TABLE_LOG = 9
NC16_V4_TABLE_SIZE = 1 << NC16_V4_TABLE_LOG  # 512
NC16_V4_MIN_FREQ = 2
NC16_ESC_SYM_NONE = 0xFFFF

NC16_V5_BFK2_DMIN = -9
NC16_V5_BFK2_DMAX = 5
NC16_V5_BFK2_DRANGE = 15
NC16_V5_BFK2_ESC_SYM = 60
NC16_V5_BFK2_ALPHA = 61
NC16_V5_BFK2_MIN_FREQ = 2

NC16_V5_TABLE_LOG = 8
NC16_V5_TABLE_SIZE = 1 << NC16_V5_TABLE_LOG  # 256
NC16_V5_MIN_FREQ = 1

NC16_N_LAYERS = 72
NC16_N_MOE_LAYERS = 28
NC16_N_EXPERTS = 512
NC16_EXPERT_IN_DIM = 768
NC16_EXPERT_HIDDEN_DIM = 4096
NC16_W1_SCALES_PER_ROW = 24
NC16_W2_SCALES_PER_ROW = 128
NC16_ALIVE_BITMAP_WORDS = 64

NC16_TANS_FLAG_MXFP4_NIB = 1
NC16_TANS_FLAG_BF16_EXP = 2
NC16_TANS_FLAG_BF16_EXP_ESC = 4
NC16_TANS_FLAG_MXFP4_DUAL9 = 8
NC16_TANS_FLAG_E8M0_SC9 = 16
NC16_TANS_FLAG_BF16_SHIFT_K2 = 32
NC16_TANS_FLAG_MXFP4_QUAD8 = 64
NC16_TANS_FLAG_E8M0_SC8 = 128

NC16_DTYPE_BF16 = 1
NC16_DTYPE_F32 = 2
NC16_DTYPE_U8 = 3

NC16_CODEC_RAW = 0
NC16_CODEC_BF16_TANS_W64 = 1
NC16_CODEC_BF16_W2_ZSKIP = 2
NC16_CODEC_BF16_TANS_V4 = 3
NC16_CODEC_BF16_SHIFT_K2 = 4

NC16_BFK2_SHIFT_MASK = 3
NC16_BFK2_SHIFT_CONST = 0
NC16_BFK2_SHIFT_ROW = 1
NC16_BFK2_SHIFT_COL = 2
NC16_BFK2_FLAG_SORTED = 4

NC16_HDR_FLAG_PARTIAL_PACK = 1
NC16_HDR_FLAG_EMBED_PAD8K = 2

NC16_SLAB_FLAG_W1_SCATTER = 1
NC16_SLAB_FLAG_W2_ZSKIP = 2
NC16_SLAB_FLAG_W2_RAW_KM = 4
NC16_SLAB_FLAG_W1_V4_SORTED = 8
NC16_SLAB_FLAG_W1_SCALES_TANS = 16
NC16_SLAB_FLAG_W2_V4_ZSKIP_1L = 32
NC16_SLAB_FLAG_W2_V4_ROWMAJOR = 64
NC16_SLAB_FLAG_W2_SCALES_TANS = 128
NC16_SLAB_FLAG_W1_V5_QUAD8 = 256
NC16_SLAB_FLAG_W1_SCALES_ORD1 = 512
NC16_SLAB_FLAG_W2_V5_ZSKIP_1L = 1024
NC16_SLAB_FLAG_W2_V5_ROWMAJOR = 2048
NC16_SLAB_FLAG_W2_SCALES_V5 = 4096
NC16_TBL_NONE = 0xFFFF  # sentinel when no tANS table is used

NC16_SLAB_MAGIC = 0x3253434E  # "NCS2"

DEFAULT_MODEL_DIR = (
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/"
    "NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)

# ---------------------------------------------------------------------------
# ctypes binding to libtans_codec.so
# ---------------------------------------------------------------------------


class TansEncSym(ctypes.Structure):
    _fields_ = [
        ("cum", ctypes.c_uint16),
        ("freq", ctypes.c_uint16),
        ("nb_base", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
    ]


class TansTable(ctypes.Structure):
    _fields_ = [
        ("table_log", ctypes.c_uint16),
        ("table_size", ctypes.c_uint16),
        ("alpha_size", ctypes.c_uint16),
        ("is_mxfp4", ctypes.c_uint16),
        ("norm_freq", ctypes.c_int16 * NC16_MAX_ALPHA),
        ("lut_mxfp4", ctypes.c_uint32 * NC16_TABLE_SIZE),
        ("lut_bf16", ctypes.c_uint32 * NC16_TABLE_SIZE),
        ("sym_at", ctypes.c_uint8 * NC16_TABLE_SIZE),
        ("esym", TansEncSym * NC16_MAX_ALPHA),
        ("enc_state", ctypes.c_uint16 * NC16_TABLE_SIZE),
    ]


class TansBf16V4Table(ctypes.Structure):
    _fields_ = [
        ("esc_sym", ctypes.c_uint16),
        ("n_kept", ctypes.c_uint16),
        ("is_kept", ctypes.c_uint8 * 256),
        ("base", TansTable),
    ]


class TansV4Table(ctypes.Structure):
    _fields_ = [
        ("alpha_size", ctypes.c_uint16),
        ("is_mxfp4", ctypes.c_uint16),
        ("norm_freq", ctypes.c_int16 * NC16_MAX_ALPHA),
        ("lut", ctypes.c_uint32 * NC16_V4_TABLE_SIZE),
        ("sym_at", ctypes.c_uint8 * NC16_V4_TABLE_SIZE),
        ("esym", TansEncSym * NC16_MAX_ALPHA),
        ("enc_state", ctypes.c_uint16 * NC16_V4_TABLE_SIZE),
    ]


class TansV4DualTable(ctypes.Structure):
    _fields_ = [
        ("bkt", TansV4Table * 2),
        ("lut_combined", ctypes.c_uint32 * NC16_TABLE_SIZE),
    ]


class TansBf16V5Table(ctypes.Structure):
    _fields_ = [
        ("alpha_size", ctypes.c_uint16),
        ("pad0", ctypes.c_uint16),
        ("norm_freq", ctypes.c_int16 * 64),
        ("lut", ctypes.c_uint32 * NC16_TABLE_SIZE),
        ("sym_at", ctypes.c_uint8 * NC16_TABLE_SIZE),
        ("esym", TansEncSym * 64),
        ("enc_state", ctypes.c_uint16 * NC16_TABLE_SIZE),
    ]


class TansV5Table(ctypes.Structure):
    _fields_ = [
        ("alpha_size", ctypes.c_uint16),
        ("is_mxfp4", ctypes.c_uint16),
        ("norm_freq", ctypes.c_int16 * NC16_MAX_ALPHA),
        ("lut", ctypes.c_uint32 * NC16_V5_TABLE_SIZE),
        ("sym_at", ctypes.c_uint8 * NC16_V5_TABLE_SIZE),
        ("esym", TansEncSym * NC16_MAX_ALPHA),
        ("enc_state", ctypes.c_uint16 * NC16_V5_TABLE_SIZE),
    ]


class TansV5QuadTable(ctypes.Structure):
    _fields_ = [
        ("bkt", TansV5Table * 4),
        ("lut_combined", ctypes.c_uint32 * NC16_TABLE_SIZE),
    ]


class TansV5ScalePair:
    """Wrapper to serialize ctx0 norm_freq with combined [ctx0.lut | ctx1.lut] 2 KiB GPU LUT."""

    __slots__ = ("ctx0", "ctx1")

    def __init__(self, ctx0: TansV5Table, ctx1: Optional[TansV5Table] = None):
        self.ctx0 = ctx0
        self.ctx1 = ctx1 if ctx1 is not None else ctx0


class Nc16GlobalHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint8 * 8),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("model_sha256", ctypes.c_uint8 * 32),
        ("n_layers", ctypes.c_uint32),
        ("n_moe_layers", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("expert_in_dim", ctypes.c_uint32),
        ("expert_hidden_dim", ctypes.c_uint32),
        ("table_log", ctypes.c_uint32),
        ("n_ways", ctypes.c_uint32),
        ("page_align", ctypes.c_uint32),
        ("tans_tables_offset", ctypes.c_uint64),
        ("tans_tables_bytes", ctypes.c_uint64),
        ("tans_tables_count", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dense_toc_offset", ctypes.c_uint64),
        ("dense_data_offset", ctypes.c_uint64),
        ("dense_data_bytes", ctypes.c_uint64),
        ("dense_toc_count", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("expert_toc_offset", ctypes.c_uint64),
        ("expert_data_offset", ctypes.c_uint64),
        ("expert_data_bytes", ctypes.c_uint64),
        ("expert_toc_count", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
        ("embed_offset", ctypes.c_uint64),
        ("embed_bytes", ctypes.c_uint64),
        ("embed_rows", ctypes.c_uint32),
        ("embed_cols", ctypes.c_uint32),
        ("embed_row_stride", ctypes.c_uint32),
        ("reserved2", ctypes.c_uint32),
        ("vision_toc_offset", ctypes.c_uint64),
        ("vision_data_offset", ctypes.c_uint64),
        ("vision_data_bytes", ctypes.c_uint64),
        ("vision_toc_count", ctypes.c_uint32),
        ("reserved3", ctypes.c_uint32),
        ("total_file_bytes", ctypes.c_uint64),
        ("header_crc32", ctypes.c_uint32),
        ("reserved4", ctypes.c_uint32),
        ("moe_layer_map", ctypes.c_uint16 * NC16_N_MOE_LAYERS),
        ("pad", ctypes.c_uint8 * (4096 - 304)),
    ]


class Nc16TansTableHdr(ctypes.Structure):
    _fields_ = [
        ("table_id", ctypes.c_uint32),
        ("table_log", ctypes.c_uint16),
        ("alphabet_size", ctypes.c_uint16),
        ("n_ways", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("dtable_bytes", ctypes.c_uint32),
        ("norm_freq", ctypes.c_int16 * NC16_MAX_ALPHA),
        ("crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class Nc16ExpertDesc(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("slab_bytes", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("moe_idx", ctypes.c_uint16),
        ("expert_idx", ctypes.c_uint16),
        ("n_alive", ctypes.c_uint16),
        ("tbl_w1_nib", ctypes.c_uint16),
        ("tbl_w2_nib", ctypes.c_uint16),
        ("w1_base_e8m0", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("w1_stream_bytes", ctypes.c_uint32),
        ("w2_stream_bytes", ctypes.c_uint32),
        ("neg0_canon_count", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class Nc16ExpertSlabHdr(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("moe_idx", ctypes.c_uint16),
        ("expert_idx", ctypes.c_uint16),
        ("n_alive", ctypes.c_uint16),
        ("tbl_w1_nib", ctypes.c_uint16),
        ("tbl_w2_nib", ctypes.c_uint16),
        ("w1_base_e8m0", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("w1_meta_off", ctypes.c_uint32),
        ("w1_meta_len", ctypes.c_uint32),
        ("w1_stream_off", ctypes.c_uint32),
        ("w1_stream_len", ctypes.c_uint32),
        ("w2_scales_off", ctypes.c_uint32),
        ("w2_scales_len", ctypes.c_uint32),
        ("w2_col_off_off", ctypes.c_uint32),
        ("w2_col_off_len", ctypes.c_uint32),
        ("w2_stream_off", ctypes.c_uint32),
        ("w2_stream_len", ctypes.c_uint32),
        ("neg0_canon_count", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("w2_base_e8m0", ctypes.c_uint16),
        ("tbl_w1_scale", ctypes.c_uint16),
        ("tbl_w2_scale", ctypes.c_uint16),
        ("tbl_w1_scale_ctx1", ctypes.c_uint16),
        ("w1_scales_off", ctypes.c_uint32),
        ("w1_scales_len", ctypes.c_uint32),
        ("w1_grp_base_off", ctypes.c_uint32),
        ("w2_grp_base_off", ctypes.c_uint32),
        ("w1_orig_col_off", ctypes.c_uint32),
        ("w2_orig_row_off", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 7),
        ("alive_bitmap", ctypes.c_uint64 * NC16_ALIVE_BITMAP_WORDS),
    ]


class Nc16TensorDesc(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 64),
        ("file_offset", ctypes.c_uint64),
        ("raw_bytes", ctypes.c_uint64),
        ("stream0_bytes", ctypes.c_uint32),
        ("stream1_bytes", ctypes.c_uint32),
        ("shape", ctypes.c_uint32 * 4),
        ("ndim", ctypes.c_uint8),
        ("dtype", ctypes.c_uint8),
        ("codec", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("table_id", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("crc32", ctypes.c_uint32),
        ("stream1_off", ctypes.c_uint32),
        ("stream2_bytes", ctypes.c_uint32),
    ]


assert ctypes.sizeof(Nc16GlobalHeader) == 4096
assert ctypes.sizeof(Nc16ExpertDesc) == 64
assert ctypes.sizeof(Nc16ExpertSlabHdr) == 640
assert ctypes.sizeof(Nc16TensorDesc) == 128


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def tensor_stream2_off(td: Nc16TensorDesc) -> int:
    return align_up(int(td.stream1_off) + int(td.stream1_bytes), NC16_STREAM_ALIGN)


def is_dense_w2_zskip_tensor(name: str, shape: Sequence[int]) -> bool:
    if len(shape) != 2 or (shape[0] % 768) != 0:
        return False
    return name.endswith(".shared_experts.w2.weight") or name.endswith(".ffn.ffn.w2.weight")


def dense_bf16_table_class(name: str) -> str:
    """Group dense BF16 tensors by exponent distribution so wide-tail FFN tensors
    do not dilute table_log=10 slots for narrow-exponent attention/GDP/output weights.
    """
    if name == "output.weight":
        return "output_head"
    if name.endswith(".shared_experts.w2.weight") or name.endswith(".ffn.ffn.w2.weight"):
        return "ffn_w2"
    if (
        name.endswith(".shared_experts.w1.weight")
        or name.endswith(".shared_experts.w3.weight")
        or name.endswith(".ffn.ffn.w1.weight")
        or name.endswith(".ffn.ffn.w3.weight")
    ):
        return "ffn_w1"
    return "attn_gdp"


def load_codec(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    if lib_path is None:
        lib_path = Path(__file__).resolve().parent / "libtans_codec.so"
    lib = ctypes.CDLL(str(lib_path))

    lib.nc16_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.nc16_crc32.restype = ctypes.c_uint32

    lib.tans_normalize_counts.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int16),
    ]
    lib.tans_normalize_counts.restype = ctypes.c_int

    lib.tans_build_table.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.tans_build_table.restype = ctypes.c_int

    lib.tans_w64_bf16_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_w64_bf16_stream_bound.restype = ctypes.c_size_t

    lib.tans_w64_bf16_w2_zskip_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_w64_bf16_w2_zskip_stream_bound.restype = ctypes.c_size_t

    lib.tans_w64_mxfp4_rows_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_w64_mxfp4_rows_stream_bound.restype = ctypes.c_size_t

    lib.tans_w64_mxfp4_w2_zskip_stream_bound.argtypes = [ctypes.c_size_t]
    lib.tans_w64_mxfp4_w2_zskip_stream_bound.restype = ctypes.c_size_t

    lib.tans_pack_bf16_w64.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.tans_pack_bf16_w64.restype = ctypes.c_int

    lib.tans_decode_bf16_w64.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_decode_bf16_w64.restype = ctypes.c_int

    lib.tans_pack_bf16_w2_zskip.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.tans_pack_bf16_w2_zskip.restype = ctypes.c_int

    lib.tans_decode_bf16_w2_zskip.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_decode_bf16_w2_zskip.restype = ctypes.c_int

    lib.tans_pack_mxfp4_rows_w64.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.tans_pack_mxfp4_rows_w64.restype = ctypes.c_int

    lib.tans_decode_mxfp4_rows_w64.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_decode_mxfp4_rows_w64.restype = ctypes.c_int

    lib.tans_pack_mxfp4_w2_zskip.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.tans_pack_mxfp4_w2_zskip.restype = ctypes.c_int

    lib.tans_decode_mxfp4_w2_zskip.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_decode_mxfp4_w2_zskip.restype = ctypes.c_int

    lib.nc16_pack_mxfp4_w2_raw_km.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.nc16_pack_mxfp4_w2_raw_km.restype = ctypes.c_int

    lib.nc16_decode_mxfp4_w2_raw_km.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nc16_decode_mxfp4_w2_raw_km.restype = ctypes.c_int

    lib.nc16_best_base_e8m0.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.nc16_best_base_e8m0.restype = ctypes.c_uint8

    lib.nc16_strip_and_canon_expert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nc16_strip_and_canon_expert.restype = ctypes.c_uint32

    # NC16-v4 bindings
    lib.tans_bf16_v4_build_table.argtypes = [
        ctypes.POINTER(TansBf16V4Table),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_double,
        ctypes.c_uint32,
    ]
    lib.tans_bf16_v4_build_table.restype = ctypes.c_int

    lib.tans_bf16_v4_build_from_norm.argtypes = [
        ctypes.POINTER(TansBf16V4Table),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_uint32,
    ]
    lib.tans_bf16_v4_build_from_norm.restype = ctypes.c_int

    lib.tans_bf16_v4_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_bf16_v4_stream_bound.restype = ctypes.c_size_t

    lib.tans_pack_bf16_v4.argtypes = [
        ctypes.POINTER(TansBf16V4Table),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.tans_pack_bf16_v4.restype = ctypes.c_int

    lib.tans_decode_bf16_v4.argtypes = [
        ctypes.POINTER(TansBf16V4Table),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_decode_bf16_v4.restype = ctypes.c_int

    lib.tans_v4_build_table.argtypes = [
        ctypes.POINTER(TansV4Table),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.tans_v4_build_table.restype = ctypes.c_int

    lib.tans_v4_build_table_from_norm.argtypes = [
        ctypes.POINTER(TansV4Table),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.tans_v4_build_table_from_norm.restype = ctypes.c_int

    lib.tans_v4_build_dual_table.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
    ]
    lib.tans_v4_build_dual_table.restype = ctypes.c_int

    lib.tans_v4_build_dual_from_norm.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.POINTER(ctypes.c_int16),
    ]
    lib.tans_v4_build_dual_from_norm.restype = ctypes.c_int

    lib.tans_v4_scales_w64_bound.argtypes = [ctypes.c_size_t]
    lib.tans_v4_scales_w64_bound.restype = ctypes.c_size_t

    lib.tans_v4_pack_scales_w64.argtypes = [
        ctypes.POINTER(TansV4Table),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.tans_v4_pack_scales_w64.restype = ctypes.c_int

    lib.tans_v4_decode_scales_w64.argtypes = [
        ctypes.POINTER(TansV4Table),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v4_decode_scales_w64.restype = ctypes.c_int

    lib.tans_v4_w1_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_v4_w1_stream_bound.restype = ctypes.c_size_t

    lib.tans_v4_pack_w1_w64_sorted.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.tans_v4_pack_w1_w64_sorted.restype = ctypes.c_int

    lib.tans_v4_decode_w1_w64_sorted.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_v4_decode_w1_w64_sorted.restype = ctypes.c_int

    lib.tans_v4_w2_zskip_1l_bound.argtypes = [ctypes.c_uint16]
    lib.tans_v4_w2_zskip_1l_bound.restype = ctypes.c_size_t

    lib.tans_v4_pack_w2_zskip_1l.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.tans_v4_pack_w2_zskip_1l.restype = ctypes.c_int

    lib.tans_v4_decode_w2_zskip_1l.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v4_decode_w2_zskip_1l.restype = ctypes.c_int

    lib.tans_v4_w2_rm_bound.argtypes = [ctypes.c_uint16]
    lib.tans_v4_w2_rm_bound.restype = ctypes.c_size_t

    lib.tans_v4_pack_w2_rm_w64.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.tans_v4_pack_w2_rm_w64.restype = ctypes.c_int

    lib.tans_v4_decode_w2_rm_w64.argtypes = [
        ctypes.POINTER(TansV4DualTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v4_decode_w2_rm_w64.restype = ctypes.c_int

    # ---- NC16-v5 bindings ----
    lib.tans_bf16_v5_count_syms.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_bf16_v5_count_syms.restype = None

    lib.tans_bf16_v5_build_table.argtypes = [
        ctypes.POINTER(TansBf16V5Table),
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.tans_bf16_v5_build_table.restype = ctypes.c_int

    lib.tans_bf16_v5_build_from_norm.argtypes = [
        ctypes.POINTER(TansBf16V5Table),
        ctypes.c_void_p,
    ]
    lib.tans_bf16_v5_build_from_norm.restype = ctypes.c_int

    lib.tans_bf16_v5_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_bf16_v5_stream_bound.restype = ctypes.c_size_t

    lib.tans_bf16_v5_sm6_u32_count.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_bf16_v5_sm6_u32_count.restype = ctypes.c_size_t

    lib.tans_pack_bf16_v5.argtypes = [
        ctypes.POINTER(TansBf16V5Table),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_pack_bf16_v5.restype = ctypes.c_int

    lib.tans_decode_bf16_v5.argtypes = [
        ctypes.POINTER(TansBf16V5Table),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_decode_bf16_v5.restype = ctypes.c_int

    lib.tans_v5_build_table.argtypes = [
        ctypes.POINTER(TansV5Table),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.tans_v5_build_table.restype = ctypes.c_int

    lib.tans_v5_build_table_from_norm.argtypes = [
        ctypes.POINTER(TansV5Table),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.tans_v5_build_table_from_norm.restype = ctypes.c_int

    lib.tans_v5_build_quad_table.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.tans_v5_build_quad_table.restype = ctypes.c_int

    lib.tans_v5_build_quad_from_norm.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
    ]
    lib.tans_v5_build_quad_from_norm.restype = ctypes.c_int

    lib.tans_v5_scales_w64_bound.argtypes = [ctypes.c_size_t]
    lib.tans_v5_scales_w64_bound.restype = ctypes.c_size_t

    lib.tans_v5_pack_scales_w64.argtypes = [
        ctypes.POINTER(TansV5Table),
        ctypes.POINTER(TansV5Table),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.tans_v5_pack_scales_w64.restype = ctypes.c_int

    lib.tans_v5_decode_scales_w64.argtypes = [
        ctypes.POINTER(TansV5Table),
        ctypes.POINTER(TansV5Table),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v5_decode_scales_w64.restype = ctypes.c_int

    lib.tans_v5_w1_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.tans_v5_w1_stream_bound.restype = ctypes.c_size_t

    lib.tans_v5_pack_w1_w64_u16.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tans_v5_pack_w1_w64_u16.restype = ctypes.c_int

    lib.tans_v5_decode_w1_w64_u16.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v5_decode_w1_w64_u16.restype = ctypes.c_int

    lib.tans_v5_w2_zskip_1l_bound.argtypes = [ctypes.c_uint16]
    lib.tans_v5_w2_zskip_1l_bound.restype = ctypes.c_size_t

    lib.tans_v5_pack_w2_zskip_1l.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.tans_v5_pack_w2_zskip_1l.restype = ctypes.c_int

    lib.tans_v5_decode_w2_zskip_1l.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v5_decode_w2_zskip_1l.restype = ctypes.c_int

    lib.tans_v5_w2_rm_bound.argtypes = [ctypes.c_uint16]
    lib.tans_v5_w2_rm_bound.restype = ctypes.c_size_t

    lib.tans_v5_pack_w2_rm_w64_u16.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.tans_v5_pack_w2_rm_w64_u16.restype = ctypes.c_int

    lib.tans_v5_decode_w2_rm_w64_u16.argtypes = [
        ctypes.POINTER(TansV5QuadTable),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tans_v5_decode_w2_rm_w64_u16.restype = ctypes.c_int

    return lib


# ---------------------------------------------------------------------------
# Safetensors lightweight reader (no full-file load, strict bounded RAM)
# ---------------------------------------------------------------------------


class SafetensorsIndex:
    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "consolidated.safetensors.index.json"
        self.index_sha256 = hashlib.sha256(idx_path.read_bytes()).digest()
        self.tensors: Dict[str, Tuple[Path, int, str, List[int], int, int]] = {}
        self._local = threading.local()  # per-thread handle cache (pack workers)

        for fn in sorted(os.listdir(self.model_dir)):
            if not fn.endswith(".safetensors"):
                continue
            p = self.model_dir / fn
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            hdr.pop("__metadata__", None)
            base = 8 + hlen
            for k, v in hdr.items():
                o0, o1 = v["data_offsets"]
                self.tensors[k] = (p, base + o0, v["dtype"], list(v["shape"]), o0, o1)

        self.moe_layers = sorted(
            {
                int(k.split(".")[1])
                for k in self.tensors
                if k.startswith("layers.") and ".experts." in k
            }
        )

    def _handles(self) -> Dict[Path, object]:
        h = getattr(self._local, "handles", None)
        if h is None:
            h = {}
            self._local.handles = h
        return h

    def close(self) -> None:
        for f in self._handles().values():
            f.close()
        self._handles().clear()

    def _get_file(self, path: Path):
        handles = self._handles()
        f = handles.get(path)
        if f is None:
            f = open(path, "rb")
            handles[path] = f
        return f

    def read_bytes(self, name: str) -> bytes:
        path, abs_off, _dt, _sh, o0, o1 = self.tensors[name]
        f = self._get_file(path)
        f.seek(abs_off)
        n = o1 - o0
        data = f.read(n)
        if len(data) != n:
            raise IOError(f"short read on {name}: got {len(data)} of {n}")
        return data

    def read_range(self, name: str, byte_off: int, byte_len: int) -> bytes:
        path, abs_off, _dt, _sh, o0, o1 = self.tensors[name]
        assert byte_off + byte_len <= (o1 - o0)
        f = self._get_file(path)
        f.seek(abs_off + byte_off)
        data = f.read(byte_len)
        if len(data) != byte_len:
            raise IOError(f"short range read on {name}")
        return data

    def classify(self) -> Tuple[List[str], List[str], str]:
        """Classify checkpoint keys into (dense, vision, embed_name).
        Drops mtp_layers.* and unused F32 *.qscale_weight (~147 MiB) from dense!
        """
        dense, vision = [], []
        for k in sorted(self.tensors.keys()):
            if k.startswith("mtp_"):
                continue
            elif k == "tok_embeddings.weight":
                continue
            elif k.endswith(".qscale_weight"):
                # Unused FP8/QAT calibration scales (~147 MiB F32); weights are exact BF16
                continue
            elif k.startswith(
                (
                    "vision_encoder.",
                    "vision_language_adapter.",
                    "patch_merger.",
                    "pre_mm_projector_norm.",
                )
            ):
                vision.append(k)
            elif k.startswith("layers.") and ".experts." in k:
                continue
            else:
                dense.append(k)
        return dense, vision, "tok_embeddings.weight"


def crc32_bytes(lib: ctypes.CDLL, data: bytes) -> int:
    if not data:
        return 0
    arr = np.frombuffer(data, dtype=np.uint8)
    return int(lib.nc16_crc32(arr.ctypes.data, arr.size, 0))


def build_table_from_counts(
    lib: ctypes.CDLL, counts: np.ndarray, alpha_size: int, min_freq: int = NC16_MIN_FREQ
) -> TansTable:
    c_counts = (ctypes.c_uint64 * alpha_size)()
    for i in range(alpha_size):
        c_counts[i] = int(counts[i])
    norm = (ctypes.c_int16 * NC16_MAX_ALPHA)()
    rc = lib.tans_normalize_counts(
        c_counts, alpha_size, NC16_TABLE_LOG, min_freq, norm
    )
    if rc != 0:
        raise RuntimeError(f"tans_normalize_counts failed: rc={rc}")
    tbl = TansTable()
    rc = lib.tans_build_table(ctypes.byref(tbl), norm, alpha_size, NC16_TABLE_LOG)
    if rc != 0:
        raise RuntimeError(f"tans_build_table failed: rc={rc}")
    return tbl


def serialize_table(lib: ctypes.CDLL, table_id: int, tbl) -> bytes:
    hdr = Nc16TansTableHdr()
    hdr.table_id = table_id
    hdr.n_ways = NC16_N_WAYS

    if isinstance(tbl, TansBf16V5Table):
        hdr.table_log = NC16_TABLE_LOG
        hdr.alphabet_size = NC16_V5_BFK2_ALPHA
        hdr.flags = NC16_TANS_FLAG_BF16_SHIFT_K2
        for i in range(NC16_V5_BFK2_ALPHA):
            hdr.norm_freq[i] = tbl.norm_freq[i]
        lut_bytes = bytes(tbl.lut)  # exact 4096 B
    elif isinstance(tbl, TansV5QuadTable):
        hdr.table_log = NC16_V5_TABLE_LOG
        hdr.alphabet_size = 16
        hdr.flags = NC16_TANS_FLAG_MXFP4_QUAD8
        for b in range(4):
            for i in range(16):
                hdr.norm_freq[b * 16 + i] = tbl.bkt[b].norm_freq[i]
        lut_bytes = bytes(tbl.lut_combined)  # exact 4096 B
    elif isinstance(tbl, TansV5ScalePair):
        hdr.table_log = NC16_V5_TABLE_LOG
        hdr.alphabet_size = tbl.ctx0.alpha_size
        hdr.flags = NC16_TANS_FLAG_E8M0_SC8
        ctypes.memmove(hdr.norm_freq, tbl.ctx0.norm_freq, ctypes.sizeof(hdr.norm_freq))
        # Pack ctx0 (1024 B) + ctx1 (1024 B) into first 2048 B of uniform 4096 B LUT slot
        lut_bytes = (
            bytes(tbl.ctx0.lut)
            + bytes(tbl.ctx1.lut)
            + (b"\x00" * (NC16_LUT_BYTES - 2 * NC16_V5_TABLE_SIZE * 4))
        )
    elif isinstance(tbl, TansV5Table):
        hdr.table_log = NC16_V5_TABLE_LOG
        hdr.alphabet_size = tbl.alpha_size
        hdr.flags = NC16_TANS_FLAG_E8M0_SC8
        ctypes.memmove(hdr.norm_freq, tbl.norm_freq, ctypes.sizeof(hdr.norm_freq))
        lut_bytes = (
            bytes(tbl.lut)
            + bytes(tbl.lut)
            + (b"\x00" * (NC16_LUT_BYTES - 2 * NC16_V5_TABLE_SIZE * 4))
        )
    elif isinstance(tbl, TansBf16V4Table):
        hdr.table_log = NC16_TABLE_LOG
        hdr.alphabet_size = 256
        hdr.flags = NC16_TANS_FLAG_BF16_EXP_ESC
        hdr.reserved[0] = (
            int(tbl.esc_sym) if int(tbl.esc_sym) < 256 else 0xFFFFFFFF
        )
        ctypes.memmove(hdr.norm_freq, tbl.base.norm_freq, ctypes.sizeof(hdr.norm_freq))
        lut_bytes = bytes(tbl.base.lut_bf16)
    elif isinstance(tbl, TansV4DualTable):
        hdr.table_log = NC16_V4_TABLE_LOG
        hdr.alphabet_size = 16
        hdr.flags = NC16_TANS_FLAG_MXFP4_DUAL9
        for i in range(16):
            hdr.norm_freq[i] = tbl.bkt[0].norm_freq[i]
            hdr.norm_freq[16 + i] = tbl.bkt[1].norm_freq[i]
        lut_bytes = bytes(tbl.lut_combined)  # exact 4096 B
    elif isinstance(tbl, TansV4Table):
        hdr.table_log = NC16_V4_TABLE_LOG
        hdr.alphabet_size = tbl.alpha_size
        hdr.flags = NC16_TANS_FLAG_E8M0_SC9
        ctypes.memmove(hdr.norm_freq, tbl.norm_freq, ctypes.sizeof(hdr.norm_freq))
        # Pad 2048 B LUT to uniform 4096 B LDS LUT slot
        lut_bytes = bytes(tbl.lut) + (b"\x00" * (NC16_LUT_BYTES - NC16_V4_TABLE_SIZE * 4))
    else:
        hdr.table_log = tbl.table_log
        hdr.alphabet_size = tbl.alpha_size
        ctypes.memmove(hdr.norm_freq, tbl.norm_freq, ctypes.sizeof(hdr.norm_freq))
        if tbl.is_mxfp4:
            hdr.flags = NC16_TANS_FLAG_MXFP4_NIB
            lut_bytes = bytes(tbl.lut_mxfp4)  # exact 4096 B
        else:
            hdr.flags = NC16_TANS_FLAG_BF16_EXP
            lut_bytes = bytes(tbl.lut_bf16)  # exact 4096 B

    assert len(lut_bytes) == NC16_LUT_BYTES
    hdr.dtable_bytes = len(lut_bytes)
    hdr.crc32 = crc32_bytes(lib, bytes(hdr.norm_freq) + lut_bytes)
    raw = bytes(hdr) + lut_bytes
    pad_len = align_up(len(raw), NC16_STREAM_ALIGN) - len(raw)
    return raw + (b"\x00" * pad_len)


def build_bf16_v4_table(
    lib: ctypes.CDLL, counts: np.ndarray, esc_thresh: float = 0.0, min_freq: int = NC16_MIN_FREQ
) -> TansBf16V4Table:
    c_counts = (ctypes.c_uint64 * 256)()
    for i in range(256):
        c_counts[i] = int(counts[i])
    tbl = TansBf16V4Table()
    rc = lib.tans_bf16_v4_build_table(ctypes.byref(tbl), c_counts, float(esc_thresh), int(min_freq))
    if rc != 0:
        raise RuntimeError(f"tans_bf16_v4_build_table failed: rc={rc}")
    return tbl


def build_v4_scale_table(
    lib: ctypes.CDLL, counts: np.ndarray, min_freq: int = 1
) -> TansV4Table:
    c_counts = (ctypes.c_uint64 * 256)()
    for i in range(256):
        c_counts[i] = int(counts[i])
    tbl = TansV4Table()
    rc = lib.tans_v4_build_table(ctypes.byref(tbl), c_counts, 256, int(min_freq), 0)
    if rc != 0:
        raise RuntimeError(f"tans_v4_build_table (scale) failed: rc={rc}")
    return tbl


def build_v4_dual_table(
    lib: ctypes.CDLL, cnt0: np.ndarray, cnt1: np.ndarray, min_freq: int = NC16_V4_MIN_FREQ
) -> TansV4DualTable:
    c0 = (ctypes.c_uint64 * 16)()
    c1 = (ctypes.c_uint64 * 16)()
    for i in range(16):
        c0[i] = int(cnt0[i])
        c1[i] = int(cnt1[i])
    dtbl = TansV4DualTable()
    rc = lib.tans_v4_build_dual_table(ctypes.byref(dtbl), c0, c1, int(min_freq))
    if rc != 0:
        raise RuntimeError(f"tans_v4_build_dual_table failed: rc={rc}")
    return dtbl


def pack_bf16_v4_c(
    lib: ctypes.CDLL, tbl: TansBf16V4Table, w_u16: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, k = w_u16.shape
    assert w_u16.dtype == np.uint16 and w_u16.flags.c_contiguous and (k % 16 == 0)
    n_grp = (n + 63) // 64
    row_meta2 = np.empty((n, 2), dtype=np.uint32)
    grp_base = np.empty(n_grp, dtype=np.uint32)
    cap = int(lib.tans_bf16_v4_stream_bound(n, k))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    sm = np.empty((n_grp, k // 16, 64, 16), dtype=np.uint8)
    rc = lib.tans_pack_bf16_v4(
        ctypes.byref(tbl),
        w_u16.ctypes.data,
        n,
        k,
        row_meta2.ctypes.data,
        grp_base.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
        sm.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"tans_pack_bf16_v4 failed: rc={rc}")
    return row_meta2, grp_base, stream[: int(out_words.value)].copy(), sm


def pack_v4_scales_w64_c(
    lib: ctypes.CDLL, sc_tbl: TansV4Table, scales_n_x_64: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.ascontiguousarray(scales_n_x_64, dtype=np.uint8)
    assert sc.ndim == 2 and sc.shape[1] == 64
    n_per_lane = sc.shape[0]
    init_states = np.empty(64, dtype=np.uint16)
    cap = int(lib.tans_v4_scales_w64_bound(n_per_lane))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    rc = lib.tans_v4_pack_scales_w64(
        ctypes.byref(sc_tbl),
        sc.ctypes.data,
        n_per_lane,
        init_states.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v4_pack_scales_w64 failed: rc={rc}")
    return init_states, stream[: int(out_words.value)].copy()


def pack_v4_w1_c(
    lib: ctypes.CDLL,
    dtbl: TansV4DualTable,
    nibbles: np.ndarray,
    scales: np.ndarray,
    base_e8m0: int,
    orig_col_map: Optional[np.ndarray] = None,
    inline_scales: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nib = np.ascontiguousarray(nibbles, dtype=np.uint8)
    sc = np.ascontiguousarray(scales, dtype=np.uint8)
    n_rows, n_blocks = sc.shape
    n_grp = (n_rows + 63) // 64
    row_meta2 = np.empty((n_rows, 2), dtype=np.uint32)
    grp_base = np.empty(n_grp, dtype=np.uint32)
    cap = int(lib.tans_v4_w1_stream_bound(n_rows, n_blocks))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    sorted_order = np.empty(n_rows, dtype=np.uint32)
    oc_ptr = orig_col_map.ctypes.data if orig_col_map is not None else 0
    rc = lib.tans_v4_pack_w1_w64_sorted(
        ctypes.byref(dtbl),
        nib.ctypes.data,
        sc.ctypes.data,
        n_rows,
        n_blocks,
        base_e8m0,
        oc_ptr,
        int(inline_scales),
        row_meta2.ctypes.data,
        grp_base.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
        sorted_order.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"tans_v4_pack_w1_w64_sorted failed: rc={rc}")
    return row_meta2, grp_base, stream[: int(out_words.value)].copy(), sorted_order


def pack_v4_w2_zskip_1l_c(
    lib: ctypes.CDLL,
    dtbl: TansV4DualTable,
    w2_nib_alive: np.ndarray,
    w2_scales: np.ndarray,
    alive_idx: np.ndarray,
    base_e8m0: int,
) -> Tuple[np.ndarray, np.ndarray]:
    nib = np.ascontiguousarray(w2_nib_alive, dtype=np.uint8)
    sc = np.ascontiguousarray(w2_scales, dtype=np.uint8)
    aidx = np.ascontiguousarray(alive_idx, dtype=np.uint16)
    na = int(aidx.size)
    col_off = np.empty(NC16_EXPERT_HIDDEN_DIM, dtype=np.uint32)
    cap = int(lib.tans_v4_w2_zskip_1l_bound(na))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    rc = lib.tans_v4_pack_w2_zskip_1l(
        ctypes.byref(dtbl),
        nib.ctypes.data,
        sc.ctypes.data,
        aidx.ctypes.data,
        na,
        base_e8m0,
        col_off.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v4_pack_w2_zskip_1l failed: rc={rc}")
    return col_off, stream[: int(out_words.value)].copy()


def pack_v4_w2_rm_c(
    lib: ctypes.CDLL,
    dtbl: TansV4DualTable,
    w2_nib_alive: np.ndarray,
    w2_scales: np.ndarray,
    alive_idx: np.ndarray,
    base_e8m0: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nib = np.ascontiguousarray(w2_nib_alive, dtype=np.uint8)
    sc = np.ascontiguousarray(w2_scales, dtype=np.uint8)
    aidx = np.ascontiguousarray(alive_idx, dtype=np.uint16)
    na = int(aidx.size)
    row_meta2 = np.empty((NC16_EXPERT_IN_DIM, 2), dtype=np.uint32)
    grp_base = np.empty(12, dtype=np.uint32)
    cap = int(lib.tans_v4_w2_rm_bound(na))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    rc = lib.tans_v4_pack_w2_rm_w64(
        ctypes.byref(dtbl),
        nib.ctypes.data,
        sc.ctypes.data,
        aidx.ctypes.data,
        na,
        base_e8m0,
        row_meta2.ctypes.data,
        grp_base.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v4_pack_w2_rm_w64 failed: rc={rc}")
    return row_meta2, grp_base, stream[: int(out_words.value)].copy()


# ---------------------------------------------------------------------------
# NC16-v5 Python helper wrappers
# ---------------------------------------------------------------------------

def choose_bfk2_shift_mode(name: str, shape: Sequence[int]) -> int:
    """Choose optimal neuron-axis shift mode for BF16 Shift+K2."""
    if name in ("output.weight", "tok_embeddings.weight"):
        return NC16_BFK2_SHIFT_ROW
    if (
        name.endswith(".w1.weight")
        or name.endswith(".w3.weight")
        or ".ffn.w1." in name
        or ".shared_experts.w1." in name
    ):
        return NC16_BFK2_SHIFT_ROW
    if (
        name.endswith(".w2.weight")
        or name.endswith(".routed_expert_down_proj.weight")
        or ".ffn.w2." in name
        or ".shared_experts.w2." in name
    ):
        return NC16_BFK2_SHIFT_COL
    return NC16_BFK2_SHIFT_CONST


def compute_bfk2_base(
    u16: np.ndarray,
    shift_mode: int,
    sym_bits: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-tensor / per-row / per-col exponent base for Shift+K2."""
    exp = ((u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    m, k = exp.shape
    if shift_mode == NC16_BFK2_SHIFT_CONST:
        b0 = int(np.bincount(exp.ravel(), minlength=256).argmax())
        if sym_bits is not None:
            m2 = ((u16 >> np.uint16(5)) & np.uint16(3)).astype(np.int32)
            best_b, best_c = b0, 1e30
            for cand in range(max(0, b0 - 2), min(255, b0 + 3)):
                ds = ((exp.astype(np.int16) - cand) & 0xFF).astype(np.int8)
                sym = np.where(
                    (ds >= NC16_V5_BFK2_DMIN) & (ds <= NC16_V5_BFK2_DMAX),
                    (ds.astype(np.int32) - NC16_V5_BFK2_DMIN) * 4 + m2,
                    NC16_V5_BFK2_ESC_SYM,
                )
                cost = float(sym_bits[sym].sum())
                if cost < best_c:
                    best_c = cost
                    best_b = cand
            return np.array([best_b], dtype=np.uint8)
        return np.array([b0], dtype=np.uint8)
    if shift_mode == NC16_BFK2_SHIFT_ROW:
        idx_p65 = (k * 65) // 100
        return np.ascontiguousarray(np.partition(exp, idx_p65, axis=1)[:, idx_p65], dtype=np.uint8)
    idx_p65 = (m * 65) // 100
    return np.ascontiguousarray(np.partition(exp, idx_p65, axis=0)[idx_p65, :], dtype=np.uint8)


def build_bf16_v5_table(
    lib: ctypes.CDLL, counts: np.ndarray, min_freq: int = NC16_V5_BFK2_MIN_FREQ
) -> TansBf16V5Table:
    c = np.ascontiguousarray(counts[:64], dtype=np.uint64)
    tbl = TansBf16V5Table()
    rc = lib.tans_bf16_v5_build_table(ctypes.byref(tbl), c.ctypes.data, int(min_freq))
    if rc != 0:
        raise RuntimeError(f"tans_bf16_v5_build_table failed: rc={rc}")
    return tbl


def pack_bf16_v5_c(
    lib: ctypes.CDLL,
    tbl: TansBf16V5Table,
    w_u16: np.ndarray,
    shift_mode: int,
    base_arr: np.ndarray,
    sort_rows: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u16 = np.ascontiguousarray(w_u16, dtype=np.uint16)
    n, k = u16.shape
    assert (k % 16) == 0
    base = np.ascontiguousarray(base_arr, dtype=np.uint8)
    n_grp = (n + 63) // 64
    row_meta2 = np.empty((n, 2), dtype=np.uint32)
    grp_base = np.empty(n_grp, dtype=np.uint32)
    cap = int(lib.tans_bf16_v5_stream_bound(n, k))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    sm6_cnt = int(lib.tans_bf16_v5_sm6_u32_count(n, k))
    sm6 = np.empty(sm6_cnt, dtype=np.uint32)
    base_len = 1 if shift_mode == NC16_BFK2_SHIFT_CONST else (n if shift_mode == NC16_BFK2_SHIFT_ROW else k)
    base_sorted = np.empty(base_len, dtype=np.uint8)
    rc = lib.tans_pack_bf16_v5(
        ctypes.byref(tbl),
        u16.ctypes.data,
        n,
        k,
        int(shift_mode),
        base.ctypes.data,
        int(sort_rows),
        row_meta2.ctypes.data,
        grp_base.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
        sm6.ctypes.data,
        base_sorted.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"tans_pack_bf16_v5 failed: rc={rc}")
    return row_meta2, grp_base, stream[: int(out_words.value)].copy(), sm6, base_sorted


def build_v5_scale_table(
    lib: ctypes.CDLL, counts: np.ndarray, min_freq: int = NC16_V5_MIN_FREQ
) -> TansV5Table:
    c = np.ascontiguousarray(counts[:256], dtype=np.uint64)
    tbl = TansV5Table()
    rc = lib.tans_v5_build_table(ctypes.byref(tbl), c.ctypes.data, 256, int(min_freq), 0)
    if rc != 0:
        raise RuntimeError(f"tans_v5_build_table (scale) failed: rc={rc}")
    return tbl


def build_v5_quad_table(
    lib: ctypes.CDLL,
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    min_freq: int = NC16_V5_MIN_FREQ,
) -> TansV5QuadTable:
    a0 = np.ascontiguousarray(c0[:16], dtype=np.uint64)
    a1 = np.ascontiguousarray(c1[:16], dtype=np.uint64)
    a2 = np.ascontiguousarray(c2[:16], dtype=np.uint64)
    a3 = np.ascontiguousarray(c3[:16], dtype=np.uint64)
    qt = TansV5QuadTable()
    rc = lib.tans_v5_build_quad_table(
        ctypes.byref(qt),
        a0.ctypes.data,
        a1.ctypes.data,
        a2.ctypes.data,
        a3.ctypes.data,
        int(min_freq),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v5_build_quad_table failed: rc={rc}")
    return qt


def pack_v5_scales_w64_c(
    lib: ctypes.CDLL,
    sc_ctx0: TansV5Table,
    sc_ctx1: Optional[TansV5Table],
    scales_n_x_64: np.ndarray,
    n_blk_reset: int = 0,
    base_e8m0: int = 255,
) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.ascontiguousarray(scales_n_x_64, dtype=np.uint8)
    assert sc.ndim == 2 and sc.shape[1] == 64
    n_per_lane = sc.shape[0]
    init_st = np.empty(64, dtype=np.uint8)
    cap = int(lib.tans_v5_scales_w64_bound(n_per_lane))
    stream = np.empty(cap, dtype=np.uint16)
    out_u16 = ctypes.c_size_t(0)
    t1_ref = ctypes.byref(sc_ctx1) if sc_ctx1 is not None else ctypes.byref(sc_ctx0)
    rc = lib.tans_v5_pack_scales_w64(
        ctypes.byref(sc_ctx0),
        t1_ref,
        sc.ctypes.data,
        n_per_lane,
        int(n_blk_reset),
        int(base_e8m0),
        init_st.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_u16),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v5_pack_scales_w64 failed: rc={rc}")
    return init_st, stream[: int(out_u16.value)].copy()


def pack_v5_w1_c(
    lib: ctypes.CDLL,
    qt: TansV5QuadTable,
    nibbles: np.ndarray,
    scales_e8m0: np.ndarray,
    base_e8m0: int,
    orig_col_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    nib = np.ascontiguousarray(nibbles, dtype=np.uint8)
    sc = np.ascontiguousarray(scales_e8m0, dtype=np.uint8)
    n_rows, k = nib.shape
    n_blocks = k // 32
    n_grp = (n_rows + 63) // 64
    oc_ptr = 0
    if orig_col_map is not None:
        oc_arr = np.ascontiguousarray(orig_col_map, dtype=np.uint16)
        oc_ptr = oc_arr.ctypes.data
    row_st = np.empty(n_rows, dtype=np.uint32)
    orig_col = np.empty(n_rows, dtype=np.uint16)
    grp_base = np.empty(n_grp, dtype=np.uint32)
    cap = int(lib.tans_v5_w1_stream_bound(n_rows, n_blocks))
    stream = np.empty(cap, dtype=np.uint16)
    out_u16 = ctypes.c_size_t(0)
    sord = np.empty(n_rows, dtype=np.uint32)
    neg0 = ctypes.c_uint32(0)
    rc = lib.tans_v5_pack_w1_w64_u16(
        ctypes.byref(qt),
        nib.ctypes.data,
        sc.ctypes.data,
        n_rows,
        n_blocks,
        int(base_e8m0),
        oc_ptr,
        row_st.ctypes.data,
        orig_col.ctypes.data,
        grp_base.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_u16),
        sord.ctypes.data,
        ctypes.byref(neg0),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v5_pack_w1_w64_u16 failed: rc={rc}")
    return row_st, orig_col, grp_base, stream[: int(out_u16.value)].copy(), sord, int(neg0.value)


def pack_v5_w2_zskip_1l_c(
    lib: ctypes.CDLL,
    qt: TansV5QuadTable,
    w2_nib_alive: np.ndarray,
    w2_scales: np.ndarray,
    alive_idx: np.ndarray,
    base_e8m0: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    nib = np.ascontiguousarray(w2_nib_alive, dtype=np.uint8)
    sc = np.ascontiguousarray(w2_scales, dtype=np.uint8)
    aidx = np.ascontiguousarray(alive_idx, dtype=np.uint16)
    na = int(aidx.size)
    grp64_off = np.empty(64, dtype=np.uint32)
    col_u16len = np.empty(4096, dtype=np.uint8)
    cap = int(lib.tans_v5_w2_zskip_1l_bound(na))
    stream = np.empty(cap, dtype=np.uint16)
    out_u16 = ctypes.c_size_t(0)
    neg0 = ctypes.c_uint32(0)
    rc = lib.tans_v5_pack_w2_zskip_1l(
        ctypes.byref(qt),
        nib.ctypes.data,
        sc.ctypes.data,
        aidx.ctypes.data,
        na,
        int(base_e8m0),
        grp64_off.ctypes.data,
        col_u16len.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_u16),
        ctypes.byref(neg0),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v5_pack_w2_zskip_1l failed: rc={rc}")
    return grp64_off, col_u16len, stream[: int(out_u16.value)].copy(), int(neg0.value)


def pack_v5_w2_rm_c(
    lib: ctypes.CDLL,
    qt: TansV5QuadTable,
    w2_nib_alive: np.ndarray,
    w2_scales: np.ndarray,
    alive_idx: np.ndarray,
    base_e8m0: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    nib = np.ascontiguousarray(w2_nib_alive, dtype=np.uint8)
    sc = np.ascontiguousarray(w2_scales, dtype=np.uint8)
    aidx = np.ascontiguousarray(alive_idx, dtype=np.uint16)
    na = int(aidx.size)
    row_st = np.empty(NC16_EXPERT_IN_DIM, dtype=np.uint32)
    orig_row = np.empty(NC16_EXPERT_IN_DIM, dtype=np.uint16)
    grp_base = np.empty(12, dtype=np.uint32)
    cap = int(lib.tans_v5_w2_rm_bound(na))
    stream = np.empty(cap, dtype=np.uint16)
    out_u16 = ctypes.c_size_t(0)
    neg0 = ctypes.c_uint32(0)
    rc = lib.tans_v5_pack_w2_rm_w64_u16(
        ctypes.byref(qt),
        nib.ctypes.data,
        sc.ctypes.data,
        aidx.ctypes.data,
        na,
        int(base_e8m0),
        row_st.ctypes.data,
        orig_row.ctypes.data,
        grp_base.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_u16),
        ctypes.byref(neg0),
    )
    if rc != 0:
        raise RuntimeError(f"tans_v5_pack_w2_rm_w64_u16 failed: rc={rc}")
    return row_st, orig_row, grp_base, stream[: int(out_u16.value)].copy(), int(neg0.value)


def strip_expert_c(
    lib: ctypes.CDLL, w1: bytes, w1s: bytes, w2: bytes
) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    w1_a = np.frombuffer(w1, dtype=np.uint8)
    w1s_a = np.frombuffer(w1s, dtype=np.uint8)
    w2_a = np.frombuffer(w2, dtype=np.uint8)

    bitmap = (ctypes.c_uint64 * NC16_ALIVE_BITMAP_WORDS)()
    n_alive = ctypes.c_uint16(0)
    alive_idx = np.empty(NC16_EXPERT_HIDDEN_DIM, dtype=np.uint16)
    w1_nib = np.empty(NC16_EXPERT_HIDDEN_DIM * NC16_EXPERT_IN_DIM, dtype=np.uint8)
    w1s_out = np.empty(NC16_EXPERT_HIDDEN_DIM * NC16_W1_SCALES_PER_ROW, dtype=np.uint8)
    w2_nib = np.empty(NC16_EXPERT_IN_DIM * NC16_EXPERT_HIDDEN_DIM, dtype=np.uint8)

    neg0 = int(
        lib.nc16_strip_and_canon_expert(
            w1_a.ctypes.data,
            w1s_a.ctypes.data,
            w2_a.ctypes.data,
            bitmap,
            ctypes.byref(n_alive),
            alive_idx.ctypes.data,
            w1_nib.ctypes.data,
            w1s_out.ctypes.data,
            w2_nib.ctypes.data,
        )
    )
    na = int(n_alive.value)
    bm_arr = np.ctypeslib.as_array(bitmap).copy()
    return (
        bm_arr,
        na,
        alive_idx[:na].copy(),
        w1_nib[: na * NC16_EXPERT_IN_DIM],
        w1s_out[: na * NC16_W1_SCALES_PER_ROW],
        w2_nib[: NC16_EXPERT_IN_DIM * na],
        neg0,
    )


def pack_bf16_w64_c(
    lib: ctypes.CDLL, tbl: TansTable, w_u16: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = w_u16.shape
    assert w_u16.dtype == np.uint16 and w_u16.flags.c_contiguous and (k % 16 == 0)
    row_meta = np.empty((n, 3), dtype=np.int32)
    cap = int(lib.tans_w64_bf16_stream_bound(n, k))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    n_grp = (n + 63) // 64
    sm = np.empty((n_grp, k // 16, 64, 16), dtype=np.uint8)
    rc = lib.tans_pack_bf16_w64(
        ctypes.byref(tbl),
        w_u16.ctypes.data,
        n,
        k,
        row_meta.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
        sm.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"tans_pack_bf16_w64 failed: rc={rc}")
    return row_meta, stream[: int(out_words.value)].copy(), sm


def pack_bf16_w2_zskip_c(
    lib: ctypes.CDLL, tbl: TansTable, w_u16: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = w_u16.shape
    assert w_u16.dtype == np.uint16 and w_u16.flags.c_contiguous and (n % 768 == 0)
    n_tiles = n // 768
    col_off = np.empty((k, n_tiles), dtype=np.int32)
    cap = int(lib.tans_w64_bf16_w2_zskip_stream_bound(n, k))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    sm_i32 = np.empty((k, n_tiles, 64, 3), dtype=np.int32)
    rc = lib.tans_pack_bf16_w2_zskip(
        ctypes.byref(tbl),
        w_u16.ctypes.data,
        n,
        k,
        col_off.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
        sm_i32.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"tans_pack_bf16_w2_zskip failed: rc={rc}")
    return col_off, stream[: int(out_words.value)].copy(), sm_i32


def pack_mxfp4_rows_w64_c(
    lib: ctypes.CDLL,
    tbl: TansTable,
    nibbles: np.ndarray,
    scales: np.ndarray,
    base_e8m0: int,
    orig_col_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    nib = np.ascontiguousarray(nibbles, dtype=np.uint8)
    sc = np.ascontiguousarray(scales, dtype=np.uint8)
    n = sc.shape[0]
    n_blocks = sc.shape[1]
    row_meta = np.empty((n, 3), dtype=np.int32)
    cap = int(lib.tans_w64_mxfp4_rows_stream_bound(n, n_blocks))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    oc_ptr = orig_col_map.ctypes.data if orig_col_map is not None else 0
    rc = lib.tans_pack_mxfp4_rows_w64(
        ctypes.byref(tbl),
        nib.ctypes.data,
        sc.ctypes.data,
        n,
        n_blocks,
        base_e8m0,
        oc_ptr,
        row_meta.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
    )
    if rc != 0:
        raise RuntimeError(f"tans_pack_mxfp4_rows_w64 failed: rc={rc}")
    return row_meta, stream[: int(out_words.value)].copy()


def pack_mxfp4_w2_zskip_c(
    lib: ctypes.CDLL,
    tbl: TansTable,
    nibbles: np.ndarray,
    scales: np.ndarray,
    alive_bitmap: Optional[np.ndarray] = None,
    n_alive: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nib = np.ascontiguousarray(nibbles, dtype=np.uint8)
    sc = np.ascontiguousarray(scales, dtype=np.uint8)
    n_blocks = sc.shape[1]
    n_cols = n_blocks * 32
    scales_km = np.empty((n_blocks, 12, 64), dtype=np.int8)
    col_off = np.empty(n_cols, dtype=np.int32)
    n_enc_cols = n_alive if alive_bitmap is not None else n_cols
    cap = int(lib.tans_w64_mxfp4_w2_zskip_stream_bound(n_enc_cols))
    stream = np.empty(cap, dtype=np.uint32)
    out_words = ctypes.c_size_t(0)
    bm_ptr = alive_bitmap.ctypes.data if alive_bitmap is not None else 0
    rc = lib.tans_pack_mxfp4_w2_zskip(
        ctypes.byref(tbl),
        nib.ctypes.data,
        sc.ctypes.data,
        n_blocks,
        bm_ptr,
        n_alive,
        scales_km.ctypes.data,
        col_off.ctypes.data,
        stream.ctypes.data,
        cap,
        ctypes.byref(out_words),
    )
    if rc != 0:
        raise RuntimeError(f"tans_pack_mxfp4_w2_zskip failed: rc={rc}")
    return scales_km, col_off, stream[: int(out_words.value)].copy()


def pack_mxfp4_w2_raw_km_c(
    lib: ctypes.CDLL,
    nibbles: np.ndarray,
    scales: np.ndarray,
    alive_bitmap: Optional[np.ndarray] = None,
    n_alive: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw K-major column-contiguous MXFP4 w2 (v3 W2_RAW_KM).

    nibbles: [768, n_alive] compacted alive-column nibbles (canonicalized).
    scales:  [768, n_blocks] E8M0 scales (original block layout).
    Returns (scales_km [n_blocks,12,64] i8, col_rank [n_cols] u16, raw bytes).
    """
    nib = np.ascontiguousarray(nibbles, dtype=np.uint8)
    sc = np.ascontiguousarray(scales, dtype=np.uint8)
    n_blocks = sc.shape[1]
    n_cols = n_blocks * 32
    n_enc = n_alive if alive_bitmap is not None else n_cols
    scales_km = np.empty((n_blocks, 12, 64), dtype=np.int8)
    col_rank = np.empty(n_cols, dtype=np.uint16)
    raw = np.empty(n_enc * 384, dtype=np.uint8)
    out_bytes = ctypes.c_size_t(0)
    bm_ptr = alive_bitmap.ctypes.data if alive_bitmap is not None else 0
    rc = lib.nc16_pack_mxfp4_w2_raw_km(
        nib.ctypes.data,
        sc.ctypes.data,
        n_blocks,
        bm_ptr,
        n_alive,
        scales_km.ctypes.data,
        col_rank.ctypes.data,
        raw.ctypes.data,
        raw.size,
        ctypes.byref(out_bytes),
    )
    if rc != 0:
        raise RuntimeError(f"nc16_pack_mxfp4_w2_raw_km failed: rc={rc}")
    return scales_km, col_rank, raw[: int(out_bytes.value)].copy()


# ---------------------------------------------------------------------------
# Per-class min_freq selection (bonus fix): simulated tANS stream size.
#
# Measured on the real model (see report): lowering min_freq below 4 is
# impossible for the 4-way wave64 row-major codec (u64 bitbuf refills one u32
# per 4 symbols -> nb_bits <= 8 required) and measurably HURTS every class
# (tail symbols get nb 9-10 and wave64 max-row/max-lane padding amplifies
# them). The dominant ffn-class loss is structural tile padding, not table
# starvation. Raising min_freq (>= 4 keeps nb_bits <= 8, wire-compatible)
# helps wide-tail row-major classes (ffn_w1: 1.027x -> 1.076x at mf=8).
# We therefore pick per class the better of mf in {4, 8} by exact simulation
# of the wave64 tile padding on the class's largest sample tensors.
# ---------------------------------------------------------------------------

_MF_CANDIDATES = (4, 8)


def _mean_nb_per_symbol(lib: ctypes.CDLL, counts: np.ndarray, alpha_size: int, min_freq: int) -> np.ndarray:
    """Exact per-symbol mean nb_bits over its tANS states (replica of tans_build_table)."""
    tbl = build_table_from_counts(lib, counts, alpha_size, min_freq)
    norm = np.ctypeslib.as_array(tbl.norm_freq).copy()
    sym_at = np.ctypeslib.as_array(tbl.sym_at).copy()
    occ = norm.copy()
    nb = np.zeros(NC16_TABLE_SIZE, dtype=np.int64)
    for x in range(NC16_TABLE_SIZE):
        s = int(sym_at[x])
        y = int(occ[s])
        occ[s] += 1
        nb[x] = NC16_TABLE_LOG - (y.bit_length() - 1)
    mean_nb = np.zeros(alpha_size, dtype=np.float64)
    for s in range(alpha_size):
        if norm[s] > 0:
            mean_nb[s] = nb[sym_at == s].mean()
    return mean_nb


def _sim_w64_stream_words(exp: np.ndarray, mean_nb: np.ndarray) -> int:
    """Simulated tans_pack_bf16_w64 stream words (validated vs real within 0.1%)."""
    n, k = exp.shape
    row_words = np.empty(n, dtype=np.int64)
    chunk = max(64, (8_000_000 // max(k, 1)) // 64 * 64)
    for r0 in range(0, n, chunk):
        blk = mean_nb[exp[r0 : r0 + chunk]]
        row_words[r0 : r0 + chunk] = np.ceil(blk.sum(axis=1) / 32.0).astype(np.int64)
    pad = (-n) % 64
    if pad:
        row_words = np.concatenate([row_words, np.zeros(pad, dtype=np.int64)])
    groups = row_words.reshape(-1, 64)
    return int((groups.max(axis=1) + 2).sum() * 64)


def _sim_zskip_stream_words(exp: np.ndarray, mean_nb: np.ndarray) -> int:
    """Simulated tans_pack_bf16_w2_zskip stream words (validated vs real within 0.1%)."""
    n, k = exp.shape
    n_tiles = n // 768
    total = 0
    chunk = max(1, 4_000_000 // max(n, 1))
    for k0 in range(0, k, chunk):
        blk = mean_nb[exp[:, k0 : k0 + chunk]]
        ch = blk.shape[1]
        lane_sums = blk.reshape(n_tiles, 12, 64, ch).sum(axis=1)  # [n_tiles, 64, ch]
        lane_words = np.ceil((20.0 + lane_sums) / 32.0)
        tile_rows = np.maximum(2.0, lane_words.max(axis=1))  # [n_tiles, ch]
        total += int(tile_rows.sum()) * 64
    return total + 128  # +2 sentinel rows once at stream end


def choose_class_min_freq(
    lib: ctypes.CDLL,
    idx: "SafetensorsIndex",
    cls: str,
    hist: np.ndarray,
    member_names: Sequence[str],
    is_zskip_cls: bool,
) -> int:
    """Pick min_freq in {4, 8} minimizing simulated stream bytes on the class's
    largest sample tensors. Guards: uniq*mf <= 1024 (C falls back to mf=1
    otherwise) and nb_bits <= 8 (wire format invariant)."""
    uniq = int((hist > 0).sum())
    cands = [mf for mf in _MF_CANDIDATES if uniq * mf <= NC16_TABLE_SIZE]
    if len(cands) <= 1:
        return cands[0] if cands else NC16_MIN_FREQ
    # sample up to 3 largest eligible members of the class
    sized = []
    for nm in member_names:
        _p, _ao, _dt, _sh, o0, o1 = idx.tensors[nm]
        sized.append((o1 - o0, nm))
    sized.sort(reverse=True)
    sample = [nm for _sz, nm in sized[:3]]
    best_mf, best_bytes = cands[0], None
    for mf in cands:
        mean_nb = _mean_nb_per_symbol(lib, hist, 256, mf)
        if mean_nb.max() > 8.0 + 1e-9:
            continue  # would break nb_bits <= 8 wire invariant
        total = 0
        for nm in sample:
            raw = idx.read_bytes(nm)
            _p, _ao, _dt, shape, _o0, _o1 = idx.tensors[nm]
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape[0], shape[1])
            exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
            if is_zskip_cls:
                total += _sim_zskip_stream_words(exp, mean_nb)
            else:
                total += _sim_w64_stream_words(exp, mean_nb)
        if best_bytes is None or total < best_bytes:
            best_bytes, best_mf = total, mf
    return best_mf


def pack_nc16(
    model_dir: str,
    out_path: str,
    layers_subset: Optional[Sequence[int]] = None,
    experts_subset: Optional[Sequence[int]] = None,
    dense_names: Optional[Sequence[str]] = None,
    tensor_max_rows: Optional[Dict[str, int]] = None,
    include_embed: bool = True,
    embed_max_rows: Optional[int] = None,
    include_vision: bool = True,
    embed_pad8k: bool = False,
    lib_path: Optional[Path] = None,
    workers: int = 8,
    fmt: str = "v3",
    w2_mode: str = "zskip1l",
) -> dict:
    if fmt not in ("v3", "v4", "v5"):
        raise ValueError(f"unsupported format: {fmt} (expected 'v3', 'v4', or 'v5')")
    if w2_mode not in ("zskip1l", "rowmajor"):
        raise ValueError(f"unsupported w2_mode: {w2_mode} (expected 'zskip1l' or 'rowmajor')")
    is_v4 = (fmt == "v4")
    is_v5 = (fmt == "v5")

    t_start = time.monotonic()
    lib = load_codec(lib_path)
    # warm the crc32 table init before worker threads start (lazy init race)
    _warm = np.zeros(1, dtype=np.uint8)
    lib.nc16_crc32(_warm.ctypes.data, 1, 0)
    idx = SafetensorsIndex(model_dir)
    all_dense, all_vision, embed_name = idx.classify()

    selected_moe_layers = (
        sorted(layers_subset) if layers_subset is not None else list(idx.moe_layers)
    )
    for l in selected_moe_layers:
        if l not in idx.moe_layers:
            raise ValueError(f"layer {l} is not an MoE layer (valid: {idx.moe_layers})")

    selected_experts = (
        list(experts_subset) if experts_subset is not None else list(range(NC16_N_EXPERTS))
    )
    selected_dense = list(dense_names) if dense_names is not None else all_dense
    selected_vision = all_vision if include_vision else []

    tensor_max_rows = tensor_max_rows or {}
    is_partial = (
        len(selected_moe_layers) != NC16_N_MOE_LAYERS
        or len(selected_experts) != NC16_N_EXPERTS
        or len(selected_dense) != len(all_dense)
        or bool(tensor_max_rows)
        or not include_embed
        or embed_max_rows is not None
        or not include_vision
    )

    def _read_tensor_maybe_slice(name: str) -> Tuple[bytes, List[int]]:
        _p, _ao, dt_str, shape, _o0, _o1 = idx.tensors[name]
        if name in tensor_max_rows and len(shape) == 2:
            mr = min(int(tensor_max_rows[name]), int(shape[0]))
            elem_b = 2 if dt_str == "BF16" else (4 if dt_str == "F32" else 1)
            raw = idx.read_range(name, 0, mr * int(shape[1]) * elem_b)
            return raw, [mr, int(shape[1])]
        return idx.read_bytes(name), list(shape)

    tables: List = []

    def add_table(tbl) -> int:
        tid = len(tables)
        if tid >= NC16_MAX_TABLES:
            raise RuntimeError("exceeded NC16_MAX_TABLES")
        tables.append(tbl)
        return tid

    def _is_bf16_tans_eligible(name: str) -> bool:
        _p, _ao, dt_str, shape, _o0, _o1 = idx.tensors[name]
        if dt_str != "BF16" or len(shape) != 2:
            return False
        if is_v4 or is_v5:
            return shape[1] % 16 == 0 and shape[0] * shape[1] >= 4096
        return is_dense_w2_zskip_tensor(name, shape) or (shape[1] % 16 == 0 and shape[0] * shape[1] >= 4096)

    # ------------------------------------------------------------------
    # Phase 1: Build tANS tables (v3: tlog=10; v4: BF16 esc + dual-9; v5: Shift+K2 + quad-8)
    # ------------------------------------------------------------------
    dense_cls_hists: Dict[str, np.ndarray] = {}
    dense_cls_members: Dict[str, List[str]] = {}
    dense_cls_tbl_ids: Dict[str, int] = {}
    dense_cls_min_freq: Dict[str, int] = {}
    vision_tbl_id = 0
    v5_bf16_shared_tid = NC16_TBL_NONE
    v5_bf16_sym_bits: Optional[np.ndarray] = None

    if is_v5:
        # Single shared 4 KiB LDS Shift+K2 table across ALL dense + vision BF16 tensors!
        bfk2_counts = np.zeros(64, dtype=np.uint64)
        bf_pool = [k for k in selected_dense if _is_bf16_tans_eligible(k)]
        if not bf_pool:
            bf_pool = [k for k in selected_vision if _is_bf16_tans_eligible(k)]
        # Sample up to 24 tensors across all classes when packing full 1,055-tensor dense set
        if len(bf_pool) > 24:
            step = max(1, len(bf_pool) // 24)
            bf_sample = bf_pool[::step][:24]
            for must in ("output.weight", "layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w2.weight",
                         "layers.14.shared_experts.w1.weight", "layers.14.shared_experts.w2.weight"):
                if must in bf_pool and must not in bf_sample:
                    bf_sample.append(must)
        else:
            bf_sample = bf_pool
        for k in bf_sample:
            raw, sh = _read_tensor_maybe_slice(k)
            u16 = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(sh[0], sh[1]))
            sm = choose_bfk2_shift_mode(k, sh)
            base = compute_bfk2_base(u16, sm)
            lib.tans_bf16_v5_count_syms(u16.ctypes.data, sh[0], sh[1], sm, base.ctypes.data, bfk2_counts.ctypes.data)
        if bfk2_counts.sum() > 0:
            v5_bf_tbl = build_bf16_v5_table(lib, bfk2_counts, NC16_V5_BFK2_MIN_FREQ)
            v5_bf16_shared_tid = add_table(v5_bf_tbl)
            nf = np.array([v5_bf_tbl.norm_freq[i] for i in range(NC16_V5_BFK2_ALPHA)], dtype=np.float64)
            v5_bf16_sym_bits = -np.log2(np.maximum(nf, 1.0) / float(NC16_TABLE_SIZE))
            v5_bf16_sym_bits[NC16_V5_BFK2_ESC_SYM] += 10.0
            for cls in ("output_head", "ffn_w2", "ffn_w1", "attn_gdp"):
                dense_cls_tbl_ids[cls] = v5_bf16_shared_tid
                dense_cls_min_freq[cls] = NC16_V5_BFK2_MIN_FREQ
            vision_tbl_id = v5_bf16_shared_tid
    else:
        for k in selected_dense:
            if not _is_bf16_tans_eligible(k):
                continue
            cls = dense_bf16_table_class(k)
            if cls not in dense_cls_hists:
                dense_cls_hists[cls] = np.zeros(256, dtype=np.uint64)
                dense_cls_members[cls] = []
            raw, _sh = _read_tensor_maybe_slice(k)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            exp = (u16 >> 7) & 0xFF
            dense_cls_hists[cls] += np.bincount(exp, minlength=256).astype(np.uint64)
            dense_cls_members[cls].append(k)
        for cls, hist in dense_cls_hists.items():
            if is_v4:
                dense_cls_min_freq[cls] = NC16_MIN_FREQ
                dense_cls_tbl_ids[cls] = add_table(
                    build_bf16_v4_table(lib, hist, esc_thresh=0.0, min_freq=NC16_MIN_FREQ)
                )
            else:
                members = dense_cls_members[cls]
                is_zskip_cls = all(
                    is_dense_w2_zskip_tensor(nm, idx.tensors[nm][3]) for nm in members
                )
                mf = choose_class_min_freq(lib, idx, cls, hist, members, is_zskip_cls)
                dense_cls_min_freq[cls] = mf
                dense_cls_tbl_ids[cls] = add_table(build_table_from_counts(lib, hist, 256, mf))

        if any(_is_bf16_tans_eligible(k) for k in selected_vision):
            v_hist = np.zeros(256, dtype=np.uint64)
            for k in selected_vision:
                if not _is_bf16_tans_eligible(k):
                    continue
                raw = idx.read_bytes(k)
                u16 = np.frombuffer(raw, dtype=np.uint16)
                exp = (u16 >> 7) & 0xFF
                v_hist += np.bincount(exp, minlength=256).astype(np.uint64)
            if is_v4:
                vision_tbl_id = add_table(
                    build_bf16_v4_table(lib, v_hist, esc_thresh=0.0, min_freq=NC16_MIN_FREQ)
                )
            else:
                vision_tbl_id = add_table(build_table_from_counts(lib, v_hist, 256))

    # Per-layer MXFP4 tables:
    #   v3: (tbl_w1_nib, NC16_TBL_NONE, NC16_TBL_NONE, NC16_TBL_NONE, NC16_TBL_NONE)
    #   v4: (tbl_w1_dual9, tbl_w2_dual9, tbl_w1_sc9, tbl_w2_sc9, NC16_TBL_NONE)
    #   v5: (tbl_w1_quad8, tbl_w2_quad8, tbl_w1_sc8_ctx0, tbl_w2_sc8, tbl_w1_sc8_ctx1)
    layer_tbl_ids: Dict[int, Tuple[int, int, int, int, int]] = {}
    for ml in selected_moe_layers:
        nib_sample = set(selected_experts)
        if len(selected_experts) > 32:
            step = max(1, len(selected_experts) // 32)
            nib_sample = set(selected_experts[::step][:32])

        if (not is_v4) and (not is_v5):
            h_w1n = np.zeros(16, dtype=np.uint64)
            for s in range(16):
                if s != 8:
                    h_w1n[s] = 1
            for e in nib_sample:
                w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
                w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
                w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
                _bm, _na, _aidx, w1n, _w1sa, _w2n, _neg0 = strip_expert_c(lib, w1, w1s, w2)
                h_w1n += np.bincount(w1n, minlength=16).astype(np.uint64)
            t_w1n = add_table(build_table_from_counts(lib, h_w1n, 16))
            layer_tbl_ids[ml] = (t_w1n, NC16_TBL_NONE, NC16_TBL_NONE, NC16_TBL_NONE, NC16_TBL_NONE)
        elif is_v4:
            w1_bkt = np.zeros((2, 16), dtype=np.uint64)
            w2_bkt = np.zeros((2, 16), dtype=np.uint64)
            for s in range(16):
                if s != 8:
                    w1_bkt[:, s] = 1
                    w2_bkt[:, s] = 1
            h_w1sc = np.zeros(256, dtype=np.uint64)
            h_w2sc = np.zeros(256, dtype=np.uint64)

            for e in nib_sample:
                w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
                w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
                w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
                w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
                _bm, na, aidx, w1n, w1sa, w2n, _neg0 = strip_expert_c(lib, w1, w1s, w2)
                w1n2 = w1n.reshape(na, NC16_EXPERT_IN_DIM)
                w1s2 = w1sa.reshape(na, NC16_W1_SCALES_PER_ROW)
                w2n2 = w2n.reshape(NC16_EXPERT_IN_DIM, na)
                w2s2 = np.frombuffer(w2s, dtype=np.uint8).reshape(
                    NC16_EXPERT_IN_DIM, NC16_W2_SCALES_PER_ROW
                )
                b1 = int(lib.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))
                b2 = int(lib.nc16_best_base_e8m0(w2s2.ctypes.data, w2s2.size))
                m1 = np.repeat(w1s2 > b1, 32, axis=1)
                w1_bkt[0] += np.bincount(w1n2[~m1], minlength=16).astype(np.uint64)
                w1_bkt[1] += np.bincount(w1n2[m1], minlength=16).astype(np.uint64)
                m2 = w2s2[:, aidx >> 5] > b2
                w2_bkt[0] += np.bincount(w2n2[~m2], minlength=16).astype(np.uint64)
                w2_bkt[1] += np.bincount(w2n2[m2], minlength=16).astype(np.uint64)

            # Complete scale histogram over all selected experts in this layer so
            # every E8M0 value present in any expert is guaranteed encodable.
            for e in selected_experts:
                w1s = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale"),
                    dtype=np.uint8,
                )
                w2s = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale"),
                    dtype=np.uint8,
                )
                h_w1sc += np.bincount(w1s, minlength=256).astype(np.uint64)
                h_w2sc += np.bincount(w2s, minlength=256).astype(np.uint64)

            t_w1n = add_table(build_v4_dual_table(lib, w1_bkt[0], w1_bkt[1], NC16_V4_MIN_FREQ))
            t_w2n = add_table(build_v4_dual_table(lib, w2_bkt[0], w2_bkt[1], NC16_V4_MIN_FREQ))
            t_w1sc = add_table(build_v4_scale_table(lib, h_w1sc, min_freq=1))
            t_w2sc = add_table(build_v4_scale_table(lib, h_w2sc, min_freq=1))
            layer_tbl_ids[ml] = (t_w1n, t_w2n, t_w1sc, t_w2sc, NC16_TBL_NONE)
        else:
            # NC16-v5: table_log=8 4-bucket (2-E8M0 x 2-quad_seen67) + order-1 w1 scales
            w1_c4 = np.zeros((4, 16), dtype=np.uint64)
            w2_c4 = np.zeros((4, 16), dtype=np.uint64)
            mask15 = (np.arange(16) != 8).astype(np.uint64)
            sc1_ctx = np.zeros((2, 256), dtype=np.uint64)
            sc2_all = np.zeros(256, dtype=np.uint64)

            for e in nib_sample:
                w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
                w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
                w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
                w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
                _bm, na, aidx, w1n, w1sa, w2n, _neg0 = strip_expert_c(lib, w1, w1s, w2)
                w1n_q = w1n.reshape(-1, 8, 4)  # [na*24, 8 quads, 4 lanes]
                w1s2 = w1sa.reshape(na, NC16_W1_SCALES_PER_ROW)
                w2n2 = w2n.reshape(NC16_EXPERT_IN_DIM, na)
                w2s2 = np.frombuffer(w2s, dtype=np.uint8).reshape(
                    NC16_EXPERT_IN_DIM, NC16_W2_SCALES_PER_ROW
                )
                b1 = int(lib.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))
                b2 = int(lib.nc16_best_base_e8m0(w2s2.ctypes.data, w2s2.size))

                # Quad-level causal seen_max67 for w1
                eb1 = (w1sa.ravel() > b1).astype(np.int32)
                q_hit1 = ((w1n_q & 7) >= 6).any(axis=2)  # [na*24, 8]
                seen1 = np.zeros_like(q_hit1, dtype=np.int32)
                seen1[:, 1:] = np.maximum.accumulate(q_hit1[:, :-1].astype(np.int32), axis=1)
                bkt1 = (eb1[:, None] << 1) | seen1  # [na*24, 8]
                bkt1_4 = np.broadcast_to(bkt1[:, :, None], w1n_q.shape)
                for b in range(4):
                    sel = (bkt1_4 == b)
                    if sel.any():
                        w1_c4[b] += np.bincount(w1n_q[sel], minlength=16).astype(np.uint64)

                # w2 buckets (4-bucket for ROWMAJOR, 2-bucket merged below for ZSKIP-1L)
                sb_col = aidx >> 5
                eb2_2d = (w2s2[:, sb_col] > b2).astype(np.int32)
                if w2_mode == "zskip1l":
                    sel0 = (eb2_2d == 0)
                    sel2 = (eb2_2d == 1)
                    if sel0.any():
                        w2_c4[0] += np.bincount(w2n2[sel0], minlength=16).astype(np.uint64)
                    if sel2.any():
                        w2_c4[2] += np.bincount(w2n2[sel2], minlength=16).astype(np.uint64)
                else:
                    w2_bkt = np.empty_like(eb2_2d)
                    for sb in range(NC16_W2_SCALES_PER_ROW):
                        cols = np.flatnonzero(sb_col == sb)
                        if cols.size == 0:
                            continue
                        mag = w2n2[:, cols] & 7
                        cm = np.zeros_like(mag)
                        if cols.size > 1:
                            cm[:, 1:] = np.maximum.accumulate(mag[:, :-1], axis=1)
                        w2_bkt[:, cols] = (eb2_2d[:, cols] << 1) | (cm >= 6).astype(np.int32)
                    for b in range(4):
                        sel = (w2_bkt == b)
                        if sel.any():
                            w2_c4[b] += np.bincount(w2n2[sel], minlength=16).astype(np.uint64)

            # Complete scale histograms over ALL selected experts in this layer
            for e in selected_experts:
                w1s_raw = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale"),
                    dtype=np.uint8,
                ).reshape(NC16_EXPERT_HIDDEN_DIM, NC16_W1_SCALES_PER_ROW)
                w2s_raw = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale"),
                    dtype=np.uint8,
                )
                b1 = int(lib.nc16_best_base_e8m0(w1s_raw.ctypes.data, w1s_raw.size))
                prev_gt = np.zeros_like(w1s_raw, dtype=bool)
                prev_gt[:, 1:] = (w1s_raw[:, :-1] > b1)
                sc1_ctx[0] += np.bincount(w1s_raw[~prev_gt], minlength=256).astype(np.uint64)
                sc1_ctx[1] += np.bincount(w1s_raw[prev_gt], minlength=256).astype(np.uint64)
                sc2_all += np.bincount(w2s_raw, minlength=256).astype(np.uint64)

            w1_fallback = np.maximum(w1_c4.sum(axis=0), 1)
            w1_b = [
                np.maximum(w1_c4[b] if w1_c4[b].sum() > 0 else w1_fallback, 1) * mask15
                for b in range(4)
            ]
            t_w1n = add_table(build_v5_quad_table(lib, w1_b[0], w1_b[1], w1_b[2], w1_b[3], NC16_V5_MIN_FREQ))

            if w2_mode == "zskip1l":
                w2_b0 = np.maximum(w2_c4[0] + w2_c4[1], 1) * mask15
                w2_b2 = np.maximum(w2_c4[2] + w2_c4[3], 1) * mask15
                t_w2n = add_table(build_v5_quad_table(lib, w2_b0, w2_b0, w2_b2, w2_b2, NC16_V5_MIN_FREQ))
            else:
                w2_fallback = np.maximum(w2_c4.sum(axis=0), 1)
                w2_b = [
                    np.maximum(w2_c4[b] if w2_c4[b].sum() > 0 else w2_fallback, 1) * mask15
                    for b in range(4)
                ]
                t_w2n = add_table(build_v5_quad_table(lib, w2_b[0], w2_b[1], w2_b[2], w2_b[3], NC16_V5_MIN_FREQ))

            s1_union = (sc1_ctx[0] + sc1_ctx[1]) > 0
            sc1_t0 = build_v5_scale_table(lib, np.where(s1_union, np.maximum(sc1_ctx[0], 1), 0), NC16_V5_MIN_FREQ)
            sc1_t1 = build_v5_scale_table(lib, np.where(s1_union, np.maximum(sc1_ctx[1], 1), 0), NC16_V5_MIN_FREQ)
            sc2_t = build_v5_scale_table(lib, sc2_all, NC16_V5_MIN_FREQ)
            t_w1sc0 = add_table(TansV5ScalePair(sc1_t0, sc1_t1))
            t_w1sc1 = add_table(sc1_t1)
            t_w2sc = add_table(sc2_t)
            layer_tbl_ids[ml] = (t_w1n, t_w2n, t_w1sc0, t_w2sc, t_w1sc1)

    # ------------------------------------------------------------------
    # Phase 2: Lay out sections and stream GPU-ready payloads to disk
    # ------------------------------------------------------------------
    n_expert_total = len(selected_moe_layers) * len(selected_experts)
    tans_blob = b"".join(serialize_table(lib, i, t) for i, t in enumerate(tables))

    hdr = Nc16GlobalHeader()
    ctypes.memmove(hdr.magic, NC16_MAGIC, 8)
    hdr.version = NC16_VERSION_V5 if is_v5 else (NC16_VERSION_V4 if is_v4 else NC16_VERSION)
    hdr.header_bytes = 4096
    ctypes.memmove(hdr.model_sha256, idx.index_sha256, 32)
    hdr.n_layers = NC16_N_LAYERS
    hdr.n_moe_layers = NC16_N_MOE_LAYERS
    hdr.n_experts = NC16_N_EXPERTS
    hdr.expert_in_dim = NC16_EXPERT_IN_DIM
    hdr.expert_hidden_dim = NC16_EXPERT_HIDDEN_DIM
    hdr.table_log = NC16_TABLE_LOG
    hdr.n_ways = NC16_N_WAYS
    hdr.page_align = NC16_PAGE_ALIGN
    for i, ml in enumerate(idx.moe_layers):
        hdr.moe_layer_map[i] = ml
    hdr.flags = 0
    if is_partial:
        hdr.flags |= NC16_HDR_FLAG_PARTIAL_PACK
    if embed_pad8k:
        hdr.flags |= NC16_HDR_FLAG_EMBED_PAD8K

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    stats = {
        "dense_raw_bytes": 0,
        "dense_packed_bytes": 0,
        "dense_tensors": len(selected_dense),
        "dense_w2_zskip_tensors": 0,
        "expert_raw_bytes": 0,
        "expert_slab_bytes": 0,
        "expert_payload_bytes": 0,
        "expert_count": n_expert_total,
        "expert_dead_cols": 0,
        "expert_total_cols": 0,
        "expert_neg0_canon": 0,
        "expert_w2_raw_bytes": 0,
        "vision_raw_bytes": 0,
        "vision_packed_bytes": 0,
        "embed_bytes": 0,
        "tans_tables_count": len(tables),
        "tans_tables_bytes": len(tans_blob),
    }

    dense_descs: List[Nc16TensorDesc] = []
    expert_descs: List[Nc16ExpertDesc] = []
    vision_descs: List[Nc16TensorDesc] = []

    def pad_to(f, target: int) -> None:
        cur = f.tell()
        if target > cur:
            f.write(b"\x00" * (target - cur))

    def pack_tensor_list(
        f,
        names: Sequence[str],
        bf16_tid_fn,
        descs_out: List[Nc16TensorDesc],
        count_zskip: bool = False,
    ) -> Tuple[int, int]:
        raw_sum = 0
        packed_sum = 0
        for name in names:
            _p, _ao, dt_str, _orig_shape, _o0, _o1 = idx.tensors[name]
            raw, shape = _read_tensor_maybe_slice(name)
            raw_len = len(raw)
            raw_sum += raw_len
            if len(name.encode("utf-8")) >= 64:
                raise ValueError(f"tensor name too long (>63): {name}")

            # 4K-align all tensors >= 4 KiB (or all tANS tensors) for direct O_DIRECT reads!
            align = NC16_PAGE_ALIGN if (raw_len >= 4096 or _is_bf16_tans_eligible(name)) else NC16_STREAM_ALIGN
            off = align_up(f.tell(), align)
            pad_to(f, off)

            td = Nc16TensorDesc()
            td.name = name.encode("utf-8")
            td.file_offset = off
            td.raw_bytes = raw_len
            td.ndim = len(shape)
            for si in range(min(4, len(shape))):
                td.shape[si] = shape[si]
            td.crc32 = crc32_bytes(lib, raw)

            if is_v5 and dt_str == "BF16" and _is_bf16_tans_eligible(name):
                bf16_tid = bf16_tid_fn(name)
                td.dtype = NC16_DTYPE_BF16
                td.codec = NC16_CODEC_BF16_SHIFT_K2
                td.table_id = bf16_tid
                u16 = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(shape[0], shape[1]))
                sm_mode = choose_bfk2_shift_mode(name, shape)
                base_arr = compute_bfk2_base(u16, sm_mode, sym_bits=v5_bf16_sym_bits)
                row_meta2, grp_base, stream_u32, sm6_u32, base_sorted = pack_bf16_v5_c(
                    lib, tables[bf16_tid], u16, sm_mode, base_arr, sort_rows=1
                )
                td.flags = sm_mode | NC16_BFK2_FLAG_SORTED
                td.reserved0 = int(base_sorted[0]) if sm_mode == NC16_BFK2_SHIFT_CONST else 0
                bm = row_meta2.tobytes()
                bg = grp_base.tobytes()
                bs = base_sorted.tobytes()
                gb_off = align_up(len(bm), NC16_STREAM_ALIGN)
                sh_off = align_up(gb_off + len(bg), NC16_STREAM_ALIGN)
                b0 = (
                    bm
                    + (b"\x00" * (gb_off - len(bm)))
                    + bg
                    + (b"\x00" * (sh_off - (gb_off + len(bg))))
                    + bs
                )
                b1 = stream_u32.tobytes()
                b2 = sm6_u32.tobytes()
                s1_off = align_up(len(b0), NC16_STREAM_ALIGN)
                s2_off = align_up(s1_off + len(b1), NC16_STREAM_ALIGN)
                f.write(b0)
                if s1_off > len(b0):
                    f.write(b"\x00" * (s1_off - len(b0)))
                f.write(b1)
                if s2_off > s1_off + len(b1):
                    f.write(b"\x00" * (s2_off - (s1_off + len(b1))))
                f.write(b2)
                td.stream0_bytes = len(b0)
                td.stream1_bytes = len(b1)
                td.stream1_off = s1_off
                td.stream2_bytes = len(b2)
                packed_sum += s2_off + len(b2)
            elif is_v4 and dt_str == "BF16" and _is_bf16_tans_eligible(name):
                bf16_tid = bf16_tid_fn(name)
                td.dtype = NC16_DTYPE_BF16
                td.codec = NC16_CODEC_BF16_TANS_V4
                td.table_id = bf16_tid
                u16 = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(shape[0], shape[1]))
                row_meta2, grp_base, stream_u32, sm_u8 = pack_bf16_v4_c(lib, tables[bf16_tid], u16)
                bm = row_meta2.tobytes()
                bg = grp_base.tobytes()
                gb_off = align_up(len(bm), NC16_STREAM_ALIGN)
                b0 = bm + (b"\x00" * (gb_off - len(bm))) + bg
                b1 = stream_u32.tobytes()
                b2 = sm_u8.tobytes()
                s1_off = align_up(len(b0), NC16_STREAM_ALIGN)
                s2_off = align_up(s1_off + len(b1), NC16_STREAM_ALIGN)
                f.write(b0)
                if s1_off > len(b0):
                    f.write(b"\x00" * (s1_off - len(b0)))
                f.write(b1)
                if s2_off > s1_off + len(b1):
                    f.write(b"\x00" * (s2_off - (s1_off + len(b1))))
                f.write(b2)
                td.stream0_bytes = len(b0)
                td.stream1_bytes = len(b1)
                td.stream1_off = s1_off
                td.stream2_bytes = len(b2)
                packed_sum += s2_off + len(b2)
            elif (not is_v4) and (not is_v5) and dt_str == "BF16" and is_dense_w2_zskip_tensor(name, shape):
                bf16_tid = bf16_tid_fn(name)
                td.dtype = NC16_DTYPE_BF16
                td.codec = NC16_CODEC_BF16_W2_ZSKIP
                td.table_id = bf16_tid
                u16 = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(shape[0], shape[1]))
                col_off, stream_u32, sm_i32 = pack_bf16_w2_zskip_c(lib, tables[bf16_tid], u16)
                b0 = col_off.tobytes()
                b1 = stream_u32.tobytes()
                b2 = sm_i32.tobytes()
                s1_off = align_up(len(b0), NC16_STREAM_ALIGN)
                s2_off = align_up(s1_off + len(b1), NC16_STREAM_ALIGN)
                f.write(b0)
                if s1_off > len(b0):
                    f.write(b"\x00" * (s1_off - len(b0)))
                f.write(b1)
                if s2_off > s1_off + len(b1):
                    f.write(b"\x00" * (s2_off - (s1_off + len(b1))))
                f.write(b2)
                td.stream0_bytes = len(b0)
                td.stream1_bytes = len(b1)
                td.stream1_off = s1_off
                td.stream2_bytes = len(b2)
                packed_sum += s2_off + len(b2)
                if count_zskip:
                    stats["dense_w2_zskip_tensors"] += 1
            elif dt_str == "BF16" and _is_bf16_tans_eligible(name):
                bf16_tid = bf16_tid_fn(name)
                td.dtype = NC16_DTYPE_BF16
                td.codec = NC16_CODEC_BF16_TANS_W64
                td.table_id = bf16_tid
                u16 = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(shape[0], shape[1]))
                row_meta, stream_u32, sm_u8 = pack_bf16_w64_c(lib, tables[bf16_tid], u16)
                b0 = row_meta.tobytes()
                b1 = stream_u32.tobytes()
                b2 = sm_u8.tobytes()
                s1_off = align_up(len(b0), NC16_STREAM_ALIGN)
                s2_off = align_up(s1_off + len(b1), NC16_STREAM_ALIGN)
                f.write(b0)
                if s1_off > len(b0):
                    f.write(b"\x00" * (s1_off - len(b0)))
                f.write(b1)
                if s2_off > s1_off + len(b1):
                    f.write(b"\x00" * (s2_off - (s1_off + len(b1))))
                f.write(b2)
                td.stream0_bytes = len(b0)
                td.stream1_bytes = len(b1)
                td.stream1_off = s1_off
                td.stream2_bytes = len(b2)
                packed_sum += s2_off + len(b2)
            else:
                td.dtype = NC16_DTYPE_BF16 if dt_str == "BF16" else (NC16_DTYPE_F32 if dt_str == "F32" else NC16_DTYPE_U8)
                td.codec = NC16_CODEC_RAW
                f.write(raw)
                td.stream0_bytes = raw_len
                td.stream1_bytes = 0
                td.stream1_off = 0
                td.stream2_bytes = 0
                packed_sum += raw_len

            descs_out.append(td)
        return raw_sum, packed_sum

    with open(out_path, "wb") as f:
        f.write(b"\x00" * 4096)

        # Shared 4 KiB tANS LDS LUTs (4K-aligned)
        hdr.tans_tables_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.tans_tables_offset)
        f.write(tans_blob)
        hdr.tans_tables_bytes = len(tans_blob)
        hdr.tans_tables_count = len(tables)

        # Dense TOC + data (4K-aligned)
        hdr.dense_toc_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.dense_toc_offset)
        hdr.dense_toc_count = len(selected_dense)
        f.write(b"\x00" * (hdr.dense_toc_count * ctypes.sizeof(Nc16TensorDesc)))

        hdr.dense_data_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.dense_data_offset)
        d_raw, d_packed = pack_tensor_list(
            f,
            selected_dense,
            lambda nm: dense_cls_tbl_ids[dense_bf16_table_class(nm)],
            dense_descs,
            count_zskip=True,
        )
        hdr.dense_data_bytes = align_up(f.tell() - hdr.dense_data_offset, NC16_PAGE_ALIGN)
        pad_to(f, hdr.dense_data_offset + hdr.dense_data_bytes)
        stats["dense_raw_bytes"] = d_raw
        stats["dense_packed_bytes"] = d_packed

        # Expert TOC + 4K-aligned contiguous GPU-ready expert slabs
        hdr.expert_toc_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.expert_toc_offset)
        hdr.expert_toc_count = n_expert_total
        f.write(b"\x00" * (hdr.expert_toc_count * ctypes.sizeof(Nc16ExpertDesc)))

        hdr.expert_data_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.expert_data_offset)
        moe_map = {ml: i for i, ml in enumerate(idx.moe_layers)}
        slab_hdr_sz = ctypes.sizeof(Nc16ExpertSlabHdr)  # 640 B

        def pack_expert_task(ml: int, e: int) -> dict:
            """Pack one routed expert slab. Runs in worker threads; the heavy C
            codec calls release the GIL, numpy glue is small. Read-only shared
            state: lib, idx (thread-local handles), tables, layer_tbl_ids."""
            t_w1n, t_w2n, t_w1sc, t_w2sc, t_w1sc1 = layer_tbl_ids[ml]
            midx = moe_map[ml]
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            raw_e = len(w1) + len(w1s) + len(w2) + len(w2s)

            bm_arr, na, alive_idx, w1n, w1sa, w2n, neg0 = strip_expert_c(lib, w1, w1s, w2)
            w1sa_2d = w1sa.reshape(na, NC16_W1_SCALES_PER_ROW)
            w2sa_2d = np.frombuffer(w2s, dtype=np.uint8).reshape(
                NC16_EXPERT_IN_DIM, NC16_W2_SCALES_PER_ROW
            )

            base_e8m0 = int(lib.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))

            if (not is_v4) and (not is_v5):
                w1_meta, w1_stream = pack_mxfp4_rows_w64_c(
                    lib,
                    tables[t_w1n],
                    w1n.reshape(na, NC16_EXPERT_IN_DIM),
                    w1sa_2d,
                    base_e8m0,
                    orig_col_map=alive_idx,
                )
                w2_scales, w2_rank, w2_raw = pack_mxfp4_w2_raw_km_c(
                    lib,
                    w2n.reshape(NC16_EXPERT_IN_DIM, na),
                    w2sa_2d,
                    alive_bitmap=bm_arr,
                    n_alive=na,
                )

                b_w1m = w1_meta.tobytes()
                b_w1s = w1_stream.tobytes()
                b_w2sc = w2_scales.tobytes()
                b_w2co = w2_rank.tobytes()
                b_w2st = w2_raw.tobytes()

                off_w1m = slab_hdr_sz
                off_w1s = align_up(off_w1m + len(b_w1m), NC16_STREAM_ALIGN)
                off_w2sc = align_up(off_w1s + len(b_w1s), NC16_STREAM_ALIGN)
                off_w2co = align_up(off_w2sc + len(b_w2sc), NC16_STREAM_ALIGN)
                off_w2st = align_up(off_w2co + len(b_w2co), NC16_STREAM_ALIGN)
                payload_len = off_w2st + len(b_w2st)
                slab_bytes = align_up(payload_len, NC16_PAGE_ALIGN)

                slab_flags = NC16_SLAB_FLAG_W1_SCATTER | NC16_SLAB_FLAG_W2_RAW_KM
                sh = Nc16ExpertSlabHdr()
                sh.magic = NC16_SLAB_MAGIC
                sh.layer_idx = ml
                sh.moe_idx = midx
                sh.expert_idx = e
                sh.n_alive = na
                sh.tbl_w1_nib = t_w1n
                sh.tbl_w2_nib = NC16_TBL_NONE
                sh.w1_base_e8m0 = base_e8m0
                sh.flags = slab_flags
                sh.w1_meta_off = off_w1m
                sh.w1_meta_len = len(b_w1m)
                sh.w1_stream_off = off_w1s
                sh.w1_stream_len = len(b_w1s)
                sh.w2_scales_off = off_w2sc
                sh.w2_scales_len = len(b_w2sc)
                sh.w2_col_off_off = off_w2co
                sh.w2_col_off_len = len(b_w2co)
                sh.w2_stream_off = off_w2st
                sh.w2_stream_len = len(b_w2st)
                sh.neg0_canon_count = neg0
                sh.payload_bytes = payload_len
                for wi in range(NC16_ALIVE_BITMAP_WORDS):
                    sh.alive_bitmap[wi] = int(bm_arr[wi])

                payload = bytearray(payload_len)
                payload[0:slab_hdr_sz] = bytes(sh)
                payload[off_w1m : off_w1m + len(b_w1m)] = b_w1m
                payload[off_w1s : off_w1s + len(b_w1s)] = b_w1s
                payload[off_w2sc : off_w2sc + len(b_w2sc)] = b_w2sc
                payload[off_w2co : off_w2co + len(b_w2co)] = b_w2co
                payload[off_w2st : off_w2st + len(b_w2st)] = b_w2st
                payload_bytes_obj = bytes(payload)
            elif is_v4:
                # NC16-v4: dual-bucket table_log=9 + length-sorted w1 + wave64 tANS E8M0 scales
                # + W2-ZSKIP-1L or W2-ROWMAJOR
                w2_base_e8m0 = int(lib.nc16_best_base_e8m0(w2sa_2d.ctypes.data, w2sa_2d.size))
                w1_rm2, w1_gb, w1_stream, sord = pack_v4_w1_c(
                    lib,
                    tables[t_w1n],
                    w1n.reshape(na, NC16_EXPERT_IN_DIM),
                    w1sa_2d,
                    base_e8m0,
                    orig_col_map=alive_idx,
                    inline_scales=0,
                )
                # Pack w1 scales in sorted row order, coalesced [n_grp, 24, 64]
                n_grp = (na + 63) // 64
                w1s_pad = np.full((n_grp * 64, NC16_W1_SCALES_PER_ROW), base_e8m0, dtype=np.uint8)
                w1s_pad[:na] = w1sa_2d[sord]
                w1s_coal = np.ascontiguousarray(
                    w1s_pad.reshape(n_grp, 64, NC16_W1_SCALES_PER_ROW).transpose(0, 2, 1)
                ).reshape(n_grp * NC16_W1_SCALES_PER_ROW, 64)
                w1sc_init, w1sc_st = pack_v4_scales_w64_c(lib, tables[t_w1sc], w1s_coal)

                # Pack w2 scales [768, 128] viewed directly as [1536, 64]
                w2sc_init, w2sc_st = pack_v4_scales_w64_c(
                    lib, tables[t_w2sc], w2sa_2d.reshape(1536, 64)
                )

                if w2_mode == "zskip1l":
                    w2_co, w2_st = pack_v4_w2_zskip_1l_c(
                        lib, tables[t_w2n], w2n.reshape(NC16_EXPERT_IN_DIM, na),
                        w2sa_2d, alive_idx, w2_base_e8m0,
                    )
                    b_w2co = w2_co.tobytes()
                    b_w2gb = b""
                    w2_flag = NC16_SLAB_FLAG_W2_V4_ZSKIP_1L
                else:
                    w2_rm2, w2_gb, w2_st = pack_v4_w2_rm_c(
                        lib, tables[t_w2n], w2n.reshape(NC16_EXPERT_IN_DIM, na),
                        w2sa_2d, alive_idx, w2_base_e8m0,
                    )
                    b_w2co = w2_rm2.tobytes()
                    b_w2gb = w2_gb.tobytes()
                    w2_flag = NC16_SLAB_FLAG_W2_V4_ROWMAJOR

                b_w1m = w1_rm2.tobytes()
                b_w1gb = w1_gb.tobytes()
                b_w1s = w1_stream.tobytes()
                b_w1sc = w1sc_init.tobytes() + w1sc_st.tobytes()
                b_w2sc = w2sc_init.tobytes() + w2sc_st.tobytes()
                b_w2st = w2_st.tobytes()

                off_w1m = slab_hdr_sz
                off_w1gb = align_up(off_w1m + len(b_w1m), NC16_STREAM_ALIGN)
                off_w1s = align_up(off_w1gb + len(b_w1gb), NC16_STREAM_ALIGN)
                off_w1sc = align_up(off_w1s + len(b_w1s), NC16_STREAM_ALIGN)
                off_w2sc = align_up(off_w1sc + len(b_w1sc), NC16_STREAM_ALIGN)
                off_w2co = align_up(off_w2sc + len(b_w2sc), NC16_STREAM_ALIGN)
                if b_w2gb:
                    off_w2gb = align_up(off_w2co + len(b_w2co), NC16_STREAM_ALIGN)
                    off_w2st = align_up(off_w2gb + len(b_w2gb), NC16_STREAM_ALIGN)
                else:
                    off_w2gb = 0
                    off_w2st = align_up(off_w2co + len(b_w2co), NC16_STREAM_ALIGN)
                payload_len = off_w2st + len(b_w2st)
                slab_bytes = align_up(payload_len, NC16_PAGE_ALIGN)

                slab_flags = (
                    NC16_SLAB_FLAG_W1_SCATTER
                    | NC16_SLAB_FLAG_W1_V4_SORTED
                    | NC16_SLAB_FLAG_W1_SCALES_TANS
                    | NC16_SLAB_FLAG_W2_SCALES_TANS
                    | w2_flag
                )
                sh = Nc16ExpertSlabHdr()
                sh.magic = NC16_SLAB_MAGIC
                sh.layer_idx = ml
                sh.moe_idx = midx
                sh.expert_idx = e
                sh.n_alive = na
                sh.tbl_w1_nib = t_w1n
                sh.tbl_w2_nib = t_w2n
                sh.w1_base_e8m0 = base_e8m0
                sh.flags = slab_flags
                sh.w1_meta_off = off_w1m
                sh.w1_meta_len = len(b_w1m)
                sh.w1_stream_off = off_w1s
                sh.w1_stream_len = len(b_w1s)
                sh.w2_scales_off = off_w2sc
                sh.w2_scales_len = len(b_w2sc)
                sh.w2_col_off_off = off_w2co
                sh.w2_col_off_len = len(b_w2co)
                sh.w2_stream_off = off_w2st
                sh.w2_stream_len = len(b_w2st)
                sh.neg0_canon_count = neg0
                sh.payload_bytes = payload_len
                sh.w2_base_e8m0 = w2_base_e8m0
                sh.tbl_w1_scale = t_w1sc
                sh.tbl_w2_scale = t_w2sc
                sh.w1_scales_off = off_w1sc
                sh.w1_scales_len = len(b_w1sc)
                sh.w1_grp_base_off = off_w1gb
                sh.w2_grp_base_off = off_w2gb
                for wi in range(NC16_ALIVE_BITMAP_WORDS):
                    sh.alive_bitmap[wi] = int(bm_arr[wi])

                payload = bytearray(payload_len)
                payload[0:slab_hdr_sz] = bytes(sh)
                payload[off_w1m : off_w1m + len(b_w1m)] = b_w1m
                payload[off_w1gb : off_w1gb + len(b_w1gb)] = b_w1gb
                payload[off_w1s : off_w1s + len(b_w1s)] = b_w1s
                payload[off_w1sc : off_w1sc + len(b_w1sc)] = b_w1sc
                payload[off_w2sc : off_w2sc + len(b_w2sc)] = b_w2sc
                payload[off_w2co : off_w2co + len(b_w2co)] = b_w2co
                if b_w2gb:
                    payload[off_w2gb : off_w2gb + len(b_w2gb)] = b_w2gb
                payload[off_w2st : off_w2st + len(b_w2st)] = b_w2st
                payload_bytes_obj = bytes(payload)
            else:
                # NC16-v5: table_log=8 4-bucket quad-seen67 + u16 wave64 + 6B/row w1 meta
                # + order-1 wave64 w1 E8M0 scales + compact ZSKIP-1L or ROWMAJOR w2
                w2_base_e8m0 = int(lib.nc16_best_base_e8m0(w2sa_2d.ctypes.data, w2sa_2d.size))
                w1_rst, w1_oc, w1_gb, w1_st, sord, neg0_w1 = pack_v5_w1_c(
                    lib,
                    tables[t_w1n],
                    w1n.reshape(na, NC16_EXPERT_IN_DIM),
                    w1sa_2d,
                    base_e8m0,
                    orig_col_map=alive_idx,
                )
                n_grp = (na + 63) // 64
                w1s_pad = np.full((n_grp * 64, NC16_W1_SCALES_PER_ROW), base_e8m0, dtype=np.uint8)
                w1s_pad[:na] = w1sa_2d[sord]
                w1s_coal = np.ascontiguousarray(
                    w1s_pad.reshape(n_grp, 64, NC16_W1_SCALES_PER_ROW).transpose(0, 2, 1)
                ).reshape(n_grp * NC16_W1_SCALES_PER_ROW, 64)
                sc1_pair = tables[t_w1sc]
                w1sc_init, w1sc_st = pack_v5_scales_w64_c(
                    lib,
                    sc1_pair.ctx0,
                    sc1_pair.ctx1,
                    w1s_coal,
                    n_blk_reset=NC16_W1_SCALES_PER_ROW,
                    base_e8m0=base_e8m0,
                )

                w2sc_init, w2sc_st = pack_v5_scales_w64_c(
                    lib,
                    tables[t_w2sc],
                    tables[t_w2sc],
                    w2sa_2d.reshape(1536, 64),
                    n_blk_reset=0,
                    base_e8m0=255,
                )

                if w2_mode == "zskip1l":
                    w2_g64, w2_clen, w2_st, neg0_w2 = pack_v5_w2_zskip_1l_c(
                        lib,
                        tables[t_w2n],
                        w2n.reshape(NC16_EXPERT_IN_DIM, na),
                        w2sa_2d,
                        alive_idx,
                        w2_base_e8m0,
                    )
                    # Pack [grp64_off (256 B) | col_u16len (4096 B)] = exact 4352 B (64B-aligned)
                    b_w2co = w2_g64.tobytes() + w2_clen.tobytes()
                    b_w2or = b""
                    b_w2gb = b""
                    w2_flag = NC16_SLAB_FLAG_W2_V5_ZSKIP_1L
                else:
                    w2_rst, w2_orow, w2_gb, w2_st, neg0_w2 = pack_v5_w2_rm_c(
                        lib,
                        tables[t_w2n],
                        w2n.reshape(NC16_EXPERT_IN_DIM, na),
                        w2sa_2d,
                        alive_idx,
                        w2_base_e8m0,
                    )
                    b_w2co = w2_rst.tobytes()
                    b_w2or = w2_orow.tobytes()
                    b_w2gb = w2_gb.tobytes()
                    w2_flag = NC16_SLAB_FLAG_W2_V5_ROWMAJOR
                neg0 += neg0_w1 + neg0_w2

                b_w1m = w1_rst.tobytes()
                b_w1oc = w1_oc.tobytes()
                b_w1gb = w1_gb.tobytes()
                b_w1s = w1_st.tobytes()
                b_w1sc = w1sc_init.tobytes() + w1sc_st.tobytes()
                b_w2sc = w2sc_init.tobytes() + w2sc_st.tobytes()
                b_w2st = w2_st.tobytes()

                off_w1m = slab_hdr_sz
                off_w1oc = align_up(off_w1m + len(b_w1m), NC16_STREAM_ALIGN)
                off_w1gb = align_up(off_w1oc + len(b_w1oc), NC16_STREAM_ALIGN)
                off_w1s = align_up(off_w1gb + len(b_w1gb), NC16_STREAM_ALIGN)
                off_w1sc = align_up(off_w1s + len(b_w1s), NC16_STREAM_ALIGN)
                off_w2sc = align_up(off_w1sc + len(b_w1sc), NC16_STREAM_ALIGN)
                off_w2co = align_up(off_w2sc + len(b_w2sc), NC16_STREAM_ALIGN)
                if b_w2gb:
                    off_w2or = align_up(off_w2co + len(b_w2co), NC16_STREAM_ALIGN)
                    off_w2gb = align_up(off_w2or + len(b_w2or), NC16_STREAM_ALIGN)
                    off_w2st = align_up(off_w2gb + len(b_w2gb), NC16_STREAM_ALIGN)
                else:
                    off_w2or = 0
                    off_w2gb = 0
                    off_w2st = align_up(off_w2co + len(b_w2co), NC16_STREAM_ALIGN)
                payload_len = off_w2st + len(b_w2st)
                slab_bytes = align_up(payload_len, NC16_PAGE_ALIGN)

                slab_flags = (
                    NC16_SLAB_FLAG_W1_SCATTER
                    | NC16_SLAB_FLAG_W1_V5_QUAD8
                    | NC16_SLAB_FLAG_W1_SCALES_ORD1
                    | NC16_SLAB_FLAG_W2_SCALES_V5
                    | w2_flag
                )
                sh = Nc16ExpertSlabHdr()
                sh.magic = NC16_SLAB_MAGIC
                sh.layer_idx = ml
                sh.moe_idx = midx
                sh.expert_idx = e
                sh.n_alive = na
                sh.tbl_w1_nib = t_w1n
                sh.tbl_w2_nib = t_w2n
                sh.w1_base_e8m0 = base_e8m0
                sh.flags = slab_flags
                sh.w1_meta_off = off_w1m
                sh.w1_meta_len = len(b_w1m)
                sh.w1_stream_off = off_w1s
                sh.w1_stream_len = len(b_w1s)
                sh.w2_scales_off = off_w2sc
                sh.w2_scales_len = len(b_w2sc)
                sh.w2_col_off_off = off_w2co
                sh.w2_col_off_len = len(b_w2co)
                sh.w2_stream_off = off_w2st
                sh.w2_stream_len = len(b_w2st)
                sh.neg0_canon_count = neg0
                sh.payload_bytes = payload_len
                sh.w2_base_e8m0 = w2_base_e8m0
                sh.tbl_w1_scale = t_w1sc
                sh.tbl_w2_scale = t_w2sc
                sh.tbl_w1_scale_ctx1 = t_w1sc1
                sh.w1_scales_off = off_w1sc
                sh.w1_scales_len = len(b_w1sc)
                sh.w1_grp_base_off = off_w1gb
                sh.w2_grp_base_off = off_w2gb
                sh.w1_orig_col_off = off_w1oc
                sh.w2_orig_row_off = off_w2or
                for wi in range(NC16_ALIVE_BITMAP_WORDS):
                    sh.alive_bitmap[wi] = int(bm_arr[wi])

                payload = bytearray(payload_len)
                payload[0:slab_hdr_sz] = bytes(sh)
                payload[off_w1m : off_w1m + len(b_w1m)] = b_w1m
                payload[off_w1oc : off_w1oc + len(b_w1oc)] = b_w1oc
                payload[off_w1gb : off_w1gb + len(b_w1gb)] = b_w1gb
                payload[off_w1s : off_w1s + len(b_w1s)] = b_w1s
                payload[off_w1sc : off_w1sc + len(b_w1sc)] = b_w1sc
                payload[off_w2sc : off_w2sc + len(b_w2sc)] = b_w2sc
                payload[off_w2co : off_w2co + len(b_w2co)] = b_w2co
                if b_w2or:
                    payload[off_w2or : off_w2or + len(b_w2or)] = b_w2or
                if b_w2gb:
                    payload[off_w2gb : off_w2gb + len(b_w2gb)] = b_w2gb
                payload[off_w2st : off_w2st + len(b_w2st)] = b_w2st
                payload_bytes_obj = bytes(payload)

            return {
                "ml": ml,
                "e": e,
                "midx": midx,
                "na": na,
                "t_w1n": t_w1n,
                "t_w2n": t_w2n,
                "base_e8m0": base_e8m0,
                "flags": slab_flags,
                "neg0": neg0,
                "payload": payload_bytes_obj,
                "payload_len": payload_len,
                "slab_bytes": slab_bytes,
                "crc": crc32_bytes(lib, payload_bytes_obj),
                "raw_e": raw_e,
                "w1_stream_bytes": len(b_w1s),
                "w2_stream_bytes": len(b_w2st),
            }

        class _Done:
            __slots__ = ("v",)

            def __init__(self, v):
                self.v = v

            def result(self):
                return self.v

        expert_tasks = [
            (ml, e) for ml in selected_moe_layers for e in selected_experts
        ]
        task_iter = iter(expert_tasks)
        executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        max_in_flight = max(1, workers * 2) if executor is not None else 1
        pending = collections.deque()

        def submit_next() -> bool:
            try:
                ml, e = next(task_iter)
            except StopIteration:
                return False
            if executor is not None:
                pending.append(executor.submit(pack_expert_task, ml, e))
            else:
                pending.append(_Done(pack_expert_task(ml, e)))
            return True

        for _ in range(max_in_flight):
            if not submit_next():
                break

        while pending:
            res = pending.popleft().result()
            file_off = align_up(f.tell(), NC16_PAGE_ALIGN)
            pad_to(f, file_off)
            f.write(res["payload"])
            if res["slab_bytes"] > res["payload_len"]:
                f.write(b"\x00" * (res["slab_bytes"] - res["payload_len"]))

            ed = Nc16ExpertDesc()
            ed.file_offset = file_off
            ed.slab_bytes = res["slab_bytes"]
            ed.payload_bytes = res["payload_len"]
            ed.layer_idx = res["ml"]
            ed.moe_idx = res["midx"]
            ed.expert_idx = res["e"]
            ed.n_alive = res["na"]
            ed.tbl_w1_nib = res["t_w1n"]
            ed.tbl_w2_nib = res["t_w2n"]
            ed.w1_base_e8m0 = res["base_e8m0"]
            ed.flags = res["flags"]
            ed.w1_stream_bytes = res["w1_stream_bytes"]
            ed.w2_stream_bytes = res["w2_stream_bytes"]
            ed.neg0_canon_count = res["neg0"]
            ed.crc32 = res["crc"]
            expert_descs.append(ed)

            stats["expert_raw_bytes"] += res["raw_e"]
            stats["expert_slab_bytes"] += res["slab_bytes"]
            stats["expert_payload_bytes"] += res["payload_len"]
            stats["expert_dead_cols"] += NC16_EXPERT_HIDDEN_DIM - res["na"]
            stats["expert_total_cols"] += NC16_EXPERT_HIDDEN_DIM
            stats["expert_neg0_canon"] += res["neg0"]
            stats["expert_w2_raw_bytes"] += res["w2_stream_bytes"]
            submit_next()

        if executor is not None:
            executor.shutdown()

        hdr.expert_data_bytes = f.tell() - hdr.expert_data_offset

        # Zero-RAM tok_embeddings section (4K-aligned)
        hdr.embed_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.embed_offset)
        if include_embed:
            _p, _ao, _dt, emb_sh, _o0, _o1 = idx.tensors[embed_name]
            rows = min(emb_sh[0], embed_max_rows) if embed_max_rows is not None else emb_sh[0]
            cols = emb_sh[1]
            raw_stride = cols * 2  # 6144 B BF16
            out_stride = 8192 if embed_pad8k else raw_stride
            hdr.embed_rows = rows
            hdr.embed_cols = cols
            hdr.embed_row_stride = out_stride
            chunk_rows = 4096
            for r0 in range(0, rows, chunk_rows):
                nr = min(chunk_rows, rows - r0)
                buf = idx.read_range(embed_name, r0 * raw_stride, nr * raw_stride)
                if embed_pad8k:
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape(nr, raw_stride)
                    padded = np.zeros((nr, out_stride), dtype=np.uint8)
                    padded[:, :raw_stride] = arr
                    f.write(padded.tobytes())
                else:
                    f.write(buf)
            hdr.embed_bytes = rows * out_stride
            stats["embed_bytes"] = hdr.embed_bytes
        else:
            hdr.embed_bytes = 0
            hdr.embed_rows = 0
            hdr.embed_cols = 0
            hdr.embed_row_stride = 0

        # On-demand vision_mm section (4K-aligned)
        hdr.vision_toc_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.vision_toc_offset)
        hdr.vision_toc_count = len(selected_vision)
        f.write(b"\x00" * (hdr.vision_toc_count * ctypes.sizeof(Nc16TensorDesc)))

        hdr.vision_data_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.vision_data_offset)
        if selected_vision:
            v_raw, v_packed = pack_tensor_list(
                f, selected_vision, lambda _nm: vision_tbl_id, vision_descs
            )
            hdr.vision_data_bytes = align_up(f.tell() - hdr.vision_data_offset, NC16_PAGE_ALIGN)
            pad_to(f, hdr.vision_data_offset + hdr.vision_data_bytes)
            stats["vision_raw_bytes"] = v_raw
            stats["vision_packed_bytes"] = v_packed
        else:
            hdr.vision_data_bytes = 0

        # Pad file end to 4K boundary so O_DIRECT reads at EOF never see short pages
        hdr.total_file_bytes = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.total_file_bytes)

        # Patch TOCs and Global Header CRC32
        f.seek(hdr.dense_toc_offset)
        for td in dense_descs:
            f.write(bytes(td))

        f.seek(hdr.expert_toc_offset)
        for ed in expert_descs:
            f.write(bytes(ed))

        f.seek(hdr.vision_toc_offset)
        for td in vision_descs:
            f.write(bytes(td))

        hdr.header_crc32 = 0
        hdr.header_crc32 = crc32_bytes(lib, bytes(hdr))
        f.seek(0)
        f.write(bytes(hdr))

    idx.close()
    stats["total_file_bytes"] = hdr.total_file_bytes
    stats["format"] = fmt
    stats["w2_mode"] = w2_mode if (is_v4 or is_v5) else "raw_km"
    stats["dense_cls_min_freq"] = dict(dense_cls_min_freq)
    stats["workers"] = workers
    stats["elapsed_sec"] = round(time.monotonic() - t_start, 3)
    return stats


def parse_int_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":", 1)
            out.extend(range(int(a), int(b)))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Bit-exact NemoChonk-Nano .nc16 v3/v4/v5 packer")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--output", required=True)
    ap.add_argument("--format", dest="fmt", choices=("v3", "v4", "v5"), default="v5", help="archive wire format (default v5)")
    ap.add_argument("--w2-mode", choices=("zskip1l", "rowmajor"), default="zskip1l", help="v4/v5 routed w2 layout (default zskip1l)")
    ap.add_argument("--layers", default=None, help="comma/range list of physical MoE layers")
    ap.add_argument("--experts", default=None, help="comma/range list of expert indices (e.g. 0:16)")
    ap.add_argument("--dense", default="all", help="all | none | comma-separated tensor names")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--embed-max-rows", type=int, default=None)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--embed-pad8k", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="expert packing threads (default 8)")
    ap.add_argument("--nice", type=int, default=10, help="niceness increment for this process")
    args = ap.parse_args()

    if args.nice > 0:
        os.nice(args.nice)

    layers = parse_int_list(args.layers) if args.layers else None
    experts = parse_int_list(args.experts) if args.experts else None
    dense_names: Optional[List[str]]
    if args.dense == "all":
        dense_names = None
    elif args.dense == "none":
        dense_names = []
    else:
        dense_names = [s.strip() for s in args.dense.split(",") if s.strip()]

    stats = pack_nc16(
        model_dir=args.model_dir,
        out_path=args.output,
        layers_subset=layers,
        experts_subset=experts,
        dense_names=dense_names,
        include_embed=not args.no_embed,
        embed_max_rows=args.embed_max_rows,
        include_vision=not args.no_vision,
        embed_pad8k=args.embed_pad8k,
        workers=args.workers,
        fmt=args.fmt,
        w2_mode=args.w2_mode,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
