"""Bit-exact .nc16 v2 + v3 + v5 + v6 + v7 archive loader over C++ O_DIRECT io_uring.

Auto-detects format version from the 4096-byte global header and supports:
  - v7 (NC16_VERSION_V7): strictly lossless wide-bitstream b128 repack of v6
    (docs/V7_WIDE_BITSTREAM_ABI.md, packer/pack_v7_repack.py): 64 B NCV6 table
    records, 512 B slab/extent alignment, 64 B W2V6 stream_off, 16 B EOF
    sentinels, enforced header_crc32c, optional per-layer SHK2 tables, and a
    real non-identity Zipf order_table. 100% backwards-compatible with v6.
  - v6 (NC16_VERSION_V6): BF16-SHK2-4W dense (NC16_CODEC_BF16_SHK2_4W, table_log=11
    8 KiB LUT) + NC16-DWZ-48 dense/shared w2 (NC16_CODEC_BF16_DWZ48) + routed MXFP4
    HUF_PAIR w1/w2 (slab flags 0xcb: SPLIT_W1W2 + SCALES_TANS + W2_PAGED4K) with
    split 4 KiB-aligned w1/w2 extents, compressed E8M0 scales, and external
    output.weight served from a .penumbra sidecar (NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL).
    Codec tables are NCV6 records (32 B hdr + meta + lut, 4 KiB-padded).
  - v5 (NC16_VERSION_V5): Shift+K2 dense BF16 (NC16_CODEC_BF16_SHIFT_K2) +
    table_log=8 4-bucket MXFP4 w1/w2 (W1_V5_QUAD8, W2_V5_ZSKIP_1L / W2_V5_ROWMAJOR,
    order-1/order-0 E8M0 scale streams).
  - v3 (NC16_SLAB_FLAG_W2_RAW_KM): raw K-major column-contiguous MXFP4 w2 +
    u16 alive-rank table + per-class min_freq dense BF16 tANS.
  - v2 legacy (NC16_SLAB_FLAG_W2_ZSKIP): K-major wave64 tANS MXFP4 w2 + i32 col_off.

Memory discipline:
  - Dense BF16 tANS + raw 1D params packed into ONE contiguous unified pool
    (optionally excluding output.weight when zero-duplicate Penumbra lm_head is active,
    freeing +366.3 MiB RAM inside <= 16.00 GiB!).
  - tok_embeddings stays 0 GiB RAM (O_DIRECT 8 KiB row read per token).
  - vision_mm stays 0 GiB RAM (not loaded during text turns).
"""

from __future__ import annotations

import ctypes
import dataclasses
import struct
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import MAX_DENSE_RAM_GIB, process_rss_gib
from .ncab_v2 import (
    NCAB_V2_MAGIC,
    NCAB_V2_MAX_FILE_BYTES,
    NCABv2BlockEntry,
    NCABv2Table,
    load_ncab_v2_binary,
)
from .runtime_bridge import HalBuffer, LoomGpuHal, UringReader

NC16_MAGIC = b"NC16\x00\x00\x00\x01"
NC16_VERSION_V3 = 3
NC16_VERSION_V4 = 4
NC16_VERSION_V5 = 5
NC16_VERSION_V6 = 6
NC16_VERSION_V7 = 7
NC16_SLAB_MAGIC = 0x3253434E  # "NCS2"
NC16_PAGE_ALIGN = 4096
NC16_STREAM_ALIGN = 64
NC16_TABLE_LOG = 10
NC16_TABLE_LOG_V6 = 11
NC16_TABLE_SIZE = 1024
NC16_MAX_ALPHA = 256
NC16_MAX_TABLES = 192
NC16_N_MOE_LAYERS = 28

NC16_DTYPE_BF16 = 1
NC16_DTYPE_F32 = 2
NC16_DTYPE_U8 = 3

NC16_CODEC_RAW = 0
NC16_CODEC_BF16_TANS_W64 = 1
NC16_CODEC_BF16_W2_ZSKIP = 2
NC16_CODEC_BF16_TANS_V4 = 3
NC16_CODEC_BF16_SHIFT_K2 = 4
NC16_CODEC_BF16_SHK2_4W = 5       # v6: BF16-SHK2-4W 4-way tANS11 + 8 KiB LUT + sm6
NC16_CODEC_MXFP4_HUF_PAIR_W1 = 6   # v6: routed MXFP4 w1 paired-magnitude canonical Huffman
NC16_CODEC_MXFP4_HUF_PAIR_W2Z = 7  # v6: routed MXFP4 w2 column-contiguous zskip HUF-PAIR
NC16_CODEC_MXFP4_HUF_PAIR_W2RM = 8 # v6: routed MXFP4 w2 row-major ksplit HUF-PAIR
NC16_CODEC_PENUMBRA_LMHEAD = 9     # v6: Penumbra progressive bitplane lm_head
NC16_CODEC_BF16_DWZ48 = 10         # v6: NC16-DWZ-48 column-wise zero-skip BF16 dense/shared w2

NC16_BFK2_SHIFT_MASK = 3
NC16_BFK2_SHIFT_CONST = 0
NC16_BFK2_SHIFT_ROW = 1
NC16_BFK2_SHIFT_COL = 2
NC16_BFK2_FLAG_SORTED = 4

NC16_TANS_FLAG_MXFP4_NIB = 1
NC16_TANS_FLAG_BF16_EXP = 2
NC16_TANS_FLAG_BF16_EXP_ESC = 4
NC16_TANS_FLAG_MXFP4_DUAL9 = 8
NC16_TANS_FLAG_E8M0_SC9 = 16
NC16_TANS_FLAG_BF16_SHIFT_K2 = 32
NC16_TANS_FLAG_MXFP4_QUAD8 = 64
NC16_TANS_FLAG_E8M0_SC8 = 128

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
NC16_TBL_NONE = 0xFFFF

# v6 slab flags (include/nc16_format.h NC16_SLAB_FLAG_V6_*)
NC16_SLAB_FLAG_V6_HUF_PAIR_W1 = 0x0001
NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z = 0x0002
NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM = 0x0004
NC16_SLAB_FLAG_V6_SPLIT_W1W2 = 0x0008
NC16_SLAB_FLAG_V6_W2_CHUNKED = 0x0010
NC16_SLAB_FLAG_V6_SCALES_RAW = 0x0020
NC16_SLAB_FLAG_V6_SCALES_TANS = 0x0040
NC16_SLAB_FLAG_V6_W2_PAGED4K = 0x0080

# v6 global header flags (NC16_HDR_FLAG_V6_*)
NC16_HDR_FLAG_V6_PENUMBRA_INTEGRATED = 0x00010000
NC16_HDR_FLAG_V6_ORDER_TABLE = 0x00020000
NC16_HDR_FLAG_V6_CRC32C = 0x00040000
NC16_HDR_FLAG_V6_SPLIT_W1W2 = 0x00080000
NC16_HDR_FLAG_V6_W2_CHUNKED = 0x00100000
NC16_HDR_FLAG_V6_W2_PAGED4K = 0x00200000
NC16_HDR_FLAG_V6_SCALES_TANS = 0x00400000
NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL = 0x00800000

# v7 global header flags (NC16_HDR_FLAG_V7_*, docs/V7_WIDE_BITSTREAM_ABI.md)
NC16_HDR_FLAG_V7_WIDE_B128 = 0x01000000
NC16_HDR_FLAG_V7_SLAB_ALIGN512 = 0x02000000
NC16_HDR_FLAG_V7_TBL_ALIGN64 = 0x04000000
NC16_HDR_FLAG_V7_PER_LAYER_SHK2 = 0x08000000
NC16_HDR_FLAG_V7_ZIPF_ORDER = 0x10000000

# v7 slab flags (NC16_SLAB_FLAG_V7_*)
NC16_SLAB_FLAG_V7_W1_B128 = 0x0100
NC16_SLAB_FLAG_V7_W2Z_B128 = 0x0200
NC16_SLAB_FLAG_V7_ALIGN512 = 0x0400

# v7 tensor_desc flags (NC16_TD_FLAG_V7_*)
NC16_TD_FLAG_V7_SHK2_B128 = 0x0100
NC16_TD_FLAG_V7_SM6_B128 = 0x0200

# v7 alignments & EOF sentinels
NC16_V7_SLAB_ALIGN = 512
NC16_V7_TABLE_ALIGN = 64
NC16_V7_W2_STREAM_ALIGN = 64
NC16_V7_SHK2_SENTINEL_U32 = 32    # 128 B s1_v7 EOF sentinel (v6: 128 u32 = 512 B)
NC16_V7_HUF_W1_SENTINEL_U16 = 32  # 64 B w1 EOF sentinel (v6: 256 u16 = 512 B)
NC16_V7_HUF_W2Z_SENTINEL_U16 = 8  # 16 B w2_zskip EOF sentinel (v6: 4 u16 = 8 B)
NC16_V6_W2Z_SENTINEL_U16 = 4

# v6 codec table record (NCV6) constants
NC16_V6_TABLE_MAGIC = 0x3656434E  # "NCV6"
NC16_V6_W2_MAGIC = 0x36563257     # "W2V6"
NC16_V6_TBL_CODEC_SHK2 = 1
NC16_V6_TBL_CODEC_HUF_PAIR = 2
NC16_V6_TBL_CODEC_E8M0_SC8 = 3
NC16_V6_TBL_CODEC_BFK2_V5 = 4
NC16_V6_EXT_OFFSET = 304          # v6 extension block offset in the 4096 B header
NC16_TD_FLAG_V6_LMHEAD_EXTERNAL = 0x0001


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


_CRC32C_TAB = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (0x82F63B78 ^ (_c >> 1)) if (_c & 1) else (_c >> 1)
    _CRC32C_TAB.append(_c)


def crc32c(data: bytes, seed: int = 0) -> int:
    """Castagnoli CRC32C (reflected poly 0x82F63B78), matching
    packer/shannon_fast_codec.c nc16_crc32c and the C++ runtime loader."""
    c = (~seed) & 0xFFFFFFFF
    for b in data:
        c = _CRC32C_TAB[(c ^ b) & 0xFF] ^ (c >> 8)
    return (~c) & 0xFFFFFFFF


class Nc16GlobalHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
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
        ("alive_bitmap", ctypes.c_uint64 * 64),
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


class Nc16V6Extension(ctypes.Structure):
    """v6 extension block carved from the global header pad (offset 304, 256 B)."""

    _fields_ = [
        ("penumbra_offset", ctypes.c_uint64),
        ("penumbra_bytes", ctypes.c_uint64),
        ("order_table_offset", ctypes.c_uint64),
        ("order_table_bytes", ctypes.c_uint64),
        ("order_table_count", ctypes.c_uint32),
        ("v6_flags", ctypes.c_uint32),
        ("w2_chunk_bytes", ctypes.c_uint32),
        ("w1_split_align", ctypes.c_uint32),
        ("header_crc32c", ctypes.c_uint32),
        ("lmhead_sidecar", ctypes.c_char * 64),
        ("reserved_v6", ctypes.c_uint32 * 35),
    ]


class Nc16V7Extension(ctypes.Structure):
    """v7 extension block AS WRITTEN ON DISK by packer/pack_v7_repack.py (#1066):
    the words in [+24,+44) are 4-byte-shifted vs Nc16V6Extension (u32
    order_table_bytes @+24, order_table_count @+28, v6_flags @+32,
    w2_stream_align @+36, slab_align @+40; the @+44 word is a stale v6 copy).
    header_crc32c @+48 and lmhead_sidecar @+52 match the v6 layout. This is the
    on-disk truth for all v7 archives produced so far (verified against the full
    #1069 repack); see nc16_v7_extension_t in include/nc16_format.h."""

    _fields_ = [
        ("penumbra_offset", ctypes.c_uint64),
        ("penumbra_bytes", ctypes.c_uint64),
        ("order_table_offset", ctypes.c_uint64),
        ("order_table_bytes", ctypes.c_uint32),
        ("order_table_count", ctypes.c_uint32),
        ("v6_flags", ctypes.c_uint32),
        ("w2_stream_align", ctypes.c_uint32),
        ("slab_align", ctypes.c_uint32),
        ("stale_v6_word", ctypes.c_uint32),
        ("header_crc32c", ctypes.c_uint32),
        ("lmhead_sidecar", ctypes.c_char * 64),
        ("reserved_v7", ctypes.c_uint32 * 35),
    ]


class Nc16V6TableHdr(ctypes.Structure):
    """v6 codec table record header (32 B), followed by meta[lut] payload,
    the whole record padded to 4 KiB (packer append_table_record)."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("codec", ctypes.c_uint16),
        ("table_id", ctypes.c_uint16),
        ("meta_bytes", ctypes.c_uint32),
        ("lut_bytes", ctypes.c_uint32),
        ("crc32c", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class Nc16V6W2Hdr(ctypes.Structure):
    """'W2V6' w2 extent header (64 B) at offset 0 of every w2 extent when
    NC16_SLAB_FLAG_V6_W2_PAGED4K is set. All offsets relative to extent start."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("n_alive", ctypes.c_uint16),
        ("n_4k_pages", ctypes.c_uint16),
        ("scales_off", ctypes.c_uint32),
        ("scales_len", ctypes.c_uint32),
        ("col_dir_off", ctypes.c_uint32),
        ("col_dir_len", ctypes.c_uint32),
        ("pg_col_off", ctypes.c_uint32),
        ("pg_col_len", ctypes.c_uint32),
        ("stream_off", ctypes.c_uint32),
        ("stream_len", ctypes.c_uint32),
        ("stream_u16", ctypes.c_uint32),
        ("perm_mode", ctypes.c_uint8),
        ("scales_codec", ctypes.c_uint8),
        ("base_e8m0", ctypes.c_uint16),
        ("crc32c", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


assert ctypes.sizeof(Nc16GlobalHeader) == 4096
assert ctypes.sizeof(Nc16ExpertDesc) == 64
assert ctypes.sizeof(Nc16ExpertSlabHdr) == 640
assert ctypes.sizeof(Nc16TensorDesc) == 128
assert ctypes.sizeof(Nc16V6Extension) == 256
assert ctypes.sizeof(Nc16V7Extension) == 256
assert ctypes.sizeof(Nc16V6TableHdr) == 32
assert ctypes.sizeof(Nc16V6W2Hdr) == 64


def tensor_stream2_off(td: Nc16TensorDesc) -> int:
    return align_up(int(td.stream1_off) + int(td.stream1_bytes), NC16_STREAM_ALIGN)


def tensor_total_packed_bytes(td: Nc16TensorDesc) -> int:
    if td.codec == NC16_CODEC_RAW:
        return int(td.stream0_bytes)
    return tensor_stream2_off(td) + int(td.stream2_bytes)


# v6 codec-table LUT byte sizes (packer/pack_v6.py *_LUT_BYTES constants)
_V6_TBL_LUT_BYTES = {
    NC16_V6_TBL_CODEC_SHK2: 8192,     # 2048 u32 tlog=11 LUT
    NC16_V6_TBL_CODEC_HUF_PAIR: 4096,  # 2048 u16
    NC16_V6_TBL_CODEC_E8M0_SC8: 1024,  # 256 u32 (tans_v5 table_log=8 lut)
    NC16_V6_TBL_CODEC_BFK2_V5: 4096,   # 1024 u32 (tans_bf16_v5_table_t lut)
}


def v6_table_lut_bytes(codec: int, lut_bytes_field: int) -> int:
    """Exact LUT byte size for a v6 table record; falls back to the record field."""
    return _V6_TBL_LUT_BYTES.get(codec, lut_bytes_field)


@dataclasses.dataclass
class DenseTensorView:
    """View of one dense tensor inside the contiguous dense pool."""

    name: str
    shape: Tuple[int, ...]
    dtype: int
    codec: int
    table_id: int
    pool_offset: int
    total_bytes: int
    stream0_off: int
    stream0_bytes: int
    stream1_off: int
    stream1_bytes: int
    stream2_off: int
    stream2_bytes: int
    flags: int = 0
    reserved0: int = 0


@dataclasses.dataclass
class AbliterationHookData:
    """Optional <= 512 KiB gated abliteration hook (disabled by default).

    version 1: legacy .npz layer_dirs_bf16 + global (alpha, tau).
    version 2: NCAB v2 (CG-NPA-RMD) per-block descriptors with decoupled
    2-signal cosine gate, per-stream rank-r whitened basis, ACE anchors.
    """

    layer_dirs_bf16: Dict[int, np.ndarray]  # block_idx -> [3, rank, 3072] uint16 BF16 (v1)
    alpha: float = 1.0
    tau: float = 0.0
    norm_preserve: bool = True
    total_bytes: int = 0
    # NCAB v2 fields:
    version: int = 1
    blocks_v2: Dict[int, NCABv2BlockEntry] = dataclasses.field(default_factory=dict)
    table_v2: Optional[NCABv2Table] = None
    model_hash_lo: bytes = b""

    @property
    def is_v2(self) -> bool:
        return self.version == 2 and bool(self.blocks_v2)


def load_abliteration_file(path: str | Path) -> AbliterationHookData:
    """Loads an optional gated abliteration hook.

    Formats (unified wire format, fixes v1 defect #1):
      - NCAB v2 .bin (magic b"NCAB\\x00\\x00\\x00\\x02"): native parser with
        CRC32 + model-hash + steer-window validation (engine/ncab_v2.py).
      - legacy .npz (v1 layer_* arrays): retained for backward compat.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"abliteration file not found: {p}")
    with p.open("rb") as f:
        head = f.read(8)
    if head == NCAB_V2_MAGIC:
        table = load_ncab_v2_binary(p)
        total_b = p.stat().st_size
        if total_b > NCAB_V2_MAX_FILE_BYTES:
            raise ValueError(f"abliteration hook too large: {total_b} B (> 512 KiB)")
        blocks = {e.block_idx: e for e in table.blocks}
        # Legacy-compatible view: basis slice per block for old code paths.
        layer_dirs = {e.block_idx: e.basis_bf16 for e in table.blocks}
        any_norm = any(e.norm_preserve for e in table.blocks)
        return AbliterationHookData(
            layer_dirs_bf16=layer_dirs,
            alpha=1.0,
            tau=0.0,
            norm_preserve=any_norm,
            total_bytes=total_b,
            version=2,
            blocks_v2=blocks,
            table_v2=table,
            model_hash_lo=bytes(table.model_hash_lo),
        )
    z = np.load(p)
    dirs: Dict[int, np.ndarray] = {}
    total_b = 0
    for k in z.files:
        if k.startswith("layer_"):
            bidx = int(k.split("_", 1)[1])
            arr = np.ascontiguousarray(z[k], dtype=np.uint16)
            assert arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] == 3072
            dirs[bidx] = arr
            total_b += arr.nbytes
    if total_b > 512 * 1024:
        raise ValueError(f"abliteration hook too large: {total_b} B (> 512 KiB)")
    alpha = float(z["alpha"]) if "alpha" in z.files else 1.0
    tau = float(z["tau"]) if "tau" in z.files else 0.0
    norm_preserve = bool(int(z["norm_preserve"])) if "norm_preserve" in z.files else True
    return AbliterationHookData(
        layer_dirs_bf16=dirs,
        alpha=alpha,
        tau=tau,
        norm_preserve=norm_preserve,
        total_bytes=total_b,
    )


class Nc16Archive:
    """Opened .nc16 v2/v3/v5 archive backed by C++ O_DIRECT io_uring."""

    def __init__(self, path: str | Path, use_o_direct: bool = True, queue_depth: int = 128):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f".nc16 archive not found: {self.path}")
        self.uring = UringReader(self.path, use_o_direct=use_o_direct, queue_depth=queue_depth)

        hdr_bytes = self.uring.read_bytes(0, 4096)
        self.hdr = Nc16GlobalHeader.from_buffer_copy(hdr_bytes)
        if hdr_bytes[:8] != NC16_MAGIC:
            raise ValueError(f"bad .nc16 magic: {hdr_bytes[:8]!r}")
        if int(self.hdr.version) not in (2, 3, 5, 6, 7):
            raise ValueError(f"unsupported .nc16 version: {self.hdr.version} (expected 2, 3, 5, 6, or 7)")
        self.version = int(self.hdr.version)
        expected_tlog = NC16_TABLE_LOG_V6 if self.version in (NC16_VERSION_V6, NC16_VERSION_V7) else NC16_TABLE_LOG
        if int(self.hdr.table_log) != expected_tlog:
            raise ValueError(
                f"unsupported table_log={self.hdr.table_log} (expected {expected_tlog} for v{self.version})"
            )

        self.luts: Dict[int, np.ndarray] = {}
        self.table_flags: Dict[int, int] = {}
        self.table_codec: Dict[int, int] = {}  # v6: NC16_V6_TBL_CODEC_* per table_id
        self.table_meta: Dict[int, bytes] = {}  # v6: raw meta bytes per table_id
        self.table_lut_bytes: Dict[int, int] = {}  # v6: exact LUT bytes per table_id
        self.v6_ext: Optional[Nc16V6Extension | Nc16V7Extension] = None
        self._order_table_cache: Optional[np.ndarray] = None
        self.dense_toc: Dict[str, Nc16TensorDesc] = {}
        self.expert_toc: List[Nc16ExpertDesc] = []
        self.expert_map: Dict[Tuple[int, int], int] = {}  # (moe_idx, expert_idx) -> item_id

        self._load_tables_and_tocs()

    def close(self) -> None:
        if getattr(self, "uring", None) is not None:
            self.uring.close()
            self.uring = None

    def __del__(self) -> None:
        self.close()

    def _load_tables_and_tocs(self) -> None:
        # 0. v6/v7 extension block (offset 304 in the 4096 B global header).
        # v7 on disk uses the shifted Nc16V7Extension word layout (#1066 writer);
        # self.v6_ext holds whichever view matches the archive version.
        if self.version in (NC16_VERSION_V6, NC16_VERSION_V7):
            hdr_bytes = self.uring.read_bytes(0, 4096)
            ext_cls = Nc16V7Extension if self.version == NC16_VERSION_V7 else Nc16V6Extension
            self.v6_ext = ext_cls.from_buffer_copy(
                hdr_bytes[NC16_V6_EXT_OFFSET : NC16_V6_EXT_OFFSET + 256]
            )
            # pack_v7_repack.py mirrors only the upper 16 flag bits into
            # v6_ext.v6_flags (low bits like PARTIAL_PACK are not mirrored),
            # so compare masked; v6 writers mirror the full word.
            if self.version == NC16_VERSION_V7:
                if (int(self.v6_ext.v6_flags) & 0xFFFF0000) != (int(self.hdr.flags) & 0xFFFF0000):
                    raise ValueError(
                        f"v7 ext flags 0x{int(self.v6_ext.v6_flags):08x} != hdr flags 0x{int(self.hdr.flags):08x} (upper 16 bits)"
                    )
                # v7 archives always carry a header CRC32C (CRC32C of the
                # 4096 B header with the header_crc32c field zeroed).
                ext_off = NC16_V6_EXT_OFFSET + 48
                stored = struct.unpack_from("<I", hdr_bytes, ext_off)[0]
                zeroed = bytearray(hdr_bytes)
                struct.pack_into("<I", zeroed, ext_off, 0)
                if crc32c(bytes(zeroed)) != stored:
                    raise ValueError("v7 header_crc32c mismatch")
            elif int(self.v6_ext.v6_flags) != int(self.hdr.flags):
                raise ValueError(
                    f"v6 ext flags 0x{int(self.v6_ext.v6_flags):08x} != hdr flags 0x{int(self.hdr.flags):08x}"
                )

        # 1. Shared codec tables
        if self.version in (NC16_VERSION_V6, NC16_VERSION_V7):
            self._load_v6_tables()
        elif self.hdr.tans_tables_count > 0 and self.hdr.tans_tables_bytes > 0:
            tbl_blob = self.uring.read_bytes(
                int(self.hdr.tans_tables_offset), int(self.hdr.tans_tables_bytes)
            )
            pos = 0
            th_sz = ctypes.sizeof(Nc16TansTableHdr)
            for _ in range(int(self.hdr.tans_tables_count)):
                th = Nc16TansTableHdr.from_buffer_copy(tbl_blob[pos : pos + th_sz])
                lut = np.frombuffer(
                    tbl_blob[pos + th_sz : pos + th_sz + int(th.dtable_bytes)], dtype=np.int32
                ).copy()
                self.luts[int(th.table_id)] = lut
                self.table_flags[int(th.table_id)] = int(th.flags)
                pos += align_up(th_sz + int(th.dtable_bytes), NC16_STREAM_ALIGN)

        # 2. Dense TOC
        if self.hdr.dense_toc_count > 0:
            dense_b = self.uring.read_bytes(
                int(self.hdr.dense_toc_offset), int(self.hdr.dense_toc_count) * 128
            )
            for i in range(int(self.hdr.dense_toc_count)):
                td = Nc16TensorDesc.from_buffer_copy(dense_b[i * 128 : (i + 1) * 128])
                name = td.name.decode("utf-8")
                self.dense_toc[name] = td

        # 3. Expert TOC
        if self.hdr.expert_toc_count > 0:
            exp_b = self.uring.read_bytes(
                int(self.hdr.expert_toc_offset), int(self.hdr.expert_toc_count) * 64
            )
            for i in range(int(self.hdr.expert_toc_count)):
                ed = Nc16ExpertDesc.from_buffer_copy(exp_b[i * 64 : (i + 1) * 64])
                self.expert_toc.append(ed)
                self.expert_map[(int(ed.moe_idx), int(ed.expert_idx))] = i

    def _load_v6_tables(self) -> None:
        """Parse v6/v7 NCV6 codec table records (32 B hdr + meta + lut).

        v6 pads each record to 4 KiB; v7 (NC16_HDR_FLAG_V7_TBL_ALIGN64) pads
        to 64 B, which is where the ~385 KiB table-section saving comes from.
        """
        count = int(self.hdr.tans_tables_count)
        total = int(self.hdr.tans_tables_bytes)
        if count <= 0 or total <= 0:
            return
        tbl_align = self.table_align
        blob = self.uring.read_bytes(int(self.hdr.tans_tables_offset), total)
        pos = 0
        th_sz = ctypes.sizeof(Nc16V6TableHdr)
        for _ in range(count):
            if pos + th_sz > len(blob):
                raise ValueError("v6 table records overrun tans_tables_bytes")
            th = Nc16V6TableHdr.from_buffer_copy(blob[pos : pos + th_sz])
            if int(th.magic) != NC16_V6_TABLE_MAGIC:
                raise ValueError(f"bad v6 table magic at record offset {pos}: 0x{int(th.magic):08x}")
            tid = int(th.table_id)
            meta_bytes = int(th.meta_bytes)
            lut_bytes = int(th.lut_bytes)
            payload_off = pos + th_sz
            payload_end = payload_off + meta_bytes + lut_bytes
            if payload_end > len(blob):
                raise ValueError(f"v6 table {tid} payload overruns tables section")
            meta = bytes(blob[payload_off : payload_off + meta_bytes])
            lut_raw = blob[payload_off + meta_bytes : payload_end]
            if self.version == NC16_VERSION_V7 and crc32c(meta + lut_raw) != int(th.crc32c):
                # v7 enforces per-record CRC32C (pack_v7_repack.py verifies
                # every record); v6 keeps the legacy unchecked path.
                raise ValueError(f"table {tid} crc32c mismatch")
            self.table_codec[tid] = int(th.codec)
            self.table_meta[tid] = meta
            # LUT stored raw; keep as uint8 view (consumers reinterpret per codec:
            # SHK2 -> 2048 u32, HUF_PAIR -> 2048 u16, E8M0_SC8/BFK2_V5 -> 1024 u32)
            self.luts[tid] = np.frombuffer(lut_raw, dtype=np.uint8).copy()
            self.table_flags[tid] = int(th.codec)
            self.table_lut_bytes[tid] = v6_table_lut_bytes(int(th.codec), lut_bytes)
            pos = align_up(payload_end, tbl_align)

    def _lut_bytes(self, tid: int) -> int:
        """Byte size of one table LUT as stored/copied into the dense HAL pool."""
        if self.version in (NC16_VERSION_V6, NC16_VERSION_V7):
            return int(self.table_lut_bytes.get(tid, 4096))
        return 4096

    def v6_e8m0_triples(self) -> List[Tuple[int, int, int]]:
        """Group v6 E8M0_SC8 table ids into (ctx0, ctx1, w2) triples.

        The v6 packer appends three consecutive codec-3 records per MoE layer
        (packer/pack_v6.py: t_sc0 = w1 ctx0, t_sc1 = w1 ctx1, t_sc2 = w2
        order-0), so their table ids form maximal runs of consecutive integers
        of length exactly 3. nc16_tans_e8m0_v5_decode reads ONE contiguous
        2048 B LUT ([0..255] = ctx0, [256..511] = ctx1); load_dense_into_hal
        stages each triple as a single 4096 B slot laid out
        [ctx0 | ctx1 | w2 | zero], so binding lut_offs[ctx0] with len 2048 is
        exactly [ctx0|ctx1] and binding lut_offs[w2] with len 2048 stays
        in-bounds (order-0 indexes only the first 1024 B).
        """
        if self.version not in (NC16_VERSION_V6, NC16_VERSION_V7):
            return []
        e8 = sorted(
            tid for tid, c in self.table_codec.items() if c == NC16_V6_TBL_CODEC_E8M0_SC8
        )
        triples: List[Tuple[int, int, int]] = []
        i = 0
        while i < len(e8):
            j = i
            while j + 1 < len(e8) and e8[j + 1] == e8[j] + 1:
                j += 1
            run = e8[i : j + 1]
            if len(run) != 3:
                raise ValueError(
                    f"v6 E8M0_SC8 table ids form a run of {len(run)} (expected 3): {run}"
                )
            triples.append((run[0], run[1], run[2]))
            i = j + 1
        return triples

    def _lut_slot_plan(self) -> List[Tuple[Tuple[int, ...], int, Dict[int, int]]]:
        """Staged LUT slot plan: list of (tids, slot_bytes, {tid: offset in slot}).

        v6 E8M0_SC8 triples share one 4096 B slot staged as
        [ctx0@0 | ctx1@1024 | w2@2048 | zero@3072] (see v6_e8m0_triples);
        every other table keeps its own page-aligned slot exactly as before.
        """
        plan: List[Tuple[Tuple[int, ...], int, Dict[int, int]]] = []
        grouped: Set[int] = set()
        for t0, t1, t2 in self.v6_e8m0_triples():
            plan.append(((t0, t1, t2), NC16_PAGE_ALIGN, {t0: 0, t1: 1024, t2: 2048}))
            grouped.update((t0, t1, t2))
        for tid in sorted(self.luts.keys()):
            if tid in grouped:
                continue
            plan.append(((tid,), align_up(self._lut_bytes(tid), NC16_PAGE_ALIGN), {tid: 0}))
        return plan

    @property
    def is_v5(self) -> bool:
        return self.version == NC16_VERSION_V5

    @property
    def is_v6(self) -> bool:
        return self.version == NC16_VERSION_V6

    @property
    def is_v7(self) -> bool:
        return self.version == NC16_VERSION_V7

    @property
    def is_v6_or_v7(self) -> bool:
        """v7 is a strictly lossless repack of v6: every v6 code path applies."""
        return self.version in (NC16_VERSION_V6, NC16_VERSION_V7)

    # ---- v7 wide-bitstream b128 capabilities (docs/V7_WIDE_BITSTREAM_ABI.md) ----

    @property
    def v7_wide_b128(self) -> bool:
        return bool(int(self.hdr.flags) & NC16_HDR_FLAG_V7_WIDE_B128)

    @property
    def v7_per_layer_shk2(self) -> bool:
        """Per-layer custom SHK2 tables (--per-layer-shk2): dense SHK2 tensor
        table_id values reference per-layer NCV6 records loaded in self.luts."""
        return bool(int(self.hdr.flags) & NC16_HDR_FLAG_V7_PER_LAYER_SHK2)

    @property
    def v7_zipf_order(self) -> bool:
        """Verified non-identity Zipf order_table present (fixes v6 identity
        fallback #1062)."""
        return bool(int(self.hdr.flags) & NC16_HDR_FLAG_V7_ZIPF_ORDER)

    @property
    def table_align(self) -> int:
        """NCV6 table record alignment: 64 B for v7, 4096 B for v6."""
        if self.version == NC16_VERSION_V7 and int(self.hdr.flags) & NC16_HDR_FLAG_V7_TBL_ALIGN64:
            return NC16_V7_TABLE_ALIGN
        return NC16_PAGE_ALIGN

    @property
    def slab_align(self) -> int:
        """Expert slab / w1 / w2 extent alignment: 512 B for v7, 4096 B for v6.
        For v7 the value lives in the on-disk ext slab_align word (@+40)."""
        if self.version == NC16_VERSION_V7:
            if self.v6_ext is not None and int(self.v6_ext.slab_align) != 0:
                return int(self.v6_ext.slab_align)
            if int(self.hdr.flags) & NC16_HDR_FLAG_V7_SLAB_ALIGN512:
                return NC16_V7_SLAB_ALIGN
        return NC16_PAGE_ALIGN

    @property
    def w2_stream_align(self) -> int:
        """W2V6 stream_off alignment: 64 B for v7, 4096 B for v6.
        For v7 the value lives in the on-disk ext w2_stream_align word (@+36)."""
        if self.version == NC16_VERSION_V7:
            if self.v6_ext is not None:
                v = int(self.v6_ext.w2_stream_align)
                if 0 < v <= NC16_PAGE_ALIGN:
                    return v
            return NC16_V7_W2_STREAM_ALIGN
        return NC16_PAGE_ALIGN

    @property
    def w2z_sentinel_u16(self) -> int:
        """W2_ZSKIP stream EOF zero sentinel in u16 words (v7: 8 = 16 B, v6: 4)."""
        return NC16_V7_HUF_W2Z_SENTINEL_U16 if self.version == NC16_VERSION_V7 else NC16_V6_W2Z_SENTINEL_U16

    @property
    def shk2_sentinel_u32(self) -> int:
        """SHK2 s1 stream EOF zero sentinel in u32 words (v7: 32 = 128 B, v6: 128)."""
        return NC16_V7_SHK2_SENTINEL_U32 if self.version == NC16_VERSION_V7 else 128

    @property
    def w1_sentinel_u16(self) -> int:
        """HUF_PAIR W1 stream EOF zero sentinel in u16 words (v7: 32 = 64 B, v6: 256)."""
        return NC16_V7_HUF_W1_SENTINEL_U16 if self.version == NC16_VERSION_V7 else 256

    @property
    def v6_lmhead_external(self) -> bool:
        return bool(
            self.version in (NC16_VERSION_V6, NC16_VERSION_V7)
            and int(self.hdr.flags) & NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL
        )

    def v6_lmhead_sidecar_path(self) -> Optional[Path]:
        """Absolute path of the external Penumbra lm_head sidecar named by the v6
        extension block, or None when lm_head is integrated/not external."""
        if not self.v6_lmhead_external or self.v6_ext is None:
            return None
        raw = bytes(self.v6_ext.lmhead_sidecar).split(b"\x00")[0].decode("utf-8")
        if not raw:
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = self.path.parent / p
        return p

    def read_order_table(self) -> Optional[np.ndarray]:
        """Reads the embedded v6/v7 order_table payload (28 KiB, 14,336 u16
        entries, layout order_table[moe_layer][slot] -> expert_idx) via the
        io_uring reader. Returns a uint16 array of shape (order_table_count,),
        or None when the archive carries no order table. Cached after the
        first read. v6.nc16 files ship the identity mapping (packer fallback,
        no measured Zipf trace yet); v7.nc16 files carry a real verified
        non-identity Zipf order_table (NC16_HDR_FLAG_V7_ZIPF_ORDER, fixes
        #1062) built by packer/pack_v7_repack.py from a trace or structural
        hotness proxy. The boot preloader consumes whatever ordering the
        table carries."""
        if self._order_table_cache is not None:
            return self._order_table_cache
        if self.version not in (NC16_VERSION_V6, NC16_VERSION_V7) or self.v6_ext is None:
            return None
        count = int(self.v6_ext.order_table_count)
        nbytes = int(self.v6_ext.order_table_bytes)
        off = int(self.v6_ext.order_table_offset)
        if count <= 0 or nbytes < count * 2 or off <= 0:
            return None
        raw = self.uring.read_bytes(off, count * 2)
        table = np.frombuffer(raw, dtype="<u2").copy()
        self._order_table_cache = table
        return table

    def v6_expert_extents(self, item_id: int) -> Tuple[int, int, int, int]:
        """(w1_extent_off, w1_extent_bytes, w2_extent_off, w2_extent_bytes) for one
        expert TOC entry. For split slabs the w2 extent follows the slab_align
        (512 B v7 / 4 KiB v6) aligned w1 payload; w1 extent bytes are derived
        from the slab header payload_bytes (read on demand by the caller) -
        here we return the TOC-derived span and let the caller refine with the
        slab header."""
        ed = self.expert_toc[item_id]
        off = int(ed.file_offset)
        total = int(ed.slab_bytes)
        flags = int(ed.flags)
        if flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2:
            # w2 extent offset requires the w1 slab header payload_bytes; the
            # runtime reads the 640 B header first, then issues the w2 read.
            # here we only know the combined span.
            return off, 0, 0, total
        return off, total, off, 0

    @property
    def uses_raw_w2(self) -> bool:
        if not self.expert_toc:
            return self.version == NC16_VERSION_V3
        return bool(int(self.expert_toc[0].flags) & NC16_SLAB_FLAG_W2_RAW_KM)

    @property
    def uses_v5_zskip(self) -> bool:
        if not self.expert_toc:
            return self.version == NC16_VERSION_V5
        return bool(int(self.expert_toc[0].flags) & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L)

    @property
    def uses_v5_rowmajor(self) -> bool:
        if not self.expert_toc:
            return False
        return bool(int(self.expert_toc[0].flags) & NC16_SLAB_FLAG_W2_V5_ROWMAJOR)

    @property
    def dense_data_bytes(self) -> int:
        return int(self.hdr.dense_data_bytes)

    def estimate_dense_pool_bytes(self, exclude_tensors: Optional[Set[str]] = None) -> int:
        """Exact byte size of the unified dense+LUTs HAL pool (accounting for excluded tensors)."""
        lut_bytes = sum(slot_bytes for _tids, slot_bytes, _rel in self._lut_slot_plan())
        if not exclude_tensors:
            return align_up(align_up(int(self.hdr.dense_data_bytes), NC16_PAGE_ALIGN) + lut_bytes, NC16_PAGE_ALIGN)
        cur = 0
        for name, td in sorted(self.dense_toc.items(), key=lambda kv: int(kv[1].file_offset)):
            if name in exclude_tensors:
                continue
            tot = tensor_total_packed_bytes(td)
            al = NC16_PAGE_ALIGN if tot >= (1 << 20) else NC16_STREAM_ALIGN
            cur = align_up(cur, al) + tot
        luts_base = align_up(cur, NC16_PAGE_ALIGN)
        return align_up(luts_base + lut_bytes, NC16_PAGE_ALIGN)

    def read_embedding_row_f32(self, token_id: int) -> np.ndarray:
        """Zero-RAM O_DIRECT lookup of one tok_embeddings row [3072] -> float32."""
        if token_id < 0 or token_id >= int(self.hdr.embed_rows):
            raise IndexError(f"token_id {token_id} out of range [0, {self.hdr.embed_rows})")
        row_bytes = int(self.hdr.embed_cols) * 2
        raw = self.uring.read_embed_row(
            int(self.hdr.embed_offset),
            int(token_id),
            int(self.hdr.embed_row_stride),
            row_bytes,
        )
        u16 = raw.view(np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()

    def load_dense_into_hal(
        self,
        hal: LoomGpuHal,
        max_dense_gib: float = MAX_DENSE_RAM_GIB,
        exclude_tensors: Optional[Set[str]] = None,
    ) -> Tuple[HalBuffer, Dict[str, DenseTensorView], Dict[int, Tuple[HalBuffer, int]]]:
        """Streams the dense section from .nc16 straight into ONE unified HAL buffer
        via O_DIRECT io_uring (zero duplicate CPU copy!).
        When `exclude_tensors` is provided (e.g. {'output.weight'} with Penumbra lm_head),
        excluded tensors are completely skipped so zero duplicate RAM is allocated."""
        excl = set(exclude_tensors) if exclude_tensors else set()
        # per-group LUT slots, each page-aligned; v6 E8M0_SC8 triples share one
        # slot staged as [ctx0|ctx1|w2|zero] so the 2048 B kernel LUT bind is exact
        lut_groups: List[Tuple[int, Tuple[int, ...], int, Dict[int, int]]] = []
        lut_cur = 0
        for tids, slot_bytes, rel in self._lut_slot_plan():
            lut_groups.append((lut_cur, tids, slot_bytes, rel))
            lut_cur += slot_bytes
        lut_bytes = lut_cur
        src_base = int(self.hdr.dense_data_offset)
        chunk_sz = 16 * 1024 * 1024

        if not excl:
            dense_bytes = int(self.hdr.dense_data_bytes)
            if dense_bytes / (1024.0**3) > max_dense_gib:
                raise MemoryError(
                    f"dense section {dense_bytes / (1024.0**3):.3f} GiB exceeds {max_dense_gib:.2f} GiB cap"
                )
            luts_base = align_up(dense_bytes, NC16_PAGE_ALIGN)
            total_alloc = align_up(luts_base + lut_bytes, NC16_PAGE_ALIGN)
            if total_alloc / (1024.0**3) > max_dense_gib:
                raise MemoryError(
                    f"dense+LUTs {total_alloc / (1024.0**3):.3f} GiB exceeds {max_dense_gib:.2f} GiB cap"
                )

            dense_buf = hal.alloc_buffer(total_alloc, min_alignment=NC16_PAGE_ALIGN)
            done = 0
            while done < dense_bytes:
                n = min(chunk_sz, dense_bytes - done)
                self.uring.read_into_ptr(
                    src_base + done, n, dense_buf.host_ptr + done, direct=False
                )
                done += n

            rel_offsets = {name: int(td.file_offset) - src_base for name, td in self.dense_toc.items()}
        else:
            # Compact layout skipping excluded tensors while preserving alignment & coalescing I/O runs
            ordered = [
                (name, td)
                for name, td in sorted(self.dense_toc.items(), key=lambda kv: int(kv[1].file_offset))
                if name not in excl
            ]
            rel_offsets: Dict[str, int] = {}
            io_runs: List[Tuple[int, int, int]] = []  # (file_off, dst_off, length)
            cur = 0
            for name, td in ordered:
                tot = tensor_total_packed_bytes(td)
                al = NC16_PAGE_ALIGN if tot >= (1 << 20) else NC16_STREAM_ALIGN
                dst_off = align_up(cur, al)
                f_off = int(td.file_offset)
                # Preserve contiguous disk runs when file gap == buffer gap (zero extra syscalls)
                if io_runs:
                    prev_f, prev_d, prev_l = io_runs[-1]
                    file_gap = f_off - (prev_f + prev_l)
                    buf_gap = dst_off - (prev_d + prev_l)
                    if file_gap >= 0 and file_gap == buf_gap:
                        io_runs[-1] = (prev_f, prev_d, (dst_off + tot) - prev_d)
                    else:
                        io_runs.append((f_off, dst_off, tot))
                else:
                    io_runs.append((f_off, dst_off, tot))
                rel_offsets[name] = dst_off
                cur = dst_off + tot

            luts_base = align_up(cur, NC16_PAGE_ALIGN)
            total_alloc = align_up(luts_base + lut_bytes, NC16_PAGE_ALIGN)
            if total_alloc / (1024.0**3) > max_dense_gib:
                raise MemoryError(
                    f"dense+LUTs {total_alloc / (1024.0**3):.3f} GiB exceeds {max_dense_gib:.2f} GiB cap"
                )
            dense_buf = hal.alloc_buffer(total_alloc, min_alignment=NC16_PAGE_ALIGN)
            for f_off, dst_off, run_len in io_runs:
                done = 0
                while done < run_len:
                    n = min(chunk_sz, run_len - done)
                    self.uring.read_into_ptr(
                        f_off + done, n, dense_buf.host_ptr + dst_off + done, direct=False
                    )
                    done += n

        # Copy LUTs at luts_base (per-group page-aligned slots; v6 E8M0_SC8
        # triples are staged merged as [ctx0|ctx1|w2|zero] in one 4096 B slot)
        lut_views: Dict[int, Tuple[HalBuffer, int]] = {}
        for base_off, tids, slot_bytes, rel in lut_groups:
            for tid in tids:
                off = luts_base + base_off + rel[tid]
                nb = self._lut_bytes(tid)
                lut_arr = self.luts[tid]
                if lut_arr.dtype == np.uint8:
                    dense_buf.u8(off, nb)[:] = lut_arr[:nb]
                else:
                    dense_buf.i32(off, nb // 4)[:] = lut_arr.reshape(-1)[: nb // 4]
                lut_views[tid] = (dense_buf, off)
            if len(tids) == 3:
                # zero the 1024 B tail pad so the w2 order-0 2048 B LUT bind
                # reads [w2 lut | zeros] deterministically
                dense_buf.u8(luts_base + base_off + 3072, 1024)[:] = 0

        # Build exact relative views for every loaded dense tensor
        views: Dict[str, DenseTensorView] = {}
        for name, td in self.dense_toc.items():
            if name in excl:
                continue
            rel_off = rel_offsets[name]
            assert rel_off >= 0, f"dense tensor {name} offset before dense_data_offset"
            s2_off = tensor_stream2_off(td) if td.codec != NC16_CODEC_RAW else 0
            tot = tensor_total_packed_bytes(td)
            views[name] = DenseTensorView(
                name=name,
                shape=tuple(int(td.shape[i]) for i in range(int(td.ndim))),
                dtype=int(td.dtype),
                codec=int(td.codec),
                table_id=int(td.table_id),
                pool_offset=rel_off,
                total_bytes=tot,
                stream0_off=rel_off,
                stream0_bytes=int(td.stream0_bytes),
                stream1_off=rel_off + int(td.stream1_off),
                stream1_bytes=int(td.stream1_bytes),
                stream2_off=rel_off + s2_off,
                stream2_bytes=int(td.stream2_bytes),
                flags=int(td.flags),
                reserved0=int(td.reserved0),
            )

        return dense_buf, views, lut_views

    def read_slab_header_from_ptr(self, base_u8: np.ndarray) -> Nc16ExpertSlabHdr:
        sh = Nc16ExpertSlabHdr.from_buffer_copy(bytes(base_u8[:640]))
        if int(sh.magic) != NC16_SLAB_MAGIC:
            raise ValueError(f"corrupt expert slab magic: 0x{sh.magic:08x}")
        return sh

    def summary(self) -> dict:
        if self.version in (NC16_VERSION_V6, NC16_VERSION_V7):
            w2_fmt = "v6_huf_pair_w2z" if (int(self.expert_toc[0].flags) & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) else (
                "v6_huf_pair_w2rm" if self.expert_toc and (int(self.expert_toc[0].flags) & NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM) else "v6_huf_pair"
            ) if self.expert_toc else "v6_huf_pair"
            if self.version == NC16_VERSION_V7:
                w2_fmt = "v7_" + w2_fmt + ("_b128" if self.v7_wide_b128 else "")
        elif self.uses_v5_zskip:
            w2_fmt = "v5_zskip_1l"
        elif self.uses_v5_rowmajor:
            w2_fmt = "v5_rowmajor"
        elif self.uses_raw_w2:
            w2_fmt = "raw_km_v3"
        else:
            w2_fmt = "tans_zskip_v2"
        return {
            "path": str(self.path),
            "version": self.version,
            "w2_format": w2_fmt,
            "tans_tables": len(self.luts),
            "dense_tensors": len(self.dense_toc),
            "dense_data_gib": round(self.dense_data_bytes / (1024.0**3), 3),
            "expert_slabs": len(self.expert_toc),
            "embed_rows": int(self.hdr.embed_rows),
            "embed_cols": int(self.hdr.embed_cols),
            "embed_ram_gib": 0.0,
            "vision_tensors": int(self.hdr.vision_toc_count),
            "rss_gib": round(process_rss_gib(), 3),
        }
