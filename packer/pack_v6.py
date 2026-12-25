#!/usr/bin/env python3
"""NC16 v6 unified checkpoint packer: SHK2_4W dense BF16 + HUF_PAIR routed MXFP4.

numpy-free: pure python + ctypes + struct. Streams real NemoChonk-Nano-95B-A7B-MXFP4
safetensors into a single contiguous [posix_fallocate'd] .nc16 v6 file with:
  - dense BF16  -> BF16-SHK2-4W (4-way pipelined tANS11 + 8 KiB LUT + sm6)
  - routed MXFP4 -> MXFP4-HUF-PAIR w1 (wave64 u16) + w2 (zskip column-contiguous
    or row-major ksplit), split into independent 4 KiB-aligned w1/w2 extents
    with optional 512 KiB column-chunked w2 for dead-ReLU^2 column skip
  - CRC32C (Castagnoli) integrity on header, tables, tensor payloads, slabs
  - optional CoAct/Zipf physical expert ordering table

RAM-bounded: one tensor / one expert slab in flight at a time (<= 2 GiB RSS).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

# ---------------------------------------------------------------------------
# v6 format constants (mirror include/nc16_format.h)
# ---------------------------------------------------------------------------

NC16_VERSION_V6 = 6
NC16_PAGE_ALIGN = 4096
NC16_STREAM_ALIGN = 64
NC16_V6_W2_CHUNK_ALIGN = 512 * 1024
NC16_V6_W1_SPLIT_ALIGN = 4096
NC16_V6_EXT_OFFSET = 304

NC16_CODEC_RAW = 0
NC16_CODEC_BF16_SHK2_4W = 5
NC16_CODEC_MXFP4_HUF_PAIR_W1 = 6
NC16_CODEC_MXFP4_HUF_PAIR_W2Z = 7
NC16_CODEC_MXFP4_HUF_PAIR_W2RM = 8
NC16_CODEC_PENUMBRA_LMHEAD = 9

NC16_DTYPE_BF16 = 1
NC16_DTYPE_F32 = 2
NC16_DTYPE_U8 = 3

NC16_SLAB_MAGIC = 0x3253434E  # "NCS2"
NC16_V6_TABLE_MAGIC = 0x3656434E  # "NCV6"
NC16_V6_TBL_CODEC_SHK2 = 1
NC16_V6_TBL_CODEC_HUF_PAIR = 2

NC16_SLAB_FLAG_V6_HUF_PAIR_W1 = 0x0001
NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z = 0x0002
NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM = 0x0004
NC16_SLAB_FLAG_V6_SPLIT_W1W2 = 0x0008
NC16_SLAB_FLAG_V6_W2_CHUNKED = 0x0010
NC16_SLAB_FLAG_V6_SCALES_RAW = 0x0020

NC16_HDR_FLAG_PARTIAL_PACK = 1
NC16_HDR_FLAG_EMBED_PAD8K = 2
NC16_HDR_FLAG_V6_PENUMBRA_INTEGRATED = 0x00010000
NC16_HDR_FLAG_V6_ORDER_TABLE = 0x00020000
NC16_HDR_FLAG_V6_CRC32C = 0x00040000
NC16_HDR_FLAG_V6_SPLIT_W1W2 = 0x00080000
NC16_HDR_FLAG_V6_W2_CHUNKED = 0x00100000

NC16_BFK2_SHIFT_CONST = 0
NC16_BFK2_SHIFT_ROW = 1
NC16_BFK2_SHIFT_COL = 2
NC16_BFK2_FLAG_SORTED = 4

NC16_N_LAYERS = 72
NC16_N_MOE_LAYERS = 28
NC16_N_EXPERTS = 512
NC16_EXPERT_IN_DIM = 768
NC16_EXPERT_HIDDEN_DIM = 4096
NC16_W1_SCALES_PER_ROW = 24
NC16_W2_SCALES_PER_ROW = 128
NC16_ALIVE_BITMAP_WORDS = 64
NC16_TBL_NONE = 0xFFFF

SHK2_META_BYTES = 64 * 2 + 64 * 2 + 2048 * 2  # 4352
SHK2_LUT_BYTES = 2048 * 4  # 8192
HUF_META_BYTES = 2 * 64 + 2 * 64 * 2  # 384
HUF_LUT_BYTES = 2048 * 2  # 4096

DEFAULT_MODEL_DIR = (
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/"
    "NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


# ---------------------------------------------------------------------------
# minimal numpy-free safetensors reader
# ---------------------------------------------------------------------------

class SafetensorsIndex:
    """Lightweight safetensors shard index. No numpy, bounded RAM."""

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "consolidated.safetensors.index.json"
        self.index_sha256 = hashlib.sha256(idx_path.read_bytes()).digest()
        # name -> (path, abs_off, dtype, shape, o0, o1)
        self.tensors: Dict[str, Tuple[Path, int, str, List[int], int, int]] = {}
        self._handles: Dict[Path, object] = {}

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

    def _get_file(self, path: Path):
        f = self._handles.get(path)
        if f is None:
            f = open(path, "rb")
            self._handles[path] = f
        return f

    def close(self) -> None:
        for f in self._handles.values():
            f.close()
        self._handles.clear()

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
        dense, vision = [], []
        for k in sorted(self.tensors.keys()):
            if k.startswith("mtp_"):
                continue
            elif k == "tok_embeddings.weight":
                continue
            elif k.endswith(".qscale_weight"):
                continue
            elif k.startswith((
                "vision_encoder.", "vision_language_adapter.",
                "patch_merger.", "pre_mm_projector_norm.",
            )):
                vision.append(k)
            elif k.startswith("layers.") and ".experts." in k:
                continue
            else:
                dense.append(k)
        return dense, vision, "tok_embeddings.weight"


# ---------------------------------------------------------------------------
# numpy-free BF16 helpers (mirror pack_nc16.py logic)
# ---------------------------------------------------------------------------

def choose_bfk2_shift_mode(name: str, shape: Sequence[int]) -> int:
    if name in ("output.weight", "tok_embeddings.weight"):
        return NC16_BFK2_SHIFT_ROW
    if (name.endswith(".w1.weight") or name.endswith(".w3.weight")
            or ".ffn.w1." in name or ".shared_experts.w1." in name):
        return NC16_BFK2_SHIFT_ROW
    if (name.endswith(".w2.weight") or name.endswith(".routed_expert_down_proj.weight")
            or ".ffn.w2." in name or ".shared_experts.w2." in name):
        return NC16_BFK2_SHIFT_COL
    return NC16_BFK2_SHIFT_CONST


def compute_bfk2_base(u16_buf: bytes, n: int, k: int, shift_mode: int) -> bytes:
    """Compute per-tensor/row/col exponent base for Shift+K2. Returns bytes."""
    u16 = struct.unpack(f"<{n * k}H", u16_buf)
    if shift_mode == NC16_BFK2_SHIFT_CONST:
        # mode of all exponents
        exp_counts = [0] * 256
        for i in range(n * k):
            e = (u16[i] >> 7) & 0xFF
            exp_counts[e] += 1
        b0 = max(range(256), key=lambda i: exp_counts[i])
        return bytes([b0])
    if shift_mode == NC16_BFK2_SHIFT_ROW:
        # 65th percentile exponent per row
        out = bytearray(n)
        idx_p65 = (k * 65) // 100
        for r in range(n):
            exps = sorted((u16[r * k + c] >> 7) & 0xFF for c in range(k))
            out[r] = exps[idx_p65]
        return bytes(out)
    # SHIFT_COL: 65th percentile per column
    out = bytearray(k)
    idx_p65 = (n * 65) // 100
    for c in range(k):
        exps = sorted((u16[r * k + c] >> 7) & 0xFF for r in range(n))
        out[c] = exps[idx_p65]
    return bytes(out)


# ---------------------------------------------------------------------------
# ctypes structs mirroring include/nc16_format.h
# ---------------------------------------------------------------------------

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


class Nc16V6Extension(ctypes.Structure):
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
        ("reserved_v6", ctypes.c_uint32 * 51),
    ]


class Nc16V6TableHdr(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("codec", ctypes.c_uint16),
        ("table_id", ctypes.c_uint16),
        ("meta_bytes", ctypes.c_uint32),
        ("lut_bytes", ctypes.c_uint32),
        ("crc32c", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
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


class Nc16V6ExpertExtents(ctypes.Structure):
    _fields_ = [
        ("w1_extent_off", ctypes.c_uint64),
        ("w1_extent_bytes", ctypes.c_uint32),
        ("w1_payload_bytes", ctypes.c_uint32),
        ("w2_extent_off", ctypes.c_uint64),
        ("w2_extent_bytes", ctypes.c_uint32),
        ("w2_payload_bytes", ctypes.c_uint32),
        ("w2_chunk_count", ctypes.c_uint32),
        ("w2_chunk_bytes", ctypes.c_uint32),
        ("crc32c_w1", ctypes.c_uint32),
        ("crc32c_w2", ctypes.c_uint32),
    ]


class SfcBf16Shk2Tbl(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_uint16 * 64),
        ("cum", ctypes.c_uint16 * 64),
        ("sym_slots", ctypes.c_uint16 * 2048),
        ("lut", ctypes.c_uint32 * 2048),
    ]


class SfcMx4HufPairTbl(ctypes.Structure):
    _fields_ = [
        ("len", (ctypes.c_uint8 * 64) * 2),
        ("code_rev", (ctypes.c_uint16 * 64) * 2),
        ("lut", ctypes.c_uint16 * 2048),
    ]


# ---------------------------------------------------------------------------
# library loading
# ---------------------------------------------------------------------------

_LIBS: Dict[str, ctypes.CDLL] = {}


def load_sfc() -> ctypes.CDLL:
    if "sfc" in _LIBS:
        return _LIBS["sfc"]
    so = REPO / "packer" / "libshannon_fast_codec.so"
    lib = ctypes.CDLL(str(so))
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    i32 = ctypes.c_int
    u32 = ctypes.c_uint32
    u16 = ctypes.c_uint16
    u8 = ctypes.c_uint8
    psz = ctypes.POINTER(sz)

    lib.nc16_crc32c.argtypes = [vp, sz, u32]
    lib.nc16_crc32c.restype = u32

    lib.sfc_bf16_shk2_count.argtypes = [vp, sz, sz, i32, vp, vp]
    lib.sfc_bf16_shk2_build.argtypes = [vp, vp]
    lib.sfc_bf16_shk2_build.restype = i32
    lib.sfc_bf16_shk2_stream_bound.argtypes = [sz, sz]
    lib.sfc_bf16_shk2_stream_bound.restype = sz
    lib.sfc_bf16_shk2_pack.argtypes = [vp, vp, sz, sz, i32, vp, i32, vp, vp, vp, vp, sz, psz, vp, vp]
    lib.sfc_bf16_shk2_pack.restype = i32
    lib.sfc_bf16_shk2_decode.argtypes = [vp, sz, sz, i32, vp, vp, vp, vp, vp, sz, vp, vp]
    lib.sfc_bf16_shk2_decode.restype = i32

    lib.sfc_mx4_huf_pair_count.argtypes = [vp, vp, sz, sz, u8, i32, vp, sz, vp]
    lib.sfc_mx4_huf_pair_build.argtypes = [vp, vp]
    lib.sfc_mx4_huf_pair_build.restype = i32
    lib.sfc_mx4_huf_pair_stream_bound.argtypes = [sz, sz]
    lib.sfc_mx4_huf_pair_stream_bound.restype = sz
    lib.sfc_mx4_huf_pair_pack_w1.argtypes = [vp, vp, vp, sz, sz, u8, vp, vp, vp, vp, sz, psz, vp]
    lib.sfc_mx4_huf_pair_pack_w1.restype = i32
    lib.sfc_mx4_huf_pair_decode_w1.argtypes = [vp, sz, sz, u8, vp, vp, vp, sz, vp]
    lib.sfc_mx4_huf_pair_decode_w1.restype = i32
    lib.sfc_mx4_huf_pair_pack_w2_zskip.argtypes = [vp, vp, vp, vp, u16, u8, vp, vp, vp, sz, psz]
    lib.sfc_mx4_huf_pair_pack_w2_zskip.restype = i32
    lib.sfc_mx4_huf_pair_decode_w2_zskip.argtypes = [vp, vp, vp, u16, u8, vp, vp, vp, sz, vp]
    lib.sfc_mx4_huf_pair_decode_w2_zskip.restype = i32
    lib.sfc_mx4_huf_pair_pack_w2_rm.argtypes = [vp, vp, vp, vp, u16, u8, u32, vp, vp, vp, sz, psz]
    lib.sfc_mx4_huf_pair_pack_w2_rm.restype = i32
    lib.sfc_mx4_huf_pair_decode_w2_rm.argtypes = [vp, vp, vp, u16, u8, u32, vp, vp, vp, sz, vp]
    lib.sfc_mx4_huf_pair_decode_w2_rm.restype = i32

    _LIBS["sfc"] = lib
    return lib


def load_tans() -> ctypes.CDLL:
    if "tans" in _LIBS:
        return _LIBS["tans"]
    so = REPO / "packer" / "libtans_codec.so"
    lib = ctypes.CDLL(str(so))
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    u16 = ctypes.c_uint16
    u32 = ctypes.c_uint32

    lib.nc16_best_base_e8m0.argtypes = [vp, sz]
    lib.nc16_best_base_e8m0.restype = ctypes.c_uint8
    lib.nc16_strip_and_canon_expert.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.nc16_strip_and_canon_expert.restype = u32

    _LIBS["tans"] = lib
    return lib


def crc32c(lib: ctypes.CDLL, data: bytes) -> int:
    if not data:
        return 0
    arr = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    return lib.nc16_crc32c(arr, len(data), 0) & 0xFFFFFFFF


def crc32c_buf(lib: ctypes.CDLL, buf, length: int) -> int:
    return lib.nc16_crc32c(buf, length, 0) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# numpy-free strip_expert (calls C function)
# ---------------------------------------------------------------------------

def strip_expert(tans_lib: ctypes.CDLL, w1: bytes, w1s: bytes, w2: bytes) -> Dict:
    """Strip dead neurons + canonicalize -0.0. Returns dict of ctypes arrays."""
    w1_arr = (ctypes.c_uint8 * len(w1)).from_buffer_copy(w1)
    w1s_arr = (ctypes.c_uint8 * len(w1s)).from_buffer_copy(w1s)
    w2_arr = (ctypes.c_uint8 * len(w2)).from_buffer_copy(w2)

    bitmap = (ctypes.c_uint64 * NC16_ALIVE_BITMAP_WORDS)()
    n_alive = ctypes.c_uint16(0)
    alive_idx = (ctypes.c_uint16 * NC16_EXPERT_HIDDEN_DIM)()
    w1_nib = (ctypes.c_uint8 * (NC16_EXPERT_HIDDEN_DIM * NC16_EXPERT_IN_DIM))()
    w1s_out = (ctypes.c_uint8 * (NC16_EXPERT_HIDDEN_DIM * NC16_W1_SCALES_PER_ROW))()
    w2_nib = (ctypes.c_uint8 * (NC16_EXPERT_IN_DIM * NC16_EXPERT_HIDDEN_DIM))()

    neg0 = tans_lib.nc16_strip_and_canon_expert(
        w1_arr, w1s_arr, w2_arr,
        bitmap, ctypes.byref(n_alive), alive_idx,
        w1_nib, w1s_out, w2_nib,
    )
    na = n_alive.value
    return {
        "bitmap": bitmap,
        "n_alive": na,
        "alive_idx": alive_idx,
        "w1_nib": w1_nib,
        "w1s_out": w1s_out,
        "w2_nib": w2_nib,
        "neg0": neg0,
    }


def best_base_e8m0(tans_lib: ctypes.CDLL, scales_buf, n: int) -> int:
    return tans_lib.nc16_best_base_e8m0(scales_buf, n)


# ---------------------------------------------------------------------------
# v6 table serialization
# ---------------------------------------------------------------------------

def serialize_shk2_table(lib: ctypes.CDLL, tbl: SfcBf16Shk2Tbl, table_id: int) -> bytes:
    meta = bytes(tbl.freq) + bytes(tbl.cum) + bytes(tbl.sym_slots)
    lut = bytes(tbl.lut)
    payload = meta + lut
    hdr = Nc16V6TableHdr()
    hdr.magic = NC16_V6_TABLE_MAGIC
    hdr.codec = NC16_V6_TBL_CODEC_SHK2
    hdr.table_id = table_id
    hdr.meta_bytes = SHK2_META_BYTES
    hdr.lut_bytes = SHK2_LUT_BYTES
    hdr.crc32c = crc32c(lib, payload)
    return bytes(hdr) + payload


def serialize_huf_pair_table(lib: ctypes.CDLL, tbl: SfcMx4HufPairTbl, table_id: int) -> bytes:
    meta = bytes(tbl.len) + bytes(tbl.code_rev)
    lut = bytes(tbl.lut)
    payload = meta + lut
    hdr = Nc16V6TableHdr()
    hdr.magic = NC16_V6_TABLE_MAGIC
    hdr.codec = NC16_V6_TBL_CODEC_HUF_PAIR
    hdr.table_id = table_id
    hdr.meta_bytes = HUF_META_BYTES
    hdr.lut_bytes = HUF_LUT_BYTES
    hdr.crc32c = crc32c(lib, payload)
    return bytes(hdr) + payload


# ---------------------------------------------------------------------------
# dense BF16 SHK2_4W packing (numpy-free)
# ---------------------------------------------------------------------------

def pack_dense_shk2(
    lib: ctypes.CDLL,
    tbl: SfcBf16Shk2Tbl,
    w_buf: bytes,
    n: int,
    k: int,
    shift_mode: int,
    base_buf: bytes,
    sort_rows: int = 1,
) -> Dict:
    """Pack one dense BF16 tensor with SHK2_4W. Returns dict of ctypes arrays + bytes."""
    w_arr = (ctypes.c_uint16 * (n * k)).from_buffer_copy(w_buf)
    base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
    n_grp = (n + 63) // 64

    cap = lib.sfc_bf16_shk2_stream_bound(n, k)
    stream = (ctypes.c_uint32 * cap)()
    init_st = (ctypes.c_uint16 * (n * 3))()
    orig_row = (ctypes.c_uint32 * n)()
    grp_base = (ctypes.c_uint32 * n_grp)()
    sm6 = (ctypes.c_uint32 * (n_grp * (k // 16) * 3 * 64))()
    base_len = 1 if shift_mode == NC16_BFK2_SHIFT_CONST else (n if shift_mode == NC16_BFK2_SHIFT_ROW else k)
    base_sorted = (ctypes.c_uint8 * base_len)()
    out_words = ctypes.c_size_t(0)

    rc = lib.sfc_bf16_shk2_pack(
        ctypes.byref(tbl), w_arr, n, k, shift_mode, base_arr, sort_rows,
        init_st, orig_row, grp_base,
        stream, cap, ctypes.byref(out_words), sm6, base_sorted,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_bf16_shk2_pack failed: rc={rc}")

    nw = out_words.value
    return {
        "init_st_bytes": bytes(init_st),
        "orig_row_bytes": bytes(orig_row),
        "grp_base_bytes": bytes(grp_base),
        "stream_bytes": bytes(ctypes.string_at(stream, nw * 4)),
        "sm6_bytes": bytes(sm6),
        "base_sorted_bytes": bytes(base_sorted),
        "n": n, "k": k, "n_grp": n_grp,
        "shift_mode": shift_mode,
        "stream_words": nw,
        # keep ctypes arrays for decode verification
        "_init_st": init_st, "_orig_row": orig_row, "_grp_base": grp_base,
        "_stream": stream, "_sm6": sm6, "_base_sorted": base_sorted,
    }


def decode_dense_shk2(
    lib: ctypes.CDLL,
    tbl: SfcBf16Shk2Tbl,
    packed: Dict,
) -> bytes:
    """Decode SHK2_4W packed arrays back to BF16 bytes. For test verification."""
    n, k = packed["n"], packed["k"]
    rec = (ctypes.c_uint16 * (n * k))()
    rc = lib.sfc_bf16_shk2_decode(
        ctypes.byref(tbl), n, k, packed["shift_mode"],
        packed["_base_sorted"], packed["_init_st"], packed["_orig_row"],
        packed["_grp_base"], packed["_stream"], packed["stream_words"],
        packed["_sm6"], rec,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_bf16_shk2_decode failed: rc={rc}")
    return bytes(rec)


# ---------------------------------------------------------------------------
# expert MXFP4 HUF_PAIR packing (numpy-free)
# ---------------------------------------------------------------------------

def pack_expert_huf_pair(
    lib: ctypes.CDLL,
    tans_lib: ctypes.CDLL,
    tbl: SfcMx4HufPairTbl,
    w1_raw: bytes,
    w1s_raw: bytes,
    w2_raw: bytes,
    w2s_raw: bytes,
    w2_mode: str = "zskip",
    ksplit: int = 4,
) -> Dict:
    """Pack one routed expert with HUF_PAIR. Returns dict of payload bytes + arrays."""
    st = strip_expert(tans_lib, w1_raw, w1s_raw, w2_raw)
    na = st["n_alive"]
    alive_idx = st["alive_idx"]
    w1_nib = st["w1_nib"]   # [na * 768] unpacked nibbles
    w1s_out = st["w1s_out"]  # [na * 24] scales
    w2_nib = st["w2_nib"]   # [768 * na] unpacked nibbles (compacted)

    # w2 scales: file stores [4096, 24] = 98304 bytes = [768, 128] logical
    w2s_arr = (ctypes.c_uint8 * len(w2s_raw)).from_buffer_copy(w2s_raw)

    base_e8m0 = best_base_e8m0(tans_lib, w1s_out, na * NC16_W1_SCALES_PER_ROW)
    w2_base_e8m0 = best_base_e8m0(tans_lib, w2s_arr, len(w2s_raw))

    n_grp = (na + 63) // 64

    # --- w1 HUF_PAIR pack ---
    cap_w1 = lib.sfc_mx4_huf_pair_stream_bound(na, NC16_EXPERT_IN_DIM)
    w1_stream = (ctypes.c_uint16 * cap_w1)()
    w1_orig_col = (ctypes.c_uint16 * na)()
    w1_grp_base = (ctypes.c_uint32 * n_grp)()
    w1_sort_order = (ctypes.c_uint32 * na)()
    nw = ctypes.c_size_t(0)
    rc = lib.sfc_mx4_huf_pair_pack_w1(
        ctypes.byref(tbl), w1_nib, w1s_out,
        na, NC16_W1_SCALES_PER_ROW, base_e8m0,
        alive_idx,
        w1_orig_col, w1_grp_base,
        w1_stream, cap_w1, ctypes.byref(nw), w1_sort_order,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_pack_w1 failed: rc={rc}")
    w1_nw = nw.value

    # scales in sorted row order for decode: gather w1s_out[sort_order[i]]
    w1s_sorted = (ctypes.c_uint8 * (na * NC16_W1_SCALES_PER_ROW))()
    for i in range(na):
        src_r = w1_sort_order[i]
        for j in range(NC16_W1_SCALES_PER_ROW):
            w1s_sorted[i * NC16_W1_SCALES_PER_ROW + j] = \
                w1s_out[src_r * NC16_W1_SCALES_PER_ROW + j]

    # --- w2 HUF_PAIR pack ---
    if w2_mode == "zskip":
        grp64_off = (ctypes.c_uint32 * 64)()
        col_u16len = (ctypes.c_uint8 * 4096)()
        cap_w2 = na * 256 + 16
        w2_stream = (ctypes.c_uint16 * cap_w2)()
        rc = lib.sfc_mx4_huf_pair_pack_w2_zskip(
            ctypes.byref(tbl), w2_nib, w2s_arr,
            alive_idx, na, w2_base_e8m0,
            grp64_off, col_u16len,
            w2_stream, cap_w2, ctypes.byref(nw),
        )
        if rc != 0:
            raise RuntimeError(f"sfc_mx4_huf_pair_pack_w2_zskip failed: rc={rc}")
        w2_nw = nw.value
        w2_meta_bytes = bytes(grp64_off) + bytes(col_u16len)
        w2_codec = NC16_CODEC_MXFP4_HUF_PAIR_W2Z
        w2_meta = {"grp64_off": grp64_off, "col_u16len": col_u16len}
    else:
        orig_row = (ctypes.c_uint16 * (ksplit * 768))()
        grp_base = (ctypes.c_uint32 * (ksplit * 12))()
        chunk = ((na + ksplit - 1) // ksplit + 1) & ~1
        cap_w2 = lib.sfc_mx4_huf_pair_stream_bound(768 * ksplit, chunk + 16)
        w2_stream = (ctypes.c_uint16 * cap_w2)()
        rc = lib.sfc_mx4_huf_pair_pack_w2_rm(
            ctypes.byref(tbl), w2_nib, w2s_arr,
            alive_idx, na, w2_base_e8m0, ksplit,
            orig_row, grp_base,
            w2_stream, cap_w2, ctypes.byref(nw),
        )
        if rc != 0:
            raise RuntimeError(f"sfc_mx4_huf_pair_pack_w2_rm failed: rc={rc}")
        w2_nw = nw.value
        w2_meta_bytes = bytes(orig_row) + bytes(grp_base)
        w2_codec = NC16_CODEC_MXFP4_HUF_PAIR_W2RM
        w2_meta = {"orig_row": orig_row, "grp_base": grp_base, "ksplit": ksplit}

    return {
        "n_alive": na,
        "alive_idx": alive_idx,
        "alive_bitmap": st["bitmap"],
        "neg0": st["neg0"],
        "base_e8m0": base_e8m0,
        "w2_base_e8m0": w2_base_e8m0,
        "w1_orig_col_bytes": bytes(w1_orig_col),
        "w1_grp_base_bytes": bytes(w1_grp_base),
        "w1_stream_bytes": bytes(ctypes.string_at(w1_stream, w1_nw * 2)),
        "w1_scales_sorted_bytes": bytes(w1s_sorted),
        "w2_stream_bytes": bytes(ctypes.string_at(w2_stream, w2_nw * 2)),
        "w2_scales_bytes": w2s_raw,
        "w2_meta_bytes": w2_meta_bytes,
        "w2_codec": w2_codec,
        "w2_mode": w2_mode,
        # keep for decode verification
        "_w1_stream": w1_stream, "_w1_nw": w1_nw,
        "_w1_grp_base": w1_grp_base, "_w1s_sorted": w1s_sorted,
        "_w2_stream": w2_stream, "_w2_nw": w2_nw,
        "_w2_meta": w2_meta, "_w2s_arr": w2s_arr,
        "_alive_idx": alive_idx,
        # raw stripped inputs for test comparison
        "_w1_nib": w1_nib, "_w1s_out": w1s_out, "_w2_nib": w2_nib,
        "_w1_sort_order": w1_sort_order,
    }


def decode_expert_huf_pair(
    lib: ctypes.CDLL,
    tbl: SfcMx4HufPairTbl,
    packed: Dict,
) -> Tuple[bytes, bytes]:
    """Decode HUF_PAIR expert back to (w1_nibbles_bytes, w2_nibbles_bytes)."""
    na = packed["n_alive"]
    w1_rec = (ctypes.c_uint8 * (na * NC16_EXPERT_IN_DIM))()
    rc = lib.sfc_mx4_huf_pair_decode_w1(
        ctypes.byref(tbl), na, NC16_W1_SCALES_PER_ROW, packed["base_e8m0"],
        packed["_w1s_sorted"], packed["_w1_grp_base"],
        packed["_w1_stream"], packed["_w1_nw"],
        w1_rec,
    )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_decode_w1 failed: rc={rc}")

    w2_rec = (ctypes.c_uint8 * (NC16_EXPERT_IN_DIM * na))()
    if packed["w2_mode"] == "zskip":
        rc = lib.sfc_mx4_huf_pair_decode_w2_zskip(
            ctypes.byref(tbl), packed["_w2s_arr"],
            packed["_alive_idx"], na, packed["w2_base_e8m0"],
            packed["_w2_meta"]["grp64_off"], packed["_w2_meta"]["col_u16len"],
            packed["_w2_stream"], packed["_w2_nw"],
            w2_rec,
        )
    else:
        rc = lib.sfc_mx4_huf_pair_decode_w2_rm(
            ctypes.byref(tbl), packed["_w2s_arr"],
            packed["_alive_idx"], na, packed["w2_base_e8m0"],
            packed["_w2_meta"]["ksplit"],
            packed["_w2_meta"]["orig_row"], packed["_w2_meta"]["grp_base"],
            packed["_w2_stream"], packed["_w2_nw"],
            w2_rec,
        )
    if rc != 0:
        raise RuntimeError(f"sfc_mx4_huf_pair_decode_w2 failed: rc={rc}")
    return bytes(w1_rec), bytes(w2_rec)


# ---------------------------------------------------------------------------
# v6 file writer with posix_fallocate
# ---------------------------------------------------------------------------

class V6Writer:
    """Streaming v6 .nc16 writer with posix_fallocate contiguous extent."""

    def __init__(self, path: str, estimated_bytes: int = 0):
        self.path = path
        self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        self.pos = 0
        if estimated_bytes > 0:
            try:
                os.posix_fallocate(self.fd, 0, estimated_bytes)
            except (OSError, AttributeError):
                pass

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int) -> None:
        os.lseek(self.fd, off, os.SEEK_SET)
        self.pos = off

    def write(self, data: bytes) -> None:
        os.write(self.fd, data)
        self.pos += len(data)

    def pad_to(self, off: int) -> None:
        if off > self.pos:
            self.write(b"\x00" * (off - self.pos))

    def close(self) -> None:
        os.close(self.fd)


# ---------------------------------------------------------------------------
# main v6 pack function
# ---------------------------------------------------------------------------

def pack_nc16_v6(
    model_dir: str,
    out_path: str,
    layers_subset: Optional[Sequence[int]] = None,
    experts_subset: Optional[Sequence[int]] = None,
    dense_names: Optional[Sequence[str]] = None,
    tensor_max_rows: Optional[Dict[str, int]] = None,
    include_embed: bool = True,
    embed_max_rows: Optional[int] = None,
    include_vision: bool = True,
    w2_mode: str = "zskip",
    ksplit: int = 4,
    split_w1w2: bool = True,
    w2_chunked: bool = False,
    order_table: Optional[str] = None,
) -> dict:
    """Pack a .nc16 v6 file. Supports partial packing for testing."""
    t_start = time.monotonic()
    sfc = load_sfc()
    tans_lib = load_tans()
    _warm = (ctypes.c_uint8 * 1)()
    sfc.nc16_crc32c(_warm, 1, 0)

    idx = SafetensorsIndex(model_dir)
    all_dense, all_vision, embed_name = idx.classify()

    selected_moe_layers = (
        sorted(layers_subset) if layers_subset is not None else list(idx.moe_layers)
    )
    selected_experts = (
        list(experts_subset) if experts_subset is not None else list(range(NC16_N_EXPERTS))
    )
    selected_dense = list(dense_names) if dense_names is not None else all_dense
    selected_vision = all_vision if include_vision else []

    tensor_max_rows = tensor_max_rows or {}
    is_partial = (
        len(selected_moe_layers) != len(idx.moe_layers)
        or len(selected_experts) != NC16_N_EXPERTS
        or len(selected_dense) != len(all_dense)
        or bool(tensor_max_rows)
        or not include_embed
        or embed_max_rows is not None
        or not include_vision
    )

    def _read_tensor(name: str) -> Tuple[bytes, List[int]]:
        _p, _ao, dt_str, shape, _o0, _o1 = idx.tensors[name]
        if name in tensor_max_rows and len(shape) == 2:
            mr = min(int(tensor_max_rows[name]), int(shape[0]))
            elem_b = 2 if dt_str == "BF16" else (4 if dt_str == "F32" else 1)
            raw = idx.read_range(name, 0, mr * int(shape[1]) * elem_b)
            return raw, [mr, int(shape[1])]
        return idx.read_bytes(name), list(shape)

    def _is_bf16_shk2_eligible(name: str) -> bool:
        _p, _ao, dt_str, shape, _o0, _o1 = idx.tensors[name]
        if dt_str != "BF16" or len(shape) != 2:
            return False
        return shape[1] % 16 == 0 and shape[0] * shape[1] >= 4096

    stats: Dict = {"format": "v6", "w2_mode": w2_mode, "split_w1w2": split_w1w2,
                    "w2_chunked": w2_chunked, "partial": is_partial}

    # ------------------------------------------------------------------
    # phase 1: build shared SHK2 table + per-layer HUF_PAIR tables
    # ------------------------------------------------------------------
    tables_blob = bytearray()
    table_id_counter = 0

    # Shared SHK2 table from sampled dense tensors
    shk2_counts = (ctypes.c_uint64 * 64)()
    bf_pool = [k for k in selected_dense if _is_bf16_shk2_eligible(k)]
    if len(bf_pool) > 24:
        step = max(1, len(bf_pool) // 24)
        bf_sample = bf_pool[::step][:24]
    else:
        bf_sample = bf_pool
    for name in bf_sample:
        raw, sh = _read_tensor(name)
        n, k = sh[0], sh[1]
        sm = choose_bfk2_shift_mode(name, sh)
        base_buf = compute_bfk2_base(raw, n, k, sm)
        w_arr = (ctypes.c_uint16 * (n * k)).from_buffer_copy(raw)
        base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
        sfc.sfc_bf16_shk2_count(w_arr, n, k, sm, base_arr, shk2_counts)

    shk2_tbl = SfcBf16Shk2Tbl()
    rc = sfc.sfc_bf16_shk2_build(ctypes.byref(shk2_tbl), shk2_counts)
    if rc != 0:
        raise RuntimeError(f"sfc_bf16_shk2_build failed: rc={rc}")
    shk2_tid = table_id_counter
    table_id_counter += 1
    tables_blob += serialize_shk2_table(sfc, shk2_tbl, shk2_tid)
    while len(tables_blob) % NC16_PAGE_ALIGN:
        tables_blob += b"\x00"

    # Per-layer HUF_PAIR tables
    layer_huf: Dict[int, Tuple[int, SfcMx4HufPairTbl]] = {}
    for ml in selected_moe_layers:
        nib_sample = list(selected_experts)
        if len(nib_sample) > 16:
            step = max(1, len(nib_sample) // 16)
            nib_sample = nib_sample[::step][:16]
        huf_counts = (ctypes.c_uint64 * (2 * 64))()
        for e in nib_sample:
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            st = strip_expert(tans_lib, w1, w1s, w2)
            na = st["n_alive"]
            w2s_arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
            b0 = best_base_e8m0(tans_lib, st["w1s_out"], na * NC16_W1_SCALES_PER_ROW)
            b1 = best_base_e8m0(tans_lib, w2s_arr, len(w2s))
            # w1 counts (is_w2=0)
            sfc.sfc_mx4_huf_pair_count(
                st["w1_nib"], st["w1s_out"], na, NC16_W1_SCALES_PER_ROW,
                b0, 0, None, 0, huf_counts,
            )
            # w2 counts (is_w2=1)
            sfc.sfc_mx4_huf_pair_count(
                st["w2_nib"], w2s_arr, NC16_EXPERT_IN_DIM,
                NC16_W2_SCALES_PER_ROW, b1, 1,
                st["alive_idx"], na, huf_counts,
            )
        huf_tbl = SfcMx4HufPairTbl()
        rc = sfc.sfc_mx4_huf_pair_build(ctypes.byref(huf_tbl), huf_counts)
        if rc != 0:
            raise RuntimeError(f"sfc_mx4_huf_pair_build failed for layer {ml}: rc={rc}")
        tid = table_id_counter
        table_id_counter += 1
        layer_huf[ml] = (tid, huf_tbl)
        tables_blob += serialize_huf_pair_table(sfc, huf_tbl, tid)

    while len(tables_blob) % NC16_PAGE_ALIGN:
        tables_blob += b"\x00"

    # ------------------------------------------------------------------
    # phase 2: write file
    # ------------------------------------------------------------------
    n_expert_total = len(selected_moe_layers) * len(selected_experts)
    est_bytes = 64 * MIB
    for name in selected_dense:
        _p, _ao, _dt, shape, _o0, _o1 = idx.tensors[name]
        n = 1
        for d in shape:
            n *= d
        est_bytes += int(n * 2 * 0.70)
    est_bytes += n_expert_total * 3 * MIB
    if include_embed:
        est_bytes += int(1.6 * GIB)

    w = V6Writer(out_path, int(est_bytes))
    w.write(b"\x00" * 4096)  # header placeholder

    # tables section
    hdr_tables_off = align_up(w.tell(), NC16_PAGE_ALIGN)
    w.pad_to(hdr_tables_off)
    w.write(bytes(tables_blob))
    tables_bytes = len(tables_blob)

    # dense TOC (reserve)
    dense_toc_off = align_up(w.tell(), NC16_PAGE_ALIGN)
    w.pad_to(dense_toc_off)
    w.write(b"\x00" * (len(selected_dense) * ctypes.sizeof(Nc16TensorDesc)))

    # dense data
    dense_data_off = align_up(w.tell(), NC16_PAGE_ALIGN)
    w.pad_to(dense_data_off)
    dense_descs: List[Nc16TensorDesc] = []
    dense_raw_sum = 0
    dense_packed_sum = 0

    for name in selected_dense:
        raw, shape = _read_tensor(name)
        raw_len = len(raw)
        dense_raw_sum += raw_len
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"tensor name too long: {name}")

        align = NC16_PAGE_ALIGN if (raw_len >= 4096 or _is_bf16_shk2_eligible(name)) else NC16_STREAM_ALIGN
        off = align_up(w.tell(), align)
        w.pad_to(off)

        td = Nc16TensorDesc()
        td.name = name.encode("utf-8")
        td.file_offset = off
        td.raw_bytes = raw_len
        td.ndim = len(shape)
        for si in range(min(4, len(shape))):
            td.shape[si] = shape[si]
        td.crc32 = crc32c(sfc, raw)

        dt_str = idx.tensors[name][2]
        if dt_str == "BF16" and _is_bf16_shk2_eligible(name):
            td.dtype = NC16_DTYPE_BF16
            td.codec = NC16_CODEC_BF16_SHK2_4W
            td.table_id = shk2_tid
            n, k = shape[0], shape[1]
            sm_mode = choose_bfk2_shift_mode(name, shape)
            base_buf = compute_bfk2_base(raw, n, k, sm_mode)
            pk = pack_dense_shk2(sfc, shk2_tbl, raw, n, k, sm_mode, base_buf, sort_rows=1)
            td.flags = sm_mode | NC16_BFK2_FLAG_SORTED
            td.reserved0 = pk["base_sorted_bytes"][0] if sm_mode == NC16_BFK2_SHIFT_CONST else 0

            # stream0 = init_st + orig_row + grp_base + base_sorted (64B-aligned)
            b0 = bytearray()
            for part in (pk["init_st_bytes"], pk["orig_row_bytes"],
                         pk["grp_base_bytes"], pk["base_sorted_bytes"]):
                b0 += part
                while len(b0) % NC16_STREAM_ALIGN:
                    b0 += b"\x00"
            b1 = pk["stream_bytes"]
            b2 = pk["sm6_bytes"]
            s1_off = align_up(len(b0), NC16_STREAM_ALIGN)
            s2_off = align_up(s1_off + len(b1), NC16_STREAM_ALIGN)
            w.write(bytes(b0))
            w.pad_to(off + s1_off)
            w.write(b1)
            w.pad_to(off + s2_off)
            w.write(b2)
            td.stream0_bytes = len(b0)
            td.stream1_bytes = len(b1)
            td.stream1_off = s1_off
            td.stream2_bytes = len(b2)
            dense_packed_sum += s2_off + len(b2)
        else:
            td.dtype = NC16_DTYPE_BF16 if dt_str == "BF16" else (
                NC16_DTYPE_F32 if dt_str == "F32" else NC16_DTYPE_U8)
            td.codec = NC16_CODEC_RAW
            w.write(raw)
            td.stream0_bytes = raw_len
            dense_packed_sum += raw_len
        dense_descs.append(td)

    dense_data_bytes = align_up(w.tell() - dense_data_off, NC16_PAGE_ALIGN)
    w.pad_to(dense_data_off + dense_data_bytes)

    # expert TOC (reserve)
    expert_toc_off = align_up(w.tell(), NC16_PAGE_ALIGN)
    w.pad_to(expert_toc_off)
    w.write(b"\x00" * (n_expert_total * ctypes.sizeof(Nc16ExpertDesc)))

    # expert data
    expert_data_off = align_up(w.tell(), NC16_PAGE_ALIGN)
    w.pad_to(expert_data_off)
    expert_descs: List[Nc16ExpertDesc] = []
    moe_map = {ml: i for i, ml in enumerate(idx.moe_layers)}
    expert_raw_sum = 0
    expert_packed_sum = 0

    for ml in selected_moe_layers:
        tid, huf_tbl = layer_huf[ml]
        midx = moe_map[ml]
        for e in selected_experts:
            w1_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            expert_raw_sum += len(w1_raw) + len(w1s_raw) + len(w2_raw) + len(w2s_raw)

            pk = pack_expert_huf_pair(
                sfc, tans_lib, huf_tbl, w1_raw, w1s_raw, w2_raw, w2s_raw,
                w2_mode=w2_mode, ksplit=ksplit,
            )
            na = pk["n_alive"]
            slab_hdr_sz = ctypes.sizeof(Nc16ExpertSlabHdr)

            # --- build w1 extent ---
            w1_payload = bytearray()
            w1_payload += b"\x00" * slab_hdr_sz
            off_w1_orig = len(w1_payload)
            w1_payload += pk["w1_orig_col_bytes"]
            while len(w1_payload) % NC16_STREAM_ALIGN:
                w1_payload += b"\x00"
            off_w1_gb = len(w1_payload)
            w1_payload += pk["w1_grp_base_bytes"]
            while len(w1_payload) % NC16_STREAM_ALIGN:
                w1_payload += b"\x00"
            off_w1_stream = len(w1_payload)
            w1_payload += pk["w1_stream_bytes"]
            while len(w1_payload) % NC16_STREAM_ALIGN:
                w1_payload += b"\x00"
            off_w1_scales = len(w1_payload)
            w1_payload += pk["w1_scales_sorted_bytes"]
            w1_payload_bytes = len(w1_payload)
            w1_extent_bytes = align_up(w1_payload_bytes, NC16_PAGE_ALIGN)
            while len(w1_payload) < w1_extent_bytes:
                w1_payload += b"\x00"

            # slab header into w1 extent
            sh = Nc16ExpertSlabHdr()
            sh.magic = NC16_SLAB_MAGIC
            sh.layer_idx = ml
            sh.moe_idx = midx
            sh.expert_idx = e
            sh.n_alive = na
            sh.tbl_w1_nib = tid
            sh.tbl_w2_nib = tid
            sh.w1_base_e8m0 = pk["base_e8m0"]
            sh.w2_base_e8m0 = pk["w2_base_e8m0"]
            v6_flags = NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_SCALES_RAW
            if split_w1w2:
                v6_flags |= NC16_SLAB_FLAG_V6_SPLIT_W1W2
            if pk["w2_mode"] == "zskip":
                v6_flags |= NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z
            else:
                v6_flags |= NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM
            if w2_chunked:
                v6_flags |= NC16_SLAB_FLAG_V6_W2_CHUNKED
            sh.flags = v6_flags & 0xFFFF
            sh.w1_meta_off = off_w1_orig
            sh.w1_meta_len = len(pk["w1_orig_col_bytes"])
            sh.w1_stream_off = off_w1_stream
            sh.w1_stream_len = len(pk["w1_stream_bytes"])
            sh.w1_grp_base_off = off_w1_gb
            sh.w1_scales_off = off_w1_scales
            sh.w1_scales_len = len(pk["w1_scales_sorted_bytes"])
            sh.w1_orig_col_off = off_w1_orig
            sh.neg0_canon_count = pk["neg0"]
            sh.payload_bytes = w1_payload_bytes
            for wi in range(NC16_ALIVE_BITMAP_WORDS):
                sh.alive_bitmap[wi] = pk["alive_bitmap"][wi]
            w1_payload[0:slab_hdr_sz] = bytes(sh)

            # --- build w2 extent ---
            w2_payload = bytearray()
            w2_payload += pk["w2_meta_bytes"]
            while len(w2_payload) % NC16_STREAM_ALIGN:
                w2_payload += b"\x00"
            w2_payload += pk["w2_scales_bytes"]
            while len(w2_payload) % NC16_STREAM_ALIGN:
                w2_payload += b"\x00"
            w2_payload += pk["w2_stream_bytes"]
            w2_payload_bytes = len(w2_payload)
            w2_extent_bytes = align_up(w2_payload_bytes, NC16_PAGE_ALIGN)
            while len(w2_payload) < w2_extent_bytes:
                w2_payload += b"\x00"

            # --- write extents ---
            if split_w1w2:
                w1_off = align_up(w.tell(), NC16_PAGE_ALIGN)
                w.pad_to(w1_off)
                w.write(bytes(w1_payload))
                w2_off = align_up(w.tell(), NC16_PAGE_ALIGN)
                w.pad_to(w2_off)
                w.write(bytes(w2_payload))
                slab_file_off = w1_off
                slab_total_bytes = (w2_off + w2_extent_bytes) - w1_off
            else:
                slab_file_off = align_up(w.tell(), NC16_PAGE_ALIGN)
                w.pad_to(slab_file_off)
                w.write(bytes(w1_payload))
                w2_off = w.tell()
                w.write(bytes(w2_payload))
                slab_total_bytes = w.tell() - slab_file_off

            expert_packed_sum += slab_total_bytes

            ed = Nc16ExpertDesc()
            ed.file_offset = slab_file_off
            ed.slab_bytes = slab_total_bytes
            ed.payload_bytes = w1_payload_bytes + w2_payload_bytes
            ed.layer_idx = ml
            ed.moe_idx = midx
            ed.expert_idx = e
            ed.n_alive = na
            ed.tbl_w1_nib = tid
            ed.tbl_w2_nib = tid
            ed.w1_base_e8m0 = pk["base_e8m0"]
            ed.flags = v6_flags & 0xFFFF
            ed.w1_stream_bytes = len(pk["w1_stream_bytes"])
            ed.w2_stream_bytes = len(pk["w2_stream_bytes"])
            ed.neg0_canon_count = pk["neg0"]
            ed.crc32 = crc32c(sfc, bytes(w1_payload[:w1_payload_bytes]) + bytes(w2_payload[:w2_payload_bytes]))
            expert_descs.append(ed)

    expert_data_bytes = align_up(w.tell() - expert_data_off, NC16_PAGE_ALIGN)
    w.pad_to(expert_data_off + expert_data_bytes)

    # embed section
    embed_off = 0
    embed_bytes = 0
    embed_rows = 0
    embed_cols = 0
    embed_row_stride = 0
    if include_embed and embed_name in idx.tensors:
        _p, _ao, dt_str, shape, _o0, _o1 = idx.tensors[embed_name]
        embed_rows = int(shape[0])
        embed_cols = int(shape[1])
        if embed_max_rows is not None:
            embed_rows = min(embed_rows, int(embed_max_rows))
        embed_row_stride = embed_cols * 2
        embed_off = align_up(w.tell(), NC16_PAGE_ALIGN)
        w.pad_to(embed_off)
        raw_embed = idx.read_range(embed_name, 0, embed_rows * embed_cols * 2)
        w.write(raw_embed)
        embed_bytes = len(raw_embed)
        w.pad_to(align_up(w.tell(), NC16_PAGE_ALIGN))

    # vision section (raw)
    vision_toc_off = 0
    vision_data_off = 0
    vision_data_bytes = 0
    vision_descs: List[Nc16TensorDesc] = []
    if include_vision and selected_vision:
        vision_toc_off = align_up(w.tell(), NC16_PAGE_ALIGN)
        w.pad_to(vision_toc_off)
        w.write(b"\x00" * (len(selected_vision) * ctypes.sizeof(Nc16TensorDesc)))
        vision_data_off = align_up(w.tell(), NC16_PAGE_ALIGN)
        w.pad_to(vision_data_off)
        for name in selected_vision:
            raw, shape = _read_tensor(name)
            off = align_up(w.tell(), NC16_PAGE_ALIGN if len(raw) >= 4096 else NC16_STREAM_ALIGN)
            w.pad_to(off)
            td = Nc16TensorDesc()
            td.name = name.encode("utf-8")
            td.file_offset = off
            td.raw_bytes = len(raw)
            td.ndim = len(shape)
            for si in range(min(4, len(shape))):
                td.shape[si] = shape[si]
            td.crc32 = crc32c(sfc, raw)
            dt_str = idx.tensors[name][2]
            td.dtype = NC16_DTYPE_BF16 if dt_str == "BF16" else NC16_DTYPE_F32
            td.codec = NC16_CODEC_RAW
            w.write(raw)
            td.stream0_bytes = len(raw)
            vision_descs.append(td)
        vision_data_bytes = align_up(w.tell() - vision_data_off, NC16_PAGE_ALIGN)
        w.pad_to(vision_data_off + vision_data_bytes)

    # optional order table
    order_table_off = 0
    order_table_bytes = 0
    order_entries: List[int] = []
    if order_table == "zipf":
        order_table_off = align_up(w.tell(), NC16_PAGE_ALIGN)
        w.pad_to(order_table_off)
        for mi, ml in enumerate(selected_moe_layers):
            for e in selected_experts:
                order_entries.append((mi << 9) | e)
        order_blob = struct.pack(f"<{len(order_entries)}H", *order_entries)
        w.write(order_blob)
        order_table_bytes = len(order_blob)
        w.pad_to(align_up(w.tell(), NC16_PAGE_ALIGN))

    total_file_bytes = align_up(w.tell(), NC16_PAGE_ALIGN)
    w.pad_to(total_file_bytes)

    # ------------------------------------------------------------------
    # phase 3: patch TOCs + header
    # ------------------------------------------------------------------
    w.seek(dense_toc_off)
    for td in dense_descs:
        w.write(bytes(td))

    w.seek(expert_toc_off)
    for ed in expert_descs:
        w.write(bytes(ed))

    if vision_descs:
        w.seek(vision_toc_off)
        for td in vision_descs:
            w.write(bytes(td))

    # global header
    hdr = Nc16GlobalHeader()
    # ctypes c_char*N assignment truncates at null; use memmove for exact bytes
    ctypes.memmove(ctypes.addressof(hdr) + Nc16GlobalHeader.magic.offset,
                   b"NC16\x00\x00\x00\x01", 8)
    hdr.version = NC16_VERSION_V6
    hdr.header_bytes = 4096
    for i in range(32):
        hdr.model_sha256[i] = idx.index_sha256[i]
    hdr.n_layers = NC16_N_LAYERS
    hdr.n_moe_layers = len(idx.moe_layers)
    hdr.n_experts = NC16_N_EXPERTS
    hdr.expert_in_dim = NC16_EXPERT_IN_DIM
    hdr.expert_hidden_dim = NC16_EXPERT_HIDDEN_DIM
    hdr.table_log = 11
    hdr.n_ways = 4
    hdr.page_align = NC16_PAGE_ALIGN
    hdr.tans_tables_offset = hdr_tables_off
    hdr.tans_tables_bytes = tables_bytes
    hdr.tans_tables_count = table_id_counter
    hdr.flags = NC16_HDR_FLAG_V6_CRC32C
    if is_partial:
        hdr.flags |= NC16_HDR_FLAG_PARTIAL_PACK
    if split_w1w2:
        hdr.flags |= NC16_HDR_FLAG_V6_SPLIT_W1W2
    if w2_chunked:
        hdr.flags |= NC16_HDR_FLAG_V6_W2_CHUNKED
    if order_table:
        hdr.flags |= NC16_HDR_FLAG_V6_ORDER_TABLE
    hdr.dense_toc_offset = dense_toc_off
    hdr.dense_data_offset = dense_data_off
    hdr.dense_data_bytes = dense_data_bytes
    hdr.dense_toc_count = len(dense_descs)
    hdr.expert_toc_offset = expert_toc_off
    hdr.expert_data_offset = expert_data_off
    hdr.expert_data_bytes = expert_data_bytes
    hdr.expert_toc_count = len(expert_descs)
    hdr.embed_offset = embed_off
    hdr.embed_bytes = embed_bytes
    hdr.embed_rows = embed_rows
    hdr.embed_cols = embed_cols
    hdr.embed_row_stride = embed_row_stride
    hdr.vision_toc_offset = vision_toc_off
    hdr.vision_data_offset = vision_data_off
    hdr.vision_data_bytes = vision_data_bytes
    hdr.vision_toc_count = len(vision_descs)
    hdr.total_file_bytes = total_file_bytes
    hdr.header_crc32 = 0
    for i, ml in enumerate(idx.moe_layers[:NC16_N_MOE_LAYERS]):
        hdr.moe_layer_map[i] = ml

    ext = Nc16V6Extension()
    ext.penumbra_offset = 0
    ext.penumbra_bytes = 0
    ext.order_table_offset = order_table_off
    ext.order_table_bytes = order_table_bytes
    ext.order_table_count = len(order_entries)
    ext.v6_flags = hdr.flags & 0xFFFF0000
    ext.w2_chunk_bytes = NC16_V6_W2_CHUNK_ALIGN if w2_chunked else 0
    ext.w1_split_align = NC16_V6_W1_SPLIT_ALIGN if split_w1w2 else 0
    ext.header_crc32c = 0
    hdr_bytes = bytearray(bytes(hdr))
    hdr_bytes[NC16_V6_EXT_OFFSET:NC16_V6_EXT_OFFSET + ctypes.sizeof(ext)] = bytes(ext)
    hdr_crc = crc32c(sfc, bytes(hdr_bytes))
    ext.header_crc32c = hdr_crc
    hdr_bytes[NC16_V6_EXT_OFFSET:NC16_V6_EXT_OFFSET + ctypes.sizeof(ext)] = bytes(ext)

    w.seek(0)
    w.write(bytes(hdr_bytes))
    w.close()
    idx.close()

    elapsed = time.monotonic() - t_start
    stats.update({
        "elapsed_s": round(elapsed, 3),
        "total_file_bytes": total_file_bytes,
        "total_file_gib": round(total_file_bytes / GIB, 4),
        "dense_raw_bytes": dense_raw_sum,
        "dense_packed_bytes": dense_packed_sum,
        "dense_ratio": round(dense_packed_sum / max(1, dense_raw_sum), 4),
        "expert_raw_bytes": expert_raw_sum,
        "expert_packed_bytes": expert_packed_sum,
        "expert_ratio": round(expert_packed_sum / max(1, expert_raw_sum), 4),
        "n_dense_tensors": len(dense_descs),
        "n_expert_slabs": len(expert_descs),
        "n_tables": table_id_counter,
        "throughput_mbps": round((dense_raw_sum + expert_raw_sum) / MIB / max(elapsed, 1e-9), 1),
    })
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="nc16 v6 unified checkpoint packer")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--output", required=True)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--experts", default=None)
    ap.add_argument("--dense", default="all")
    ap.add_argument("--tensor-max-rows", default=None)
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--embed-max-rows", type=int, default=None)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--w2-mode", choices=["zskip", "rm"], default="zskip")
    ap.add_argument("--ksplit", type=int, default=4)
    ap.add_argument("--no-split-w1w2", action="store_true")
    ap.add_argument("--w2-chunked", action="store_true")
    ap.add_argument("--order-table", choices=["zipf"], default=None)
    ap.add_argument("--nice", type=int, default=10)
    args = ap.parse_args()

    if args.nice:
        os.nice(args.nice)

    def _parse_range(s: Optional[str]) -> Optional[List[int]]:
        if s is None:
            return None
        if ":" in s:
            a, b = s.split(":")
            return list(range(int(a), int(b)))
        return [int(x) for x in s.split(",")]

    layers = _parse_range(args.layers)
    experts = _parse_range(args.experts)
    dense_names = None
    if args.dense == "none":
        dense_names = []
    elif args.dense != "all":
        dense_names = args.dense.split(",")
    tmr = json.loads(args.tensor_max_rows) if args.tensor_max_rows else None

    stats = pack_nc16_v6(
        model_dir=args.model_dir,
        out_path=args.output,
        layers_subset=layers,
        experts_subset=experts,
        dense_names=dense_names,
        tensor_max_rows=tmr,
        include_embed=not args.no_embed,
        embed_max_rows=args.embed_max_rows,
        include_vision=not args.no_vision,
        w2_mode=args.w2_mode,
        ksplit=args.ksplit,
        split_w1w2=not args.no_split_w1w2,
        w2_chunked=args.w2_chunked,
        order_table=args.order_table,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
