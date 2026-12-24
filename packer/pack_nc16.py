#!/usr/bin/env python3
"""Offline 100% bit-exact .nc16 packer for NemoChonk-Nano-95B-A7B-MXFP4.

Converts safetensors shards into a 4K-aligned .nc16 binary archive:
  - Joint dead_w2+w1 exact-zero neuron strip (zero mask overhead in matmul)
  - Canonicalized -0.0 -> +0.0 MXFP4 nibbles + E8M0 scales via 8-way tANS (table_log=11)
  - Contiguous 4K-aligned whole-cold-w2 expert slabs (1 O_DIRECT read per miss)
  - Dense BF16 backbone (excl. tok_embeddings, vision_mm, mtp_layers.0) via unified
    8-way tANS on BF16 exponents + raw 8-bit sign|mantissa
  - Separate 4K-aligned tok_embeddings section (raw BF16, mmap / O_DIRECT row lookup)
  - Separate 4K-aligned vision_mm section (hot-loadable on image turns)

Runs CPU-only with bounded memory (well under 16 GiB RAM).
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

import numpy as np

# ---------------------------------------------------------------------------
# Format constants (must match packer/nc16_format.h exactly)
# ---------------------------------------------------------------------------

NC16_MAGIC = b"NC16\x00\x00\x00\x01"
NC16_VERSION = 1
NC16_PAGE_ALIGN = 4096
NC16_STREAM_ALIGN = 64
NC16_TABLE_LOG = 11
NC16_TABLE_SIZE = 1 << NC16_TABLE_LOG  # 2048
NC16_N_WAYS = 8
NC16_MAX_ALPHA = 256
NC16_MAX_TABLES = 128

NC16_N_LAYERS = 72
NC16_N_MOE_LAYERS = 28
NC16_N_EXPERTS = 512
NC16_EXPERT_IN_DIM = 768
NC16_EXPERT_HIDDEN_DIM = 4096
NC16_W1_SCALES_PER_ROW = 24
NC16_W2_SCALES_PER_ROW = 128
NC16_ALIVE_BITMAP_WORDS = 64

NC16_TANS_FLAG_NIBBLE16 = 1
NC16_TANS_FLAG_BYTE256 = 2

NC16_DTYPE_BF16 = 1
NC16_DTYPE_F32 = 2
NC16_DTYPE_U8 = 3

NC16_CODEC_RAW = 0
NC16_CODEC_BF16_TANS_EXP = 1
NC16_CODEC_TANS_BYTE = 2

NC16_HDR_FLAG_PARTIAL_PACK = 1
NC16_HDR_FLAG_EMBED_PAD8K = 2

NC16_SLAB_MAGIC = 0x3153434E  # "NCS1"

DEFAULT_MODEL_DIR = (
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/"
    "NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)

# ---------------------------------------------------------------------------
# ctypes binding to libtans_codec.so
# ---------------------------------------------------------------------------


class TansEncSym(ctypes.Structure):
    _fields_ = [
        ("thresh", ctypes.c_uint32),
        ("cum", ctypes.c_uint16),
        ("freq", ctypes.c_uint16),
        ("k", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
    ]


class TansTable(ctypes.Structure):
    _fields_ = [
        ("table_log", ctypes.c_uint16),
        ("table_size", ctypes.c_uint16),
        ("alpha_size", ctypes.c_uint16),
        ("is_nibble16", ctypes.c_uint16),
        ("norm_freq", ctypes.c_int16 * NC16_MAX_ALPHA),
        ("dtable16", ctypes.c_uint16 * NC16_TABLE_SIZE),
        ("dtable32", ctypes.c_uint32 * NC16_TABLE_SIZE),
        ("esym", TansEncSym * NC16_MAX_ALPHA),
        ("enc_state", ctypes.c_uint16 * NC16_TABLE_SIZE),
    ]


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
        ("tbl_w1_scl", ctypes.c_uint16),
        ("tbl_w2_nib", ctypes.c_uint16),
        ("tbl_w2_scl", ctypes.c_uint16),
        ("w1_nib_stream_bytes", ctypes.c_uint32),
        ("w1_scl_stream_bytes", ctypes.c_uint32),
        ("w2_nib_stream_bytes", ctypes.c_uint32),
        ("w2_scl_stream_bytes", ctypes.c_uint32),
        ("neg0_canon_count", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class Nc16ExpertSlabHdr(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("moe_idx", ctypes.c_uint16),
        ("expert_idx", ctypes.c_uint16),
        ("n_alive", ctypes.c_uint16),
        ("tbl_w1_nib", ctypes.c_uint16),
        ("tbl_w1_scl", ctypes.c_uint16),
        ("tbl_w2_nib", ctypes.c_uint16),
        ("tbl_w2_scl", ctypes.c_uint16),
        ("w1_nib_off", ctypes.c_uint32),
        ("w1_nib_len", ctypes.c_uint32),
        ("w1_scl_off", ctypes.c_uint32),
        ("w1_scl_len", ctypes.c_uint32),
        ("w2_nib_off", ctypes.c_uint32),
        ("w2_nib_len", ctypes.c_uint32),
        ("w2_scl_off", ctypes.c_uint32),
        ("w2_scl_len", ctypes.c_uint32),
        ("neg0_canon_count", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 1),
        ("alive_bitmap", ctypes.c_uint64 * NC16_ALIVE_BITMAP_WORDS),
        ("pad", ctypes.c_uint8 * 64),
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
        ("reserved1", ctypes.c_uint32),
    ]


assert ctypes.sizeof(Nc16GlobalHeader) == 4096
assert ctypes.sizeof(Nc16ExpertDesc) == 64
assert ctypes.sizeof(Nc16ExpertSlabHdr) == 640
assert ctypes.sizeof(Nc16TensorDesc) == 128


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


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

    lib.tans_compress_bound.argtypes = [ctypes.c_size_t, ctypes.c_uint32]
    lib.tans_compress_bound.restype = ctypes.c_size_t

    lib.tans_encode_8way.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tans_encode_8way.restype = ctypes.c_size_t

    lib.tans_decode_8way.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tans_decode_8way.restype = ctypes.c_size_t

    lib.tans_decode_8way_nibble16.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tans_decode_8way_nibble16.restype = ctypes.c_size_t

    lib.tans_decode_8way_nibble_packed.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tans_decode_8way_nibble_packed.restype = ctypes.c_size_t

    lib.nc16_bf16_split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.nc16_bf16_join.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.nc16_strip_and_canon_expert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nc16_strip_and_canon_expert.restype = ctypes.c_uint32

    lib.nc16_decode_bf16_fused.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.nc16_decode_bf16_fused.restype = ctypes.c_size_t

    lib.nc16_decode_bf16_tensor.argtypes = [
        ctypes.POINTER(TansTable),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nc16_decode_bf16_tensor.restype = ctypes.c_size_t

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

    def close(self) -> None:
        for f in self._handles.values():
            f.close()
        self._handles.clear()

    def _get_file(self, path: Path):
        f = self._handles.get(path)
        if f is None:
            f = open(path, "rb")
            self._handles[path] = f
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
        dense, vision = [], []
        for k in sorted(self.tensors.keys()):
            if k.startswith("mtp_"):
                continue
            elif k == "tok_embeddings.weight":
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
    lib: ctypes.CDLL, counts: np.ndarray, alpha_size: int
) -> TansTable:
    c_counts = (ctypes.c_uint64 * alpha_size)()
    for i in range(alpha_size):
        c_counts[i] = int(counts[i])
    norm = (ctypes.c_int16 * NC16_MAX_ALPHA)()
    rc = lib.tans_normalize_counts(c_counts, alpha_size, NC16_TABLE_LOG, norm)
    if rc != 0:
        raise RuntimeError(f"tans_normalize_counts failed: rc={rc}")
    tbl = TansTable()
    rc = lib.tans_build_table(ctypes.byref(tbl), norm, alpha_size, NC16_TABLE_LOG)
    if rc != 0:
        raise RuntimeError(f"tans_build_table failed: rc={rc}")
    return tbl


def encode_u8_stream(
    lib: ctypes.CDLL, tbl: TansTable, arr: np.ndarray
) -> bytes:
    assert arr.dtype == np.uint8 and arr.flags.c_contiguous
    n = int(arr.size)
    bound = int(lib.tans_compress_bound(n, NC16_TABLE_LOG))
    out = np.empty(bound, dtype=np.uint8)
    enc_len = int(
        lib.tans_encode_8way(
            ctypes.byref(tbl), arr.ctypes.data, n, out.ctypes.data, bound
        )
    )
    if enc_len == 0:
        raise RuntimeError(f"tans_encode_8way failed (n={n})")
    return out[:enc_len].tobytes()


def serialize_table(lib: ctypes.CDLL, table_id: int, tbl: TansTable) -> bytes:
    hdr = Nc16TansTableHdr()
    hdr.table_id = table_id
    hdr.table_log = tbl.table_log
    hdr.alphabet_size = tbl.alpha_size
    hdr.n_ways = NC16_N_WAYS
    ctypes.memmove(hdr.norm_freq, tbl.norm_freq, ctypes.sizeof(hdr.norm_freq))

    if tbl.is_nibble16:
        hdr.flags = NC16_TANS_FLAG_NIBBLE16
        lut_bytes = bytes(tbl.dtable16)  # exact 4096 B
    else:
        hdr.flags = NC16_TANS_FLAG_BYTE256
        lut_bytes = bytes(tbl.dtable32)  # exact 8192 B
    hdr.dtable_bytes = len(lut_bytes)
    hdr.crc32 = crc32_bytes(lib, bytes(hdr.norm_freq) + lut_bytes)
    raw = bytes(hdr) + lut_bytes
    pad_len = align_up(len(raw), NC16_STREAM_ALIGN) - len(raw)
    return raw + (b"\x00" * pad_len)


def strip_expert_c(
    lib: ctypes.CDLL, w1: bytes, w1s: bytes, w2: bytes
) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, int]:
    w1_a = np.frombuffer(w1, dtype=np.uint8)
    w1s_a = np.frombuffer(w1s, dtype=np.uint8)
    w2_a = np.frombuffer(w2, dtype=np.uint8)

    bitmap = (ctypes.c_uint64 * NC16_ALIVE_BITMAP_WORDS)()
    n_alive = ctypes.c_uint16(0)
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
        w1_nib[: na * NC16_EXPERT_IN_DIM],
        w1s_out[: na * NC16_W1_SCALES_PER_ROW],
        w2_nib[: NC16_EXPERT_IN_DIM * na],
        neg0,
    )


def pack_nc16(
    model_dir: str,
    out_path: str,
    layers_subset: Optional[Sequence[int]] = None,
    experts_subset: Optional[Sequence[int]] = None,
    dense_names: Optional[Sequence[str]] = None,
    include_embed: bool = True,
    include_vision: bool = True,
    embed_pad8k: bool = False,
    lib_path: Optional[Path] = None,
) -> dict:
    t_start = time.monotonic()
    lib = load_codec(lib_path)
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

    is_partial = (
        len(selected_moe_layers) != NC16_N_MOE_LAYERS
        or len(selected_experts) != NC16_N_EXPERTS
        or len(selected_dense) != len(all_dense)
        or not include_embed
        or not include_vision
    )

    tables: List[TansTable] = []

    def add_table(tbl: TansTable) -> int:
        tid = len(tables)
        if tid >= NC16_MAX_TABLES:
            raise RuntimeError("exceeded NC16_MAX_TABLES")
        tables.append(tbl)
        return tid

    # ------------------------------------------------------------------
    # Phase 1: Build tANS tables (exact histograms over selected tensors)
    # ------------------------------------------------------------------
    # Dense BF16 exponent table
    dense_tbl_id = 0
    if any(idx.tensors[k][2] == "BF16" for k in selected_dense):
        exp_hist = np.zeros(256, dtype=np.uint64)
        for k in selected_dense:
            if idx.tensors[k][2] != "BF16":
                continue
            raw = idx.read_bytes(k)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            exp = (u16 >> 7) & 0xFF
            exp_hist += np.bincount(exp, minlength=256).astype(np.uint64)
        dense_tbl_id = add_table(build_table_from_counts(lib, exp_hist, 256))

    # Vision BF16 exponent table
    vision_tbl_id = 0
    if any(idx.tensors[k][2] == "BF16" for k in selected_vision):
        v_hist = np.zeros(256, dtype=np.uint64)
        for k in selected_vision:
            if idx.tensors[k][2] != "BF16":
                continue
            raw = idx.read_bytes(k)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            exp = (u16 >> 7) & 0xFF
            v_hist += np.bincount(exp, minlength=256).astype(np.uint64)
        vision_tbl_id = add_table(build_table_from_counts(lib, v_hist, 256))

    # Per-layer expert tables (4 tables/layer <= 112 total).
    # Scan exact scale histograms over ALL selected experts (small: 98 KB/expert)
    # so no rare E8M0 scale outlier can ever miss; sample up to 32 experts for
    # nibbles (all 15 non-(-0.0) nibbles are pre-seeded >= 1 so misses are impossible).
    layer_tbl_ids: Dict[int, Tuple[int, int, int, int]] = {}
    for ml in selected_moe_layers:
        h_w1n = np.zeros(16, dtype=np.uint64)
        h_w2n = np.zeros(16, dtype=np.uint64)
        h_w1s = np.zeros(256, dtype=np.uint64)
        h_w2s = np.zeros(256, dtype=np.uint64)
        for s in range(16):
            if s != 8:
                h_w1n[s] = 1
                h_w2n[s] = 1
        nib_sample = set(selected_experts)
        if len(selected_experts) > 32:
            step = max(1, len(selected_experts) // 32)
            nib_sample = set(selected_experts[::step][:32])
        for e in selected_experts:
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            h_w1s += np.bincount(np.frombuffer(w1s, dtype=np.uint8), minlength=256).astype(np.uint64)
            h_w2s += np.bincount(np.frombuffer(w2s, dtype=np.uint8), minlength=256).astype(np.uint64)
            if e in nib_sample:
                w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
                w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
                _bm, _na, w1n, _w1sa, w2n, _neg0 = strip_expert_c(lib, w1, w1s, w2)
                h_w1n += np.bincount(w1n, minlength=16).astype(np.uint64)
                h_w2n += np.bincount(w2n, minlength=16).astype(np.uint64)
        t_w1n = add_table(build_table_from_counts(lib, h_w1n, 16))
        t_w1s = add_table(build_table_from_counts(lib, h_w1s, 256))
        t_w2n = add_table(build_table_from_counts(lib, h_w2n, 16))
        t_w2s = add_table(build_table_from_counts(lib, h_w2s, 256))
        layer_tbl_ids[ml] = (t_w1n, t_w1s, t_w2n, t_w2s)

    # ------------------------------------------------------------------
    # Phase 2: Lay out sections and stream compressed payloads to disk
    # ------------------------------------------------------------------
    n_expert_total = len(selected_moe_layers) * len(selected_experts)
    tans_blob = b"".join(serialize_table(lib, i, t) for i, t in enumerate(tables))

    hdr = Nc16GlobalHeader()
    ctypes.memmove(hdr.magic, NC16_MAGIC, 8)
    hdr.version = NC16_VERSION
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
        "expert_raw_bytes": 0,
        "expert_slab_bytes": 0,
        "expert_payload_bytes": 0,
        "expert_count": n_expert_total,
        "expert_dead_cols": 0,
        "expert_total_cols": 0,
        "expert_neg0_canon": 0,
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

    def pack_tensor_list(f, names: Sequence[str], bf16_tid: int, descs_out: List[Nc16TensorDesc]) -> Tuple[int, int]:
        raw_sum = 0
        packed_sum = 0
        for name in names:
            _p, _ao, dt_str, shape, o0, o1 = idx.tensors[name]
            raw = idx.read_bytes(name)
            raw_len = len(raw)
            raw_sum += raw_len
            if len(name.encode("utf-8")) >= 64:
                raise ValueError(f"tensor name too long (>63): {name}")

            align = NC16_PAGE_ALIGN if raw_len >= (1 << 20) else NC16_STREAM_ALIGN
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

            if dt_str == "BF16":
                td.dtype = NC16_DTYPE_BF16
                td.codec = NC16_CODEC_BF16_TANS_EXP
                td.table_id = bf16_tid
                n_elems = raw_len // 2
                u16 = np.frombuffer(raw, dtype=np.uint16)
                exp = np.empty(n_elems, dtype=np.uint8)
                sm = np.empty(n_elems, dtype=np.uint8)
                lib.nc16_bf16_split(u16.ctypes.data, exp.ctypes.data, sm.ctypes.data, n_elems)
                s0 = encode_u8_stream(lib, tables[bf16_tid], exp)
                s1 = sm.tobytes()
                s1_off = align_up(len(s0), NC16_STREAM_ALIGN)
                f.write(s0)
                if s1_off > len(s0):
                    f.write(b"\x00" * (s1_off - len(s0)))
                f.write(s1)
                td.stream0_bytes = len(s0)
                td.stream1_bytes = len(s1)
                td.stream1_off = s1_off
                packed_sum += s1_off + len(s1)
            elif dt_str == "F32":
                td.dtype = NC16_DTYPE_F32
                td.codec = NC16_CODEC_RAW
                f.write(raw)
                td.stream0_bytes = raw_len
                td.stream1_bytes = 0
                td.stream1_off = 0
                packed_sum += raw_len
            else:
                td.dtype = NC16_DTYPE_U8
                td.codec = NC16_CODEC_RAW
                f.write(raw)
                td.stream0_bytes = raw_len
                td.stream1_bytes = 0
                td.stream1_off = 0
                packed_sum += raw_len

            descs_out.append(td)
        return raw_sum, packed_sum

    with open(out_path, "wb") as f:
        # Reserve 4096-byte global header
        f.write(b"\x00" * 4096)

        # Shared tANS tables (4K-aligned)
        hdr.tans_tables_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.tans_tables_offset)
        f.write(tans_blob)
        hdr.tans_tables_bytes = len(tans_blob)
        hdr.tans_tables_count = len(tables)

        # Dense TOC placeholder + dense data (4K-aligned)
        hdr.dense_toc_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.dense_toc_offset)
        hdr.dense_toc_count = len(selected_dense)
        f.write(b"\x00" * (hdr.dense_toc_count * ctypes.sizeof(Nc16TensorDesc)))

        hdr.dense_data_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.dense_data_offset)
        d_raw, d_packed = pack_tensor_list(f, selected_dense, dense_tbl_id, dense_descs)
        hdr.dense_data_bytes = align_up(f.tell() - hdr.dense_data_offset, NC16_PAGE_ALIGN)
        pad_to(f, hdr.dense_data_offset + hdr.dense_data_bytes)
        stats["dense_raw_bytes"] = d_raw
        stats["dense_packed_bytes"] = d_packed

        # Expert TOC placeholder + 4K-aligned contiguous expert slabs
        hdr.expert_toc_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.expert_toc_offset)
        hdr.expert_toc_count = n_expert_total
        f.write(b"\x00" * (hdr.expert_toc_count * ctypes.sizeof(Nc16ExpertDesc)))

        hdr.expert_data_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.expert_data_offset)
        moe_map = {ml: i for i, ml in enumerate(idx.moe_layers)}

        for ml in selected_moe_layers:
            t_w1n, t_w1s, t_w2n, t_w2s = layer_tbl_ids[ml]
            midx = moe_map[ml]
            for e in selected_experts:
                w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
                w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
                w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
                w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
                raw_e = len(w1) + len(w1s) + len(w2) + len(w2s)

                bm_arr, na, w1n, w1sa, w2n, neg0 = strip_expert_c(lib, w1, w1s, w2)
                w2sa = np.frombuffer(w2s, dtype=np.uint8)

                s_w1n = encode_u8_stream(lib, tables[t_w1n], w1n)
                s_w1s = encode_u8_stream(lib, tables[t_w1s], w1sa)
                s_w2n = encode_u8_stream(lib, tables[t_w2n], w2n)
                s_w2s = encode_u8_stream(lib, tables[t_w2s], w2sa)

                slab_hdr_sz = ctypes.sizeof(Nc16ExpertSlabHdr)  # 640 B (64B-aligned)
                off_w1n = slab_hdr_sz
                off_w1s = align_up(off_w1n + len(s_w1n), NC16_STREAM_ALIGN)
                off_w2n = align_up(off_w1s + len(s_w1s), NC16_STREAM_ALIGN)
                off_w2s = align_up(off_w2n + len(s_w2n), NC16_STREAM_ALIGN)
                payload_len = off_w2s + len(s_w2s)
                slab_bytes = align_up(payload_len, NC16_PAGE_ALIGN)

                sh = Nc16ExpertSlabHdr()
                sh.magic = NC16_SLAB_MAGIC
                sh.layer_idx = ml
                sh.moe_idx = midx
                sh.expert_idx = e
                sh.n_alive = na
                sh.tbl_w1_nib = t_w1n
                sh.tbl_w1_scl = t_w1s
                sh.tbl_w2_nib = t_w2n
                sh.tbl_w2_scl = t_w2s
                sh.w1_nib_off = off_w1n
                sh.w1_nib_len = len(s_w1n)
                sh.w1_scl_off = off_w1s
                sh.w1_scl_len = len(s_w1s)
                sh.w2_nib_off = off_w2n
                sh.w2_nib_len = len(s_w2n)
                sh.w2_scl_off = off_w2s
                sh.w2_scl_len = len(s_w2s)
                sh.neg0_canon_count = neg0
                sh.payload_bytes = payload_len
                for wi in range(NC16_ALIVE_BITMAP_WORDS):
                    sh.alive_bitmap[wi] = int(bm_arr[wi])

                payload = bytearray(payload_len)
                payload[0:slab_hdr_sz] = bytes(sh)
                payload[off_w1n : off_w1n + len(s_w1n)] = s_w1n
                payload[off_w1s : off_w1s + len(s_w1s)] = s_w1s
                payload[off_w2n : off_w2n + len(s_w2n)] = s_w2n
                payload[off_w2s : off_w2s + len(s_w2s)] = s_w2s
                payload_bytes_obj = bytes(payload)

                file_off = align_up(f.tell(), NC16_PAGE_ALIGN)
                pad_to(f, file_off)
                f.write(payload_bytes_obj)
                if slab_bytes > payload_len:
                    f.write(b"\x00" * (slab_bytes - payload_len))

                ed = Nc16ExpertDesc()
                ed.file_offset = file_off
                ed.slab_bytes = slab_bytes
                ed.payload_bytes = payload_len
                ed.layer_idx = ml
                ed.moe_idx = midx
                ed.expert_idx = e
                ed.n_alive = na
                ed.tbl_w1_nib = t_w1n
                ed.tbl_w1_scl = t_w1s
                ed.tbl_w2_nib = t_w2n
                ed.tbl_w2_scl = t_w2s
                ed.w1_nib_stream_bytes = len(s_w1n)
                ed.w1_scl_stream_bytes = len(s_w1s)
                ed.w2_nib_stream_bytes = len(s_w2n)
                ed.w2_scl_stream_bytes = len(s_w2s)
                ed.neg0_canon_count = neg0
                ed.crc32 = crc32_bytes(lib, payload_bytes_obj)
                expert_descs.append(ed)

                stats["expert_raw_bytes"] += raw_e
                stats["expert_slab_bytes"] += slab_bytes
                stats["expert_payload_bytes"] += payload_len
                stats["expert_dead_cols"] += NC16_EXPERT_HIDDEN_DIM - na
                stats["expert_total_cols"] += NC16_EXPERT_HIDDEN_DIM
                stats["expert_neg0_canon"] += neg0

        hdr.expert_data_bytes = f.tell() - hdr.expert_data_offset

        # Zero-RAM tok_embeddings section (4K-aligned)
        hdr.embed_offset = align_up(f.tell(), NC16_PAGE_ALIGN)
        pad_to(f, hdr.embed_offset)
        if include_embed:
            _p, _ao, _dt, emb_sh, o0, o1 = idx.tensors[embed_name]
            rows, cols = emb_sh[0], emb_sh[1]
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
            v_raw, v_packed = pack_tensor_list(f, selected_vision, vision_tbl_id, vision_descs)
            hdr.vision_data_bytes = align_up(f.tell() - hdr.vision_data_offset, NC16_PAGE_ALIGN)
            pad_to(f, hdr.vision_data_offset + hdr.vision_data_bytes)
            stats["vision_raw_bytes"] = v_raw
            stats["vision_packed_bytes"] = v_packed
        else:
            hdr.vision_data_bytes = 0

        hdr.total_file_bytes = f.tell()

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
    ap = argparse.ArgumentParser(description="Bit-exact NemoChonk-Nano .nc16 packer")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--output", required=True)
    ap.add_argument("--layers", default=None, help="comma/range list of physical MoE layers")
    ap.add_argument("--experts", default=None, help="comma/range list of expert indices (e.g. 0:16)")
    ap.add_argument("--dense", default="all", help="all | none | comma-separated tensor names")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--embed-pad8k", action="store_true")
    args = ap.parse_args()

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
        include_vision=not args.no_vision,
        embed_pad8k=args.embed_pad8k,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
