#!/usr/bin/env python3
"""NC16-DWZ column-wise ReLU^2 zero-skip codec verification on real tensors.

Verifies, on real NemoChonk-Nano-95B-A7B-MXFP4 BF16 w2 matrices
(4 dense MLP w2 [3072,12288] + 28 shared-expert w2 [3072,4096]):

  1. Bit-exact weight recovery: dwz_encode -> dwz_decode, memcmp == 0.
  2. Production-format cross-check: the live k1zskip-16 repacker
     (runtime/k1_repack.cc) round-trips bit-exactly too, and its per-column
     read sizes are measured for the live-vs-DWZ wire audit.
  3. GEMV bit-exactness: full ascending fma sum vs active-columns-only
     ascending fma sum are memcmp-identical (dwz_gemv_parity == 0), with
     real measured activation masks (results/dense_w2_zskip_activation_masks.npz,
     512 real decode_cot_code tokens) and adversarial edge cases.
  4. Exact wire audit per tensor: raw BF16 vs v5 row-major vs SHK2_4W
     row-major vs live k1zskip-16 vs NC16-DWZ-48 total wire bytes, column
     directory overhead (< 0.5% target), and exact per-token DRAM read bytes
     at the measured real activation sparsity.

CPU-only. No GPU/NPU device is opened. Peak RSS stays well under 2 GiB
(one tensor in flight at a time).

Usage:
  python3 tests/test_dense_w2_zskip.py [--quick] [--tensor SUB ...]
"""

import argparse
import ctypes
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PACKER = os.path.join(ROOT, "packer")
MODEL_DIR = ("/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/"
             "NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL")
MASKS_NPZ = os.path.join(ROOT, "results", "dense_w2_zskip_activation_masks.npz")
STATS_JSON = os.path.join(ROOT, "results", "dense_w2_zskip_activation_stats.json")
OUT_JSON = os.path.join(ROOT, "results", "dense_w2_zskip_wire_audit.json")

DENSE_SUBS = [1, 3, 69, 71]
SHARED_SUBS = [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39,
               41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66]

SHIFT_COL = 2  # NC16_BFK2_SHIFT_COL / SFC_SHIFT_COL


# ---------------------------------------------------------------------------
# ctypes bindings
# ---------------------------------------------------------------------------

class EncSym(ctypes.Structure):
    _fields_ = [("cum", ctypes.c_uint16), ("freq", ctypes.c_uint16),
                ("nb_base", ctypes.c_uint8), ("pad", ctypes.c_uint8 * 3)]


class Bfk2Table(ctypes.Structure):
    _fields_ = [("alpha_size", ctypes.c_uint16), ("pad0", ctypes.c_uint16),
                ("norm_freq", ctypes.c_int16 * 64),
                ("lut", ctypes.c_uint32 * 1024),
                ("sym_at", ctypes.c_uint8 * 1024),
                ("esym", EncSym * 64),
                ("enc_state", ctypes.c_uint16 * 1024)]


class Shk2Table(ctypes.Structure):
    _fields_ = [("freq", ctypes.c_uint16 * 64), ("cum", ctypes.c_uint16 * 64),
                ("sym_slots", ctypes.c_uint16 * 2048),
                ("lut", ctypes.c_uint32 * 2048)]


class DwzInfo(ctypes.Structure):
    _fields_ = [("n_rows", ctypes.c_uint32), ("k_in", ctypes.c_uint32),
                ("chain_steps", ctypes.c_uint32), ("n_tiles", ctypes.c_uint32),
                ("stream_words", ctypes.c_uint64), ("sm6_words", ctypes.c_uint64),
                ("dir_bytes", ctypes.c_uint64), ("payload_bytes", ctypes.c_uint64),
                ("total_bytes", ctypes.c_uint64), ("sum_lane_words", ctypes.c_uint64), ("tile_words", ctypes.c_uint64)]


def _u16p(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _u32p(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def _u8p(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _f32p(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class Codec:
    def __init__(self):
        self.lib = ctypes.CDLL(os.path.join(PACKER, "libdense_w2_zskip.so"))
        self.repack = ctypes.CDLL(os.path.join(PACKER, "libk1repack.so"))
        self.sfc = ctypes.CDLL(os.path.join(PACKER, "libshannon_fast_codec.so"))
        L = self.lib
        L.tans_bf16_v5_count_syms.restype = None
        L.tans_bf16_v5_count_syms.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64)]
        L.tans_bf16_v5_build_table.restype = ctypes.c_int
        L.tans_bf16_v5_build_table.argtypes = [
            ctypes.POINTER(Bfk2Table), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32]
        L.tans_bf16_v5_stream_bound.restype = ctypes.c_size_t
        L.tans_bf16_v5_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        L.tans_bf16_v5_sm6_u32_count.restype = ctypes.c_size_t
        L.tans_bf16_v5_sm6_u32_count.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        L.tans_pack_bf16_v5.restype = ctypes.c_int
        L.tans_pack_bf16_v5.argtypes = [
            ctypes.POINTER(Bfk2Table), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8)]
        L.dwz_compute_base_col.restype = None
        L.dwz_compute_base_col.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8)]
        L.dwz_stream_bound.restype = ctypes.c_size_t
        L.dwz_stream_bound.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        L.dwz_encode.restype = ctypes.c_int
        L.dwz_encode.argtypes = [
            ctypes.POINTER(Bfk2Table), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(DwzInfo)]
        L.dwz_decode.restype = ctypes.c_int
        L.dwz_decode.argtypes = [
            ctypes.POINTER(Bfk2Table), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint16)]
        L.dwz_gemv_parity.restype = ctypes.c_int
        L.dwz_gemv_parity.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float)]
        R = self.repack
        R.nc16_k1_zskip_stream_bound.restype = ctypes.c_size_t
        R.nc16_k1_zskip_stream_bound.argtypes = [ctypes.c_uint32]
        R.nc16_k1_repack_shift_col_zskip.restype = ctypes.c_int
        R.nc16_k1_repack_shift_col_zskip.argtypes = [
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_uint32)]
        R.nc16_k1_decode_shift_col_zskip.restype = ctypes.c_int
        R.nc16_k1_decode_shift_col_zskip.argtypes = [
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16)]
        S = self.sfc
        S.sfc_bf16_shk2_count.restype = None
        S.sfc_bf16_shk2_count.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64)]
        S.sfc_bf16_shk2_build.restype = ctypes.c_int
        S.sfc_bf16_shk2_build.argtypes = [
            ctypes.POINTER(Shk2Table), ctypes.POINTER(ctypes.c_uint64)]
        S.sfc_bf16_shk2_stream_bound.restype = ctypes.c_size_t
        S.sfc_bf16_shk2_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        S.sfc_bf16_shk2_pack.restype = ctypes.c_int
        S.sfc_bf16_shk2_pack.argtypes = [
            ctypes.POINTER(Shk2Table), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8)]


# ---------------------------------------------------------------------------
# safetensors reader (pure python, header + pread)
# ---------------------------------------------------------------------------

class Safetensors:
    def __init__(self, model_dir):
        self.dir = model_dir
        with open(os.path.join(model_dir, "consolidated.safetensors.index.json")) as f:
            idx = json.load(f)
        self.weight_map = idx["weight_map"]
        self._hdr = {}
        self._off = {}

    def _header(self, shard):
        if shard not in self._hdr:
            with open(os.path.join(self.dir, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._hdr[shard] = json.loads(f.read(n))
                self._off[shard] = 8 + n
        return self._hdr[shard]

    def read_bf16(self, name):
        shard = self.weight_map[name]
        hdr = self._header(shard)
        e = hdr[name]
        assert e["dtype"] == "BF16", (name, e["dtype"])
        shape = e["shape"]
        o0, o1 = e["data_offsets"]
        n_bytes = o1 - o0
        out = np.empty(n_bytes // 2, dtype=np.uint16)
        with open(os.path.join(self.dir, shard), "rb") as f:
            f.seek(self._off[shard] + o0)
            got = f.readinto(memoryview(out).cast("B"))
        assert got == n_bytes, (name, got, n_bytes)
        return out.reshape(shape)


# ---------------------------------------------------------------------------
# tensor jobs
# ---------------------------------------------------------------------------

def tensor_name(sub, kind):
    if kind == "dense":
        return f"layers.{sub}.ffn.ffn.w2.weight"
    return f"layers.{sub}.shared_experts.w2.weight"


def build_table(codec, w, n, k, base_col):
    counts = (ctypes.c_uint64 * 64)()
    codec.lib.tans_bf16_v5_count_syms(_u16p(w), n, k, SHIFT_COL, _u8p(base_col), counts)
    tbl = Bfk2Table()
    rc = codec.lib.tans_bf16_v5_build_table(ctypes.byref(tbl), counts, 2)
    assert rc == 0, f"v5 table build rc={rc}"
    return tbl, counts


def encode_dwz(codec, tbl, w, n, k, base_col):
    cap = codec.lib.dwz_stream_bound(n, k)
    col_off = np.zeros(k, dtype=np.uint32)
    col_ml = np.zeros(k, dtype=np.uint16)
    stream = np.zeros(cap, dtype=np.uint32)
    n_tiles = (n // 64) // 16
    sm6 = np.zeros(k * n_tiles * 192, dtype=np.uint32)
    words = ctypes.c_size_t(0)
    info = DwzInfo()
    rc = codec.lib.dwz_encode(ctypes.byref(tbl), _u16p(w), n, k, _u8p(base_col),
                              _u32p(col_off), col_ml.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                              _u32p(stream), cap, ctypes.byref(words), _u32p(sm6),
                              ctypes.byref(info))
    assert rc == 0, f"dwz_encode rc={rc}"
    return col_off, col_ml, stream[:words.value], sm6, info


def decode_dwz(codec, tbl, n, k, base_col, col_off, col_ml, stream, sm6):
    dst = np.zeros(n * k, dtype=np.uint16)
    rc = codec.lib.dwz_decode(ctypes.byref(tbl), n, k, _u8p(base_col), _u32p(col_off),
                               col_ml.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                               _u32p(stream), len(stream), _u32p(sm6), _u16p(dst))
    assert rc == 0, f"dwz_decode rc={rc}"
    return dst.reshape(n, k)


def pack_v5(codec, tbl, w, n, k, base_col):
    """Production v5 row-major pack (the current .nc16 'before' format)."""
    cap = codec.lib.tans_bf16_v5_stream_bound(n, k)
    row_meta2 = np.zeros(n * 2, dtype=np.uint32)
    grp_base = np.zeros((n + 63) // 64, dtype=np.uint32)
    stream = np.zeros(cap, dtype=np.uint32)
    sm6 = np.zeros(codec.lib.tans_bf16_v5_sm6_u32_count(n, k), dtype=np.uint32)
    base_sorted = np.zeros(k, dtype=np.uint8)
    words = ctypes.c_size_t(0)
    rc = codec.lib.tans_pack_bf16_v5(ctypes.byref(tbl), _u16p(w), n, k, SHIFT_COL,
                                     _u8p(base_col), 1, _u32p(row_meta2), _u32p(grp_base),
                                     _u32p(stream), cap, ctypes.byref(words), _u32p(sm6),
                                     _u8p(base_sorted))
    assert rc == 0, f"tans_pack_bf16_v5 rc={rc}"
    # wire bytes: row_meta2 8B/row + grp_base 4B/grp + base_col K + stream + sm6
    # (64 B alignment padding ignored here; counted separately as ~0.1%)
    meta_bytes = n * 8 + ((n + 63) // 64) * 4 + k
    total = meta_bytes + words.value * 4 + len(sm6) * 4
    return dict(row_meta2=row_meta2, grp_base=grp_base, stream=stream[:words.value],
                sm6=sm6, base_sorted=base_sorted, meta_bytes=meta_bytes,
                total_bytes=total, stream_words=words.value)


def repack_live_k1zskip16(codec, tbl, v5, n, k, base_col):
    """Production live k1zskip-16 repack (runtime/k1_repack.cc)."""
    lut = np.array(tbl.lut, dtype=np.uint32)
    cap = codec.repack.nc16_k1_zskip_stream_bound(k)
    col_off = np.zeros(3 * k, dtype=np.uint32)
    stream = np.zeros(cap, dtype=np.uint32)
    sm6 = np.zeros(k * 3 * 3 * 64, dtype=np.uint32)
    words = ctypes.c_size_t(0)
    rc = codec.repack.nc16_k1_repack_shift_col_zskip(
        _u32p(lut), n, k, _u8p(base_col), _u32p(v5["row_meta2"]), _u32p(v5["grp_base"]),
        _u32p(v5["stream"]), len(v5["stream"]), _u32p(v5["sm6"]),
        _u32p(col_off), _u32p(stream), cap, ctypes.byref(words), _u32p(sm6))
    assert rc == 0, f"k1 repack rc={rc}"
    # per-strip tile heights: recover from col_off deltas
    offs = np.concatenate([col_off, [words.value - 64]])  # sentinel 64 words at end
    heights = np.diff(offs.astype(np.int64)).reshape(k, 3) // 64
    total = words.value * 4 + len(sm6) * 4 + 3 * k * 4 + k  # stream+sm6+col_off+base_col
    return dict(col_off=col_off, stream=stream[:words.value], sm6=sm6,
                heights=heights, total_bytes=total, stream_words=words.value)


def pack_shk2(codec, w, n, k, base_col):
    """SHK2_4W row-major pack (shootout production winner) for wire comparison."""
    counts = (ctypes.c_uint64 * 64)()
    codec.sfc.sfc_bf16_shk2_count(_u16p(w), n, k, SHIFT_COL, _u8p(base_col), counts)
    tbl = Shk2Table()
    rc = codec.sfc.sfc_bf16_shk2_build(ctypes.byref(tbl), counts)
    assert rc == 0, f"shk2 build rc={rc}"
    cap = codec.sfc.sfc_bf16_shk2_stream_bound(n, k)
    init_st = np.zeros(n * 3, dtype=np.uint16)
    orig_row = np.zeros(n, dtype=np.uint32)
    grp_base = np.zeros((n + 63) // 64, dtype=np.uint32)
    stream = np.zeros(cap, dtype=np.uint32)
    sm6 = np.zeros(((n + 63) // 64) * (k // 16) * 3 * 64, dtype=np.uint32)
    base_sorted = np.zeros(k, dtype=np.uint8)
    words = ctypes.c_size_t(0)
    rc = codec.sfc.sfc_bf16_shk2_pack(ctypes.byref(tbl), _u16p(w), n, k, SHIFT_COL,
                                      _u8p(base_col), 1, _u16p(init_st), _u32p(orig_row),
                                      _u32p(grp_base), _u32p(stream), cap,
                                      ctypes.byref(words), _u32p(sm6), _u8p(base_sorted))
    assert rc == 0, f"shk2 pack rc={rc}"
    meta = n * 6 + n * 4 + ((n + 63) // 64) * 4 + k  # init_st + orig_row + grp_base + base
    total = meta + words.value * 4 + len(sm6) * 4
    return dict(total_bytes=total, stream_words=words.value, meta_bytes=meta,
                sm6_bytes=len(sm6) * 4)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def load_masks():
    z = np.load(MASKS_NPZ)
    masks = {}
    for key in z.keys():
        kind, sub = key.split("_")
        masks[(kind, int(sub))] = z[key]
    return masks


def active_columns(mask_packed, k):
    """mask_packed: (tok, k/8) uint8 packed bits -> list of per-token active col idx."""
    m = np.unpackbits(mask_packed, axis=1)[:, :k].astype(bool)
    return m


def run_tensor(codec, st, masks, sub, kind, do_live=True, do_shk2=True):
    name = tensor_name(sub, kind)
    w = st.read_bf16(name)
    n, k = w.shape
    assert n == 3072 and n % 64 == 0
    w = np.ascontiguousarray(w)
    res = {"sub": sub, "kind": kind, "name": name, "n": n, "k": k,
           "raw_bytes": int(w.nbytes)}

    base_col = np.zeros(k, dtype=np.uint8)
    codec.lib.dwz_compute_base_col(_u16p(w), n, k, _u8p(base_col))
    res["base_col_escape_frac"] = None

    tbl, counts = build_table(codec, w, n, k, base_col)
    esc = int(counts[60])
    tot = int(sum(counts))
    res["base_col_escape_frac"] = esc / tot

    # --- DWZ-48 encode + decode roundtrip ---
    col_off, col_ml, stream, sm6, info = encode_dwz(codec, tbl, w, n, k, base_col)
    dst = decode_dwz(codec, tbl, n, k, base_col, col_off, col_ml, stream, sm6)
    rt_ok = bool(np.array_equal(dst.reshape(-1), w.reshape(-1)))
    res["dwz_roundtrip_memcmp0"] = rt_ok
    assert rt_ok, f"DWZ roundtrip FAILED for {name}"
    res["dwz"] = {
        "stream_words": int(info.stream_words), "sm6_words": int(info.sm6_words),
        "dir_bytes": int(info.dir_bytes), "payload_bytes": int(info.payload_bytes),
        "total_bytes": int(info.total_bytes),
        "b_per_wt": info.total_bytes * 8.0 / (n * k),
        "dir_frac_of_total": info.dir_bytes / info.total_bytes,
        "col_ml": col_ml, "col_off": col_off,
    }

    # --- live k1zskip-16 (production repacker) ---
    if do_live:
        v5 = pack_v5(codec, tbl, w, n, k, base_col)
        res["v5_rowmajor"] = {"total_bytes": v5["total_bytes"],
                              "b_per_wt": v5["total_bytes"] * 8.0 / (n * k)}
        live = repack_live_k1zskip16(codec, tbl, v5, n, k, base_col)
        # production repacker bit-exactness check
        lut = np.array(tbl.lut, dtype=np.uint32)
        dst2 = np.zeros(n * k, dtype=np.uint16)
        rc = codec.repack.nc16_k1_decode_shift_col_zskip(
            _u32p(lut), k, _u8p(base_col), _u32p(live["col_off"]),
            _u32p(live["stream"]), len(live["stream"]), _u32p(live["sm6"]), _u16p(dst2))
        assert rc == 0
        live_ok = bool(np.array_equal(dst2, w.reshape(-1)))
        res["live_k1zskip16_roundtrip_memcmp0"] = live_ok
        assert live_ok, f"live k1zskip-16 roundtrip FAILED for {name}"
        res["live_k1zskip16"] = {
            "total_bytes": int(live["total_bytes"]),
            "b_per_wt": live["total_bytes"] * 8.0 / (n * k),
            "heights": live["heights"],
        }
        # per-column read size live: sum_blk ml*256 + sm6 2304 + dir 13
        h = live["heights"].astype(np.int64)
        res["live_col_read_bytes"] = (h.sum(axis=1) * 256 + 3 * 768 + 13)
        del v5, live, dst2

    # --- SHK2_4W row-major ---
    if do_shk2:
        shk = pack_shk2(codec, w, n, k, base_col)
        res["shk2_4w_rowmajor"] = {"total_bytes": shk["total_bytes"],
                                   "b_per_wt": shk["total_bytes"] * 8.0 / (n * k)}
        del shk

    # --- per-token DRAM read bytes at measured real sparsity ---
    mkey = (kind, sub)
    if mkey in masks:
        m = active_columns(masks[mkey], k)  # (tok, k) bool
        tok_active = m.any(axis=0)  # not needed; per-token below
        # DWZ per-column read bytes: stream tile ml*256 + sm6 2304 + dir 7
        dwz_col = col_ml.astype(np.int64) * 256 + 2304 + 7
        read_dwz = m @ dwz_col  # (tok,) bytes
        res["dwz_read_bytes_per_tok"] = {
            "mean": float(read_dwz.mean()), "p50": float(np.median(read_dwz)),
            "p90": float(np.percentile(read_dwz, 90)), "max": float(read_dwz.max()),
        }
        res["dwz_active_col_frac_mean"] = float(m.mean())
        if do_live and "live_col_read_bytes" in res:
            read_live = m @ res["live_col_read_bytes"]
            res["live_read_bytes_per_tok"] = {
                "mean": float(read_live.mean()), "p50": float(np.median(read_live)),
                "p90": float(np.percentile(read_live, 90)), "max": float(read_live.max()),
            }
        res["full_stream_bytes"] = int(info.total_bytes)
        # GEMV parity with real mask + synthetic bf16-rounded values
        rng = np.random.default_rng(1234 + sub)
        for trial in range(3):
            tok = trial * 170 % m.shape[0]
            act = m[tok]
            vals = rng.standard_normal(int(act.sum())).astype(np.float32)
            # round to bf16
            u = vals.view(np.uint32)
            vals = ((u + (((u >> 16) & 1) + 0x7FFF)) & 0xFFFF0000).view(np.float32)
            a = np.zeros(k, dtype=np.float32)
            a[act] = vals
            yf = np.zeros(n, dtype=np.float32)
            yz = np.zeros(n, dtype=np.float32)
            rc = codec.lib.dwz_gemv_parity(_u16p(w), n, k, _f32p(a), _f32p(yf), _f32p(yz))
            assert rc == 0, f"GEMV parity FAILED {name} trial {trial} rc={rc}"
        res["gemv_parity_real_mask"] = True
        del m
    # adversarial edge cases (no mask needed)
    for tag, a in (("all_zero", np.zeros(k, dtype=np.float32)),
                   ("all_active", np.ones(k, dtype=np.float32)),
                   ("single_active", np.eye(1, k, k // 2, dtype=np.float32).ravel())):
        yf = np.zeros(n, dtype=np.float32)
        yz = np.zeros(n, dtype=np.float32)
        rc = codec.lib.dwz_gemv_parity(_u16p(w), n, k, _f32p(a), _f32p(yf), _f32p(yz))
        assert rc == 0, f"GEMV parity FAILED {name} {tag} rc={rc}"
    res["gemv_parity_edge_cases"] = True

    # slim down big arrays before returning
    res["dwz"].pop("col_ml")
    res["dwz"].pop("col_off")
    if "live_k1zskip16" in res:
        res["live_k1zskip16"].pop("heights")
    if "live_col_read_bytes" in res:
        res.pop("live_col_read_bytes")
    del w, dst, stream, sm6, col_off, col_ml, base_col
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 tensors only")
    ap.add_argument("--tensor", action="append", default=[],
                    help="specific 'kind:sub' e.g. dense:1 shared:5")
    args = ap.parse_args()

    codec = Codec()
    st = Safetensors(MODEL_DIR)
    masks = load_masks() if os.path.exists(MASKS_NPZ) else {}

    if args.tensor:
        jobs = []
        for t in args.tensor:
            kind, sub = t.split(":")
            jobs.append((kind, int(sub)))
    elif args.quick:
        jobs = [("dense", 1), ("shared", 5)]
    else:
        jobs = ([("dense", s) for s in DENSE_SUBS] +
                [("shared", s) for s in SHARED_SUBS])

    results = []
    for kind, sub in jobs:
        print(f"=== {kind} L{sub} ===", flush=True)
        r = run_tensor(codec, st, masks, sub, kind,
                       do_live=True, do_shk2=True)
        results.append(r)
        d = r["dwz"]
        line = (f"  raw={r['raw_bytes']/2**20:7.2f}MiB v5={r.get('v5_rowmajor',{}).get('total_bytes',0)/2**20:7.2f} "
                f"shk2={r.get('shk2_4w_rowmajor',{}).get('total_bytes',0)/2**20:7.2f} "
                f"live16={r.get('live_k1zskip16',{}).get('total_bytes',0)/2**20:7.2f} "
                f"dwz48={d['total_bytes']/2**20:7.2f}MiB ({d['b_per_wt']:.4f} b/wt) "
                f"dir={100*d['dir_frac_of_total']:.3f}% rt={r['dwz_roundtrip_memcmp0']}")
        print(line, flush=True)
        if "dwz_read_bytes_per_tok" in r:
            print(f"  read/tok dwz={r['dwz_read_bytes_per_tok']['mean']/2**20:.3f}MiB "
                  f"live={r.get('live_read_bytes_per_tok',{}).get('mean',0)/2**20:.3f}MiB "
                  f"full={r['full_stream_bytes']/2**20:.2f}MiB "
                  f"active={100*r['dwz_active_col_frac_mean']:.2f}%", flush=True)

    # aggregate audit
    agg = {"tensors": results}
    tot = lambda key: sum(r.get(key, {}).get("total_bytes", 0) for r in results)
    agg["totals"] = {
        "raw_bytes": sum(r["raw_bytes"] for r in results),
        "v5_rowmajor_bytes": tot("v5_rowmajor"),
        "shk2_4w_rowmajor_bytes": tot("shk2_4w_rowmajor"),
        "live_k1zskip16_bytes": tot("live_k1zskip16"),
        "dwz48_bytes": tot("dwz"),
        "dwz_read_bytes_per_tok_mean": sum(r.get("dwz_read_bytes_per_tok", {}).get("mean", 0) for r in results),
        "live_read_bytes_per_tok_mean": sum(r.get("live_read_bytes_per_tok", {}).get("mean", 0) for r in results),
        "full_stream_bytes": sum(r.get("full_stream_bytes", 0) for r in results),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(agg, f, indent=1)
    print(f"\nwrote {OUT_JSON}")
    t = agg["totals"]
    print(f"TOTALS over {len(results)} tensors:")
    for k2, v in t.items():
        print(f"  {k2}: {v/2**20:.2f} MiB" if "bytes" in k2 else f"  {k2}: {v:.1f}")
    ok = all(r["dwz_roundtrip_memcmp0"] for r in results) and \
         all(r.get("live_k1zskip16_roundtrip_memcmp0", True) for r in results) and \
         all(r.get("gemv_parity_real_mask", True) and r["gemv_parity_edge_cases"] for r in results)
    print("ALL CHECKS PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
