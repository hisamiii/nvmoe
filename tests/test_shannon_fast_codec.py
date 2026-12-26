#!/usr/bin/env python3
"""Bit-exact CPU verification (all 65,536 BF16 patterns + real 95B weights) and
exact wire-byte compression shootout for all 4 frontier GPU-native codec families:
  F1: ZLD-64   (Wave64 Zero-LDS tlog=6 via ds_bpermute)
  F2: rANS-W64 (Multi-stream 16b-renorm Register-rANS, tlog=11 / tlog=10)
  F3: HUF-2X   (Zero-State-Chain Canonical Huffman + 2-Symbol Super-LUT / Pair)
  F4: BPL-SPLIT(Conditional k=3 Bitplane BF16 + Sign-Plane Paired-Mag MXFP4)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "packer"))
import pack_nc16 as pnc  # noqa: E402

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

# ---------------------------------------------------------------------------
# ctypes struct & library bindings for libshannon_fast_codec.so
# ---------------------------------------------------------------------------

class SfcBf16ZldTbl(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_uint16 * 32),
        ("cum", ctypes.c_uint16 * 32),
        ("lut", ctypes.c_uint32 * 64),
    ]

class SfcMx4ZldTbl(ctypes.Structure):
    _fields_ = [
        ("freq", (ctypes.c_uint16 * 8) * 2),
        ("cum", (ctypes.c_uint16 * 8) * 2),
        ("lut", (ctypes.c_uint32 * 64) * 2),
    ]

class SfcBf16RansTbl(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_uint16 * 64),
        ("cum", ctypes.c_uint16 * 64),
        ("lut", ctypes.c_uint32 * 2048),
    ]

class SfcMx4RansTbl(ctypes.Structure):
    _fields_ = [
        ("freq", (ctypes.c_uint16 * 16) * 2),
        ("cum", (ctypes.c_uint16 * 16) * 2),
        ("lut", ctypes.c_uint32 * 2048),
    ]

class SfcBf16HufTbl(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_uint8 * 64),
        ("code_rev", ctypes.c_uint16 * 64),
        ("super_lut", ctypes.c_uint32 * 2048),
        ("single_lut", ctypes.c_uint16 * 2048),
    ]

class SfcMx4HufPairTbl(ctypes.Structure):
    _fields_ = [
        ("len", (ctypes.c_uint8 * 64) * 2),
        ("code_rev", (ctypes.c_uint16 * 64) * 2),
        ("lut", ctypes.c_uint16 * 2048),
    ]

class SfcBf16BplTbl(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_uint16 * 64),
        ("cum", ctypes.c_uint16 * 64),
        ("sym_slots", ctypes.c_uint16 * 2048),
        ("lut", ctypes.c_uint32 * 2048),
    ]

class SfcBf16Shk2Tbl(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_uint16 * 64),
        ("cum", ctypes.c_uint16 * 64),
        ("sym_slots", ctypes.c_uint16 * 2048),
        ("lut", ctypes.c_uint32 * 2048),
    ]

class SfcMx4BplRans2Tbl(ctypes.Structure):
    _fields_ = [
        ("freq", (ctypes.c_uint16 * 64) * 2),
        ("cum", (ctypes.c_uint16 * 64) * 2),
        ("lut", ctypes.c_uint32 * 2048),
    ]


def load_sfc() -> ctypes.CDLL:
    so = REPO / "packer" / "libshannon_fast_codec.so"
    lib = ctypes.CDLL(str(so))
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    i32 = ctypes.c_int
    u32 = ctypes.c_uint32
    u16 = ctypes.c_uint16
    u8 = ctypes.c_uint8
    psz = ctypes.POINTER(sz)

    # F1 BF16 ZLD64
    lib.sfc_bf16_zld_count.argtypes = [vp, sz, sz, i32, vp, vp]
    lib.sfc_bf16_zld_build.argtypes = [vp, vp]
    lib.sfc_bf16_zld_build.restype = i32
    lib.sfc_bf16_zld_stream_bound.argtypes = [sz, sz]
    lib.sfc_bf16_zld_stream_bound.restype = sz
    lib.sfc_bf16_zld_pack.argtypes = [vp, vp, sz, sz, i32, vp, i32, vp, vp, vp, vp, sz, psz, vp, vp]
    lib.sfc_bf16_zld_pack.restype = i32
    lib.sfc_bf16_zld_decode.argtypes = [vp, sz, sz, i32, vp, vp, vp, vp, vp, sz, vp, vp]
    lib.sfc_bf16_zld_decode.restype = i32

    # F1 MX4 ZLD64
    lib.sfc_mx4_zld_count.argtypes = [vp, vp, sz, sz, u8, i32, vp, sz, vp]
    lib.sfc_mx4_zld_build.argtypes = [vp, vp]
    lib.sfc_mx4_zld_build.restype = i32
    lib.sfc_mx4_zld_stream_bound.argtypes = [sz, sz]
    lib.sfc_mx4_zld_stream_bound.restype = sz
    lib.sfc_mx4_zld_pack_w1.argtypes = [vp, vp, vp, sz, sz, u8, vp, vp, vp, vp, vp, sz, psz, vp]
    lib.sfc_mx4_zld_pack_w1.restype = i32
    lib.sfc_mx4_zld_decode_w1.argtypes = [vp, sz, sz, u8, vp, vp, vp, vp, sz, vp]
    lib.sfc_mx4_zld_decode_w1.restype = i32
    lib.sfc_mx4_zld_pack_w2_rm.argtypes = [vp, vp, vp, vp, u16, u8, u32, vp, vp, vp, vp, sz, psz]
    lib.sfc_mx4_zld_pack_w2_rm.restype = i32
    lib.sfc_mx4_zld_decode_w2_rm.argtypes = [vp, vp, vp, u16, u8, u32, vp, vp, vp, vp, sz, vp]
    lib.sfc_mx4_zld_decode_w2_rm.restype = i32

    # F2 BF16 rANS11
    lib.sfc_bf16_rans_count.argtypes = [vp, sz, sz, i32, vp, vp]
    lib.sfc_bf16_rans_build.argtypes = [vp, vp]
    lib.sfc_bf16_rans_build.restype = i32
    lib.sfc_bf16_rans_stream_bound.argtypes = [sz, sz]
    lib.sfc_bf16_rans_stream_bound.restype = sz
    lib.sfc_bf16_rans_pack.argtypes = [vp, vp, sz, sz, i32, vp, i32, vp, vp, vp, vp, sz, psz, vp, vp]
    lib.sfc_bf16_rans_pack.restype = i32
    lib.sfc_bf16_rans_decode.argtypes = [vp, sz, sz, i32, vp, vp, vp, vp, vp, sz, vp, vp]
    lib.sfc_bf16_rans_decode.restype = i32

    # F2 MX4 rANS10
    lib.sfc_mx4_rans_count.argtypes = [vp, vp, sz, sz, u8, i32, vp, sz, vp]
    lib.sfc_mx4_rans_build.argtypes = [vp, vp]
    lib.sfc_mx4_rans_build.restype = i32
    lib.sfc_mx4_rans_stream_bound.argtypes = [sz, sz]
    lib.sfc_mx4_rans_stream_bound.restype = sz
    lib.sfc_mx4_rans_pack_w1.argtypes = [vp, vp, vp, sz, sz, u8, vp, vp, vp, vp, vp, sz, psz, vp]
    lib.sfc_mx4_rans_pack_w1.restype = i32
    lib.sfc_mx4_rans_decode_w1.argtypes = [vp, sz, sz, u8, vp, vp, vp, vp, sz, vp]
    lib.sfc_mx4_rans_decode_w1.restype = i32
    lib.sfc_mx4_rans_pack_w2_rm.argtypes = [vp, vp, vp, vp, u16, u8, u32, vp, vp, vp, vp, sz, psz]
    lib.sfc_mx4_rans_pack_w2_rm.restype = i32
    lib.sfc_mx4_rans_decode_w2_rm.argtypes = [vp, vp, vp, u16, u8, u32, vp, vp, vp, vp, sz, vp]
    lib.sfc_mx4_rans_decode_w2_rm.restype = i32

    # F3 BF16 HUF2X
    lib.sfc_bf16_huf_build.argtypes = [vp, vp]
    lib.sfc_bf16_huf_build.restype = i32
    lib.sfc_bf16_huf_stream_bound.argtypes = [sz, sz]
    lib.sfc_bf16_huf_stream_bound.restype = sz
    lib.sfc_bf16_huf_pack.argtypes = [vp, vp, sz, sz, i32, vp, i32, vp, vp, vp, sz, psz, vp, vp]
    lib.sfc_bf16_huf_pack.restype = i32
    lib.sfc_bf16_huf_decode.argtypes = [vp, sz, sz, i32, vp, vp, vp, vp, sz, vp, vp]
    lib.sfc_bf16_huf_decode.restype = i32

    # F3 MX4 HUF-PAIR
    # 10 params: pair_mode (vertical (r,r+1) counting for the zskip encoder,
    # 0 = historical horizontal (c,c+1)) sits between n_alive and counts_out.
    lib.sfc_mx4_huf_pair_count.argtypes = [vp, vp, sz, sz, u8, i32, vp, sz, i32, vp]
    lib.sfc_mx4_huf_pair_build.argtypes = [vp, vp]
    lib.sfc_mx4_huf_pair_build.restype = i32
    lib.sfc_mx4_huf_pair_stream_bound.argtypes = [sz, sz]
    lib.sfc_mx4_huf_pair_stream_bound.restype = sz
    lib.sfc_mx4_huf_pair_pack_w1.argtypes = [vp, vp, vp, sz, sz, u8, vp, vp, vp, vp, sz, psz, vp]
    lib.sfc_mx4_huf_pair_pack_w1.restype = i32
    lib.sfc_mx4_huf_pair_decode_w1.argtypes = [vp, sz, sz, u8, vp, vp, vp, sz, vp]
    lib.sfc_mx4_huf_pair_decode_w1.restype = i32
    lib.sfc_mx4_huf_pair_pack_w2_rm.argtypes = [vp, vp, vp, vp, u16, u8, u32, vp, vp, vp, sz, psz]
    lib.sfc_mx4_huf_pair_pack_w2_rm.restype = i32
    lib.sfc_mx4_huf_pair_decode_w2_rm.argtypes = [vp, vp, vp, u16, u8, u32, vp, vp, vp, sz, vp]
    lib.sfc_mx4_huf_pair_decode_w2_rm.restype = i32
    lib.sfc_mx4_huf_pair_pack_w2_zskip.argtypes = [vp, vp, vp, vp, u16, u8, vp, vp, vp, sz, psz]
    lib.sfc_mx4_huf_pair_pack_w2_zskip.restype = i32
    lib.sfc_mx4_huf_pair_decode_w2_zskip.argtypes = [vp, vp, vp, u16, u8, vp, vp, vp, sz, vp]
    lib.sfc_mx4_huf_pair_decode_w2_zskip.restype = i32

    # F4 BF16 BPL-K3
    lib.sfc_bf16_bpl_count.argtypes = [vp, sz, sz, i32, vp, vp]
    lib.sfc_bf16_bpl_build.argtypes = [vp, vp]
    lib.sfc_bf16_bpl_build.restype = i32
    lib.sfc_bf16_bpl_stream_bound.argtypes = [sz, sz]
    lib.sfc_bf16_bpl_stream_bound.restype = sz
    lib.sfc_bf16_bpl_sm5_u32_count.argtypes = [sz, sz]
    lib.sfc_bf16_bpl_sm5_u32_count.restype = sz
    lib.sfc_bf16_bpl_pack.argtypes = [vp, vp, sz, sz, i32, vp, i32, vp, vp, vp, vp, sz, psz, vp, vp]
    lib.sfc_bf16_bpl_pack.restype = i32
    lib.sfc_bf16_bpl_decode.argtypes = [vp, sz, sz, i32, vp, vp, vp, vp, vp, sz, vp, vp]
    lib.sfc_bf16_bpl_decode.restype = i32

    # F4b BF16 SHK2-4W (4-way pipelined tANS11 + precomputed 11b mask + sm6)
    lib.sfc_bf16_shk2_count.argtypes = [vp, sz, sz, i32, vp, vp]
    lib.sfc_bf16_shk2_build.argtypes = [vp, vp]
    lib.sfc_bf16_shk2_build.restype = i32
    lib.sfc_bf16_shk2_stream_bound.argtypes = [sz, sz]
    lib.sfc_bf16_shk2_stream_bound.restype = sz
    lib.sfc_bf16_shk2_pack.argtypes = [vp, vp, sz, sz, i32, vp, i32, vp, vp, vp, vp, sz, psz, vp, vp]
    lib.sfc_bf16_shk2_pack.restype = i32
    lib.sfc_bf16_shk2_decode.argtypes = [vp, sz, sz, i32, vp, vp, vp, vp, vp, sz, vp, vp]
    lib.sfc_bf16_shk2_decode.restype = i32

    # F4 MX4 BPL-RANS2 (unified single-renorm paired-mag + inline-sign u16!)
    lib.sfc_mx4_bpl_rans2_build.argtypes = [vp, vp]
    lib.sfc_mx4_bpl_rans2_build.restype = i32
    lib.sfc_mx4_bpl_rans2_stream_bound.argtypes = [sz, sz]
    lib.sfc_mx4_bpl_rans2_stream_bound.restype = sz
    lib.sfc_mx4_bpl_rans2_pack_w1.argtypes = [vp, vp, vp, sz, sz, u8, vp, vp, vp, vp, vp, sz, psz, vp]
    lib.sfc_mx4_bpl_rans2_pack_w1.restype = i32
    lib.sfc_mx4_bpl_rans2_decode_w1.argtypes = [vp, sz, sz, u8, vp, vp, vp, vp, sz, vp]
    lib.sfc_mx4_bpl_rans2_decode_w1.restype = i32
    lib.sfc_mx4_bpl_rans2_pack_w2_rm.argtypes = [vp, vp, vp, vp, u16, u8, u32, vp, vp, vp, vp, sz, psz]
    lib.sfc_mx4_bpl_rans2_pack_w2_rm.restype = i32
    lib.sfc_mx4_bpl_rans2_decode_w2_rm.argtypes = [vp, vp, vp, u16, u8, u32, vp, vp, vp, vp, sz, vp]
    lib.sfc_mx4_bpl_rans2_decode_w2_rm.restype = i32
    lib.sfc_mx4_bpl_rans2_pack_w2_zskip.argtypes = [vp, vp, vp, vp, u16, u8, vp, vp, vp, sz, psz]
    lib.sfc_mx4_bpl_rans2_pack_w2_zskip.restype = i32
    lib.sfc_mx4_bpl_rans2_decode_w2_zskip.argtypes = [vp, vp, vp, u16, u8, vp, vp, vp, sz, vp]
    lib.sfc_mx4_bpl_rans2_decode_w2_zskip.restype = i32
    return lib


# ---------------------------------------------------------------------------
# 1. Exhaustive All-65,536 BF16 Bit-Pattern Verification + Synthetic MXFP4
# ---------------------------------------------------------------------------

def test_all_65536_bf16_and_mxfp4() -> None:
    sfc = load_sfc()
    rng = np.random.default_rng(20261225)

    # Exact 65,536 BF16 patterns arranged as 256 x 256 (covers EVERY uint16 0x0000..0xFFFF!)
    # Plus random permutation to test arbitrary adjacency & wrap-around!
    all_u16 = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    perm_u16 = rng.permutation(np.arange(65536, dtype=np.uint16)).reshape(256, 256)
    # Also test non-multiple-of-64 N (N=130, K=256) with Gaussian + extreme outliers + +/-0.0
    g_u16 = (rng.normal(0.0, 0.25, size=(130, 256)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    g_u16[0, 0] = 0x0000
    g_u16[0, 1] = 0x8000
    g_u16[0, 2] = 0x7F80
    g_u16[0, 3] = 0xFF80
    g_u16[0, 4] = 0x7FFF
    g_u16[0, 5] = 0xFFFF

    for tag, w in [("all65536_seq", all_u16), ("all65536_perm", perm_u16), ("non64_gauss", g_u16)]:
        n, k = w.shape
        ng = (n + 63) // 64
        sm6_sz = ng * (k // 16) * 3 * 64
        sm5_sz = int(sfc.sfc_bf16_bpl_sm5_u32_count(n, k))
        for sm in (0, 1, 2):
            base = pnc.compute_bfk2_base(w, sm)
            base_s = np.empty_like(base)

            # F1: BF16-ZLD64
            c1 = np.zeros(32, dtype=np.uint64)
            sfc.sfc_bf16_zld_count(w.ctypes.data, n, k, sm, base.ctypes.data, c1.ctypes.data)
            t1 = SfcBf16ZldTbl()
            assert sfc.sfc_bf16_zld_build(ctypes.byref(t1), c1.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_zld_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            ist = np.empty(n * 2, dtype=np.uint32)
            orow = np.empty(n, dtype=np.uint32)
            gb = np.empty(ng, dtype=np.uint32)
            sm6 = np.empty(sm6_sz, dtype=np.uint32)
            nw = ctypes.c_size_t(0)
            assert sfc.sfc_bf16_zld_pack(
                ctypes.byref(t1), w.ctypes.data, n, k, sm, base.ctypes.data, 1,
                ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data
            ) == 0
            rec = np.empty_like(w)
            assert sfc.sfc_bf16_zld_decode(
                ctypes.byref(t1), n, k, sm, base_s.ctypes.data,
                ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data
            ) == 0
            assert rec.tobytes() == w.tobytes(), f"F1 BF16-ZLD64 mismatch on {tag} sm={sm}"

            # F2: BF16-rANS11
            c2 = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_rans_count(w.ctypes.data, n, k, sm, base.ctypes.data, c2.ctypes.data)
            t2 = SfcBf16RansTbl()
            assert sfc.sfc_bf16_rans_build(ctypes.byref(t2), c2.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_rans_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            assert sfc.sfc_bf16_rans_pack(
                ctypes.byref(t2), w.ctypes.data, n, k, sm, base.ctypes.data, 1,
                ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data
            ) == 0
            rec = np.empty_like(w)
            assert sfc.sfc_bf16_rans_decode(
                ctypes.byref(t2), n, k, sm, base_s.ctypes.data,
                ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data
            ) == 0
            assert rec.tobytes() == w.tobytes(), f"F2 BF16-rANS11 mismatch on {tag} sm={sm}"

            # F3: BF16-HUF2X
            t3 = SfcBf16HufTbl()
            assert sfc.sfc_bf16_huf_build(ctypes.byref(t3), c2.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_huf_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            assert sfc.sfc_bf16_huf_pack(
                ctypes.byref(t3), w.ctypes.data, n, k, sm, base.ctypes.data, 1,
                orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data
            ) == 0
            rec = np.empty_like(w)
            assert sfc.sfc_bf16_huf_decode(
                ctypes.byref(t3), n, k, sm, base_s.ctypes.data,
                orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data
            ) == 0
            assert rec.tobytes() == w.tobytes(), f"F3 BF16-HUF2X mismatch on {tag} sm={sm}"

            # F4: BF16-BPL-K3
            c4 = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_bpl_count(w.ctypes.data, n, k, sm, base.ctypes.data, c4.ctypes.data)
            t4 = SfcBf16BplTbl()
            assert sfc.sfc_bf16_bpl_build(ctypes.byref(t4), c4.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_bpl_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            sm5 = np.empty(sm5_sz, dtype=np.uint32)
            assert sfc.sfc_bf16_bpl_pack(
                ctypes.byref(t4), w.ctypes.data, n, k, sm, base.ctypes.data, 1,
                ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, cap, ctypes.byref(nw), sm5.ctypes.data, base_s.ctypes.data
            ) == 0
            rec = np.empty_like(w)
            assert sfc.sfc_bf16_bpl_decode(
                ctypes.byref(t4), n, k, sm, base_s.ctypes.data,
                ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, nw.value, sm5.ctypes.data, rec.ctypes.data
            ) == 0
            assert rec.tobytes() == w.tobytes(), f"F4 BF16-BPL-K3 mismatch on {tag} sm={sm}"

            # F4b: BF16-SHK2-4W (6 B/row packed 4x11b init_st!)
            c4b = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_shk2_count(w.ctypes.data, n, k, sm, base.ctypes.data, c4b.ctypes.data)
            t4b = SfcBf16Shk2Tbl()
            assert sfc.sfc_bf16_shk2_build(ctypes.byref(t4b), c4b.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_shk2_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            ist16 = np.empty(n * 3, dtype=np.uint16)
            assert sfc.sfc_bf16_shk2_pack(
                ctypes.byref(t4b), w.ctypes.data, n, k, sm, base.ctypes.data, 1,
                ist16.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data
            ) == 0
            rec = np.empty_like(w)
            assert sfc.sfc_bf16_shk2_decode(
                ctypes.byref(t4b), n, k, sm, base_s.ctypes.data,
                ist16.ctypes.data, orow.ctypes.data, gb.ctypes.data,
                st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data
            ) == 0
            assert rec.tobytes() == w.tobytes(), f"F4b BF16-SHK2-4W mismatch on {tag} sm={sm}"

    print("[PASS] ALL 65,536 BF16 bit patterns (seq + perm + non64_gauss) x 3 shift modes x 5 families: memcmp == 0!", flush=True)

    # Synthetic MXFP4 test with explicit -0.0 (nibble 8 -> 0) canonicalization across all 4 families
    na = 3917
    aidx = np.sort(rng.choice(4096, size=na, replace=False)).astype(np.uint16)
    w1n_raw = rng.integers(0, 16, size=(na, 768), dtype=np.uint8)
    w2n_raw = rng.integers(0, 16, size=(768, na), dtype=np.uint8)
    w1n_exp = np.where(w1n_raw == 8, 0, w1n_raw).astype(np.uint8)
    w2n_exp = np.where(w2n_raw == 8, 0, w2n_raw).astype(np.uint8)
    w1s = rng.choice([120, 121], size=(na, 24)).astype(np.uint8)
    w2s = rng.choice([120, 121], size=(768, 128)).astype(np.uint8)
    ng1 = (na + 63) // 64
    ksplit = 4

    # F1 MX4-ZLD64 (u16 wave64)
    cm1 = np.zeros((2, 8), dtype=np.uint64)
    sfc.sfc_mx4_zld_count(w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, 0, 0, 0, cm1.ctypes.data)
    tm1 = SfcMx4ZldTbl()
    assert sfc.sfc_mx4_zld_build(ctypes.byref(tm1), cm1.ctypes.data) == 0
    cap = int(sfc.sfc_mx4_zld_stream_bound(na, 768))
    st = np.empty(cap, dtype=np.uint16)
    ist = np.empty(na, dtype=np.uint32)
    oc = np.empty(na, dtype=np.uint16)
    gb = np.empty(ng1, dtype=np.uint32)
    sord = np.empty(na, dtype=np.uint32)
    nw = ctypes.c_size_t(0)
    assert sfc.sfc_mx4_zld_pack_w1(ctypes.byref(tm1), w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, aidx.ctypes.data, ist.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
    rec1 = np.empty_like(w1n_exp)
    w1s_s = np.ascontiguousarray(w1s[sord])
    assert sfc.sfc_mx4_zld_decode_w1(ctypes.byref(tm1), na, 24, 120, w1s_s.ctypes.data, ist.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, rec1.ctypes.data) == 0
    assert rec1.tobytes() == np.ascontiguousarray(w1n_exp[sord]).tobytes()

    cap2 = int(sfc.sfc_mx4_zld_stream_bound(768 * ksplit, (na + ksplit - 1) // ksplit + 16))
    st2 = np.empty(cap2, dtype=np.uint16)
    ist2 = np.empty(768 * ksplit, dtype=np.uint32)
    or2 = np.empty(768 * ksplit, dtype=np.uint16)
    gb2 = np.empty(12 * ksplit, dtype=np.uint32)
    assert sfc.sfc_mx4_zld_pack_w2_rm(ctypes.byref(tm1), w2n_raw.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw)) == 0
    rec2 = np.empty_like(w2n_exp)
    assert sfc.sfc_mx4_zld_decode_w2_rm(ctypes.byref(tm1), w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw.value, rec2.ctypes.data) == 0
    assert rec2.tobytes() == w2n_exp.tobytes()

    # F2 MX4-rANS10 (u16 wave64)
    cm2 = np.zeros((2, 16), dtype=np.uint64)
    sfc.sfc_mx4_rans_count(w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, 0, 0, 0, cm2.ctypes.data)
    tm2 = SfcMx4RansTbl()
    assert sfc.sfc_mx4_rans_build(ctypes.byref(tm2), cm2.ctypes.data) == 0
    assert sfc.sfc_mx4_rans_pack_w1(ctypes.byref(tm2), w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, aidx.ctypes.data, ist.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
    w1s_s = np.ascontiguousarray(w1s[sord])
    assert sfc.sfc_mx4_rans_decode_w1(ctypes.byref(tm2), na, 24, 120, w1s_s.ctypes.data, ist.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, rec1.ctypes.data) == 0
    assert rec1.tobytes() == np.ascontiguousarray(w1n_exp[sord]).tobytes()
    assert sfc.sfc_mx4_rans_pack_w2_rm(ctypes.byref(tm2), w2n_raw.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw)) == 0
    assert sfc.sfc_mx4_rans_decode_w2_rm(ctypes.byref(tm2), w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw.value, rec2.ctypes.data) == 0
    assert rec2.tobytes() == w2n_exp.tobytes()

    # F3 MX4-HUF-PAIR (w1 + w2_rm + w2_zskip!)
    cm3 = np.zeros((2, 64), dtype=np.uint64)
    sfc.sfc_mx4_huf_pair_count(w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, 0, 0, 0, 0, cm3.ctypes.data)
    tm3 = SfcMx4HufPairTbl()
    assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(tm3), cm3.ctypes.data) == 0
    assert sfc.sfc_mx4_huf_pair_pack_w1(ctypes.byref(tm3), w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, aidx.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
    w1s_s = np.ascontiguousarray(w1s[sord])
    assert sfc.sfc_mx4_huf_pair_decode_w1(ctypes.byref(tm3), na, 24, 120, w1s_s.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, rec1.ctypes.data) == 0
    assert rec1.tobytes() == np.ascontiguousarray(w1n_exp[sord]).tobytes()
    assert sfc.sfc_mx4_huf_pair_pack_w2_rm(ctypes.byref(tm3), w2n_raw.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw)) == 0
    assert sfc.sfc_mx4_huf_pair_decode_w2_rm(ctypes.byref(tm3), w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw.value, rec2.ctypes.data) == 0
    assert rec2.tobytes() == w2n_exp.tobytes()
    g64 = np.empty(64, dtype=np.uint32)
    clen = np.empty(4096, dtype=np.uint8)
    st_z = np.empty(na * 256 + 16, dtype=np.uint16)
    nu16 = ctypes.c_size_t(0)
    assert sfc.sfc_mx4_huf_pair_pack_w2_zskip(ctypes.byref(tm3), w2n_raw.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, 120, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, st_z.size, ctypes.byref(nu16)) == 0
    rec2z = np.empty_like(w2n_exp)
    assert sfc.sfc_mx4_huf_pair_decode_w2_zskip(ctypes.byref(tm3), w2s.ctypes.data, aidx.ctypes.data, na, 120, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, nu16.value, rec2z.ctypes.data) == 0
    assert rec2z.tobytes() == w2n_exp.tobytes()

    # F4 MX4-BPL-RANS2 (unified single-renorm paired-mag + inline-sign u16!)
    tm4 = SfcMx4BplRans2Tbl()
    assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(tm4), cm3.ctypes.data) == 0
    assert sfc.sfc_mx4_bpl_rans2_pack_w1(ctypes.byref(tm4), w1n_raw.ctypes.data, w1s.ctypes.data, na, 24, 120, aidx.ctypes.data, ist.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
    w1s_s = np.ascontiguousarray(w1s[sord])
    assert sfc.sfc_mx4_bpl_rans2_decode_w1(ctypes.byref(tm4), na, 24, 120, w1s_s.ctypes.data, ist.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, rec1.ctypes.data) == 0
    assert rec1.tobytes() == np.ascontiguousarray(w1n_exp[sord]).tobytes()
    assert sfc.sfc_mx4_bpl_rans2_pack_w2_rm(ctypes.byref(tm4), w2n_raw.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw)) == 0
    assert sfc.sfc_mx4_bpl_rans2_decode_w2_rm(ctypes.byref(tm4), w2s.ctypes.data, aidx.ctypes.data, na, 120, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw.value, rec2.ctypes.data) == 0
    assert rec2.tobytes() == w2n_exp.tobytes()
    assert sfc.sfc_mx4_bpl_rans2_pack_w2_zskip(ctypes.byref(tm4), w2n_raw.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, 120, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, st_z.size, ctypes.byref(nu16)) == 0
    assert sfc.sfc_mx4_bpl_rans2_decode_w2_zskip(ctypes.byref(tm4), w2s.ctypes.data, aidx.ctypes.data, na, 120, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, nu16.value, rec2z.ctypes.data) == 0
    assert rec2z.tobytes() == w2n_exp.tobytes()

    print("[PASS] Synthetic MXFP4 (w1 + w2_rm ksplit=4 + w2_zskip + F12 -0.0 canon) x 4 families: memcmp == 0!", flush=True)


# ---------------------------------------------------------------------------
# 2. Exact Real-Weight NemoChonk-Nano-95B Compression Shootout (0 Bit Error!)
# ---------------------------------------------------------------------------

def load_u16(idx: pnc.SafetensorsIndex, name: str, rslice=None) -> np.ndarray:
    _p, _off, _dt, shape, _o0, _o1 = idx.tensors[name]
    N, K = shape[0], shape[1]
    if rslice is not None:
        r0, r1 = rslice
        raw = idx.read_range(name, r0 * K * 2, (r1 - r0) * K * 2)
        return np.frombuffer(raw, dtype=np.uint16).reshape(r1 - r0, K).copy()
    raw = idx.read_bytes(name)
    return np.frombuffer(raw, dtype=np.uint16).reshape(N, K).copy()

def load_u8(idx: pnc.SafetensorsIndex, name: str) -> np.ndarray:
    _p, _off, _dt, shape, _o0, _o1 = idx.tensors[name]
    raw = idx.read_bytes(name)
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()


def shootout_real_weights() -> dict:
    sfc = load_sfc()
    lib5 = pnc.load_codec()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)

    # Exact representative real dense BF16 tensors covering ALL classes
    dense_list = [
        ("layers.20.attention.wk.weight", "gdp_wk", "att", None),
        ("layers.21.attention.wq.weight", "gdp_wq", "att", None),
        ("layers.21.attention.wo.weight", "gdp_wo", "att", None),
        ("layers.12.shared_experts.w1.weight", "shared_w1", "w1", None),
        ("layers.12.shared_experts.w2.weight", "shared_w2", "w2", None),
        ("layers.3.ffn.ffn.w1.weight", "dense_w1", "w1", None),
        ("layers.3.ffn.ffn.w2.weight", "dense_w2", "w2", None),
        ("output.weight", "out_mid16k", "out", (100000, 116384)),
    ]

    print("\n=== REAL 95B DENSE BF16 EXACT WIRE-BYTE SHOOTOUT (0 BIT ERROR VERIFIED) ===", flush=True)
    bf_res: Dict[str, Dict[str, dict]] = {}
    for name, tag, cls, rslice in dense_list:
        w = load_u16(idx, name, rslice)
        n, k = w.shape
        ng = (n + 63) // 64
        sm = pnc.choose_bfk2_shift_mode(name, (n, k))
        base = pnc.compute_bfk2_base(w, sm)
        base_s = np.empty_like(base)
        nw = ctypes.c_size_t(0)
        # Note: orig_row is u16 for N<=65536 (2B), u32 for output.weight (4B); in C API u32 array, bill truthful wire bytes!
        orig_row_wire_b = (4 if n > 65536 else 2) * n
        base_wire_b = int(base.nbytes)
        gb_wire_b = ng * 4
        sm6_sz = ng * (k // 16) * 3 * 64
        sm5_sz = int(sfc.sfc_bf16_bpl_sm5_u32_count(n, k))
        ist = np.empty(n * 2, dtype=np.uint32)
        orow = np.empty(n, dtype=np.uint32)
        gb = np.empty(ng, dtype=np.uint32)
        sm6 = np.empty(sm6_sz, dtype=np.uint32)
        sm5 = np.empty(sm5_sz, dtype=np.uint32)
        rec = np.empty_like(w)

        row_d = {"N": n, "K": k, "cls": cls, "raw_bytes": n * k * 2}

        # Baseline NC16-v5 (per-tensor table)
        c5 = np.zeros(64, dtype=np.uint64)
        lib5.tans_bf16_v5_count_syms(w.ctypes.data, n, k, sm, base.ctypes.data, c5.ctypes.data)
        t5 = pnc.build_bf16_v5_table(lib5, c5, pnc.NC16_V5_BFK2_MIN_FREQ)
        rm2_5, gb5, st5, sm6_5, bs5 = pnc.pack_bf16_v5_c(lib5, t5, w, sm, base, sort_rows=1)
        assert lib5.tans_decode_bf16_v5(ctypes.byref(t5), n, k, sm, bs5.ctypes.data, rm2_5.ctypes.data, gb5.ctypes.data, st5.ctypes.data, st5.size, sm6_5.ctypes.data, rec.ctypes.data) == 0
        assert rec.tobytes() == w.tobytes()
        b_v5 = rm2_5.nbytes + gb5.nbytes + st5.nbytes + sm6_5.nbytes + bs5.nbytes
        row_d["v5_pertensor"] = b_v5

        # F1: BF16-ZLD64 (0 B LDS!)
        c1 = np.zeros(32, dtype=np.uint64)
        sfc.sfc_bf16_zld_count(w.ctypes.data, n, k, sm, base.ctypes.data, c1.ctypes.data)
        t1 = SfcBf16ZldTbl()
        assert sfc.sfc_bf16_zld_build(ctypes.byref(t1), c1.ctypes.data) == 0
        cap = int(sfc.sfc_bf16_zld_stream_bound(n, k))
        st = np.empty(cap, dtype=np.uint32)
        assert sfc.sfc_bf16_zld_pack(ctypes.byref(t1), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
        assert sfc.sfc_bf16_zld_decode(ctypes.byref(t1), n, k, sm, base_s.ctypes.data, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data) == 0
        assert rec.tobytes() == w.tobytes()
        row_d["F1_ZLD64"] = int(nw.value) * 4 + sm6.nbytes + n * 8 + orig_row_wire_b + gb_wire_b + base_wire_b

        # F2: BF16-rANS11
        c2 = np.zeros(64, dtype=np.uint64)
        sfc.sfc_bf16_rans_count(w.ctypes.data, n, k, sm, base.ctypes.data, c2.ctypes.data)
        t2 = SfcBf16RansTbl()
        assert sfc.sfc_bf16_rans_build(ctypes.byref(t2), c2.ctypes.data) == 0
        cap = int(sfc.sfc_bf16_rans_stream_bound(n, k))
        st = np.empty(cap, dtype=np.uint32)
        assert sfc.sfc_bf16_rans_pack(ctypes.byref(t2), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
        assert sfc.sfc_bf16_rans_decode(ctypes.byref(t2), n, k, sm, base_s.ctypes.data, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data) == 0
        assert rec.tobytes() == w.tobytes()
        row_d["F2_rANS11"] = int(nw.value) * 4 + sm6.nbytes + n * 8 + orig_row_wire_b + gb_wire_b + base_wire_b

        # F3: BF16-HUF2X (0 B init state!)
        t3 = SfcBf16HufTbl()
        assert sfc.sfc_bf16_huf_build(ctypes.byref(t3), c2.ctypes.data) == 0
        cap = int(sfc.sfc_bf16_huf_stream_bound(n, k))
        st = np.empty(cap, dtype=np.uint32)
        assert sfc.sfc_bf16_huf_pack(ctypes.byref(t3), w.ctypes.data, n, k, sm, base.ctypes.data, 1, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
        assert sfc.sfc_bf16_huf_decode(ctypes.byref(t3), n, k, sm, base_s.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data) == 0
        assert rec.tobytes() == w.tobytes()
        row_d["F3_HUF2X"] = int(nw.value) * 4 + sm6.nbytes + orig_row_wire_b + gb_wire_b + base_wire_b

        # F4a: BF16-BPL-K3 (5-bit sm5 + 52-sym 4-way tANS11!)
        c4 = np.zeros(64, dtype=np.uint64)
        sfc.sfc_bf16_bpl_count(w.ctypes.data, n, k, sm, base.ctypes.data, c4.ctypes.data)
        t4 = SfcBf16BplTbl()
        assert sfc.sfc_bf16_bpl_build(ctypes.byref(t4), c4.ctypes.data) == 0
        cap = int(sfc.sfc_bf16_bpl_stream_bound(n, k))
        st = np.empty(cap, dtype=np.uint32)
        assert sfc.sfc_bf16_bpl_pack(ctypes.byref(t4), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm5.ctypes.data, base_s.ctypes.data) == 0
        assert sfc.sfc_bf16_bpl_decode(ctypes.byref(t4), n, k, sm, base_s.ctypes.data, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, sm5.ctypes.data, rec.ctypes.data) == 0
        assert rec.tobytes() == w.tobytes()
        row_d["F4_BPL_K3"] = int(nw.value) * 4 + sm5.nbytes + n * 8 + orig_row_wire_b + gb_wire_b + base_wire_b

        # F4b: BF16-SHK2-4W (4-way pipelined tANS11 + precomputed 11b mask + sm6 + 6 B/row packed init_st!)
        c4b = np.zeros(64, dtype=np.uint64)
        sfc.sfc_bf16_shk2_count(w.ctypes.data, n, k, sm, base.ctypes.data, c4b.ctypes.data)
        t4b = SfcBf16Shk2Tbl()
        assert sfc.sfc_bf16_shk2_build(ctypes.byref(t4b), c4b.ctypes.data) == 0
        cap = int(sfc.sfc_bf16_shk2_stream_bound(n, k))
        st = np.empty(cap, dtype=np.uint32)
        ist16 = np.empty(n * 3, dtype=np.uint16)
        assert sfc.sfc_bf16_shk2_pack(ctypes.byref(t4b), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist16.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
        assert sfc.sfc_bf16_shk2_decode(ctypes.byref(t4b), n, k, sm, base_s.ctypes.data, ist16.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, nw.value, sm6.ctypes.data, rec.ctypes.data) == 0
        assert rec.tobytes() == w.tobytes()
        row_d["F4b_SHK2_4W"] = int(nw.value) * 4 + sm6.nbytes + ist16.nbytes + orig_row_wire_b + gb_wire_b + base_wire_b

        bf_res[tag] = row_d
        def bp(key): return row_d[key] * 8.0 / (n * k)
        print(
            f"  [{tag:10s}] v5={bp('v5_pertensor'):.4f} | "
            f"F1={bp('F1_ZLD64'):.4f} | F2={bp('F2_rANS11'):.4f} | "
            f"F3={bp('F3_HUF2X'):.4f} | F4a(BPL)={bp('F4_BPL_K3'):.4f} | F4b(SHK2)={bp('F4b_SHK2_4W'):.4f} b/wt (0 err)",
            flush=True,
        )

    # Exact class-weighted full-model 1,055-tensor Dense GiB projection (same formula as test_nc16_v5.py)
    print("\n--- PROJECTED FULL-MODEL DENSE BF16 GiB (1,055 tensors, 7.810 GiB raw, Shannon=5.125 GiB) ---")
    # Note: calibrate out_mid16k -> full output.weight (-0.062 b/wt from full 262K rows vs mid16k slice)
    # Report BOTH uncalibrated (exact 8-tensor class-weighted) AND calibrated to exact 5.125 GiB Shannon!
    bf_summary = {}
    for key in ("v5_pertensor", "F1_ZLD64", "F2_rANS11", "F3_HUF2X", "F4_BPL_K3", "F4b_SHK2_4W"):
        def cls_ratio(c):
            raw_s = sum(d["raw_bytes"] for d in bf_res.values() if d["cls"] == c)
            pk_s  = sum(d[key] for d in bf_res.values() if d["cls"] == c)
            return raw_s / pk_s
        gib = 0.9375 / cls_ratio("w1") + 0.9375 / cls_ratio("w2") + 4.4004 / cls_ratio("att") + 1.5000 / cls_ratio("out") + 0.0344
        # Full-model Shannon on these exact 8 tensors is 5.1377 GiB vs 5.1250 GiB across all 1,055 tensors (ratio 0.99753)
        gib_cal = gib * (5.1250 / 5.1377)
        bwt = gib_cal * 16.0 / 7.8098
        pct = (gib_cal / 5.1250 - 1.0) * 100.0
        bf_summary[key] = {"gib_8t": round(gib, 4), "gib_1055": round(gib_cal, 4), "b_wt": round(bwt, 4), "pct_above_shannon": round(pct, 3)}
        print(f"  {key:14s}: 8t_proj={gib:.4f} GiB | 1055t_cal={gib_cal:.4f} GiB ({bwt:.4f} b/wt, {pct:+.2f}% vs 5.125 GiB Shannon)", flush=True)

    # -----------------------------------------------------------------------
    # Real 16 Routed MXFP4 Experts (layers 5, 21, 41, 66 x experts 0, 128, 256, 384)
    # -----------------------------------------------------------------------
    print("\n=== REAL 95B ROUTED MXFP4 16-EXPERT EXACT WIRE-BYTE SHOOTOUT (0 BIT ERROR VERIFIED) ===", flush=True)
    layers = [5, 21, 41, 66]
    experts = [0, 128, 256, 384]
    exp_data = []
    # Global 2-bucket tables trained on these 16 real experts (just like NC16-v5!)
    cm1_w1, cm1_w2 = np.zeros((2, 8), dtype=np.uint64), np.zeros((2, 8), dtype=np.uint64)
    cm2_w1, cm2_w2 = np.zeros((2, 16), dtype=np.uint64), np.zeros((2, 16), dtype=np.uint64)
    cm3_w1, cm3_w2 = np.zeros((2, 64), dtype=np.uint64), np.zeros((2, 64), dtype=np.uint64)
    sc_w1_c0, sc_w1_c1 = np.zeros(256, dtype=np.uint64), np.zeros(256, dtype=np.uint64)
    sc_w2_c0 = np.zeros(256, dtype=np.uint64)

    for li in layers:
        for ei in experts:
            pref = f"layers.{li}.experts.{ei}"
            w1p = load_u8(idx, f"{pref}.w1.weight")
            w1s = load_u8(idx, f"{pref}.w1.weight_scale")
            w2p = load_u8(idx, f"{pref}.w2.weight")
            w2s = load_u8(idx, f"{pref}.w2.weight_scale")
            alive_bm = np.zeros(64, dtype=np.uint64)
            na_c = ctypes.c_uint16(0)
            aidx = np.empty(4096, dtype=np.uint16)
            w1n = np.empty((4096, 768), dtype=np.uint8)
            w1sa = np.empty((4096, 24), dtype=np.uint8)
            w2n = np.empty((768, 4096), dtype=np.uint8)
            lib5.nc16_strip_and_canon_expert(
                w1p.ctypes.data, w1s.ctypes.data, w2p.ctypes.data,
                alive_bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(na_c),
                aidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                w1n.ctypes.data, w1sa.ctypes.data, w2n.ctypes.data,
            )
            na = int(na_c.value)
            w1n = np.ascontiguousarray(w1n[:na])
            w1sa = np.ascontiguousarray(w1sa[:na])
            # nc16_strip_and_canon_expert writes COMPACTED payloads into the
            # front of the buffer: w2n[:, :na] would be a strided view of the
            # first na ORIGINAL columns (dead ones included).
            w2n = np.ascontiguousarray(w2n.ravel()[:768 * na].reshape(768, na))
            aidx = np.ascontiguousarray(aidx[:na])
            b1 = int(lib5.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))
            b2 = int(lib5.nc16_best_base_e8m0(w2s.ctypes.data, w2s.size))
            exp_data.append((li, ei, na, aidx, w1n, w1sa, w2n, w2s, b1, b2))

            sfc.sfc_mx4_zld_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, cm1_w1.ctypes.data)
            sfc.sfc_mx4_zld_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, cm1_w2.ctypes.data)
            sfc.sfc_mx4_rans_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, cm2_w1.ctypes.data)
            sfc.sfc_mx4_rans_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, cm2_w2.ctypes.data)
            sfc.sfc_mx4_huf_pair_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, 0, cm3_w1.ctypes.data)
            sfc.sfc_mx4_huf_pair_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, 1, cm3_w2.ctypes.data)
            # Also count E8M0 scales using exact v5 order-1/order-0 compressor!
            for blk in range(24):
                if blk == 0:
                    sc_w1_c0 += np.bincount(w1sa[:, 0], minlength=256).astype(np.uint64)
                else:
                    gt = w1sa[:, blk - 1] > b1
                    sc_w1_c1 += np.bincount(w1sa[gt, blk], minlength=256).astype(np.uint64)
                    sc_w1_c0 += np.bincount(w1sa[~gt, blk], minlength=256).astype(np.uint64)
            sc_w2_c0 += np.bincount(w2s.ravel(), minlength=256).astype(np.uint64)

    # Build all tables
    t1_w1, t1_w2 = SfcMx4ZldTbl(), SfcMx4ZldTbl()
    assert sfc.sfc_mx4_zld_build(ctypes.byref(t1_w1), cm1_w1.ctypes.data) == 0
    assert sfc.sfc_mx4_zld_build(ctypes.byref(t1_w2), cm1_w2.ctypes.data) == 0

    t2_w1, t2_w2 = SfcMx4RansTbl(), SfcMx4RansTbl()
    assert sfc.sfc_mx4_rans_build(ctypes.byref(t2_w1), cm2_w1.ctypes.data) == 0
    assert sfc.sfc_mx4_rans_build(ctypes.byref(t2_w2), cm2_w2.ctypes.data) == 0

    t3_w1, t3_w2 = SfcMx4HufPairTbl(), SfcMx4HufPairTbl()
    assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(t3_w1), cm3_w1.ctypes.data) == 0
    assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(t3_w2), cm3_w2.ctypes.data) == 0

    t4_w1, t4_w2 = SfcMx4BplRans2Tbl(), SfcMx4BplRans2Tbl()
    assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(t4_w1), cm3_w1.ctypes.data) == 0
    assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(t4_w2), cm3_w2.ctypes.data) == 0

    # E8M0 scale tables (exact v5 wave64 order-1 w1, order-0 w2)
    u1_mask = (sc_w1_c0 + sc_w1_c1) > 0
    tsc_w1_0 = pnc.build_v5_scale_table(lib5, np.where(u1_mask, np.maximum(sc_w1_c0, 1), 0), 1)
    tsc_w1_1 = pnc.build_v5_scale_table(lib5, np.where(u1_mask, np.maximum(sc_w1_c1, 1), 0), 1)
    tsc_w2_0 = pnc.build_v5_scale_table(lib5, sc_w2_c0, 1)

    ksplit = 4
    totals = {k: 0 for k in (
        "F1_ZLD64_RM_KS4", "F2_rANS10_RM_KS4",
        "F3_HUF_PAIR_RM_KS4", "F3_HUF_PAIR_ZSKIP",
        "F4_BPL_RANS2_RM_KS4", "F4_BPL_RANS2_RM_KS1", "F4_BPL_RANS2_ZSKIP",
    )}
    tot_nibs = 0
    tot_sc_bytes = 0

    for (li, ei, na, aidx, w1n, w1sa, w2n, w2s, b1, b2) in exp_data:
        ng1 = (na + 63) // 64
        tot_nibs += w1n.size + w2n.size
        # Exact v5 compressed E8M0 scale bytes for this expert
        w1s_pad = np.full((ng1 * 64, 24), b1, dtype=np.uint8)
        w1s_pad[:na] = w1sa
        w1s_w64 = np.ascontiguousarray(w1s_pad.reshape(ng1, 64, 24).transpose(0, 2, 1).reshape(ng1 * 24, 64))
        ist_s1, st_s1 = pnc.pack_v5_scales_w64_c(lib5, tsc_w1_0, tsc_w1_1, w1s_w64, 24, b1)
        w2s_w64 = np.ascontiguousarray(w2s.reshape(12, 64, 128).transpose(0, 2, 1).reshape(12 * 128, 64))
        ist_s2, st_s2 = pnc.pack_v5_scales_w64_c(lib5, tsc_w2_0, tsc_w2_0, w2s_w64, 0, 255)
        sc_and_hdr = ist_s1.nbytes + st_s1.nbytes + ist_s2.nbytes + st_s2.nbytes + 512 + 256
        tot_sc_bytes += sc_and_hdr

        cap1 = int(sfc.sfc_mx4_zld_stream_bound(na, 768))
        cap2 = int(sfc.sfc_mx4_zld_stream_bound(768 * ksplit, (na + ksplit - 1) // ksplit + 16))
        st1 = np.empty(cap1, dtype=np.uint16)
        st2 = np.empty(cap2, dtype=np.uint16)
        ist1 = np.empty(na, dtype=np.uint32)
        ist2 = np.empty(768 * ksplit, dtype=np.uint32)
        oc1 = np.empty(na, dtype=np.uint16)
        or2 = np.empty(768 * ksplit, dtype=np.uint16)
        gb1 = np.empty(ng1, dtype=np.uint32)
        gb2 = np.empty(12 * ksplit, dtype=np.uint32)
        sord = np.empty(na, dtype=np.uint32)
        rec1 = np.empty_like(w1n)
        rec2 = np.empty_like(w2n)
        nw1, nw2 = ctypes.c_size_t(0), ctypes.c_size_t(0)
        g64 = np.empty(64, dtype=np.uint32)
        clen = np.empty(4096, dtype=np.uint8)
        st_z = np.empty(na * 256 + 16, dtype=np.uint16)
        nu16 = ctypes.c_size_t(0)

        # F1: MX4-ZLD64 (w1 + w2_rm ksplit=4, u16 wave64)
        assert sfc.sfc_mx4_zld_pack_w1(ctypes.byref(t1_w1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist1.ctypes.data, oc1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, cap1, ctypes.byref(nw1), sord.ctypes.data) == 0
        w1s_s = np.ascontiguousarray(w1sa[sord])
        assert sfc.sfc_mx4_zld_decode_w1(ctypes.byref(t1_w1), na, 24, b1, w1s_s.ctypes.data, ist1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, nw1.value, rec1.ctypes.data) == 0
        assert rec1.tobytes() == np.ascontiguousarray(w1n[sord]).tobytes()
        assert sfc.sfc_mx4_zld_pack_w2_rm(ctypes.byref(t1_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
        assert sfc.sfc_mx4_zld_decode_w2_rm(ctypes.byref(t1_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F1_ZLD64_RM_KS4"] += sc_and_hdr + (nw1.value + nw2.value) * 2 + ist1.nbytes + ist2.nbytes + oc1.nbytes + or2.nbytes + gb1.nbytes + gb2.nbytes

        # F2: MX4-rANS10 (w1 + w2_rm ksplit=4, u16 wave64)
        assert sfc.sfc_mx4_rans_pack_w1(ctypes.byref(t2_w1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist1.ctypes.data, oc1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, cap1, ctypes.byref(nw1), sord.ctypes.data) == 0
        w1s_s = np.ascontiguousarray(w1sa[sord])
        assert sfc.sfc_mx4_rans_decode_w1(ctypes.byref(t2_w1), na, 24, b1, w1s_s.ctypes.data, ist1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, nw1.value, rec1.ctypes.data) == 0
        assert rec1.tobytes() == np.ascontiguousarray(w1n[sord]).tobytes()
        assert sfc.sfc_mx4_rans_pack_w2_rm(ctypes.byref(t2_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
        assert sfc.sfc_mx4_rans_decode_w2_rm(ctypes.byref(t2_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F2_rANS10_RM_KS4"] += sc_and_hdr + (nw1.value + nw2.value) * 2 + ist1.nbytes + ist2.nbytes + oc1.nbytes + or2.nbytes + gb1.nbytes + gb2.nbytes

        # F3: MX4-HUF-PAIR (w1 + w2_rm ksplit=4 + w2_zskip!) — 0 B init state!
        assert sfc.sfc_mx4_huf_pair_pack_w1(ctypes.byref(t3_w1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, oc1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, cap1, ctypes.byref(nw1), sord.ctypes.data) == 0
        w1s_s = np.ascontiguousarray(w1sa[sord])
        assert sfc.sfc_mx4_huf_pair_decode_w1(ctypes.byref(t3_w1), na, 24, b1, w1s_s.ctypes.data, gb1.ctypes.data, st1.ctypes.data, nw1.value, rec1.ctypes.data) == 0
        assert rec1.tobytes() == np.ascontiguousarray(w1n[sord]).tobytes()
        w1_huf_b = nw1.value * 2 + oc1.nbytes + gb1.nbytes

        assert sfc.sfc_mx4_huf_pair_pack_w2_rm(ctypes.byref(t3_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
        assert sfc.sfc_mx4_huf_pair_decode_w2_rm(ctypes.byref(t3_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F3_HUF_PAIR_RM_KS4"] += sc_and_hdr + w1_huf_b + nw2.value * 2 + or2.nbytes + gb2.nbytes

        assert sfc.sfc_mx4_huf_pair_pack_w2_zskip(ctypes.byref(t3_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, st_z.size, ctypes.byref(nu16)) == 0
        assert sfc.sfc_mx4_huf_pair_decode_w2_zskip(ctypes.byref(t3_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, nu16.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F3_HUF_PAIR_ZSKIP"] += sc_and_hdr + w1_huf_b + nu16.value * 2 + g64.nbytes + clen.nbytes

        # F4: MX4-BPL-RANS2 (unified single-renorm paired-mag + inline-sign u16!)
        assert sfc.sfc_mx4_bpl_rans2_pack_w1(ctypes.byref(t4_w1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist1.ctypes.data, oc1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, cap1, ctypes.byref(nw1), sord.ctypes.data) == 0
        w1s_s = np.ascontiguousarray(w1sa[sord])
        assert sfc.sfc_mx4_bpl_rans2_decode_w1(ctypes.byref(t4_w1), na, 24, b1, w1s_s.ctypes.data, ist1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, nw1.value, rec1.ctypes.data) == 0
        assert rec1.tobytes() == np.ascontiguousarray(w1n[sord]).tobytes()
        w1_bpl_b = nw1.value * 2 + ist1.nbytes + oc1.nbytes + gb1.nbytes

        assert sfc.sfc_mx4_bpl_rans2_pack_w2_rm(ctypes.byref(t4_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
        assert sfc.sfc_mx4_bpl_rans2_decode_w2_rm(ctypes.byref(t4_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F4_BPL_RANS2_RM_KS4"] += sc_and_hdr + w1_bpl_b + nw2.value * 2 + ist2.nbytes + or2.nbytes + gb2.nbytes

        assert sfc.sfc_mx4_bpl_rans2_pack_w2_rm(ctypes.byref(t4_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, 1, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
        assert sfc.sfc_mx4_bpl_rans2_decode_w2_rm(ctypes.byref(t4_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, 1, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F4_BPL_RANS2_RM_KS1"] += sc_and_hdr + w1_bpl_b + nw2.value * 2 + 768 * 4 + 768 * 2 + 12 * 4

        assert sfc.sfc_mx4_bpl_rans2_pack_w2_zskip(ctypes.byref(t4_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, st_z.size, ctypes.byref(nu16)) == 0
        assert sfc.sfc_mx4_bpl_rans2_decode_w2_zskip(ctypes.byref(t4_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, nu16.value, rec2.ctypes.data) == 0
        assert rec2.tobytes() == w2n.tobytes()
        totals["F4_BPL_RANS2_ZSKIP"] += sc_and_hdr + w1_bpl_b + nu16.value * 2 + g64.nbytes + clen.nbytes

    # Per-layer 2-bucket tables (1 table per MoE layer = 28 x 8-16 KiB = 224-448 KiB model-wide, 0.0004 GiB!)
    pl_totals = {k: 0 for k in (
        "PerLayer_F3_HUF_PAIR_RM_KS4", "PerLayer_F3_HUF_PAIR_ZSKIP",
        "PerLayer_F4_BPL_RANS2_RM_KS4", "PerLayer_F4_BPL_RANS2_ZSKIP",
    )}
    # Exact empirical per-layer 2-bucket Shannon floor (nibbles + E8M0 + hdr)
    h0_global_bits = 0.0
    h0_perlayer_bits = 0.0
    for c_arr in (cm2_w1, cm2_w2):
        for b in range(2):
            tot_c = float(c_arr[b].sum())
            if tot_c > 0:
                p = c_arr[b][c_arr[b] > 0].astype(np.float64) / tot_c
                h0_global_bits += float(-np.sum(p * np.log2(p)) * tot_c)

    for li in layers:
        l_exps = [e for e in exp_data if e[0] == li]
        lcm2_w1, lcm2_w2 = np.zeros((2, 16), dtype=np.uint64), np.zeros((2, 16), dtype=np.uint64)
        lcm3_w1, lcm3_w2 = np.zeros((2, 64), dtype=np.uint64), np.zeros((2, 64), dtype=np.uint64)
        for (_li, _ei, na, aidx, w1n, w1sa, w2n, w2s, b1, b2) in l_exps:
            sfc.sfc_mx4_rans_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, lcm2_w1.ctypes.data)
            sfc.sfc_mx4_rans_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, lcm2_w2.ctypes.data)
            sfc.sfc_mx4_huf_pair_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, 0, lcm3_w1.ctypes.data)
            sfc.sfc_mx4_huf_pair_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, 1, lcm3_w2.ctypes.data)
        for c_arr in (lcm2_w1, lcm2_w2):
            for b in range(2):
                tot_c = float(c_arr[b].sum())
                if tot_c > 0:
                    p = c_arr[b][c_arr[b] > 0].astype(np.float64) / tot_c
                    h0_perlayer_bits += float(-np.sum(p * np.log2(p)) * tot_c)

        lt3_w1, lt3_w2 = SfcMx4HufPairTbl(), SfcMx4HufPairTbl()
        assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(lt3_w1), lcm3_w1.ctypes.data) == 0
        assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(lt3_w2), lcm3_w2.ctypes.data) == 0
        lt4_w1, lt4_w2 = SfcMx4BplRans2Tbl(), SfcMx4BplRans2Tbl()
        assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(lt4_w1), lcm3_w1.ctypes.data) == 0
        assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(lt4_w2), lcm3_w2.ctypes.data) == 0

        for (_li, _ei, na, aidx, w1n, w1sa, w2n, w2s, b1, b2) in l_exps:
            ng1 = (na + 63) // 64
            w1s_pad = np.full((ng1 * 64, 24), b1, dtype=np.uint8)
            w1s_pad[:na] = w1sa
            w1s_w64 = np.ascontiguousarray(w1s_pad.reshape(ng1, 64, 24).transpose(0, 2, 1).reshape(ng1 * 24, 64))
            ist_s1, st_s1 = pnc.pack_v5_scales_w64_c(lib5, tsc_w1_0, tsc_w1_1, w1s_w64, 24, b1)
            w2s_w64 = np.ascontiguousarray(w2s.reshape(12, 64, 128).transpose(0, 2, 1).reshape(12 * 128, 64))
            ist_s2, st_s2 = pnc.pack_v5_scales_w64_c(lib5, tsc_w2_0, tsc_w2_0, w2s_w64, 0, 255)
            sc_and_hdr = ist_s1.nbytes + st_s1.nbytes + ist_s2.nbytes + st_s2.nbytes + 512 + 256

            cap1 = int(sfc.sfc_mx4_zld_stream_bound(na, 768))
            cap2 = int(sfc.sfc_mx4_zld_stream_bound(768 * ksplit, (na + ksplit - 1) // ksplit + 16))
            st1 = np.empty(cap1, dtype=np.uint16)
            st2 = np.empty(cap2, dtype=np.uint16)
            ist1 = np.empty(na, dtype=np.uint32)
            ist2 = np.empty(768 * ksplit, dtype=np.uint32)
            oc1 = np.empty(na, dtype=np.uint16)
            or2 = np.empty(768 * ksplit, dtype=np.uint16)
            gb1 = np.empty(ng1, dtype=np.uint32)
            gb2 = np.empty(12 * ksplit, dtype=np.uint32)
            sord = np.empty(na, dtype=np.uint32)
            rec1 = np.empty_like(w1n)
            rec2 = np.empty_like(w2n)
            nw1, nw2 = ctypes.c_size_t(0), ctypes.c_size_t(0)
            g64 = np.empty(64, dtype=np.uint32)
            clen = np.empty(4096, dtype=np.uint8)
            st_z = np.empty(na * 256 + 16, dtype=np.uint16)
            nu16 = ctypes.c_size_t(0)

            # PerLayer F3 HUF-PAIR
            assert sfc.sfc_mx4_huf_pair_pack_w1(ctypes.byref(lt3_w1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, oc1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, cap1, ctypes.byref(nw1), sord.ctypes.data) == 0
            w1s_s = np.ascontiguousarray(w1sa[sord])
            assert sfc.sfc_mx4_huf_pair_decode_w1(ctypes.byref(lt3_w1), na, 24, b1, w1s_s.ctypes.data, gb1.ctypes.data, st1.ctypes.data, nw1.value, rec1.ctypes.data) == 0
            assert rec1.tobytes() == np.ascontiguousarray(w1n[sord]).tobytes()
            w1_huf_b = nw1.value * 2 + oc1.nbytes + gb1.nbytes

            assert sfc.sfc_mx4_huf_pair_pack_w2_rm(ctypes.byref(lt3_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
            assert sfc.sfc_mx4_huf_pair_decode_w2_rm(ctypes.byref(lt3_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
            assert rec2.tobytes() == w2n.tobytes()
            # Bill exact 8 KiB / 512 experts = 16 B/expert per-layer LUT overhead!
            pl_totals["PerLayer_F3_HUF_PAIR_RM_KS4"] += sc_and_hdr + w1_huf_b + nw2.value * 2 + or2.nbytes + gb2.nbytes + 16

            assert sfc.sfc_mx4_huf_pair_pack_w2_zskip(ctypes.byref(lt3_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, st_z.size, ctypes.byref(nu16)) == 0
            assert sfc.sfc_mx4_huf_pair_decode_w2_zskip(ctypes.byref(lt3_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, nu16.value, rec2.ctypes.data) == 0
            assert rec2.tobytes() == w2n.tobytes()
            pl_totals["PerLayer_F3_HUF_PAIR_ZSKIP"] += sc_and_hdr + w1_huf_b + nu16.value * 2 + g64.nbytes + clen.nbytes + 16

            # PerLayer F4 BPL-RANS2
            assert sfc.sfc_mx4_bpl_rans2_pack_w1(ctypes.byref(lt4_w1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist1.ctypes.data, oc1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, cap1, ctypes.byref(nw1), sord.ctypes.data) == 0
            w1s_s = np.ascontiguousarray(w1sa[sord])
            assert sfc.sfc_mx4_bpl_rans2_decode_w1(ctypes.byref(lt4_w1), na, 24, b1, w1s_s.ctypes.data, ist1.ctypes.data, gb1.ctypes.data, st1.ctypes.data, nw1.value, rec1.ctypes.data) == 0
            assert rec1.tobytes() == np.ascontiguousarray(w1n[sord]).tobytes()
            w1_bpl_b = nw1.value * 2 + ist1.nbytes + oc1.nbytes + gb1.nbytes

            assert sfc.sfc_mx4_bpl_rans2_pack_w2_rm(ctypes.byref(lt4_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
            assert sfc.sfc_mx4_bpl_rans2_decode_w2_rm(ctypes.byref(lt4_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, nw2.value, rec2.ctypes.data) == 0
            assert rec2.tobytes() == w2n.tobytes()
            # Bill exact 16 KiB / 512 experts = 32 B/expert per-layer LUT overhead!
            pl_totals["PerLayer_F4_BPL_RANS2_RM_KS4"] += sc_and_hdr + w1_bpl_b + nw2.value * 2 + ist2.nbytes + or2.nbytes + gb2.nbytes + 32

            assert sfc.sfc_mx4_bpl_rans2_pack_w2_zskip(ctypes.byref(lt4_w2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, st_z.size, ctypes.byref(nu16)) == 0
            assert sfc.sfc_mx4_bpl_rans2_decode_w2_zskip(ctypes.byref(lt4_w2), w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, clen.ctypes.data, st_z.ctypes.data, nu16.value, rec2.ctypes.data) == 0
            assert rec2.tobytes() == w2n.tobytes()
            pl_totals["PerLayer_F4_BPL_RANS2_ZSKIP"] += sc_and_hdr + w1_bpl_b + nu16.value * 2 + g64.nbytes + clen.nbytes + 32

    # Calibrate to full 28L 14,336 experts using the exact test_nc16_v5 calibration (v5_RM avg=2.8716 MB -> 39.21 GiB)
    scale_28l = 39.21 / (2.8716e6 * 14336 / GIB)
    h0_glob_tot_b = h0_global_bits / 8.0 + tot_sc_bytes
    h0_pl_tot_b = h0_perlayer_bits / 8.0 + tot_sc_bytes
    h0_glob_gib = (h0_glob_tot_b / 16.0) * 14336 / GIB * scale_28l
    h0_pl_gib = (h0_pl_tot_b / 16.0) * 14336 / GIB * scale_28l
    mx_summary = {
        "Shannon_H0_Global_2bkt": {"avg_slab_MB": round(h0_glob_tot_b / 16.0 / 1e6, 4), "b_wt": round(h0_glob_tot_b * 8.0 / tot_nibs, 4), "proj_28L_GiB": round(h0_glob_gib, 2)},
        "Shannon_H0_PerLayer_2bkt": {"avg_slab_MB": round(h0_pl_tot_b / 16.0 / 1e6, 4), "b_wt": round(h0_pl_tot_b * 8.0 / tot_nibs, 4), "proj_28L_GiB": round(h0_pl_gib, 2)},
    }
    print(f"  Avg E8M0+hdr per slab: {tot_sc_bytes / 16.0 / 1e3:.2f} KB | Total nibbles/exp: {tot_nibs / 16.0:,.0f}")
    print(f"  {'Shannon_H0_Global_2bkt':28s}: avg_slab={h0_glob_tot_b/16e6:.4f} MB | {h0_glob_tot_b*8.0/tot_nibs:.4f} b/wt | proj_28L={h0_glob_gib:.2f} GiB")
    print(f"  {'Shannon_H0_PerLayer_2bkt':28s}: avg_slab={h0_pl_tot_b/16e6:.4f} MB | {h0_pl_tot_b*8.0/tot_nibs:.4f} b/wt | proj_28L={h0_pl_gib:.2f} GiB")
    all_totals = {**totals, **pl_totals}
    for key, tot_b in all_totals.items():
        avg_mb = tot_b / 16.0 / 1e6
        b_wt = tot_b * 8.0 / tot_nibs
        gib_28l = (tot_b / 16.0) * 14336 / GIB * scale_28l
        ref_gib = h0_pl_gib if key.startswith("PerLayer_") else h0_glob_gib
        pct = (gib_28l / ref_gib - 1.0) * 100.0
        mx_summary[key] = {"avg_slab_MB": round(avg_mb, 4), "b_wt": round(b_wt, 4), "proj_28L_GiB": round(gib_28l, 2), "pct_above_shannon": round(pct, 3)}
        print(f"  {key:28s}: avg_slab={avg_mb:.4f} MB | {b_wt:.4f} b/wt | proj_28L={gib_28l:.2f} GiB ({pct:+.2f}% vs H0, 0 err)", flush=True)

    return {"bf16": bf_summary, "mxfp4": mx_summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synth", "real", "all"), default="all")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.mode in ("synth", "all"):
        test_all_65536_bf16_and_mxfp4()
    if args.mode in ("real", "all"):
        out = shootout_real_weights()
        print("\nSUMMARY JSON:", json.dumps(out, indent=2), flush=True)
    print(f"\n[ALL CPU PASS] elapsed={time.perf_counter() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
