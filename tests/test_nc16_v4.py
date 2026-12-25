#!/usr/bin/env python3
"""Comprehensive verification & benchmark suite for NC16-v4 codec and GPU kernels.

Covers:
  1. CPU synthetic edge-case round-trips (0 bit error):
       - Dense BF16 v4 escape-symbol + length-sorted wave64 (incl. all 256 exps, non-mult-64 N)
       - Wave64 E8M0 scale tANS
       - Routed MXFP4 v4 dual-bucket table_log=9 w1 + W2-ZSKIP-1L + W2-ROWMAJOR
  2. CPU real NemoChonk-Nano .nc16 v4 subset archive round-trips (both zskip1l & rowmajor):
       - All 4 dense BF16 classes (attn_gdp, ffn_w1, ffn_w2, output_head) + 1D raw
       - 16 real experts across 4 MoE layers (5, 21, 41, 66)
       - 0 byte mismatches across weights, scales, alive_bitmap, CRC32, and exact matvec
       - Full-model size & hot dense RAM projection vs v3 baseline
  3. Live gfx1151 GPU parity (--sanitizer=all, vs PyTorch ref):
       - nc16_tans_bf16_v4_decode (exact 0.0 binary match)
       - nc16_tans_bf16_v4 fused GEMV on real shared_experts.w1 & w2 (add_flag=0/1)
       - nc16_tans_e8m0_v4_decode (exact 0 byte diff on batched real scales)
       - nc16_tans_mxfp4_v4_w1 + nc16_tans_mxfp4_v4_w2_zskip + combine on 10 real experts
       - nc16_tans_mxfp4_v4_w2_rm + combine on 10 real experts
  4. Live gfx1151 GPU throughput benchmark (loom-benchmark) vs v3 baseline.

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_v4.py --mode cpu
  /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_v4.py --mode gpu
  /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_v4.py --mode bench
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "kernels" / "gpu"
sys.path.insert(0, str(REPO_ROOT / "packer"))
sys.path.insert(0, str(KERNELS_DIR))

import pack_nc16 as pnc  # noqa: E402
import tans_ref as ref  # noqa: E402

LOOM_TOOLS = Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_COMPILE = LOOM_TOOLS / "loom-compile" / "loom-compile"
LOOM_RUN = LOOM_TOOLS / "loom-run" / "loom-run"
LOOM_BENCH = LOOM_TOOLS / "loom-benchmark" / "loom-benchmark"

_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def dequant_mxfp4_nib(nib_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    vals = _E2M1_LUT[nib_u8]
    scales = np.ldexp(1.0, scale_u8.astype(np.int32) - 127).astype(np.float32)
    return vals * np.repeat(scales, 32, axis=1)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def clamped_relu2_np(x: np.ndarray) -> np.ndarray:
    pos = np.maximum(x, 0.0)
    clamped = 16.0 * np.tanh(pos * 0.0625)
    return np.where(x > 0.0, clamped * clamped, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. CPU Synthetic Edge-Case Verification
# ---------------------------------------------------------------------------

def test_cpu_synthetic_v4() -> None:
    lib = pnc.load_codec()
    rng = np.random.default_rng(20261225)

    # 1A. Dense BF16 v4 with non-multiple-of-64 N and ALL 256 possible exponents present!
    n, k = 130, 256
    w_f32 = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    w_bf16 = ref.f32_to_bf16_u16(w_f32)
    # Inject every exponent 0..255 at least once to test full-alphabet escape path
    for e in range(256):
        r, c = e // k, e % k
        w_bf16[r, c] = np.uint16((w_bf16[r, c] & 0x807F) | (e << 7))
    w_bf16[1, 0] = np.uint16(0x0000)  # +0.0
    w_bf16[1, 1] = np.uint16(0x8000)  # -0.0

    exps = ((w_bf16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    counts = np.bincount(exps.ravel(), minlength=256).astype(np.uint64)
    tbl = pnc.build_bf16_v4_table(lib, counts, esc_thresh=0.0, min_freq=4)
    assert int(tbl.esc_sym) < 256, "Expected escape symbol when all 256 exponents occur"

    rm2, gb, st, sm = pnc.pack_bf16_v4_c(lib, tbl, w_bf16)
    rec = np.empty_like(w_bf16)
    rc = lib.tans_decode_bf16_v4(
        ctypes.byref(tbl), n, k,
        rm2.ctypes.data, gb.ctypes.data, st.ctypes.data, st.size, sm.ctypes.data,
        rec.ctypes.data,
    )
    assert rc == 0 and np.array_equal(rec, w_bf16), "BF16 v4 synthetic round-trip mismatch!"

    # Also verify rebuild from norm_freq + esc_sym matches LUT bit-for-bit
    tbl2 = pnc.TansBf16V4Table()
    assert lib.tans_bf16_v4_build_from_norm(ctypes.byref(tbl2), tbl.base.norm_freq, tbl.esc_sym) == 0
    assert bytes(tbl2.base.lut_bf16) == bytes(tbl.base.lut_bf16)

    # 1B. Wave64 E8M0 scale tANS
    sc_data = rng.choice([120, 121, 119, 122, 0, 1, 254, 255], size=(300, 64),
                         p=[0.50, 0.45, 0.02, 0.01, 0.005, 0.005, 0.005, 0.005]).astype(np.uint8)
    sc_cnt = np.bincount(sc_data.ravel(), minlength=256).astype(np.uint64)
    sc_tbl = pnc.build_v4_scale_table(lib, sc_cnt, min_freq=1)
    init_st, sc_st = pnc.pack_v4_scales_w64_c(lib, sc_tbl, sc_data)
    dec_sc = np.empty_like(sc_data)
    rc = lib.tans_v4_decode_scales_w64(
        ctypes.byref(sc_tbl), sc_data.shape[0], init_st.ctypes.data,
        sc_st.ctypes.data, sc_st.size, dec_sc.ctypes.data,
    )
    assert rc == 0 and np.array_equal(dec_sc, sc_data), "Wave64 E8M0 scale decode mismatch!"

    # 1C. Routed MXFP4 v4 dual-bucket w1 + W2-ZSKIP-1L + W2-ROWMAJOR (non-mult-64 n_alive)
    na = 3917
    aidx = np.sort(rng.choice(4096, size=na, replace=False)).astype(np.uint16)
    w1n = rng.integers(0, 16, size=(na, 768), dtype=np.uint8)
    w1n[w1n == 8] = 0
    w1s = rng.choice([120, 121, 118, 124], size=(na, 24), p=[0.5, 0.45, 0.025, 0.025]).astype(np.uint8)
    w2n = rng.integers(0, 16, size=(768, na), dtype=np.uint8)
    w2n[w2n == 8] = 0
    w2s = rng.choice([120, 121, 119, 125], size=(768, 128), p=[0.5, 0.45, 0.025, 0.025]).astype(np.uint8)

    b1 = int(lib.nc16_best_base_e8m0(w1s.ctypes.data, w1s.size))
    b2 = int(lib.nc16_best_base_e8m0(w2s.ctypes.data, w2s.size))
    m1 = np.repeat(w1s > b1, 32, axis=1)
    dt1 = pnc.build_v4_dual_table(
        lib,
        np.maximum(np.bincount(w1n[~m1], minlength=16), 1) * (np.arange(16) != 8),
        np.maximum(np.bincount(w1n[m1], minlength=16), 1) * (np.arange(16) != 8),
    )
    m2 = w2s[:, aidx >> 5] > b2
    dt2 = pnc.build_v4_dual_table(
        lib,
        np.maximum(np.bincount(w2n[~m2], minlength=16), 1) * (np.arange(16) != 8),
        np.maximum(np.bincount(w2n[m2], minlength=16), 1) * (np.arange(16) != 8),
    )

    w1_rm2, w1_gb, w1_st, sord = pnc.pack_v4_w1_c(lib, dt1, w1n, w1s, b1, orig_col_map=aidx, inline_scales=0)
    n_grp = (na + 63) // 64
    w1s_pad = np.full((n_grp * 64, 24), b1, dtype=np.uint8)
    w1s_pad[:na] = w1s[sord]
    w1s_coal = np.ascontiguousarray(w1s_pad.reshape(n_grp, 64, 24).transpose(0, 2, 1))
    dn1 = np.empty_like(w1n)
    ds1 = np.empty_like(w1s)
    doc1 = np.empty(na, dtype=np.uint16)
    assert lib.tans_v4_decode_w1_w64_sorted(
        ctypes.byref(dt1), na, 24, b1, 0, w1s_coal.ctypes.data,
        w1_rm2.ctypes.data, w1_gb.ctypes.data, w1_st.ctypes.data, w1_st.size,
        dn1.ctypes.data, ds1.ctypes.data, doc1.ctypes.data,
    ) == 0
    assert np.array_equal(dn1, w1n[sord]) and np.array_equal(ds1, w1s[sord]) and np.array_equal(doc1, aidx[sord])

    co, w2_st_1l = pnc.pack_v4_w2_zskip_1l_c(lib, dt2, w2n, w2s, aidx, b2)
    dw2 = np.empty_like(w2n)
    assert lib.tans_v4_decode_w2_zskip_1l(
        ctypes.byref(dt2), w2s.ctypes.data, aidx.ctypes.data, na, b2,
        co.ctypes.data, w2_st_1l.ctypes.data, w2_st_1l.size, dw2.ctypes.data,
    ) == 0
    assert np.array_equal(dw2, w2n), "W2-ZSKIP-1L synthetic round-trip mismatch!"

    w2_rm2, w2_gb, w2_st_rm = pnc.pack_v4_w2_rm_c(lib, dt2, w2n, w2s, aidx, b2)
    dw2_rm = np.empty_like(w2n)
    assert lib.tans_v4_decode_w2_rm_w64(
        ctypes.byref(dt2), w2s.ctypes.data, aidx.ctypes.data, na, b2,
        w2_rm2.ctypes.data, w2_gb.ctypes.data, w2_st_rm.ctypes.data, w2_st_rm.size, dw2_rm.ctypes.data,
    ) == 0
    assert np.array_equal(dw2_rm, w2n), "W2-ROWMAJOR synthetic round-trip mismatch!"
    print("[PASS] test_cpu_synthetic_v4 (0 bit error across BF16-v4 all-256-exp, E8M0-w64, w1-v4, w2-zskip1l, w2-rm)")


# ---------------------------------------------------------------------------
# 2. CPU Real-Weight .nc16 v4 Archive Verification + Full-Model Projection
# ---------------------------------------------------------------------------

def read_nc16_v4_tables(lib: ctypes.CDLL, f, hdr: pnc.Nc16GlobalHeader) -> List:
    f.seek(hdr.tans_tables_offset)
    tables = []
    hdr_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
    for tid in range(hdr.tans_tables_count):
        th = pnc.Nc16TansTableHdr.from_buffer_copy(f.read(hdr_sz))
        assert th.table_id == tid
        assert th.dtable_bytes == pnc.NC16_LUT_BYTES == 4096
        lut = f.read(th.dtable_bytes)
        assert pnc.crc32_bytes(lib, bytes(th.norm_freq) + lut) == th.crc32
        pad_len = pnc.align_up(hdr_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN) - (hdr_sz + th.dtable_bytes)
        if pad_len:
            f.read(pad_len)

        if th.flags & pnc.NC16_TANS_FLAG_BF16_EXP_ESC:
            tbl = pnc.TansBf16V4Table()
            esc = int(th.reserved[0])
            assert lib.tans_bf16_v4_build_from_norm(ctypes.byref(tbl), th.norm_freq, esc) == 0
            assert bytes(tbl.base.lut_bf16) == lut
            tables.append(tbl)
        elif th.flags & pnc.NC16_TANS_FLAG_MXFP4_DUAL9:
            dtbl = pnc.TansV4DualTable()
            assert lib.tans_v4_build_dual_from_norm(ctypes.byref(dtbl), th.norm_freq) == 0
            assert bytes(dtbl.lut_combined) == lut
            tables.append(dtbl)
        elif th.flags & pnc.NC16_TANS_FLAG_E8M0_SC9:
            stbl = pnc.TansV4Table()
            assert lib.tans_v4_build_table_from_norm(ctypes.byref(stbl), th.norm_freq, th.alphabet_size, 0) == 0
            assert bytes(stbl.lut) == lut[: pnc.NC16_V4_TABLE_SIZE * 4]
            tables.append(stbl)
        else:
            tbl = pnc.TansTable()
            assert lib.tans_build_table(ctypes.byref(tbl), th.norm_freq, th.alphabet_size, th.table_log) == 0
            tables.append(tbl)
    return tables


def verify_v4_archive(nc16_path: str, model_dir: str, tensor_max_rows: Dict[str, int]) -> dict:
    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(model_dir)
    rng = np.random.default_rng(7)
    res = {"dense_checked": 0, "experts_checked": 0, "byte_mismatches": 0, "max_matvec_err": 0.0, "dense_sizes": {}}

    with open(nc16_path, "rb") as f:
        hdr = pnc.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
        assert bytes(hdr.magic) == pnc.NC16_MAGIC
        assert hdr.version == pnc.NC16_VERSION_V4 == 4
        saved_crc = hdr.header_crc32
        hdr.header_crc32 = 0
        assert pnc.crc32_bytes(lib, bytes(hdr)) == saved_crc
        assert bytes(hdr.model_sha256) == idx.index_sha256

        tables = read_nc16_v4_tables(lib, f, hdr)

        # Verify ALL dense tensors bit-for-bit
        f.seek(hdr.dense_toc_offset)
        dense_descs = [pnc.Nc16TensorDesc.from_buffer_copy(f.read(128)) for _ in range(hdr.dense_toc_count)]
        for td in dense_descs:
            name = td.name.decode("utf-8")
            _p, _ao, dt_str, orig_shape, _o0, _o1 = idx.tensors[name]
            if name in tensor_max_rows and len(orig_shape) == 2:
                mr = min(int(tensor_max_rows[name]), int(orig_shape[0]))
                eb = 2 if dt_str == "BF16" else 4
                orig_raw = idx.read_range(name, 0, mr * orig_shape[1] * eb)
                shape = [mr, orig_shape[1]]
            else:
                orig_raw = idx.read_bytes(name)
                shape = list(orig_shape)
            assert pnc.crc32_bytes(lib, orig_raw) == td.crc32

            if td.codec == pnc.NC16_CODEC_RAW:
                f.seek(td.file_offset)
                got = f.read(td.stream0_bytes)
                assert got == orig_raw
                packed_b = td.stream0_bytes
            elif td.codec == pnc.NC16_CODEC_BF16_TANS_V4:
                n, k = shape[0], shape[1]
                n_grp = (n + 63) // 64
                f.seek(td.file_offset)
                s0 = f.read(td.stream0_bytes)
                rm2 = np.frombuffer(s0[: n * 8], dtype=np.uint32).copy()
                gb_off = pnc.align_up(n * 8, pnc.NC16_STREAM_ALIGN)
                gb = np.frombuffer(s0[gb_off : gb_off + n_grp * 4], dtype=np.uint32).copy()
                f.seek(td.file_offset + td.stream1_off)
                st = np.frombuffer(f.read(td.stream1_bytes), dtype=np.uint32).copy()
                f.seek(td.file_offset + pnc.tensor_stream2_off(td))
                sm = np.frombuffer(f.read(td.stream2_bytes), dtype=np.uint8).copy()
                rec = np.empty((n, k), dtype=np.uint16)
                tbl = tables[td.table_id]
                rc = lib.tans_decode_bf16_v4(
                    ctypes.byref(tbl), n, k,
                    rm2.ctypes.data, gb.ctypes.data, st.ctypes.data, st.size, sm.ctypes.data,
                    rec.ctypes.data,
                )
                assert rc == 0
                if rec.tobytes() != orig_raw:
                    res["byte_mismatches"] += 1
                    raise AssertionError(f"Dense BF16 v4 byte mismatch on {name}!")
                packed_b = pnc.tensor_stream2_off(td) + td.stream2_bytes
            else:
                raise AssertionError(f"Unexpected v4 dense codec {td.codec} on {name}")
            res["dense_checked"] += 1
            res["dense_sizes"][name] = (len(orig_raw), packed_b)

        # Verify ALL routed experts bit-for-bit + exact matvec
        f.seek(hdr.expert_toc_offset)
        exp_descs = [pnc.Nc16ExpertDesc.from_buffer_copy(f.read(64)) for _ in range(hdr.expert_toc_count)]
        for ed in exp_descs:
            assert (ed.file_offset % 4096) == 0 and (ed.slab_bytes % 4096) == 0
            f.seek(ed.file_offset)
            payload = f.read(ed.payload_bytes)
            assert pnc.crc32_bytes(lib, payload) == ed.crc32
            sh = pnc.Nc16ExpertSlabHdr.from_buffer_copy(payload[:640])
            assert sh.magic == pnc.NC16_SLAB_MAGIC
            assert sh.flags & pnc.NC16_SLAB_FLAG_W1_V4_SORTED
            assert sh.flags & pnc.NC16_SLAB_FLAG_W1_SCALES_TANS
            assert sh.flags & pnc.NC16_SLAB_FLAG_W2_SCALES_TANS

            ml, e = int(sh.layer_idx), int(sh.expert_idx)
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            bm_ref, na_ref, aidx_ref, w1n_ref, w1sa_ref, w2n_ref, _ = pnc.strip_expert_c(lib, w1, w1s, w2)
            assert int(sh.n_alive) == na_ref
            n_grp = (na_ref + 63) // 64

            # Decode w1 scales
            w1sc_blob = payload[sh.w1_scales_off : sh.w1_scales_off + sh.w1_scales_len]
            w1sc_init = np.frombuffer(w1sc_blob[:128], dtype=np.uint16).copy()
            w1sc_st = np.frombuffer(w1sc_blob[128:], dtype=np.uint32).copy()
            w1sc_dec = np.empty((n_grp * 24, 64), dtype=np.uint8)
            assert lib.tans_v4_decode_scales_w64(
                ctypes.byref(tables[sh.tbl_w1_scale]), n_grp * 24,
                w1sc_init.ctypes.data, w1sc_st.ctypes.data, w1sc_st.size, w1sc_dec.ctypes.data,
            ) == 0

            # Decode w1 nibbles + orig_col
            w1_rm2 = np.frombuffer(payload[sh.w1_meta_off : sh.w1_meta_off + sh.w1_meta_len], dtype=np.uint32).copy()
            w1_gb = np.frombuffer(payload[sh.w1_grp_base_off : sh.w1_grp_base_off + n_grp * 4], dtype=np.uint32).copy()
            w1_st = np.frombuffer(payload[sh.w1_stream_off : sh.w1_stream_off + sh.w1_stream_len], dtype=np.uint32).copy()
            dn1 = np.empty((na_ref, 768), dtype=np.uint8)
            ds1 = np.empty((na_ref, 24), dtype=np.uint8)
            doc1 = np.empty(na_ref, dtype=np.uint16)
            assert lib.tans_v4_decode_w1_w64_sorted(
                ctypes.byref(tables[sh.tbl_w1_nib]), na_ref, 24, int(sh.w1_base_e8m0), 0,
                w1sc_dec.ctypes.data, w1_rm2.ctypes.data, w1_gb.ctypes.data,
                w1_st.ctypes.data, w1_st.size, dn1.ctypes.data, ds1.ctypes.data, doc1.ctypes.data,
            ) == 0
            # Re-index by orig_col to compare against canonical reference order
            inv_order = np.argsort(doc1)
            assert np.array_equal(doc1[inv_order], aidx_ref)
            assert np.array_equal(dn1[inv_order], w1n_ref.reshape(na_ref, 768))
            assert np.array_equal(ds1[inv_order], w1sa_ref.reshape(na_ref, 24))

            # Decode w2 scales
            w2sc_blob = payload[sh.w2_scales_off : sh.w2_scales_off + sh.w2_scales_len]
            w2sc_init = np.frombuffer(w2sc_blob[:128], dtype=np.uint16).copy()
            w2sc_st = np.frombuffer(w2sc_blob[128:], dtype=np.uint32).copy()
            w2sc_dec = np.empty((1536, 64), dtype=np.uint8)
            assert lib.tans_v4_decode_scales_w64(
                ctypes.byref(tables[sh.tbl_w2_scale]), 1536,
                w2sc_init.ctypes.data, w2sc_st.ctypes.data, w2sc_st.size, w2sc_dec.ctypes.data,
            ) == 0
            w2s_ref = np.frombuffer(w2s, dtype=np.uint8).reshape(768, 128)
            assert np.array_equal(w2sc_dec.reshape(768, 128), w2s_ref)

            # Decode w2 nibbles (ZSKIP-1L or ROWMAJOR)
            dw2 = np.empty((768, na_ref), dtype=np.uint8)
            w2_st = np.frombuffer(payload[sh.w2_stream_off : sh.w2_stream_off + sh.w2_stream_len], dtype=np.uint32).copy()
            if sh.flags & pnc.NC16_SLAB_FLAG_W2_V4_ZSKIP_1L:
                w2_co = np.frombuffer(payload[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len], dtype=np.uint32).copy()
                assert lib.tans_v4_decode_w2_zskip_1l(
                    ctypes.byref(tables[sh.tbl_w2_nib]), w2sc_dec.ctypes.data,
                    aidx_ref.ctypes.data, na_ref, int(sh.w2_base_e8m0),
                    w2_co.ctypes.data, w2_st.ctypes.data, w2_st.size, dw2.ctypes.data,
                ) == 0
            elif sh.flags & pnc.NC16_SLAB_FLAG_W2_V4_ROWMAJOR:
                w2_rm2 = np.frombuffer(payload[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len], dtype=np.uint32).copy()
                w2_gb = np.frombuffer(payload[sh.w2_grp_base_off : sh.w2_grp_base_off + 48], dtype=np.uint32).copy()
                assert lib.tans_v4_decode_w2_rm_w64(
                    ctypes.byref(tables[sh.tbl_w2_nib]), w2sc_dec.ctypes.data,
                    aidx_ref.ctypes.data, na_ref, int(sh.w2_base_e8m0),
                    w2_rm2.ctypes.data, w2_gb.ctypes.data, w2_st.ctypes.data, w2_st.size, dw2.ctypes.data,
                ) == 0
            else:
                raise AssertionError(f"Unknown v4 w2 flags: {sh.flags}")
            assert np.array_equal(dw2, w2n_ref.reshape(768, na_ref))

            # Verify exact matvec equivalence vs raw unstripped safetensors
            x = rng.normal(0.0, 0.5, size=(768,)).astype(np.float32)
            w1_full_raw = np.frombuffer(w1, dtype=np.uint8).reshape(4096, 384)
            w1_full_nib = np.empty((4096, 768), dtype=np.uint8)
            w1_full_nib[:, 0::2] = w1_full_raw & 0x0F
            w1_full_nib[:, 1::2] = w1_full_raw >> 4
            w1_ref_f = dequant_mxfp4_nib(w1_full_nib, np.frombuffer(w1s, dtype=np.uint8).reshape(4096, 24))
            w2_full_raw = np.frombuffer(w2, dtype=np.uint8).reshape(768, 2048)
            w2_full_nib = np.empty((768, 4096), dtype=np.uint8)
            w2_full_nib[:, 0::2] = w2_full_raw & 0x0F
            w2_full_nib[:, 1::2] = w2_full_raw >> 4
            w2_ref_f = dequant_mxfp4_nib(w2_full_nib, w2s_ref)
            y_ref = w2_ref_f @ clamped_relu2_np(w1_ref_f @ x)

            w1_dec_f = dequant_mxfp4_nib(dn1[inv_order], ds1[inv_order])
            assert np.array_equal(w1_dec_f, w1_ref_f[aidx_ref]), f"w1 dequant mismatch on L{ml}E{e}"
            h_dec = np.zeros(4096, dtype=np.float32)
            h_dec[aidx_ref] = clamped_relu2_np(w1_dec_f @ x)
            w2_dec_full = np.zeros((768, 4096), dtype=np.uint8)
            w2_dec_full[:, aidx_ref] = dw2
            w2_dec_f = dequant_mxfp4_nib(w2_dec_full, w2sc_dec.reshape(768, 128))
            assert np.array_equal(w2_dec_f, w2_ref_f), f"w2 dequant mismatch on L{ml}E{e}"
            y_dec = w2_dec_f @ h_dec
            err = float(np.max(np.abs(y_dec - y_ref)))
            res["max_matvec_err"] = max(res["max_matvec_err"], err)
            assert err <= 1e-6, f"Matvec err={err} on L{ml}E{e}"
            res["experts_checked"] += 1

    idx.close()
    return res


def test_cpu_real_weights_v4_archive() -> None:
    tmp_dir = Path("/tmp/nc16_v4_test")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        dense_subset = [
            "layers.0.attention.wq.weight",             # attn_gdp
            "layers.12.shared_experts.w1.weight",       # ffn_w1 (outlier-row showcase)
            "layers.12.shared_experts.w2.weight",       # ffn_w2 (v3 expansion fix showcase)
            "output.weight",                            # output_head (sliced to 8192 rows)
            "norm.weight",                              # raw 1D BF16
            "layers.5.gate.weight",                     # attn_gdp small 2D
            "layers.5.router_biases",                   # raw F32
        ]
        max_rows = {"output.weight": 8192}
        layers = [5, 21, 41, 66]
        experts = [0, 128, 256, 384]

        # Compare v3 vs v4_zskip1l vs v4_rowmajor on the exact same real weights
        p_v3 = tmp_dir / "subset_v3.nc16"
        p_v4_1l = tmp_dir / "subset_v4_1l.nc16"
        p_v4_rm = tmp_dir / "subset_v4_rm.nc16"

        s_v3 = pnc.pack_nc16(
            pnc.DEFAULT_MODEL_DIR, str(p_v3),
            layers_subset=layers, experts_subset=experts, dense_names=dense_subset,
            tensor_max_rows=max_rows, include_embed=False, include_vision=False,
            workers=4, fmt="v3",
        )
        s_v4_1l = pnc.pack_nc16(
            pnc.DEFAULT_MODEL_DIR, str(p_v4_1l),
            layers_subset=layers, experts_subset=experts, dense_names=dense_subset,
            tensor_max_rows=max_rows, include_embed=False, include_vision=False,
            workers=4, fmt="v4", w2_mode="zskip1l",
        )
        s_v4_rm = pnc.pack_nc16(
            pnc.DEFAULT_MODEL_DIR, str(p_v4_rm),
            layers_subset=layers, experts_subset=experts, dense_names=dense_subset,
            tensor_max_rows=max_rows, include_embed=False, include_vision=False,
            workers=4, fmt="v4", w2_mode="rowmajor",
        )

        r_1l = verify_v4_archive(str(p_v4_1l), pnc.DEFAULT_MODEL_DIR, max_rows)
        r_rm = verify_v4_archive(str(p_v4_rm), pnc.DEFAULT_MODEL_DIR, max_rows)
        assert r_1l["byte_mismatches"] == 0 and r_1l["max_matvec_err"] <= 1e-6
        assert r_rm["byte_mismatches"] == 0 and r_rm["max_matvec_err"] <= 1e-6

        # Print exact per-tensor dense savings and full-model projections
        w1_raw, w1_v4 = r_1l["dense_sizes"]["layers.12.shared_experts.w1.weight"]
        w2_raw, w2_v4 = r_1l["dense_sizes"]["layers.12.shared_experts.w2.weight"]
        wq_raw, wq_v4 = r_1l["dense_sizes"]["layers.0.attention.wq.weight"]
        out_raw, out_v4 = r_1l["dense_sizes"]["output.weight"]

        v3_exp_avg = s_v3["expert_slab_bytes"] / 16.0
        v4_1l_exp_avg = s_v4_1l["expert_slab_bytes"] / 16.0
        v4_rm_exp_avg = s_v4_rm["expert_slab_bytes"] / 16.0

        # Scale relative to live v3 full-model 43.496 GiB (exact 97.83% alive ratio)
        v4_1l_28L_gib = 43.496 * (v4_1l_exp_avg / v3_exp_avg)
        v4_rm_28L_gib = 43.496 * (v4_rm_exp_avg / v3_exp_avg)
        # Dense class-weighted full-model projection (attn_gdp=4.76GB, ffn_w1=1.01GB, ffn_w2=1.01GB, out=1.61GB -> 7.810 GiB raw)
        dense_v4_gib = (
            (4.76 * (wq_v4 / wq_raw) + 1.01 * (w1_v4 / w1_raw) + 1.01 * (w2_v4 / w2_raw) + 1.61 * (out_v4 / out_raw))
            / (1024**3 / 1e9)
        )
        print(
            f"[PASS] real-weight .nc16 v4 round-trip (0 byte diff, 0.0 matvec err):\n"
            f"  dense subset: v3={s_v3['dense_packed_bytes']/1e6:.2f} MB -> v4={s_v4_1l['dense_packed_bytes']/1e6:.2f} MB "
            f"(w1: {w1_raw/1e6:.2f}->{w1_v4/1e6:.2f} MB, w2: {w2_raw/1e6:.2f}->{w2_v4/1e6:.2f} MB, "
            f"wq: {wq_raw/1e6:.2f}->{wq_v4/1e6:.2f} MB, out_8k: {out_raw/1e6:.2f}->{out_v4/1e6:.2f} MB)\n"
            f"  16 experts avg slab: v3={v3_exp_avg/1e6:.4f} MB -> v4_1L={v4_1l_exp_avg/1e6:.4f} MB | v4_RM={v4_rm_exp_avg/1e6:.4f} MB\n"
            f"  projected 28L experts: v3=43.50 GiB -> v4_1L={v4_1l_28L_gib:.2f} GiB | v4_RM={v4_rm_28L_gib:.2f} GiB\n"
            f"  projected hot dense RAM: v3=5.88 GiB -> v4~{dense_v4_gib:.2f} GiB (delta {dense_v4_gib-5.88:+.2f} GiB)\n"
            f"  projected full .nc16 (incl. 2.09G vis + 1.50G raw emb): v4_RM~{v4_rm_28L_gib+dense_v4_gib+2.09+1.50:.2f} GiB | "
            f"v4_1L~{v4_1l_28L_gib+dense_v4_gib+2.09+1.50:.2f} GiB (vs v3 53.05 GiB)"
        )
        assert w1_v4 / 1e6 < 18.5, f"shared_experts.w1 expected < 18.5 MB, got {w1_v4/1e6:.2f} MB"
        assert w2_v4 / 1e6 < 19.0, f"shared_experts.w2 expected < 19.0 MB, got {w2_v4/1e6:.2f} MB"
        assert v4_1l_28L_gib < 40.2, f"v4_1L 28L projected {v4_1l_28L_gib:.2f} GiB too high"
        assert v4_rm_28L_gib < 39.9, f"v4_RM 28L projected {v4_rm_28L_gib:.2f} GiB too high"
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


# ---------------------------------------------------------------------------
# 3. Live gfx1151 GPU Parity (--sanitizer=all, vs PyTorch ref)
# ---------------------------------------------------------------------------

def _parse_binding_f32(stdout: str, binding_idx: int, count: int) -> np.ndarray:
    marker = f"binding[{binding_idx}]: hal.buffer_view"
    idx = stdout.find(marker)
    assert idx != -1, f"Missing {marker} in loom-run output:\n{stdout[:500]}"
    rest = stdout[idx + len(marker) :].lstrip()
    end_idx = rest.find("binding[")
    chunk = rest if end_idx == -1 else rest[:end_idx]
    eq_pos = chunk.find("=")
    assert eq_pos != -1
    vals_str = chunk[eq_pos + 1 :].replace("...", " ").replace("[", " ").replace("]", " ")
    vals = np.fromstring(vals_str, sep=" ", dtype=np.float32)
    assert len(vals) == count, f"Expected {count} floats, got {len(vals)}"
    return vals


def _run_loom(
    loom_file: Path,
    root: str,
    wg_count: Tuple[int, int, int],
    input_values: List[str],
    input_buffers: List[Tuple[str, np.ndarray]],
    output_binding: int,
    output_count: int,
    sanitizer: str = "all",
) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="nc16_v4_gpu_") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            f"--output-max-element-count={max(output_count + 16, 1024)}",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bp = tmp_path / f"b{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--kernel-input-buffer={spec}=@{bp}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"loom-run failed for {root}:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        return _parse_binding_f32(proc.stdout, output_binding, output_count)


def _run_loom_expect_exact(
    loom_file: Path,
    root: str,
    wg_count: Tuple[int, int, int],
    input_values: List[str],
    input_buffers: List[Tuple[str, np.ndarray]],
    expected_buffers: List[Tuple[str, np.ndarray]],
    sanitizer: str = "all",
) -> None:
    with tempfile.TemporaryDirectory(prefix="nc16_v4_exact_") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            "--output-max-element-count=4",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bp = tmp_path / f"in_{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--kernel-input-buffer={spec}=@{bp}")
        for bi, (spec, arr) in enumerate(expected_buffers):
            bp = tmp_path / f"exp_{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--expected-kernel-buffer={spec}=@{bp}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"loom-run exact failed for {root}:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")


def test_gpu_bf16_v4_parity() -> None:
    import torch

    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    rng = np.random.default_rng(2026)

    # 3A. Exact bit-exact decode on real shared_experts.w1 (258 rows x 256 cols, non-mult-64 + escapes!)
    raw_w1 = idx.read_bytes("layers.12.shared_experts.w1.weight")
    w1_full = np.frombuffer(raw_w1, dtype=np.uint16).reshape(idx.tensors["layers.12.shared_experts.w1.weight"][3])
    # Include both normal rows and outlier rows (stride across matrix) + non-mult-64 N=194
    n, k = 194, 256
    w_bf16 = np.ascontiguousarray(w1_full[:n, :k])
    # Inject rare exponents so escape path is heavily exercised on GPU
    for c in range(0, 64, 3):
        w_bf16[0, c] = np.uint16((w_bf16[0, c] & 0x807F) | (((c * 3 + 17) & 0xFF) << 7))
    w_exact = bf16_u16_to_f32(w_bf16)

    exps = ((w_bf16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    tbl = pnc.build_bf16_v4_table(lib, np.bincount(exps.ravel(), minlength=256).astype(np.uint64), esc_thresh=2e-3)
    lut_i32 = np.ctypeslib.as_array(tbl.base.lut_bf16).view(np.int32).copy()
    rm2, gb, st, sm = pnc.pack_bf16_v4_c(lib, tbl, w_bf16)

    out_init = np.zeros((n, k), dtype=np.float32)
    wg_x = (n + 63) // 64
    in_bufs = [
        ("1024xi32", lut_i32),
        (f"{n}x2xi32", rm2.view(np.int32)),
        (f"{gb.size}xi32", gb.view(np.int32)),
        (f"{st.size}xi32", st.view(np.int32)),
        (f"{sm.size}xi8", sm.view(np.int8)),
        (f"{n * k}xf32", out_init),
    ]
    _run_loom_expect_exact(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        root="nc16_tans_bf16_v4_decode",
        wg_count=(wg_x, 1, 1),
        input_values=[f"i32={n}", f"i32={k}", f"i32={st.size}"],
        input_buffers=in_bufs,
        expected_buffers=in_bufs[:-1] + [(f"{n * k}xf32", w_exact)],
    )
    print("[PASS] GPU nc16_tans_bf16_v4_decode: exact 0.0 bit-exact match (--sanitizer=all)")

    # 3B. Fused GEMV nc16_tans_bf16_v4 on real shared_experts.w1 & w2 (full K=3072/4096) vs PyTorch F.linear
    for nm, n_sl in [
        ("layers.12.shared_experts.w1.weight", 260),
        ("layers.12.shared_experts.w2.weight", 256),
    ]:
        sh = idx.tensors[nm][3]
        raw = idx.read_range(nm, 0, n_sl * sh[1] * 2)
        w_u16 = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(n_sl, sh[1]))
        w_f32 = bf16_u16_to_f32(w_u16)
        ex = ((w_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        tb = pnc.build_bf16_v4_table(lib, np.bincount(ex.ravel(), minlength=256).astype(np.uint64), esc_thresh=0.0)
        lut = np.ctypeslib.as_array(tb.base.lut_bf16).view(np.int32).copy()
        rm2, gb, st, sm = pnc.pack_bf16_v4_c(lib, tb, w_u16)
        n_tok = 2
        x = rng.normal(0.0, 0.25, size=(n_tok, sh[1])).astype(np.float32)
        ref_t = torch.nn.functional.linear(torch.from_numpy(x), torch.from_numpy(w_f32)).numpy()

        for add_flag in (0, 1):
            y_init = rng.normal(0.0, 0.5, size=(n_tok, n_sl)).astype(np.float32)
            expected = (y_init if add_flag else 0.0) + ref_t
            got = _run_loom(
                KERNELS_DIR / "nc16_tans_bf16.loom",
                root="nc16_tans_bf16_v4",
                wg_count=((n_sl + 63) // 64, n_tok, 1),
                input_values=[f"i32={n_sl}", f"i32={sh[1]}", f"i32={st.size}", f"i32={add_flag}"],
                input_buffers=[
                    (f"{n_tok}x{sh[1]}xf32", x),
                    ("1024xi32", lut),
                    (f"{n_sl}x2xi32", rm2.view(np.int32)),
                    (f"{gb.size}xi32", gb.view(np.int32)),
                    (f"{st.size}xi32", st.view(np.int32)),
                    (f"{sm.size}xi8", sm.view(np.int8)),
                    (f"{n_tok}x{n_sl}xf32", y_init),
                ],
                output_binding=6,
                output_count=n_tok * n_sl,
            ).reshape(n_tok, n_sl)
            max_err = float(np.max(np.abs(got - expected)))
            assert max_err <= 2e-4, f"{nm} add={add_flag} max_err={max_err}"
            print(f"[PASS] GPU nc16_tans_bf16_v4 ({nm} [{n_sl}x{sh[1]}], add={add_flag}): max_err={max_err:.2e} vs PyTorch (--sanitizer=all)")
    idx.close()


def test_gpu_mxfp4_v4_parity() -> None:
    import torch

    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    rng = np.random.default_rng(999)

    ml = 5
    n_experts = 10
    n_slots = 10
    n_tokens = 1

    # Load 10 REAL experts from MoE layer 5
    w1_bkt = np.zeros((2, 16), dtype=np.uint64)
    w2_bkt = np.zeros((2, 16), dtype=np.uint64)
    w1_bkt[:, np.arange(16) != 8] = 1
    w2_bkt[:, np.arange(16) != 8] = 1
    h_w1sc = np.zeros(256, dtype=np.uint64)
    h_w2sc = np.zeros(256, dtype=np.uint64)
    raw_exps = []

    for e in range(n_experts):
        w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
        w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
        w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
        w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
        bm, na, aidx, w1n, w1sa, w2n, _ = pnc.strip_expert_c(lib, w1, w1s, w2)
        w1n2 = w1n.reshape(na, 768)
        w1s2 = w1sa.reshape(na, 24)
        w2n2 = w2n.reshape(768, na)
        w2s2 = np.frombuffer(w2s, dtype=np.uint8).reshape(768, 128)
        b1 = int(lib.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))
        b2 = int(lib.nc16_best_base_e8m0(w2s2.ctypes.data, w2s2.size))
        m1 = np.repeat(w1s2 > b1, 32, axis=1)
        w1_bkt[0] += np.bincount(w1n2[~m1], minlength=16).astype(np.uint64)
        w1_bkt[1] += np.bincount(w1n2[m1], minlength=16).astype(np.uint64)
        m2 = w2s2[:, aidx >> 5] > b2
        w2_bkt[0] += np.bincount(w2n2[~m2], minlength=16).astype(np.uint64)
        w2_bkt[1] += np.bincount(w2n2[m2], minlength=16).astype(np.uint64)
        h_w1sc += np.bincount(w1sa, minlength=256).astype(np.uint64)
        h_w2sc += np.bincount(w2s2.ravel(), minlength=256).astype(np.uint64)
        raw_exps.append((w1, w1s, w2, w2s, na, aidx, w1n2, w1s2, w2n2, w2s2, b1, b2))

    dt1 = pnc.build_v4_dual_table(lib, w1_bkt[0], w1_bkt[1])
    dt2 = pnc.build_v4_dual_table(lib, w2_bkt[0], w2_bkt[1])
    sc1_t = pnc.build_v4_scale_table(lib, h_w1sc, min_freq=1)
    sc2_t = pnc.build_v4_scale_table(lib, h_w2sc, min_freq=1)

    # Pack all 10 experts into concatenated GPU buffers
    w1_meta_l, w1_gb_l, w1_st_l, w1_sc_l = [], [], [], []
    w2_co_l, w2_st1l_l, w2_sc_l = [], [], []
    w2_rm_m_l, w2_rm_gb_l, w2_rm_st_l, aidx_l = [], [], [], []
    sc2_desc_l, sc2_init_l, sc2_st_l = [], [], []
    exp_desc_w1 = np.zeros((n_experts, 8), dtype=np.int32)
    exp_desc_w2_1l = np.zeros((n_experts, 8), dtype=np.int32)
    exp_desc_w2_rm = np.zeros((n_experts, 8), dtype=np.int32)

    m1_off = g1_off = s1_off = sc1_g_off = 0
    co_off = s2_1l_off = sc2_r_off = 0
    rm_m_off = rm_g_off = rm_s_off = ai_off = 0
    sc2_i_off = sc2_s_off = sc2_o_off = 0

    for e, (_w1, _w1s, _w2, _w2s, na, aidx, w1n2, w1s2, w2n2, w2s2, b1, b2) in enumerate(raw_exps):
        # w1
        rm2, gb, st, sord = pnc.pack_v4_w1_c(lib, dt1, w1n2, w1s2, b1, orig_col_map=aidx, inline_scales=0)
        ng = (na + 63) // 64
        w1s_pad = np.full((ng * 64, 24), b1, dtype=np.uint8)
        w1s_pad[:na] = w1s2[sord]
        w1s_coal = np.ascontiguousarray(w1s_pad.reshape(ng, 64, 24).transpose(0, 2, 1))
        exp_desc_w1[e] = [na, m1_off, g1_off, s1_off, b1, sc1_g_off, 1, 0]
        w1_meta_l.append(rm2)
        w1_gb_l.append(gb)
        w1_st_l.append(st)
        w1_sc_l.append(w1s_coal)
        m1_off += na
        g1_off += ng
        s1_off += st.size
        sc1_g_off += ng

        # w2 scales (tANS wave64 GPU decode verification)
        sc2_init, sc2_st = pnc.pack_v4_scales_w64_c(lib, sc2_t, w2s2.reshape(1536, 64))
        sc2_desc_l.append([1536, sc2_i_off, sc2_s_off, sc2_o_off])
        sc2_init_l.append(sc2_init)
        sc2_st_l.append(sc2_st)
        sc2_i_off += 64
        sc2_s_off += sc2_st.size
        sc2_o_off += 1536

        # w2 ZSKIP-1L
        co, w2st = pnc.pack_v4_w2_zskip_1l_c(lib, dt2, w2n2, w2s2, aidx, b2)
        exp_desc_w2_1l[e] = [na, 0, 0, 0, co_off, s2_1l_off, sc2_r_off, b2]
        w2_co_l.append(co)
        w2_st1l_l.append(w2st)
        w2_sc_l.append(w2s2)
        co_off += 4096
        s2_1l_off += w2st.size
        sc2_r_off += 768

        # w2 ROWMAJOR
        w2rm_m, w2rm_gb, w2rm_st = pnc.pack_v4_w2_rm_c(lib, dt2, w2n2, w2s2, aidx, b2)
        exp_desc_w2_rm[e] = [na, rm_m_off, rm_g_off, rm_s_off, b2, e * 768, ai_off, 0]
        w2_rm_m_l.append(w2rm_m)
        w2_rm_gb_l.append(w2rm_gb)
        w2_rm_st_l.append(w2rm_st)
        aidx_l.append(aidx)
        rm_m_off += 768
        rm_g_off += 12
        rm_s_off += w2rm_st.size
        ai_off += na

    # 3C. GPU nc16_tans_e8m0_v4_decode exact 0-byte diff on all 10 experts' w2_scales
    sc2_desc = np.array(sc2_desc_l, dtype=np.int32)
    sc2_init_all = np.concatenate(sc2_init_l).view(np.int16)
    sc2_st_all = np.concatenate(sc2_st_l).view(np.int32)
    sc2_lut = np.ctypeslib.as_array(sc2_t.lut).view(np.int32).copy()
    sc2_expected = np.concatenate([r[9].reshape(1536, 64) for r in raw_exps], axis=0).view(np.int8)
    sc2_out_init = np.zeros_like(sc2_expected)
    in_sc = [
        (f"{n_experts}x4xi32", sc2_desc),
        ("512xi32", sc2_lut),
        (f"{sc2_init_all.size}xi16", sc2_init_all),
        (f"{sc2_st_all.size}xi32", sc2_st_all),
        (f"{sc2_out_init.shape[0]}x64xi8", sc2_out_init),
    ]
    _run_loom_expect_exact(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_e8m0_v4_decode",
        wg_count=(n_experts, 1, 1),
        input_values=[f"i32={sc2_init_all.size}", f"i32={sc2_st_all.size}", f"i32={sc2_out_init.shape[0]}"],
        input_buffers=in_sc,
        expected_buffers=in_sc[:-1] + [(f"{sc2_expected.shape[0]}x64xi8", sc2_expected)],
    )
    print(f"[PASS] GPU nc16_tans_e8m0_v4_decode: exact 0 byte diff on 10 real experts ({sc2_expected.size:,} scales, --sanitizer=all)")

    # 3D. GPU nc16_tans_mxfp4_v4_w1 + nc16_tans_mxfp4_v4_w2_zskip + combine vs PyTorch exact ref
    lat_in = rng.normal(0.0, 0.5, size=(n_tokens, 768)).astype(np.float32)
    top_ids = np.arange(n_slots, dtype=np.int32).reshape(n_tokens, n_slots)
    top_w = rng.uniform(0.05, 0.2, size=(n_tokens, n_slots)).astype(np.float32)
    top_w /= top_w.sum(axis=1, keepdims=True)

    # PyTorch exact reference (dequantized from raw safetensors!)
    h_ref = np.zeros((n_tokens, n_slots, 4096), dtype=np.float32)
    y_ref = np.zeros((n_tokens, 768), dtype=np.float32)
    for s in range(n_slots):
        w1_b, w1s_b, w2_b, w2s_b = raw_exps[s][:4]
        w1_raw = np.frombuffer(w1_b, dtype=np.uint8).reshape(4096, 384)
        w1_nib = np.empty((4096, 768), dtype=np.uint8)
        w1_nib[:, 0::2] = w1_raw & 0x0F
        w1_nib[:, 1::2] = w1_raw >> 4
        w1_f = torch.from_numpy(dequant_mxfp4_nib(w1_nib, np.frombuffer(w1s_b, dtype=np.uint8).reshape(4096, 24)))
        w2_raw = np.frombuffer(w2_b, dtype=np.uint8).reshape(768, 2048)
        w2_nib = np.empty((768, 4096), dtype=np.uint8)
        w2_nib[:, 0::2] = w2_raw & 0x0F
        w2_nib[:, 1::2] = w2_raw >> 4
        w2_f = torch.from_numpy(dequant_mxfp4_nib(w2_nib, np.frombuffer(w2s_b, dtype=np.uint8).reshape(768, 128)))
        u = torch.nn.functional.linear(torch.from_numpy(lat_in), w1_f)
        h = torch.where(u > 0, (16.0 * torch.tanh(u * 0.0625)) ** 2, torch.zeros_like(u))
        h_ref[:, s, :] = h.numpy()
        y_ref += top_w[:, s : s + 1] * torch.nn.functional.linear(h, w2_f).numpy()

    w1_meta_all = np.concatenate(w1_meta_l, axis=0).view(np.int32)
    w1_gb_all = np.concatenate(w1_gb_l).view(np.int32)
    w1_st_all = np.concatenate(w1_st_l).view(np.int32)
    w1_sc_all = np.concatenate(w1_sc_l, axis=0).view(np.int8)
    lut1 = np.ctypeslib.as_array(dt1.lut_combined).view(np.int32).copy()

    h_gpu = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_v4_w1",
        wg_count=(32, n_slots, n_tokens),
        input_values=[f"i32={n_experts}", f"i32={w1_meta_all.shape[0]}", f"i32={w1_gb_all.size}", f"i32={w1_st_all.size}"],
        input_buffers=[
            (f"{n_tokens}x768xf32", lat_in),
            (f"{n_tokens}x{n_slots}xi32", top_ids),
            (f"{n_experts}x8xi32", exp_desc_w1),
            ("1024xi32", lut1),
            (f"{w1_meta_all.shape[0]}x2xi32", w1_meta_all),
            (f"{w1_gb_all.size}xi32", w1_gb_all),
            (f"{w1_st_all.size}xi32", w1_st_all),
            (f"{w1_sc_all.shape[0]}x24x64xi8", w1_sc_all),
            (f"{n_tokens}x{n_slots}x4096xf32", np.zeros((n_tokens, n_slots, 4096), dtype=np.float32)),
        ],
        output_binding=8,
        output_count=n_tokens * n_slots * 4096,
    ).reshape(n_tokens, n_slots, 4096)

    # Note: dead neurons in h_gpu stay 0.0; check all ALIVE neurons match h_ref!
    w1_err = 0.0
    for s in range(n_slots):
        aidx = raw_exps[s][5]
        w1_err = max(w1_err, float(np.max(np.abs(h_gpu[:, s, aidx] - h_ref[:, s, aidx]))))
    nz_frac = float((h_gpu != 0.0).mean())
    assert w1_err <= 2e-4, f"w1_v4 max_err={w1_err}"
    print(f"[PASS] GPU nc16_tans_mxfp4_v4_w1 (10 real experts): max_err={w1_err:.2e}, nz={nz_frac*100:.1f}% (--sanitizer=all)")

    # W2-ZSKIP-1L
    w2_co_all = np.concatenate(w2_co_l).view(np.int32)
    w2_st1l_all = np.concatenate(w2_st1l_l).view(np.int32)
    w2_sc_all = np.concatenate(w2_sc_l, axis=0).view(np.int8)
    lut2 = np.ctypeslib.as_array(dt2.lut_combined).view(np.int32).copy()

    slot_p = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_v4_w2_zskip",
        wg_count=(8, n_slots, n_tokens),
        input_values=[f"i32={n_experts}", f"i32={w2_sc_all.shape[0]}", f"i32={w2_co_all.size}", f"i32={w2_st1l_all.size}"],
        input_buffers=[
            (f"{n_tokens}x{n_slots}x4096xf32", h_gpu),
            (f"{n_tokens}x{n_slots}xi32", top_ids),
            (f"{n_tokens}x{n_slots}xf32", top_w),
            (f"{n_experts}x8xi32", exp_desc_w2_1l),
            ("1024xi32", lut2),
            (f"{w2_sc_all.shape[0]}x128xi8", w2_sc_all),
            (f"{w2_co_all.size}xi32", w2_co_all),
            (f"{w2_st1l_all.size}xi32", w2_st1l_all),
            (f"{n_tokens}x{n_slots * 16}x768xf32", np.zeros((n_tokens, n_slots * 16, 768), dtype=np.float32)),
        ],
        output_binding=8,
        output_count=n_tokens * n_slots * 16 * 768,
    ).reshape(n_tokens, n_slots * 16, 768)

    y_gpu_1l = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_combine",
        wg_count=(3, n_tokens, 1),
        input_values=[f"i32={n_slots * 16}"],
        input_buffers=[
            (f"{n_tokens}x{n_slots * 16}x768xf32", slot_p),
            (f"{n_tokens}x768xf32", np.zeros((n_tokens, 768), dtype=np.float32)),
        ],
        output_binding=1,
        output_count=n_tokens * 768,
    ).reshape(n_tokens, 768)
    err_1l = float(np.max(np.abs(y_gpu_1l - y_ref)))
    assert err_1l <= 5e-4, f"w2_v4_zskip max_err={err_1l}"
    print(f"[PASS] GPU nc16_tans_mxfp4_v4_w2_zskip + combine (10 real experts): max_err={err_1l:.2e} vs PyTorch (--sanitizer=all)")

    # W2-ROWMAJOR
    w2_rm_m_all = np.concatenate(w2_rm_m_l, axis=0).view(np.int32)
    w2_rm_gb_all = np.concatenate(w2_rm_gb_l).view(np.int32)
    w2_rm_st_all = np.concatenate(w2_rm_st_l).view(np.int32)
    aidx_all = np.concatenate(aidx_l).view(np.int16)

    slot_rm = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_v4_w2_rm",
        wg_count=(12, n_slots, n_tokens),
        input_values=[
            f"i32={n_experts}", f"i32={w2_rm_m_all.shape[0]}", f"i32={w2_rm_gb_all.size}",
            f"i32={w2_rm_st_all.size}", f"i32={w2_sc_all.shape[0]}", f"i32={aidx_all.size}",
        ],
        input_buffers=[
            (f"{n_tokens}x{n_slots}x4096xf32", h_gpu),
            (f"{n_tokens}x{n_slots}xi32", top_ids),
            (f"{n_tokens}x{n_slots}xf32", top_w),
            (f"{n_experts}x8xi32", exp_desc_w2_rm),
            ("1024xi32", lut2),
            (f"{w2_rm_m_all.shape[0]}x2xi32", w2_rm_m_all),
            (f"{w2_rm_gb_all.size}xi32", w2_rm_gb_all),
            (f"{w2_rm_st_all.size}xi32", w2_rm_st_all),
            (f"{w2_sc_all.shape[0]}x128xi8", w2_sc_all),
            (f"{aidx_all.size}xi16", aidx_all),
            (f"{n_tokens}x{n_slots}x768xf32", np.zeros((n_tokens, n_slots, 768), dtype=np.float32)),
        ],
        output_binding=10,
        output_count=n_tokens * n_slots * 768,
    ).reshape(n_tokens, n_slots, 768)

    y_gpu_rm = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_combine",
        wg_count=(3, n_tokens, 1),
        input_values=[f"i32={n_slots}"],
        input_buffers=[
            (f"{n_tokens}x{n_slots}x768xf32", slot_rm),
            (f"{n_tokens}x768xf32", np.zeros((n_tokens, 768), dtype=np.float32)),
        ],
        output_binding=1,
        output_count=n_tokens * 768,
    ).reshape(n_tokens, 768)
    err_rm = float(np.max(np.abs(y_gpu_rm - y_ref)))
    assert err_rm <= 5e-4, f"w2_v4_rm max_err={err_rm}"
    print(f"[PASS] GPU nc16_tans_mxfp4_v4_w2_rm + combine (10 real experts): max_err={err_rm:.2e} vs PyTorch (--sanitizer=all)")
    idx.close()


# ---------------------------------------------------------------------------
# 4. Live gfx1151 GPU Throughput Benchmark vs v3 Baseline
# ---------------------------------------------------------------------------

def _run_loom_bench(loom_text: str, bench_sym: str, batch_size: int = 64, max_batches: int = 120) -> Tuple[float, float]:
    import json as _json
    with tempfile.TemporaryDirectory(prefix="nc16_v4_bench_") as tmp:
        lp = Path(tmp) / "bench.loom"
        out_json = Path(tmp) / "res.json"
        lp.write_text(loom_text)
        proc = subprocess.run(
            [
                str(LOOM_BENCH),
                str(lp),
                "--device=rdna",
                f"--benchmark={bench_sym}",
                "--measure=dispatch_complete",
                f"--batch-size={batch_size}",
                f"--max-batches={max_batches}",
                f"--output={out_json}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"loom-benchmark failed for {bench_sym}:\n{proc.stderr}\n{proc.stdout}")
        data = _json.loads(out_json.read_text())
        op_t = data["work_items"][0]["measurement"]["operation_timing_ns"]
        return float(op_t["p50"]) / 1e3, float(op_t["min"]) / 1e3


def run_gpu_throughput_bench() -> None:
    bf_src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    mx_src = (KERNELS_DIR / "nc16_tans_mxfp4.loom").read_text()

    # 4A. Dense BF16 GEMV: v3 vs v4 (N=12288, K=3072, raw = 75.50 MB, nb_bits=3)
    n, k = 12288, 3072
    n_grp = n // 64
    k4 = k // 4
    wpr_v3 = (k * 3 + 31) // 32 + 2
    wpr_v4 = (k * 3 + 31) // 32
    slen_v3 = n_grp * wpr_v3 * 64 + 64
    slen_v4 = n_grp * wpr_v4 * 64 + 128
    lut_bf16 = (127 << 23) | (7 << 14) | (3 << 10) | 0

    bf16_v3_loom = bf_src + f"""
kernel.def target(@nc16_bf16_w64) @bench_init_bf16_v3(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %stride_arg: i32, %meta_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta_arg[%o0] : buffer -> view<[%n_arg]x3xi32>
    %z = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c64_i = scalar.constant 64 : i32
    %grp = scalar.divsi %r32, %c64_i : i32
    %lane = scalar.remsi %r32, %c64_i : i32
    %gs = scalar.muli %stride_arg, %c64_i : i32
    %gb = scalar.muli %grp, %gs : i32
    %off = scalar.addi %gb, %lane : i32
    view.store %z, %mv[%row_ok, %c0] : i32, view<[%n_arg]x3xi32>
    view.store %z, %mv[%row_ok, %c1] : i32, view<[%n_arg]x3xi32>
    view.store %off, %mv[%row_ok, %c2] : i32, view<[%n_arg]x3xi32>
  }}
  kernel.return
}}
check.case public @bf16_v3_case {{
  %n = check.literal value({n}) : index
  %k = check.literal value({k}) : index
  %t = check.literal value(1) : index
  %slen = check.literal value({slen_v3}) : index
  %stride = check.literal value({wpr_v3}) : i32
  %add0 = check.literal value(0) : i32
  %x = check.generate.fill value(0.25) : tensor<{k}xf32>
  %lut = check.generate.fill value({lut_bf16}) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{n}x3xi32>
  %stream = check.generate.fill value(0) : tensor<{slen_v3}xi32>
  %sm = check.generate.fill value(0) : tensor<{n_grp * k4 * 64 * 4}xi8>
  %y = check.generate.fill value(0.0) : tensor<{n}xf32>
  kernel.launch @bench_init_bf16_v3[%n](%n, %stride, %meta) : [index](index, i32, tensor<{n}x3xi32>)
  kernel.launch @nc16_tans_bf16_gemv[%n, %t](%n, %k, %slen, %add0, %x, %lut, %meta, %stream, %sm, %y)
      : [index, index](index, index, index, i32, tensor<{k}xf32>, tensor<1024xi32>, tensor<{n}x3xi32>, tensor<{slen_v3}xi32>, tensor<{n_grp * k4 * 64 * 4}xi8>, tensor<{n}xf32>)
  check.return
}}
check.benchmark<@bf16_v3_case> @bench_bf16_v3
"""

    bf16_v4_loom = bf_src + f"""
kernel.def target(@nc16_bf16_w64) @bench_init_bf16_v4(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %n_grp_arg: index, %stride_arg: i32, %meta2_arg: buffer, %gb_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta2_arg[%o0] : buffer -> view<[%n_arg]x2xi32>
    %z = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c10 = scalar.constant 10 : i32
    %m1 = scalar.shli %r32, %c10 : i32
    view.store %z, %mv[%row_ok, %c0] : i32, view<[%n_arg]x2xi32>
    view.store %m1, %mv[%row_ok, %c1] : i32, view<[%n_arg]x2xi32>
  }}
  %ok_g = index.cmp ult, %row, %n_grp_arg : index
  scf.if %ok_g {{
    %g_ok = index.assume %row [ge(%row, 0), lt(%row, %n_grp_arg)] : index
    %gv = buffer.view %gb_arg[%o0] : buffer -> view<[%n_grp_arg]xi32>
    %g32 = index.cast %g_ok : index to i32
    %c64_i = scalar.constant 64 : i32
    %gs = scalar.muli %stride_arg, %c64_i : i32
    %off = scalar.muli %g32, %gs : i32
    view.store %off, %gv[%g_ok] : i32, view<[%n_grp_arg]xi32>
  }}
  kernel.return
}}
check.case public @bf16_v4_case {{
  %n = check.literal value({n}) : index
  %ng = check.literal value({n_grp}) : index
  %k = check.literal value({k}) : index
  %t = check.literal value(1) : index
  %slen = check.literal value({slen_v4}) : index
  %stride = check.literal value({wpr_v4}) : i32
  %add0 = check.literal value(0) : i32
  %x = check.generate.fill value(0.25) : tensor<{k}xf32>
  %lut = check.generate.fill value({lut_bf16}) : tensor<1024xi32>
  %meta2 = check.generate.fill value(0) : tensor<{n}x2xi32>
  %gb = check.generate.fill value(0) : tensor<{n_grp}xi32>
  %stream = check.generate.fill value(0) : tensor<{slen_v4}xi32>
  %sm = check.generate.fill value(0) : tensor<{n_grp * k4 * 64 * 4}xi8>
  %y = check.generate.fill value(0.0) : tensor<{n}xf32>
  kernel.launch @bench_init_bf16_v4[%n](%n, %ng, %stride, %meta2, %gb) : [index](index, index, i32, tensor<{n}x2xi32>, tensor<{n_grp}xi32>)
  kernel.launch @nc16_tans_bf16_v4[%n, %t](%n, %k, %slen, %add0, %x, %lut, %meta2, %gb, %stream, %sm, %y)
      : [index, index](index, index, index, i32, tensor<{k}xf32>, tensor<1024xi32>, tensor<{n}x2xi32>, tensor<{n_grp}xi32>, tensor<{slen_v4}xi32>, tensor<{n_grp * k4 * 64 * 4}xi8>, tensor<{n}xf32>)
  check.return
}}
check.benchmark<@bf16_v4_case> @bench_bf16_v4
"""
    bf16_v4_esc_loom = bf_src + f"""
kernel.def target(@nc16_bf16_w64) @bench_init_bf16_v4e(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %n_grp_arg: index, %stride_arg: i32, %meta2_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta2_arg[%o0] : buffer -> view<[%n_arg]x2xi32>
    %z = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c10 = scalar.constant 10 : i32
    %m1 = scalar.shli %r32, %c10 : i32
    view.store %z, %mv[%row_ok, %c0] : i32, view<[%n_arg]x2xi32>
    view.store %m1, %mv[%row_ok, %c1] : i32, view<[%n_arg]x2xi32>
  }}
  %ok_g = index.cmp ult, %row, %n_grp_arg : index
  scf.if %ok_g {{
    %g_ok = index.assume %row [ge(%row, 0), lt(%row, %n_grp_arg)] : index
    %gv = buffer.view %gb_arg[%o0] : buffer -> view<[%n_grp_arg]xi32>
    %g32 = index.cast %g_ok : index to i32
    %c64_i = scalar.constant 64 : i32
    %gs = scalar.muli %stride_arg, %c64_i : i32
    %off = scalar.muli %g32, %gs : i32
    view.store %off, %gv[%g_ok] : i32, view<[%n_grp_arg]xi32>
  }}
  %is0 = index.cmp eq, %row, %c0 : index
  scf.if %is0 {{
    // Mark unused LUT slot 1023 with bit 31=1 so escape-enabled loop is exercised honestly
    %c1023 = index.constant 1023 : index
    %lv = buffer.view %lut_arg[%o0] : buffer -> view<1024xi32>
    %esc_val = scalar.constant -2147483648 : i32
    view.store %esc_val, %lv[%c1023] : i32, view<1024xi32>
  }}
  kernel.return
}}
check.case public @bf16_v4_esc_case {{
  %n = check.literal value({n}) : index
  %ng = check.literal value({n_grp}) : index
  %k = check.literal value({k}) : index
  %t = check.literal value(1) : index
  %slen = check.literal value({slen_v4}) : index
  %stride = check.literal value({wpr_v4}) : i32
  %add0 = check.literal value(0) : i32
  %x = check.generate.fill value(0.25) : tensor<{k}xf32>
  %lut = check.generate.fill value({lut_bf16}) : tensor<1024xi32>
  %meta2 = check.generate.fill value(0) : tensor<{n}x2xi32>
  %gb = check.generate.fill value(0) : tensor<{n_grp}xi32>
  %stream = check.generate.fill value(0) : tensor<{slen_v4}xi32>
  %sm = check.generate.fill value(0) : tensor<{n_grp * k4 * 64 * 4}xi8>
  %y = check.generate.fill value(0.0) : tensor<{n}xf32>
  kernel.launch @bench_init_bf16_v4e[%n](%n, %ng, %stride, %meta2, %gb, %lut) : [index](index, index, i32, tensor<{n}x2xi32>, tensor<{n_grp}xi32>, tensor<1024xi32>)
  kernel.launch @nc16_tans_bf16_v4[%n, %t](%n, %k, %slen, %add0, %x, %lut, %meta2, %gb, %stream, %sm, %y)
      : [index, index](index, index, index, i32, tensor<{k}xf32>, tensor<1024xi32>, tensor<{n}x2xi32>, tensor<{n_grp}xi32>, tensor<{slen_v4}xi32>, tensor<{n_grp * k4 * 64 * 4}xi8>, tensor<{n}xf32>)
  check.return
}}
check.benchmark<@bf16_v4_esc_case> @bench_bf16_v4_esc
"""
    bf_v3_p50, bf_v3_min = _run_loom_bench(bf16_v3_loom, "@bench_bf16_v3")
    bf_v4_p50, bf_v4_min = _run_loom_bench(bf16_v4_loom, "@bench_bf16_v4")
    bf_v4e_p50, bf_v4e_min = _run_loom_bench(bf16_v4_esc_loom, "@bench_bf16_v4_esc")
    raw_bf_bytes = n * k * 2
    print(f"Dense BF16 GEMV [{n}x{k}] (raw={raw_bf_bytes/1e6:.2f} MB, matched nb=3):")
    print(f"  v3 nc16_tans_bf16_gemv         : p50={bf_v3_p50:.1f} us (min={bf_v3_min:.1f} us) -> eff={raw_bf_bytes/(bf_v3_p50*1e3):.1f} GB/s (peak {raw_bf_bytes/(bf_v3_min*1e3):.1f})")
    print(f"  v4 nc16_tans_bf16_v4 (no-esc)  : p50={bf_v4_p50:.1f} us (min={bf_v4_min:.1f} us) -> eff={raw_bf_bytes/(bf_v4_p50*1e3):.1f} GB/s (peak {raw_bf_bytes/(bf_v4_min*1e3):.1f})")
    print(f"  v4 nc16_tans_bf16_v4 (esc-path): p50={bf_v4e_p50:.1f} us (min={bf_v4e_min:.1f} us) -> eff={raw_bf_bytes/(bf_v4e_p50*1e3):.1f} GB/s (peak {raw_bf_bytes/(bf_v4e_min*1e3):.1f})")

    # 4B. Routed MXFP4 10-expert w1: v3 vs v4 (distinct 10 experts, non-aliased offsets!)
    n_slots = 10
    na = 4096
    ng_e = na // 64
    lut_mx = (1 << 24) | (15 << 14) | (4 << 10) | 0
    wpr_w1_v3 = 96 + 2
    wpr_w1_v4 = 96
    w1_words_v3 = ng_e * wpr_w1_v3 * 64
    w1_words_v4 = ng_e * wpr_w1_v4 * 64 + 128

    mx_w1_loom = mx_src + f"""
kernel.def target(@nc16_mxfp4_w64) @bench_init_w1_v3(%n_exp: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%n_exp, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%n_e: index, %ids_arg: buffer, %desc_arg: buffer, %meta_arg: buffer) {{
  %e_raw = kernel.workgroup.id<x> : index
  %tid_raw = kernel.workitem.id<x> : index
  %e = index.assume %e_raw [ge(%e_raw, 0), lt(%e_raw, %n_e)] : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 63)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c64 = index.constant 64 : index
  %o0 = index.constant 0 : offset
  %e32 = index.cast %e : index to i32
  %is0 = index.cmp eq, %tid, %c0 : index
  scf.if %is0 {{
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<1x[%n_e]xi32>
    view.store %e32, %iv[%c0, %e] : i32, view<1x[%n_e]xi32>
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<[%n_e]x8xi32>
    %cna = scalar.constant {na} : i32
    %cws = scalar.constant {w1_words_v3} : i32
    %c120 = scalar.constant 120 : i32
    %mb = scalar.muli %e32, %cna : i32
    %sb = scalar.muli %e32, %cws : i32
    view.store %cna, %dv[%e, %c0] : i32, view<[%n_e]x8xi32>
    view.store %mb, %dv[%e, %c1] : i32, view<[%n_e]x8xi32>
    view.store %sb, %dv[%e, %c2] : i32, view<[%n_e]x8xi32>
    view.store %c120, %dv[%e, %c3] : i32, view<[%n_e]x8xi32>
  }}
  %tot_m = index.mul %n_e, %c64 : index
  %tot_r = index.mul %tot_m, %c64 : index
  %mv = buffer.view %meta_arg[%o0] : buffer -> view<[%tot_r]x3xi32>
  %eb_r = index.mul %e, %c64 : index
  %eb = index.mul %eb_r, %c64 : index
  %l32 = index.cast %tid : index to i32
  %cgs = scalar.constant {wpr_w1_v3 * 64} : i32
  scf.for %g = [%c0 to %c64 step %c1] {{
    %g32 = index.cast %g : index to i32
    %goff = scalar.muli %g32, %cgs : i32
    %off = scalar.addi %goff, %l32 : i32
    %r0 = index.madd %g, %c64, %tid : index
    %rr = index.add %eb, %r0 : index
    %ra = index.assume %rr [ge(%rr, 0), lt(%rr, %tot_r)] : index
    view.store %off, %mv[%ra, %c2] : i32, view<[%tot_r]x3xi32>
  }}
  kernel.return
}}

kernel.def target(@nc16_mxfp4_w64) @bench_init_w1_v4(%n_exp: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%n_exp, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%n_e: index, %ids_arg: buffer, %desc_arg: buffer, %meta2_arg: buffer, %gb_arg: buffer) {{
  %e_raw = kernel.workgroup.id<x> : index
  %tid_raw = kernel.workitem.id<x> : index
  %e = index.assume %e_raw [ge(%e_raw, 0), lt(%e_raw, %n_e)] : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 63)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c64 = index.constant 64 : index
  %o0 = index.constant 0 : offset
  %e32 = index.cast %e : index to i32
  %is0 = index.cmp eq, %tid, %c0 : index
  scf.if %is0 {{
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<1x[%n_e]xi32>
    view.store %e32, %iv[%c0, %e] : i32, view<1x[%n_e]xi32>
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<[%n_e]x8xi32>
    %cna = scalar.constant {na} : i32
    %cng = scalar.constant {ng_e} : i32
    %cws = scalar.constant {w1_words_v4} : i32
    %c120 = scalar.constant 120 : i32
    %c1_i = scalar.constant 1 : i32
    %mb = scalar.muli %e32, %cna : i32
    %gb0 = scalar.muli %e32, %cng : i32
    %sb = scalar.muli %e32, %cws : i32
    view.store %cna, %dv[%e, %c0] : i32, view<[%n_e]x8xi32>
    view.store %mb, %dv[%e, %c1] : i32, view<[%n_e]x8xi32>
    view.store %gb0, %dv[%e, %c2] : i32, view<[%n_e]x8xi32>
    view.store %sb, %dv[%e, %c3] : i32, view<[%n_e]x8xi32>
    view.store %c120, %dv[%e, %c4] : i32, view<[%n_e]x8xi32>
    view.store %gb0, %dv[%e, %c5] : i32, view<[%n_e]x8xi32>
    view.store %c1_i, %dv[%e, %c6] : i32, view<[%n_e]x8xi32>
  }}
  %tot_g = index.mul %n_e, %c64 : index
  %tot_r = index.mul %tot_g, %c64 : index
  %gv = buffer.view %gb_arg[%o0] : buffer -> view<[%tot_g]xi32>
  %gi_r = index.madd %e, %c64, %tid : index
  %gi = index.assume %gi_r [ge(%gi_r, 0), lt(%gi_r, %tot_g)] : index
  %t32 = index.cast %tid : index to i32
  %cgs = scalar.constant {wpr_w1_v4 * 64} : i32
  %goff = scalar.muli %t32, %cgs : i32
  view.store %goff, %gv[%gi] : i32, view<[%tot_g]xi32>
  %mv = buffer.view %meta2_arg[%o0] : buffer -> view<[%tot_r]x2xi32>
  %eb_r = index.mul %e, %c64 : index
  %eb = index.mul %eb_r, %c64 : index
  %c18 = scalar.constant 18 : i32
  scf.for %g = [%c0 to %c64 step %c1] {{
    %r0 = index.madd %g, %c64, %tid : index
    %r0_i = index.cast %r0 : index to i32
    %m0 = scalar.shli %r0_i, %c18 : i32
    %rr = index.add %eb, %r0 : index
    %ra = index.assume %rr [ge(%rr, 0), lt(%rr, %tot_r)] : index
    view.store %m0, %mv[%ra, %c0] : i32, view<[%tot_r]x2xi32>
  }}
  kernel.return
}}

check.case public @mx_w1_v3_case {{
  %t = check.literal value(1) : index
  %ns = check.literal value({n_slots}) : index
  %cmr = check.literal value({n_slots * na}) : index
  %csl = check.literal value({n_slots * w1_words_v3}) : index
  %lat = check.generate.fill value(0.05) : tensor<1x768xf32>
  %ids = check.generate.fill value(0) : tensor<1x{n_slots}xi32>
  %desc = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %lut = check.generate.fill value({lut_mx}) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{n_slots * na}x3xi32>
  %stream = check.generate.fill value(0) : tensor<{n_slots * w1_words_v3}xi32>
  %h = check.generate.fill value(0.0) : tensor<1x{n_slots}x4096xf32>
  kernel.launch @bench_init_w1_v3[%ns](%ns, %ids, %desc, %meta) : [index](index, tensor<1x{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<{n_slots * na}x3xi32>)
  kernel.launch @nc16_tans_mxfp4_w1_act[%ns, %t](%ns, %cmr, %csl, %lat, %ids, %desc, %lut, %meta, %stream, %h)
      : [index, index](index, index, index, tensor<1x768xf32>, tensor<1x{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<1024xi32>, tensor<{n_slots * na}x3xi32>, tensor<{n_slots * w1_words_v3}xi32>, tensor<1x{n_slots}x4096xf32>)
  check.return
}}
check.benchmark<@mx_w1_v3_case> @bench_mx_w1_v3

check.case public @mx_w1_v4_case {{
  %t = check.literal value(1) : index
  %ns = check.literal value({n_slots}) : index
  %cmr = check.literal value({n_slots * na}) : index
  %ctg = check.literal value({n_slots * ng_e}) : index
  %csl = check.literal value({n_slots * w1_words_v4}) : index
  %lat = check.generate.fill value(0.05) : tensor<1x768xf32>
  %ids = check.generate.fill value(0) : tensor<1x{n_slots}xi32>
  %desc = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %lut = check.generate.fill value({lut_mx}) : tensor<1024xi32>
  %meta2 = check.generate.fill value(0) : tensor<{n_slots * na}x2xi32>
  %gb = check.generate.fill value(0) : tensor<{n_slots * ng_e}xi32>
  %stream = check.generate.fill value(0) : tensor<{n_slots * w1_words_v4}xi32>
  %scales = check.generate.fill value(120) : tensor<{n_slots * ng_e}x24x64xi8>
  %h = check.generate.fill value(0.0) : tensor<1x{n_slots}x4096xf32>
  kernel.launch @bench_init_w1_v4[%ns](%ns, %ids, %desc, %meta2, %gb) : [index](index, tensor<1x{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<{n_slots * na}x2xi32>, tensor<{n_slots * ng_e}xi32>)
  kernel.launch @nc16_tans_mxfp4_v4_w1[%ns, %t](%ns, %cmr, %ctg, %csl, %lat, %ids, %desc, %lut, %meta2, %gb, %stream, %scales, %h)
      : [index, index](index, index, index, index, tensor<1x768xf32>, tensor<1x{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<1024xi32>, tensor<{n_slots * na}x2xi32>, tensor<{n_slots * ng_e}xi32>, tensor<{n_slots * w1_words_v4}xi32>, tensor<{n_slots * ng_e}x24x64xi8>, tensor<1x{n_slots}x4096xf32>)
  check.return
}}
check.benchmark<@mx_w1_v4_case> @bench_mx_w1_v4
"""
    w1_v3_p50, w1_v3_min = _run_loom_bench(mx_w1_loom, "@bench_mx_w1_v3")
    w1_v4_p50, w1_v4_min = _run_loom_bench(mx_w1_loom, "@bench_mx_w1_v4")
    raw_w1_bytes = n_slots * 4096 * (768 // 2 + 24)
    print(f"Routed MXFP4 10-expert w1 (raw={raw_w1_bytes/1e6:.2f} MB):")
    print(f"  v3 nc16_tans_mxfp4_w1_act: p50={w1_v3_p50:.1f} us (min={w1_v3_min:.1f} us) -> eff={raw_w1_bytes/(w1_v3_p50*1e3):.1f} GB/s")
    print(f"  v4 nc16_tans_mxfp4_v4_w1 : p50={w1_v4_p50:.1f} us (min={w1_v4_min:.1f} us) -> eff={raw_w1_bytes/(w1_v4_p50*1e3):.1f} GB/s")

    # 4C. Routed MXFP4 10-expert w2 (~16.7% active ReLU^2): v3 raw_zskip vs v4_w2_zskip
    w2_1l_words_e = 4096 * 91 + 2
    mx_w2_loom = mx_src + f"""
kernel.def target(@nc16_mxfp4_w64) @bench_init_w2(%n_exp: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%n_exp, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%n_e: index, %ids_arg: buffer, %h_arg: buffer, %d_v3_arg: buffer, %rk_arg: buffer, %d_v4_arg: buffer, %co_arg: buffer) {{
  %e_raw = kernel.workgroup.id<x> : index
  %tid_raw = kernel.workitem.id<x> : index
  %e = index.assume %e_raw [ge(%e_raw, 0), lt(%e_raw, %n_e)] : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 63)] : index
  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %o0 = index.constant 0 : offset
  %e32 = index.cast %e : index to i32
  %is0 = index.cmp eq, %tid, %c0 : index
  scf.if %is0 {{
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<1x[%n_e]xi32>
    view.store %e32, %iv[%c0, %e] : i32, view<1x[%n_e]xi32>
    %dv3 = buffer.view %d_v3_arg[%o0] : buffer -> view<[%n_e]x8xi32>
    %dv4 = buffer.view %d_v4_arg[%o0] : buffer -> view<[%n_e]x8xi32>
    %cna = scalar.constant {na} : i32
    %c128 = scalar.constant 128 : i32
    %c768 = scalar.constant 768 : i32
    %c120 = scalar.constant 120 : i32
    %craw = scalar.constant {na * 384} : i32
    %cw4 = scalar.constant {w2_1l_words_e} : i32
    %cb = scalar.muli %e32, %cna : i32
    %rb3 = scalar.muli %e32, %craw : i32
    %sb3 = scalar.muli %e32, %c128 : i32
    %sb4 = scalar.muli %e32, %cw4 : i32
    %sr4 = scalar.muli %e32, %c768 : i32
    view.store %cna, %dv3[%e, %c0] : i32, view<[%n_e]x8xi32>
    view.store %cb, %dv3[%e, %c4] : i32, view<[%n_e]x8xi32>
    view.store %rb3, %dv3[%e, %c5] : i32, view<[%n_e]x8xi32>
    view.store %sb3, %dv3[%e, %c6] : i32, view<[%n_e]x8xi32>
    view.store %cna, %dv4[%e, %c0] : i32, view<[%n_e]x8xi32>
    view.store %cb, %dv4[%e, %c4] : i32, view<[%n_e]x8xi32>
    view.store %sb4, %dv4[%e, %c5] : i32, view<[%n_e]x8xi32>
    view.store %sr4, %dv4[%e, %c6] : i32, view<[%n_e]x8xi32>
    view.store %c120, %dv4[%e, %c7] : i32, view<[%n_e]x8xi32>
  }}
  %tot_c = index.mul %n_e, %c64 : index
  %tot_cols = index.mul %tot_c, %c64 : index
  %hv = buffer.view %h_arg[%o0] : buffer -> view<1x[%n_e]x4096xf32>
  %rkv = buffer.view %rk_arg[%o0] : buffer -> view<[%tot_cols]xi16>
  %cov = buffer.view %co_arg[%o0] : buffer -> view<[%tot_cols]xi32>
  %eb_r = index.mul %e, %c64 : index
  %eb = index.mul %eb_r, %c64 : index
  %c6_i = scalar.constant 6 : i32
  %c91_i = scalar.constant 91 : i32
  %z0_i = scalar.constant 0 : i32
  %z0_f = scalar.constant 0.0 : f32
  %o1_f = scalar.constant 1.0 : f32
  scf.for %g = [%c0 to %c64 step %c1] {{
    %col_r = index.madd %g, %c64, %tid : index
    %col = index.assume %col_r [range(%col_r, 0, 4095)] : index
    %c32 = index.cast %col : index to i32
    %rem = scalar.remsi %c32, %c6_i : i32
    %is_a = scalar.cmpi eq, %rem, %z0_i : i32
    %val = scf.select %is_a, %o1_f, %z0_f : f32
    view.store %val, %hv[%c0, %e, %col] : f32, view<1x[%n_e]x4096xf32>
    %gc_r = index.add %eb, %col : index
    %gc = index.assume %gc_r [ge(%gc_r, 0), lt(%gc_r, %tot_cols)] : index
    %rk16 = scalar.trunci %c32 : i32 to i16
    view.store %rk16, %rkv[%gc] : i16, view<[%tot_cols]xi16>
    %co32 = scalar.muli %c32, %c91_i : i32
    view.store %co32, %cov[%gc] : i32, view<[%tot_cols]xi32>
  }}
  kernel.return
}}

check.case public @mx_w2_v3_case {{
  %t = check.literal value(1) : index
  %ns = check.literal value({n_slots}) : index
  %ctb = check.literal value({n_slots * 128}) : index
  %ctc = check.literal value({n_slots * 4096}) : index
  %crl = check.literal value({n_slots * 4096 * 384}) : index
  %ids = check.generate.fill value(0) : tensor<1x{n_slots}xi32>
  %h = check.generate.fill value(0.0) : tensor<1x{n_slots}x4096xf32>
  %tw = check.generate.fill value(0.1) : tensor<1x{n_slots}xf32>
  %dv3 = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %dv4 = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %kv = check.generate.fill value(1) : tensor<16xi32>
  %sc = check.generate.fill value(120) : tensor<{n_slots * 128}x12x64xi8>
  %rk = check.generate.fill value(0) : tensor<{n_slots * 4096}xi16>
  %co = check.generate.fill value(0) : tensor<{n_slots * 4096}xi32>
  %raw = check.generate.fill value(0) : tensor<{n_slots * 4096 * 384}xi8>
  %out = check.generate.fill value(0.0) : tensor<1x{n_slots * 32}x768xf32>
  kernel.launch @bench_init_w2[%ns](%ns, %ids, %h, %dv3, %rk, %dv4, %co)
      : [index](index, tensor<1x{n_slots}xi32>, tensor<1x{n_slots}x4096xf32>, tensor<{n_slots}x8xi32>, tensor<{n_slots * 4096}xi16>, tensor<{n_slots}x8xi32>, tensor<{n_slots * 4096}xi32>)
  kernel.launch @nc16_tans_mxfp4_w2_raw_zskip[%ns, %t](%ns, %ctb, %ctc, %crl, %h, %ids, %tw, %dv3, %kv, %sc, %rk, %raw, %out)
      : [index, index](index, index, index, index, tensor<1x{n_slots}x4096xf32>, tensor<1x{n_slots}xi32>, tensor<1x{n_slots}xf32>, tensor<{n_slots}x8xi32>, tensor<16xi32>, tensor<{n_slots * 128}x12x64xi8>, tensor<{n_slots * 4096}xi16>, tensor<{n_slots * 4096 * 384}xi8>, tensor<1x{n_slots * 32}x768xf32>)
  check.return
}}
check.benchmark<@mx_w2_v3_case> @bench_mx_w2_v3

check.case public @mx_w2_v4_case {{
  %t = check.literal value(1) : index
  %ns = check.literal value({n_slots}) : index
  %csc = check.literal value({n_slots * 768}) : index
  %ctc = check.literal value({n_slots * 4096}) : index
  %csl = check.literal value({n_slots * w2_1l_words_e}) : index
  %ids = check.generate.fill value(0) : tensor<1x{n_slots}xi32>
  %h = check.generate.fill value(0.0) : tensor<1x{n_slots}x4096xf32>
  %tw = check.generate.fill value(0.1) : tensor<1x{n_slots}xf32>
  %dv3 = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %dv4 = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %lut = check.generate.fill value({lut_mx}) : tensor<1024xi32>
  %sc = check.generate.fill value(120) : tensor<{n_slots * 768}x128xi8>
  %rk = check.generate.fill value(0) : tensor<{n_slots * 4096}xi16>
  %co = check.generate.fill value(0) : tensor<{n_slots * 4096}xi32>
  %st = check.generate.fill value(0) : tensor<{n_slots * w2_1l_words_e}xi32>
  %out = check.generate.fill value(0.0) : tensor<1x{n_slots * 16}x768xf32>
  kernel.launch @bench_init_w2[%ns](%ns, %ids, %h, %dv3, %rk, %dv4, %co)
      : [index](index, tensor<1x{n_slots}xi32>, tensor<1x{n_slots}x4096xf32>, tensor<{n_slots}x8xi32>, tensor<{n_slots * 4096}xi16>, tensor<{n_slots}x8xi32>, tensor<{n_slots * 4096}xi32>)
  kernel.launch @nc16_tans_mxfp4_v4_w2_zskip[%ns, %t](%ns, %csc, %ctc, %csl, %h, %ids, %tw, %dv4, %lut, %sc, %co, %st, %out)
      : [index, index](index, index, index, index, tensor<1x{n_slots}x4096xf32>, tensor<1x{n_slots}xi32>, tensor<1x{n_slots}xf32>, tensor<{n_slots}x8xi32>, tensor<1024xi32>, tensor<{n_slots * 768}x128xi8>, tensor<{n_slots * 4096}xi32>, tensor<{n_slots * w2_1l_words_e}xi32>, tensor<1x{n_slots * 16}x768xf32>)
  check.return
}}
check.benchmark<@mx_w2_v4_case> @bench_mx_w2_v4
"""
    w2_v3_p50, w2_v3_min = _run_loom_bench(mx_w2_loom, "@bench_mx_w2_v3")
    w2_v4_p50, w2_v4_min = _run_loom_bench(mx_w2_loom, "@bench_mx_w2_v4")
    raw_w2_bytes = n_slots * (768 * 2048 + 768 * 128)
    print(f"Routed MXFP4 10-expert w2 (raw={raw_w2_bytes/1e6:.2f} MB, ~16.7% active ReLU^2):")
    print(f"  v3 nc16_tans_mxfp4_w2_raw_zskip: p50={w2_v3_p50:.1f} us (min={w2_v3_min:.1f} us) -> eff={raw_w2_bytes/(w2_v3_p50*1e3):.1f} GB/s")
    print(f"  v4 nc16_tans_mxfp4_v4_w2_zskip : p50={w2_v4_p50:.1f} us (min={w2_v4_min:.1f} us) -> eff={raw_w2_bytes/(w2_v4_p50*1e3):.1f} GB/s")


def main() -> int:
    ap = argparse.ArgumentParser(description="NC16-v4 CPU & GPU verification + benchmark suite")
    ap.add_argument("--mode", choices=("cpu", "gpu", "bench", "all"), default="cpu")
    args = ap.parse_args()

    if args.mode in ("cpu", "all"):
        test_cpu_synthetic_v4()
        test_cpu_real_weights_v4_archive()
    if args.mode in ("gpu", "all"):
        test_gpu_bf16_v4_parity()
        test_gpu_mxfp4_v4_parity()
    if args.mode in ("bench", "all"):
        run_gpu_throughput_bench()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
