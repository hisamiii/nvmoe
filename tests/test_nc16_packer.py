#!/usr/bin/env python3
"""Verification suite for unified .nc16 v3 (table_log=10) packer + C tANS codec.

Verifies:
  1. 0-byte diff between C packer/tans_codec.c and Python kernels/gpu/tans_ref.py
     on LUTs (BF16 & MXFP4), row-major BF16, K-major zskip BF16 w2, row-major
     MXFP4 + 1-bit E8M0, K-major zskip MXFP4 w2 (v2 legacy), and raw K-major
     column-contiguous MXFP4 w2 (v3 W2_RAW_KM).
  2. Unused F32 *.qscale_weight (~147 MiB) dropped from dense classification.
  3. Real NemoChonk-Nano multi-layer .nc16 pack + bit-exact round-trip decode
     (0 bit mismatches across dense BF16, dense zskip w2, raw F32, routed MXFP4
     experts with joint dead-neuron strip + exact matvec equivalence).

Runnable with:
  /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_packer.py
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "packer"))
sys.path.insert(0, str(REPO_ROOT / "kernels" / "gpu"))

import pack_nc16 as pnc  # noqa: E402
import tans_ref as ref  # noqa: E402

_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def dequant_mxfp4(packed_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    R, C_half = packed_u8.shape
    C = C_half * 2
    nib = np.empty((R, C), dtype=np.uint8)
    nib[:, 0::2] = packed_u8 & 0x0F
    nib[:, 1::2] = packed_u8 >> 4
    vals = _E2M1_LUT[nib]
    scales = np.ldexp(1.0, scale_u8.astype(np.int32) - 127).astype(np.float32)
    scales_exp = np.repeat(scales, 32, axis=1)
    return vals * scales_exp


def test_c_vs_tans_ref_zero_byte_diff() -> None:
    """Verify C packer/tans_codec.c matches kernels/gpu/tans_ref.py with 0 byte diff."""
    lib = pnc.load_codec()
    rng = np.random.default_rng(20261224)

    # 1. Row-major BF16 wave64 (including non-multiple-of-64 N = 130)
    n, k = 130, 256
    w_bf16 = ref.f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(n, k)).astype(np.float32))
    exps = ((w_bf16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    counts = np.bincount(exps.ravel(), minlength=256).astype(np.uint64)

    py_lut, py_meta, py_stream, py_sm, py_tbl = ref.pack_tans_bf16_matrix(w_bf16)
    c_tbl = pnc.build_table_from_counts(lib, counts, 256)
    c_lut = np.ctypeslib.as_array(c_tbl.lut_bf16).view(np.int32)
    assert np.array_equal(c_lut, py_lut), "BF16 LUT diff between C and tans_ref.py!"

    c_meta, c_stream, c_sm = pnc.pack_bf16_w64_c(lib, c_tbl, w_bf16)
    assert c_meta.tobytes() == py_meta.tobytes(), "BF16 row_meta byte diff!"
    assert c_stream.view(np.int32).tobytes() == py_stream.tobytes(), "BF16 stream byte diff!"
    assert c_sm.view(np.int8).tobytes() == py_sm.tobytes(), "BF16 sm byte diff!"

    rec_bf16 = np.empty_like(w_bf16)
    rc = lib.tans_decode_bf16_w64(
        ctypes.byref(c_tbl), n, k, c_meta.ctypes.data,
        c_stream.ctypes.data, c_stream.size, c_sm.ctypes.data, rec_bf16.ctypes.data
    )
    assert rc == 0 and np.array_equal(rec_bf16, w_bf16)

    # 2. K-major BF16 w2 zskip (N = 1536, K = 64)
    n2, k2 = 1536, 64
    w2_bf16 = ref.f32_to_bf16_u16(rng.normal(0.0, 0.15, size=(n2, k2)).astype(np.float32))
    exps2 = ((w2_bf16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    counts2 = np.bincount(exps2.ravel(), minlength=256).astype(np.uint64)

    py_lut2, py_coff2, py_st2, py_sm2, _ = ref.pack_tans_bf16_w2_zskip(w2_bf16)
    c_tbl2 = pnc.build_table_from_counts(lib, counts2, 256)
    assert np.array_equal(np.ctypeslib.as_array(c_tbl2.lut_bf16).view(np.int32), py_lut2)
    c_coff2, c_st2, c_sm2 = pnc.pack_bf16_w2_zskip_c(lib, c_tbl2, w2_bf16)
    assert c_coff2.tobytes() == py_coff2.tobytes(), "BF16 w2_zskip col_off byte diff!"
    assert c_st2.view(np.int32).tobytes() == py_st2.tobytes(), "BF16 w2_zskip stream byte diff!"
    assert c_sm2.tobytes() == py_sm2.tobytes(), "BF16 w2_zskip sm byte diff!"

    rec_w2 = np.empty_like(w2_bf16)
    rc = lib.tans_decode_bf16_w2_zskip(
        ctypes.byref(c_tbl2), n2, k2, c_coff2.ctypes.data,
        c_st2.ctypes.data, c_st2.size, c_sm2.ctypes.data, rec_w2.ctypes.data
    )
    assert rc == 0 and np.array_equal(rec_w2, w2_bf16)

    # 3. Row-major MXFP4 + 1-bit+escape E8M0 (N = 70, 24 blocks)
    nm, nbm = 70, 24
    nibs = rng.integers(0, 16, size=(nm, nbm, 32), dtype=np.uint8)
    sc = rng.choice([120, 121, 118, 125, 0, 1], size=(nm, nbm), p=[0.5, 0.4, 0.03, 0.03, 0.02, 0.02]).astype(np.uint8)
    ncnt = np.bincount(nibs.ravel(), minlength=16).astype(np.uint64)

    py_mlut, py_mmeta, py_mst, _ = ref.pack_tans_mxfp4_rows(nibs, sc, base_e8m0=120)
    c_mtbl = pnc.build_table_from_counts(lib, ncnt, 16)
    assert np.array_equal(np.ctypeslib.as_array(c_mtbl.lut_mxfp4).view(np.int32), py_mlut), "MXFP4 LUT diff!"
    c_mmeta, c_mst = pnc.pack_mxfp4_rows_w64_c(lib, c_mtbl, nibs.reshape(nm, nbm * 32), sc, 120)
    assert c_mmeta.tobytes() == py_mmeta.tobytes(), "MXFP4 row_meta byte diff!"
    assert c_mst.view(np.int32).tobytes() == py_mst.tobytes(), "MXFP4 stream byte diff!"

    rec_nibs = np.empty((nm, nbm * 32), dtype=np.uint8)
    rec_sc = np.empty((nm, nbm), dtype=np.uint8)
    rc = lib.tans_decode_mxfp4_rows_w64(
        ctypes.byref(c_mtbl), nm, nbm, 120, c_mmeta.ctypes.data,
        c_mst.ctypes.data, c_mst.size, rec_nibs.ctypes.data, rec_sc.ctypes.data
    )
    assert rc == 0 and np.array_equal(rec_nibs, nibs.reshape(nm, nbm * 32)) and np.array_equal(rec_sc, sc)

    # 4. K-major MXFP4 w2 zskip (768 x 4 blocks)
    nbw2 = 4
    nibs2 = rng.integers(0, 16, size=(768, nbw2, 32), dtype=np.uint8)
    sc2 = rng.choice([120, 121, 117, 126], size=(768, nbw2), p=[0.5, 0.4, 0.05, 0.05]).astype(np.uint8)
    ncnt2 = np.bincount(nibs2.ravel(), minlength=16).astype(np.uint64)

    py_wlut, py_wsc, py_wcoff, py_wst, _ = ref.pack_tans_mxfp4_w2_zskip(nibs2, sc2)
    c_wtbl = pnc.build_table_from_counts(lib, ncnt2, 16)
    assert np.array_equal(np.ctypeslib.as_array(c_wtbl.lut_mxfp4).view(np.int32), py_wlut)
    c_wsc, c_wcoff, c_wst = pnc.pack_mxfp4_w2_zskip_c(lib, c_wtbl, nibs2.reshape(768, nbw2 * 32), sc2)
    assert c_wsc.tobytes() == py_wsc.tobytes(), "MXFP4 w2_zskip scales byte diff!"
    assert c_wcoff.tobytes() == py_wcoff.tobytes(), "MXFP4 w2_zskip col_off byte diff!"
    assert c_wst.view(np.int32).tobytes() == py_wst.tobytes(), "MXFP4 w2_zskip stream byte diff!"

    rec_w2n = np.empty((768, nbw2 * 32), dtype=np.uint8)
    rec_w2s = np.empty((768, nbw2), dtype=np.uint8)
    rc = lib.tans_decode_mxfp4_w2_zskip(
        ctypes.byref(c_wtbl), nbw2, 0, c_wsc.ctypes.data, c_wcoff.ctypes.data,
        c_wst.ctypes.data, c_wst.size, rec_w2n.ctypes.data, rec_w2s.ctypes.data
    )
    assert rc == 0 and np.array_equal(rec_w2n, nibs2.reshape(768, nbw2 * 32)) and np.array_equal(rec_w2s, sc2)

    # 5. Raw K-major column-contiguous MXFP4 w2 (v3 W2_RAW_KM), with dead columns
    nbw2b = 128
    n_cols_b = nbw2b * 32
    na_b = 3517  # non-multiple of 32 on purpose
    alive_idx_b = np.sort(rng.choice(n_cols_b, size=na_b, replace=False))
    alive_mask_b = np.zeros(n_cols_b, dtype=bool)
    alive_mask_b[alive_idx_b] = True
    bm_b = np.packbits(alive_mask_b.astype(np.uint8), bitorder="little").view(np.uint64)
    nibs_b = rng.integers(0, 16, size=(768, na_b), dtype=np.uint8)
    nibs_b[nibs_b == 8] = 0
    sc_b = rng.choice([120, 121, 117, 126, 0, 1], size=(768, nbw2b), p=[0.4, 0.3, 0.1, 0.1, 0.05, 0.05]).astype(np.uint8)

    c_bsc, c_brk, c_braw = pnc.pack_mxfp4_w2_raw_km_c(lib, nibs_b, sc_b, alive_bitmap=bm_b, n_alive=na_b)
    p_bsc, p_brk, p_braw = ref.pack_mxfp4_w2_raw_km(nibs_b, sc_b, alive_bitmap=bm_b)
    assert c_bsc.tobytes() == p_bsc.tobytes(), "raw w2 scales byte diff!"
    assert c_brk.tobytes() == p_brk.tobytes(), "raw w2 col_rank byte diff!"
    assert c_braw.tobytes() == p_braw.tobytes(), "raw w2 raw bytes diff!"
    assert c_braw.size == na_b * 384

    rec_bn = np.empty((768, n_cols_b), dtype=np.uint8)
    rec_bs = np.empty((768, nbw2b), dtype=np.uint8)
    rc = lib.nc16_decode_mxfp4_w2_raw_km(
        nbw2b, bm_b.ctypes.data, c_bsc.ctypes.data, c_brk.ctypes.data,
        c_braw.ctypes.data, c_braw.size, rec_bn.ctypes.data, rec_bs.ctypes.data
    )
    assert rc == 0
    exp_bn = np.zeros((768, n_cols_b), dtype=np.uint8)
    exp_bn[:, alive_idx_b] = nibs_b
    assert np.array_equal(rec_bn, exp_bn), "raw w2 decode nibble mismatch!"
    assert np.array_equal(rec_bs, sc_b), "raw w2 decode scale mismatch!"

    print("[PASS] C tans_codec.c vs Python tans_ref.py: 0 byte diff across all LUTs & 5 GPU wire formats (incl. v3 raw w2)!")


def test_qscale_dropped_from_dense() -> None:
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    dense, vision, embed = idx.classify()
    idx.close()
    assert not any(k.endswith(".qscale_weight") for k in dense), "qscale_weight leaked into dense!"
    assert not any(k.endswith(".qscale_weight") for k in vision), "qscale_weight leaked into vision!"
    assert embed == "tok_embeddings.weight"
    print(f"[PASS] classify() dropped all *.qscale_weight (dense={len(dense)} tensors, vision={len(vision)} tensors)")


def read_nc16_tables(lib: ctypes.CDLL, f, hdr: pnc.Nc16GlobalHeader) -> List[pnc.TansTable]:
    f.seek(hdr.tans_tables_offset)
    tables: List[pnc.TansTable] = []
    hdr_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
    for tid in range(hdr.tans_tables_count):
        th = pnc.Nc16TansTableHdr.from_buffer_copy(f.read(hdr_sz))
        assert th.table_id == tid
        assert th.table_log == pnc.NC16_TABLE_LOG == 10
        assert th.dtable_bytes == 4096
        assert sum(int(th.norm_freq[i]) for i in range(th.alphabet_size)) == 1024
        lut = f.read(th.dtable_bytes)
        assert pnc.crc32_bytes(lib, bytes(th.norm_freq) + lut) == th.crc32
        pad_len = pnc.align_up(hdr_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN) - (hdr_sz + th.dtable_bytes)
        if pad_len:
            f.read(pad_len)
        tbl = pnc.TansTable()
        rc = lib.tans_build_table(ctypes.byref(tbl), th.norm_freq, th.alphabet_size, th.table_log)
        assert rc == 0
        if th.flags & pnc.NC16_TANS_FLAG_MXFP4_NIB:
            assert bytes(tbl.lut_mxfp4) == lut
        else:
            assert bytes(tbl.lut_bf16) == lut
        tables.append(tbl)
    return tables


def verify_archive(nc16_path: str, model_dir: str) -> dict:
    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(model_dir)
    results = {
        "dense_checked": 0,
        "dense_zskip_checked": 0,
        "experts_checked": 0,
        "dead_cols_total": 0,
        "total_cols": 0,
        "max_matvec_abs_err": 0.0,
    }

    with open(nc16_path, "rb") as f:
        hdr = pnc.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
        assert bytes(hdr.magic) == pnc.NC16_MAGIC
        assert hdr.version == pnc.NC16_VERSION == 3
        assert hdr.table_log == 10
        assert hdr.page_align == 4096
        saved_crc = hdr.header_crc32
        hdr.header_crc32 = 0
        assert pnc.crc32_bytes(lib, bytes(hdr)) == saved_crc
        assert bytes(hdr.model_sha256) == idx.index_sha256

        tables = read_nc16_tables(lib, f, hdr)

        # Verify dense tensors
        f.seek(hdr.dense_toc_offset)
        dense_descs = [pnc.Nc16TensorDesc.from_buffer_copy(f.read(128)) for _ in range(hdr.dense_toc_count)]
        for td in dense_descs:
            name = td.name.decode("utf-8")
            orig = idx.read_bytes(name)
            assert len(orig) == td.raw_bytes
            assert pnc.crc32_bytes(lib, orig) == td.crc32
            f.seek(td.file_offset)
            if td.codec == pnc.NC16_CODEC_RAW:
                assert f.read(td.stream0_bytes) == orig
            elif td.codec == pnc.NC16_CODEC_BF16_TANS_W64:
                n, k = int(td.shape[0]), int(td.shape[1])
                s0 = np.frombuffer(f.read(td.stream0_bytes), dtype=np.int32)
                f.seek(td.file_offset + td.stream1_off)
                s1 = np.frombuffer(f.read(td.stream1_bytes), dtype=np.uint32)
                f.seek(td.file_offset + pnc.tensor_stream2_off(td))
                s2 = np.frombuffer(f.read(td.stream2_bytes), dtype=np.uint8)
                dst = np.empty((n, k), dtype=np.uint16)
                rc = lib.tans_decode_bf16_w64(
                    ctypes.byref(tables[td.table_id]), n, k,
                    s0.ctypes.data, s1.ctypes.data, s1.size, s2.ctypes.data, dst.ctypes.data
                )
                assert rc == 0 and dst.tobytes() == orig, f"BF16 W64 mismatch on {name}"
            elif td.codec == pnc.NC16_CODEC_BF16_W2_ZSKIP:
                n, k = int(td.shape[0]), int(td.shape[1])
                s0 = np.frombuffer(f.read(td.stream0_bytes), dtype=np.int32)
                f.seek(td.file_offset + td.stream1_off)
                s1 = np.frombuffer(f.read(td.stream1_bytes), dtype=np.uint32)
                f.seek(td.file_offset + pnc.tensor_stream2_off(td))
                s2 = np.frombuffer(f.read(td.stream2_bytes), dtype=np.int32)
                dst = np.empty((n, k), dtype=np.uint16)
                rc = lib.tans_decode_bf16_w2_zskip(
                    ctypes.byref(tables[td.table_id]), n, k,
                    s0.ctypes.data, s1.ctypes.data, s1.size, s2.ctypes.data, dst.ctypes.data
                )
                assert rc == 0 and dst.tobytes() == orig, f"BF16 W2_ZSKIP mismatch on {name}"
                results["dense_zskip_checked"] += 1
            else:
                raise AssertionError(f"unknown codec {td.codec}")
            results["dense_checked"] += 1

        # Verify expert slabs
        f.seek(hdr.expert_toc_offset)
        exp_descs = [pnc.Nc16ExpertDesc.from_buffer_copy(f.read(64)) for _ in range(hdr.expert_toc_count)]
        rng = np.random.default_rng(42)
        x_test = rng.standard_normal(768, dtype=np.float32)

        prev_end = hdr.expert_data_offset
        for ed_i, ed in enumerate(exp_descs):
            assert ed.file_offset % 4096 == 0 and ed.slab_bytes % 4096 == 0
            assert ed.file_offset == prev_end
            prev_end = ed.file_offset + ed.slab_bytes

            f.seek(ed.file_offset)
            payload = f.read(ed.payload_bytes)
            assert pnc.crc32_bytes(lib, payload) == ed.crc32

            sh = pnc.Nc16ExpertSlabHdr.from_buffer_copy(payload[:640])
            assert sh.magic == pnc.NC16_SLAB_MAGIC
            assert sh.n_alive == ed.n_alive
            na = sh.n_alive
            ml, e = sh.layer_idx, sh.expert_idx

            w1m = np.frombuffer(payload, dtype=np.int32, count=sh.w1_meta_len // 4, offset=sh.w1_meta_off)
            w1s = np.frombuffer(payload, dtype=np.uint32, count=sh.w1_stream_len // 4, offset=sh.w1_stream_off)
            w2sc = np.frombuffer(payload, dtype=np.int8, count=sh.w2_scales_len, offset=sh.w2_scales_off)
            assert sh.flags & pnc.NC16_SLAB_FLAG_W2_RAW_KM, "v3 slabs must use raw K-major w2"
            assert sh.tbl_w2_nib == pnc.NC16_TBL_NONE
            w2rk = np.frombuffer(payload, dtype=np.uint16, count=sh.w2_col_off_len // 2, offset=sh.w2_col_off_off)
            w2raw = np.frombuffer(payload, dtype=np.uint8, count=sh.w2_stream_len, offset=sh.w2_stream_off)
            assert sh.w2_col_off_len == 4096 * 2, sh.w2_col_off_len
            assert sh.w2_stream_len == na * 384, (sh.w2_stream_len, na)

            dec_w1n = np.empty((na, 768), dtype=np.uint8)
            dec_w1s = np.empty((na, 24), dtype=np.uint8)
            rc = lib.tans_decode_mxfp4_rows_w64(
                ctypes.byref(tables[sh.tbl_w1_nib]), na, 24, sh.w1_base_e8m0,
                w1m.ctypes.data, w1s.ctypes.data, w1s.size, dec_w1n.ctypes.data, dec_w1s.ctypes.data
            )
            assert rc == 0

            bm_words = np.array([sh.alive_bitmap[i] for i in range(64)], dtype=np.uint64)
            dec_w2n = np.empty((768, 4096), dtype=np.uint8)
            dec_w2s = np.empty((768, 128), dtype=np.uint8)
            rc = lib.nc16_decode_mxfp4_w2_raw_km(
                128, bm_words.ctypes.data, w2sc.ctypes.data, w2rk.ctypes.data,
                w2raw.ctypes.data, w2raw.size, dec_w2n.ctypes.data, dec_w2s.ctypes.data
            )
            assert rc == 0

            # Compare bit-exact against safetensors
            orig_w1 = np.frombuffer(idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight"), dtype=np.uint8).reshape(4096, 384)
            orig_w1s = np.frombuffer(idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale"), dtype=np.uint8).reshape(4096, 24)
            orig_w2 = np.frombuffer(idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight"), dtype=np.uint8).reshape(768, 2048)
            orig_w2s = np.frombuffer(idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale"), dtype=np.uint8).reshape(768, 128)

            alive_mask = np.unpackbits(bm_words.view(np.uint8), bitorder="little").astype(bool)
            alive_idx = np.nonzero(alive_mask)[0]
            assert len(alive_idx) == na

            # Check p01 packed orig_col matches alive_idx
            p01_u = w1m.reshape(na, 3)[:, 0].astype(np.uint32)
            packed_oc = ((p01_u >> 10) & 0x3F) | (((p01_u >> 26) & 0x3F) << 6)
            assert np.array_equal(packed_oc, alive_idx.astype(np.uint32))

            o_w1n = np.empty((4096, 768), dtype=np.uint8)
            o_w1n[:, 0::2] = orig_w1 & 0x0F
            o_w1n[:, 1::2] = orig_w1 >> 4
            o_w1n = np.where(o_w1n == 8, 0, o_w1n)

            o_w2n = np.empty((768, 4096), dtype=np.uint8)
            o_w2n[:, 0::2] = orig_w2 & 0x0F
            o_w2n[:, 1::2] = orig_w2 >> 4
            o_w2n = np.where(o_w2n == 8, 0, o_w2n)

            assert np.array_equal(dec_w1n, o_w1n[alive_idx])
            assert np.array_equal(dec_w1s, orig_w1s[alive_idx])
            assert np.array_equal(dec_w2n, o_w2n)
            assert np.array_equal(dec_w2s, orig_w2s)

            # Exact FP64 matvec equivalence
            if ed_i < 4:
                ref_w1 = dequant_mxfp4(orig_w1, orig_w1s)
                ref_w2 = dequant_mxfp4(orig_w2, orig_w2s)
                rec_w1_pk = (dec_w1n[:, 0::2] | (dec_w1n[:, 1::2] << 4)).astype(np.uint8)
                rec_w1 = dequant_mxfp4(rec_w1_pk, dec_w1s)
                rec_w2_pk = (dec_w2n[:, 0::2] | (dec_w2n[:, 1::2] << 4)).astype(np.uint8)
                rec_w2 = dequant_mxfp4(rec_w2_pk, dec_w2s)
                x64 = x_test.astype(np.float64)
                y_ref = ref_w2.astype(np.float64) @ np.square(np.maximum(ref_w1.astype(np.float64) @ x64, 0.0))
                h_rec = np.zeros(4096, dtype=np.float64)
                h_rec[alive_idx] = np.square(np.maximum(rec_w1.astype(np.float64) @ x64, 0.0))
                y_rec = rec_w2.astype(np.float64) @ h_rec
                err = float(np.max(np.abs(y_ref - y_rec)))
                assert err == 0.0, f"matvec diff {err} on L{ml}.E{e}"
                results["max_matvec_abs_err"] = max(results["max_matvec_abs_err"], err)

            results["experts_checked"] += 1
            results["dead_cols_total"] += 4096 - na
            results["total_cols"] += 4096

    idx.close()
    return results


def test_real_weight_pack_and_verify() -> None:
    dense_subset = [
        "layers.0.attention.wk.weight",
        "layers.1.ffn.ffn.w2.weight",
        "layers.5.shared_experts.w2.weight",
        "layers.12.router_biases",
        "norm.weight",
    ]
    with tempfile.TemporaryDirectory(prefix="nc16_pack_v2_") as tmp:
        out_path = os.path.join(tmp, "test_v2.nc16")
        stats = pnc.pack_nc16(
            model_dir=pnc.DEFAULT_MODEL_DIR,
            out_path=out_path,
            layers_subset=[5, 66],
            experts_subset=[0, 1, 2, 3],
            dense_names=dense_subset,
            include_embed=True,
            embed_max_rows=64,
            include_vision=False,
        )
        ver = verify_archive(out_path, pnc.DEFAULT_MODEL_DIR)
        assert ver["dense_checked"] == len(dense_subset)
        assert ver["dense_zskip_checked"] == 2
        assert ver["experts_checked"] == 8
        assert ver["max_matvec_abs_err"] == 0.0
        ratio_d = stats["dense_raw_bytes"] / stats["dense_packed_bytes"]
        ratio_e = stats["expert_raw_bytes"] / stats["expert_slab_bytes"]
        print(
            f"[PASS] real-weight .nc16 v3 round-trip: dense={stats['dense_packed_bytes']/1e6:.2f} MB "
            f"({ratio_d:.3f}x, {ver['dense_zskip_checked']} zskip), "
            f"8 experts={stats['expert_slab_bytes']/1e6:.2f} MB ({ratio_e:.3f}x), "
            f"dead={ver['dead_cols_total']}/{ver['total_cols']}, err=0.0"
        )


def main() -> int:
    test_c_vs_tans_ref_zero_byte_diff()
    test_qscale_dropped_from_dense()
    test_real_weight_pack_and_verify()
    print("ALL PACKER V3 TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
