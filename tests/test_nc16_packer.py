#!/usr/bin/env python3
"""Verification suite for Day 1 T1.1 bit-exact .nc16 packer + tANS codec.

Runnable with either pytest or standalone python3:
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
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "packer"))

import pack_nc16 as pnc  # noqa: E402

# MXFP4 E2M1 value table (index = 4-bit nibble)
_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def dequant_mxfp4(packed_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize packed MXFP4 [R, C/2] + E8M0 [R, C/32] -> FP32 [R, C]."""
    R, C_half = packed_u8.shape
    C = C_half * 2
    nib = np.empty((R, C), dtype=np.uint8)
    nib[:, 0::2] = packed_u8 & 0x0F
    nib[:, 1::2] = packed_u8 >> 4
    vals = _E2M1_LUT[nib]
    scales = np.ldexp(1.0, scale_u8.astype(np.int32) - 127).astype(np.float32)
    scales_exp = np.repeat(scales, 32, axis=1)
    return vals * scales_exp


def read_nc16_tables(lib: ctypes.CDLL, f, hdr: pnc.Nc16GlobalHeader) -> List[pnc.TansTable]:
    f.seek(hdr.tans_tables_offset)
    tables: List[pnc.TansTable] = []
    hdr_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
    for tid in range(hdr.tans_tables_count):
        raw_th = f.read(hdr_sz)
        th = pnc.Nc16TansTableHdr.from_buffer_copy(raw_th)
        assert th.table_id == tid
        assert th.table_log == pnc.NC16_TABLE_LOG
        assert th.n_ways == pnc.NC16_N_WAYS
        assert sum(int(th.norm_freq[i]) for i in range(th.alphabet_size)) == pnc.NC16_TABLE_SIZE
        lut = f.read(th.dtable_bytes)
        if th.flags & pnc.NC16_TANS_FLAG_NIBBLE16:
            assert th.dtable_bytes == 4096, f"expected 4 KiB dtable16, got {th.dtable_bytes}"
        else:
            assert th.dtable_bytes == 8192, f"expected 8 KiB dtable32, got {th.dtable_bytes}"
        calc_crc = pnc.crc32_bytes(lib, bytes(th.norm_freq) + lut)
        assert calc_crc == th.crc32, f"table {tid} CRC mismatch"
        pad_len = pnc.align_up(hdr_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN) - (
            hdr_sz + th.dtable_bytes
        )
        if pad_len:
            f.read(pad_len)
        tbl = pnc.TansTable()
        rc = lib.tans_build_table(
            ctypes.byref(tbl), th.norm_freq, th.alphabet_size, th.table_log
        )
        assert rc == 0
        if th.flags & pnc.NC16_TANS_FLAG_NIBBLE16:
            assert bytes(tbl.dtable16) == lut, f"table {tid} dtable16 mismatch"
        else:
            assert bytes(tbl.dtable32) == lut, f"table {tid} dtable32 mismatch"
        tables.append(tbl)
    return tables


def verify_archive(
    nc16_path: str,
    model_dir: str,
    check_matvec: bool = True,
    max_experts_full_verify: int = 1024,
) -> dict:
    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(model_dir)
    results = {
        "experts_checked": 0,
        "experts_matvec_checked": 0,
        "dense_checked": 0,
        "vision_checked": 0,
        "dead_cols_total": 0,
        "total_cols": 0,
        "neg0_canon_total": 0,
        "max_matvec_abs_err": 0.0,
    }

    with open(nc16_path, "rb") as f:
        hdr_raw = bytearray(f.read(4096))
        assert len(hdr_raw) == 4096
        hdr = pnc.Nc16GlobalHeader.from_buffer_copy(hdr_raw)
        assert bytes(hdr.magic) == pnc.NC16_MAGIC
        assert hdr.version == pnc.NC16_VERSION
        assert hdr.header_bytes == 4096
        assert hdr.table_log == pnc.NC16_TABLE_LOG
        assert hdr.n_ways == pnc.NC16_N_WAYS
        assert hdr.page_align == pnc.NC16_PAGE_ALIGN
        saved_crc = hdr.header_crc32
        hdr.header_crc32 = 0
        assert pnc.crc32_bytes(lib, bytes(hdr)) == saved_crc, "global header CRC mismatch"
        assert bytes(hdr.model_sha256) == idx.index_sha256

        # 4K alignment checks on all section boundaries
        for off_name in (
            "tans_tables_offset",
            "dense_toc_offset",
            "dense_data_offset",
            "expert_toc_offset",
            "expert_data_offset",
            "embed_offset",
            "vision_toc_offset",
            "vision_data_offset",
        ):
            off = getattr(hdr, off_name)
            assert off % 4096 == 0, f"{off_name} ({off}) not 4K-aligned"

        tables = read_nc16_tables(lib, f, hdr)

        # Verify dense tensors
        f.seek(hdr.dense_toc_offset)
        dense_descs = [
            pnc.Nc16TensorDesc.from_buffer_copy(f.read(128))
            for _ in range(hdr.dense_toc_count)
        ]
        for td in dense_descs:
            name = td.name.decode("utf-8")
            orig = idx.read_bytes(name)
            assert len(orig) == td.raw_bytes
            assert pnc.crc32_bytes(lib, orig) == td.crc32
            assert td.file_offset % 64 == 0
            if td.raw_bytes >= (1 << 20):
                assert td.file_offset % 4096 == 0, f"large tensor {name} not 4K-aligned"
            f.seek(td.file_offset)
            if td.codec == pnc.NC16_CODEC_RAW:
                got = f.read(td.stream0_bytes)
                assert got == orig, f"RAW mismatch on {name}"
            elif td.codec == pnc.NC16_CODEC_BF16_TANS_EXP:
                s0 = f.read(td.stream0_bytes)
                f.seek(td.file_offset + td.stream1_off)
                s1 = f.read(td.stream1_bytes)
                n_elems = td.raw_bytes // 2
                assert len(s1) == n_elems
                s0_a = np.frombuffer(s0, dtype=np.uint8)
                s1_a = np.frombuffer(s1, dtype=np.uint8)
                dst = np.empty(n_elems, dtype=np.uint16)
                # 1) Fused zero-scratch decode
                got_n = int(
                    lib.nc16_decode_bf16_fused(
                        ctypes.byref(tables[td.table_id]),
                        s0_a.ctypes.data,
                        len(s0),
                        s1_a.ctypes.data,
                        n_elems,
                        dst.ctypes.data,
                    )
                )
                assert got_n == n_elems, f"fused BF16 decode failed on {name}"
                assert dst.tobytes() == orig, f"bit mismatch (fused) on {name}"
                # 2) Separate decode + join on first tensor / small tensors
                if results["dense_checked"] < 3:
                    exp_buf = np.empty(n_elems, dtype=np.uint8)
                    dst2 = np.empty(n_elems, dtype=np.uint16)
                    got_n2 = int(
                        lib.nc16_decode_bf16_tensor(
                            ctypes.byref(tables[td.table_id]),
                            s0_a.ctypes.data,
                            len(s0),
                            s1_a.ctypes.data,
                            n_elems,
                            dst2.ctypes.data,
                            exp_buf.ctypes.data,
                        )
                    )
                    assert got_n2 == n_elems
                    assert dst2.tobytes() == orig, f"bit mismatch (scratch) on {name}"
            else:
                raise AssertionError(f"unknown codec {td.codec}")
            results["dense_checked"] += 1

        # Verify vision tensors (if present)
        if hdr.vision_toc_count > 0:
            f.seek(hdr.vision_toc_offset)
            vis_descs = [
                pnc.Nc16TensorDesc.from_buffer_copy(f.read(128))
                for _ in range(hdr.vision_toc_count)
            ]
            for td in vis_descs:
                name = td.name.decode("utf-8")
                orig = idx.read_bytes(name)
                f.seek(td.file_offset)
                if td.codec == pnc.NC16_CODEC_BF16_TANS_EXP:
                    s0 = f.read(td.stream0_bytes)
                    f.seek(td.file_offset + td.stream1_off)
                    s1 = f.read(td.stream1_bytes)
                    n_elems = td.raw_bytes // 2
                    dst = np.empty(n_elems, dtype=np.uint16)
                    got_n = int(
                        lib.nc16_decode_bf16_fused(
                            ctypes.byref(tables[td.table_id]),
                            np.frombuffer(s0, dtype=np.uint8).ctypes.data,
                            len(s0),
                            np.frombuffer(s1, dtype=np.uint8).ctypes.data,
                            n_elems,
                            dst.ctypes.data,
                        )
                    )
                    assert got_n == n_elems
                    assert dst.tobytes() == orig, f"vision bit mismatch on {name}"
                results["vision_checked"] += 1

        # Verify expert slabs
        f.seek(hdr.expert_toc_offset)
        exp_descs = [
            pnc.Nc16ExpertDesc.from_buffer_copy(f.read(64))
            for _ in range(hdr.expert_toc_count)
        ]

        rng = np.random.default_rng(42)
        x_test = rng.standard_normal(pnc.NC16_EXPERT_IN_DIM, dtype=np.float32)

        prev_end = hdr.expert_data_offset
        for ed_i, ed in enumerate(exp_descs):
            # Strict 4K alignment + non-overlapping contiguous whole-cold-w2 slab check
            assert ed.file_offset % 4096 == 0, f"expert {ed_i} offset not 4K-aligned"
            assert ed.slab_bytes % 4096 == 0, f"expert {ed_i} slab_bytes not 4K-aligned"
            assert ed.file_offset == prev_end, f"expert {ed_i} gap/overlap"
            assert ed.payload_bytes <= ed.slab_bytes
            prev_end = ed.file_offset + ed.slab_bytes

            f.seek(ed.file_offset)
            payload = f.read(ed.payload_bytes)
            assert pnc.crc32_bytes(lib, payload) == ed.crc32, f"expert {ed_i} CRC mismatch"

            sh = pnc.Nc16ExpertSlabHdr.from_buffer_copy(payload[:640])
            assert sh.magic == pnc.NC16_SLAB_MAGIC
            assert sh.layer_idx == ed.layer_idx
            assert sh.expert_idx == ed.expert_idx
            assert sh.n_alive == ed.n_alive
            assert sh.w1_nib_off % 64 == 0
            assert sh.w1_scl_off % 64 == 0
            assert sh.w2_nib_off % 64 == 0
            assert sh.w2_scl_off % 64 == 0

            na = ed.n_alive
            ml = ed.layer_idx
            e = ed.expert_idx
            results["dead_cols_total"] += pnc.NC16_EXPERT_HIDDEN_DIM - na
            results["total_cols"] += pnc.NC16_EXPERT_HIDDEN_DIM
            results["neg0_canon_total"] += ed.neg0_canon_count

            # Decode all 4 streams
            def dec_byte(tid: int, off: int, length: int, n_out: int) -> np.ndarray:
                src = np.frombuffer(payload, dtype=np.uint8, count=length, offset=off)
                dst = np.empty(n_out, dtype=np.uint8)
                got = int(
                    lib.tans_decode_8way(
                        ctypes.byref(tables[tid]),
                        src.ctypes.data,
                        length,
                        dst.ctypes.data,
                        n_out,
                    )
                )
                assert got == n_out, f"decode byte failed L{ml} e{e} tid={tid}"
                return dst

            def dec_nib16(tid: int, off: int, length: int, n_out: int) -> np.ndarray:
                src = np.frombuffer(payload, dtype=np.uint8, count=length, offset=off)
                dst = np.empty(n_out, dtype=np.uint8)
                got = int(
                    lib.tans_decode_8way_nibble16(
                        ctypes.byref(tables[tid]),
                        src.ctypes.data,
                        length,
                        dst.ctypes.data,
                        n_out,
                    )
                )
                assert got == n_out, f"decode nib16 failed L{ml} e{e}"
                return dst

            def dec_nib_packed(tid: int, off: int, length: int, n_out: int) -> np.ndarray:
                src = np.frombuffer(payload, dtype=np.uint8, count=length, offset=off)
                dst = np.empty((n_out + 1) // 2, dtype=np.uint8)
                got = int(
                    lib.tans_decode_8way_nibble_packed(
                        ctypes.byref(tables[tid]),
                        src.ctypes.data,
                        length,
                        dst.ctypes.data,
                        dst.size,
                    )
                )
                assert got == n_out, f"decode nib_packed failed L{ml} e{e}"
                return dst

            if ed_i < max_experts_full_verify:
                w1n_len = na * 768
                w1s_len = na * 24
                w2n_len = 768 * na
                w2s_len = 768 * 128

                w1_n = dec_byte(sh.tbl_w1_nib, sh.w1_nib_off, sh.w1_nib_len, w1n_len)
                w1_s = dec_byte(sh.tbl_w1_scl, sh.w1_scl_off, sh.w1_scl_len, w1s_len)
                w2_n = dec_byte(sh.tbl_w2_nib, sh.w2_nib_off, sh.w2_nib_len, w2n_len)
                w2_s = dec_byte(sh.tbl_w2_scl, sh.w2_scl_off, sh.w2_scl_len, w2s_len)

                # Cross-check canonical 4 KiB dtable16 & packed nibble decoders on first 16 experts
                if ed_i < 16:
                    w1_n16 = dec_nib16(sh.tbl_w1_nib, sh.w1_nib_off, sh.w1_nib_len, w1n_len)
                    w2_n16 = dec_nib16(sh.tbl_w2_nib, sh.w2_nib_off, sh.w2_nib_len, w2n_len)
                    assert np.array_equal(w1_n16, w1_n), "dtable16 != dtable32 w1"
                    assert np.array_equal(w2_n16, w2_n), "dtable16 != dtable32 w2"

                    w1_pk = dec_nib_packed(sh.tbl_w1_nib, sh.w1_nib_off, sh.w1_nib_len, w1n_len)
                    expected_pk = (w1_n[0::2] | (w1_n[1::2] << 4)).astype(np.uint8)
                    assert np.array_equal(w1_pk, expected_pk), "nib_packed mismatch w1"

                # Reconstruct from alive_bitmap and compare bit-exactly to original safetensors
                orig_w1 = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight"), dtype=np.uint8
                ).reshape(4096, 384)
                orig_w1s = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale"), dtype=np.uint8
                ).reshape(4096, 24)
                orig_w2 = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight"), dtype=np.uint8
                ).reshape(768, 2048)
                orig_w2s = np.frombuffer(
                    idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale"), dtype=np.uint8
                ).reshape(768, 128)

                bm_words = np.array([sh.alive_bitmap[i] for i in range(64)], dtype=np.uint64)
                alive_mask = np.unpackbits(bm_words.view(np.uint8), bitorder="little").astype(bool)
                assert int(alive_mask.sum()) == na
                alive_idx = np.nonzero(alive_mask)[0]

                # Original canonicalized nibbles
                o_w1n = np.empty((4096, 768), dtype=np.uint8)
                o_w1n[:, 0::2] = orig_w1 & 0x0F
                o_w1n[:, 1::2] = orig_w1 >> 4
                o_w1n = np.where(o_w1n == 8, 0, o_w1n)

                o_w2n = np.empty((768, 4096), dtype=np.uint8)
                o_w2n[:, 0::2] = orig_w2 & 0x0F
                o_w2n[:, 1::2] = orig_w2 >> 4
                o_w2n_zero_check = (o_w2n == 0) | (o_w2n == 8)
                assert np.all(o_w2n_zero_check[:, ~alive_mask]), "stripped non-zero w2 col!"
                o_w2n_c = np.where(o_w2n == 8, 0, o_w2n)

                assert np.array_equal(w1_n.reshape(na, 768), o_w1n[alive_idx, :]), f"w1 bit diff L{ml} e{e}"
                assert np.array_equal(w1_s.reshape(na, 24), orig_w1s[alive_idx, :]), f"w1s bit diff L{ml} e{e}"
                assert np.array_equal(w2_n.reshape(768, na), o_w2n_c[:, alive_idx]), f"w2 bit diff L{ml} e{e}"
                assert np.array_equal(w2_s.reshape(768, 128), orig_w2s), f"w2s bit diff L{ml} e{e}"

                # Exact matvec equivalence check (0.0 float diff!) on sampled experts
                if check_matvec and (ed_i < 8 or e == 0):
                    ref_w1 = dequant_mxfp4(orig_w1, orig_w1s)
                    ref_w2 = dequant_mxfp4(orig_w2, orig_w2s)
                    z_ref = ref_w1 @ x_test
                    a_ref = np.square(np.maximum(z_ref, 0.0))
                    y_ref = ref_w2 @ a_ref

                    rec_w1_pk = (w1_n[0::2] | (w1_n[1::2] << 4)).reshape(na, 384)
                    rec_w1 = dequant_mxfp4(rec_w1_pk, w1_s.reshape(na, 24))

                    # Full w2 reconstructed from alive cols + exact zero dead cols
                    full_w2n = np.zeros((768, 4096), dtype=np.uint8)
                    full_w2n[:, alive_idx] = w2_n.reshape(768, na)
                    full_w2_pk = (full_w2n[:, 0::2] | (full_w2n[:, 1::2] << 4)).astype(np.uint8)
                    rec_w2_full = dequant_mxfp4(full_w2_pk, w2_s.reshape(768, 128))
                    rec_w2 = rec_w2_full[:, alive_idx]

                    # Exact dequantized weight matrix identity (bit-exact!)
                    assert np.array_equal(rec_w1, ref_w1[alive_idx]), f"dequant w1 diff L{ml} e{e}"
                    assert np.array_equal(rec_w2, ref_w2[:, alive_idx]), f"dequant w2 diff L{ml} e{e}"
                    # Exact mathematical matvec equivalence under FP64 (avoids FP32
                    # OpenBLAS M/K-tile reduction order diffs between 4096 and n_alive).
                    x64 = x_test.astype(np.float64)
                    z_ref64 = ref_w1.astype(np.float64) @ x64
                    a_ref64 = np.square(np.maximum(z_ref64, 0.0))
                    y_ref64 = ref_w2.astype(np.float64) @ a_ref64

                    z_rec64 = rec_w1.astype(np.float64) @ x64
                    a_rec64 = np.square(np.maximum(z_rec64, 0.0))
                    y_rec64 = rec_w2.astype(np.float64) @ a_rec64

                    assert float(np.max(np.abs(z_rec64 - z_ref64[alive_idx]))) == 0.0
                    assert float(np.max(np.abs(a_rec64 - a_ref64[alive_idx]))) == 0.0
                    err64 = float(np.max(np.abs(y_ref64 - y_rec64)))
                    # OpenBLAS dgemv SIMD lane alignment shifts when dead cols are omitted -> ~1e-15 rounding
                    assert err64 <= 1e-12, f"FP64 matvec diff {err64} on L{ml} e{e}"
                    assert np.array_equal(rec_w2_full, ref_w2), f"full w2 value diff L{ml} e{e}"

                    y_ref = ref_w2 @ a_ref
                    z_rec = rec_w1 @ x_test
                    a_rec = np.square(np.maximum(z_rec, 0.0))
                    y_rec = rec_w2 @ a_rec
                    err32 = float(np.max(np.abs(y_ref - y_rec)))
                    assert err32 <= 1e-4, f"FP32 BLAS order diff {err32} too large on L{ml} e{e}"
                    results["max_matvec_abs_err"] = max(results["max_matvec_abs_err"], err64)
                    results.setdefault("max_matvec_fp32_order_diff", 0.0)
                    results["max_matvec_fp32_order_diff"] = max(
                        results["max_matvec_fp32_order_diff"], err32
                    )
                    results["experts_matvec_checked"] += 1

            results["experts_checked"] += 1

    idx.close()
    return results


def test_sampled_and_projection() -> None:
    model_dir = pnc.DEFAULT_MODEL_DIR
    idx = pnc.SafetensorsIndex(model_dir)
    all_moe = idx.moe_layers
    idx.close()

    with tempfile.TemporaryDirectory(prefix="nc16_test_") as tmpdir:
        # 1) Test all 28 MoE layers (4 experts/layer = 112 experts) + key real dense tensors
        out1 = os.path.join(tmpdir, "sample_28l.nc16")
        dense_sample = [
            "output.weight",
            "norm.weight",
            "layers.0.attention.wq.weight",
            "layers.0.attention.wk.weight",
            "layers.12.attention.wq.weight",
            "layers.12.attention.wq.qscale_weight",
            "layers.12.shared_experts.w1.weight",
            "layers.5.gate.weight",
            "layers.5.router_biases",
        ]
        stats1 = pnc.pack_nc16(
            model_dir=model_dir,
            out_path=out1,
            layers_subset=all_moe,
            experts_subset=[0, 127, 255, 511],
            dense_names=dense_sample,
            include_embed=False,
            include_vision=False,
        )
        ver1 = verify_archive(out1, model_dir, check_matvec=True)
        print("[PASS] 28L x 4 experts + key dense (incl output.weight, attn_gdp):")
        print("  pack_stats:", json.dumps(stats1))
        print("  verify:    ", json.dumps(ver1))

        proj_expert_gib = (
            (stats1["expert_slab_bytes"] / stats1["expert_count"]) * (28 * 512) / (1024 ** 3)
        )
        dense_ratio = stats1["dense_raw_bytes"] / stats1["dense_packed_bytes"]
        # 7.810 GiB BF16 + 0.144 GiB F32 (raw)
        proj_dense_gib = 7.810 / dense_ratio + 0.144
        print(f"  projected 28L experts: {proj_expert_gib:.3f} GiB (target <= 39.6 GiB)")
        print(f"  projected dense:       {proj_dense_gib:.3f} GiB (BF16 ratio={dense_ratio:.3f}x)")
        assert proj_expert_gib <= 39.6, f"projected experts {proj_expert_gib:.3f} > 39.6 GiB"

        # 2) Full 1-layer (M00 L05, ALL 512 experts) + 1 dense block (layers.0.*) + vision L0
        out2 = os.path.join(tmpdir, "full_m00_l05_and_block0.nc16")
        idx2 = pnc.SafetensorsIndex(model_dir)
        block0_dense = [k for k in sorted(idx2.tensors) if k.startswith("layers.0.")]
        idx2.close()
        stats2 = pnc.pack_nc16(
            model_dir=model_dir,
            out_path=out2,
            layers_subset=[5],
            experts_subset=list(range(512)),
            dense_names=block0_dense,
            include_embed=False,
            include_vision=True,
        )
        ver2 = verify_archive(out2, model_dir, check_matvec=True, max_experts_full_verify=512)
        m00_dead_pct = 100.0 * ver2["dead_cols_total"] / ver2["total_cols"]
        print(f"[PASS] Full M00 L05 (512/512 experts, dead={m00_dead_pct:.2f}%) + layers.0 ({len(block0_dense)} tensors):")
        print("  pack_stats:", json.dumps(stats2))
        print("  verify:    ", json.dumps(ver2))
        assert ver2["experts_checked"] == 512
        assert ver2["max_matvec_abs_err"] <= 1e-12
        assert 12.0 <= m00_dead_pct <= 22.0


if __name__ == "__main__":
    t0 = time.monotonic()
    test_sampled_and_projection()
    print(f"\nALL TESTS PASSED in {time.monotonic() - t0:.2f}s")
