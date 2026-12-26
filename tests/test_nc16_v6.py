#!/usr/bin/env python3
"""NC16 v6 packer + loader bit-exact verification suite (numpy-free).

Coverage:
  1. Synthetic BF16: all 65,536 bit patterns x 3 shift modes through SHK2_4W
  2. Synthetic MXFP4: random nibbles + scales through HUF_PAIR w1/w2_zskip/w2_rm
  3. Real dense BF16 tensors from safetensors: SHK2 encode -> decode -> memcmp
  4. Real routed MXFP4 experts from safetensors: HUF_PAIR encode -> decode -> memcmp
  5. File-level: pack_v6 -> C++ loader parse -> structure validation
  6. File-level roundtrip: pack slice -> read back -> decode -> bit-exact compare
  7. Size projections for full 95B repack + throughput MB/s

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \\
    python3 tests/test_nc16_v6.py [--mode all|synthetic|real|file|bench]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "packer"))
import pack_v6 as v6  # noqa: E402

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

PASS = []
FAIL = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASS.append(name)
        print(f"  [PASS] {name} {detail}", flush=True)
    else:
        FAIL.append(name)
        print(f"  [FAIL] {name} {detail}", flush=True)


# ---------------------------------------------------------------------------
# 1. synthetic BF16: all 65,536 patterns x 3 shift modes through SHK2_4W
# ---------------------------------------------------------------------------

def test_synthetic_bf16() -> None:
    print("\n=== 1. synthetic BF16 SHK2_4W roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    random.seed(20261225)

    # all 65,536 u16 patterns as 256x256
    n, k = 256, 256
    all_vals = list(range(65536))
    random.shuffle(all_vals)
    w_buf = struct.pack(f"<{n * k}H", *all_vals)

    for sm, sm_name in [(0, "const"), (1, "row"), (2, "col")]:
        base_buf = v6.compute_bfk2_base(w_buf, n, k, sm)

        # count + build
        counts = (ctypes.c_uint64 * 64)()
        w_arr = (ctypes.c_uint16 * (n * k)).from_buffer_copy(w_buf)
        base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
        sfc.sfc_bf16_shk2_count(w_arr, n, k, sm, base_arr, counts)

        tbl = v6.SfcBf16Shk2Tbl()
        rc = sfc.sfc_bf16_shk2_build(ctypes.byref(tbl), counts)
        check(f"shk2_build sm={sm_name}", rc == 0, f"rc={rc}")

        # pack
        pk = v6.pack_dense_shk2(sfc, tbl, w_buf, n, k, sm, base_buf, sort_rows=1)

        # decode
        rec_buf = v6.decode_dense_shk2(sfc, tbl, pk)
        check(f"shk2 roundtrip sm={sm_name} all65536", rec_buf == w_buf,
              f"wire={len(pk['stream_bytes']) + len(pk['sm6_bytes'])}B raw={len(w_buf)}B")

    # non-multiple-of-64 gaussian-ish
    n2, k2 = 130, 256
    vals2 = [random.randint(0, 0xFFFF) for _ in range(n2 * k2)]
    # inject edge cases
    vals2[0] = 0x0000; vals2[1] = 0x8000; vals2[2] = 0x7F80
    vals2[3] = 0xFF80; vals2[4] = 0x7FFF; vals2[5] = 0xFFFF
    w2_buf = struct.pack(f"<{n2 * k2}H", *vals2)
    for sm, sm_name in [(0, "const"), (1, "row"), (2, "col")]:
        base_buf = v6.compute_bfk2_base(w2_buf, n2, k2, sm)
        counts = (ctypes.c_uint64 * 64)()
        w_arr = (ctypes.c_uint16 * (n2 * k2)).from_buffer_copy(w2_buf)
        base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
        sfc.sfc_bf16_shk2_count(w_arr, n2, k2, sm, base_arr, counts)
        tbl = v6.SfcBf16Shk2Tbl()
        rc = sfc.sfc_bf16_shk2_build(ctypes.byref(tbl), counts)
        check(f"shk2_build non64 sm={sm_name}", rc == 0, f"rc={rc}")
        pk = v6.pack_dense_shk2(sfc, tbl, w2_buf, n2, k2, sm, base_buf, sort_rows=1)
        rec_buf = v6.decode_dense_shk2(sfc, tbl, pk)
        check(f"shk2 roundtrip non64 sm={sm_name}", rec_buf == w2_buf)


# ---------------------------------------------------------------------------
# 2. synthetic MXFP4 through HUF_PAIR (w1 + w2_zskip + w2_rm)
# ---------------------------------------------------------------------------

def test_synthetic_mxfp4() -> None:
    print("\n=== 2. synthetic MXFP4 HUF_PAIR roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    random.seed(42)

    na = 3917  # non-multiple-of-64 alive count
    # build synthetic expert: w1 [4096, 384] packed, w1s [4096, 24], w2 [4096, 384], w2s [4096, 24]
    # we need to create raw packed data that strip_expert will process
    # w1_packed: [4096, 384] bytes (2 nibbles per byte)
    # w2_packed: [4096, 384] bytes (transposed layout)

    # generate random nibbles, then pack
    w1_nibbles = [random.randint(0, 15) for _ in range(4096 * 768)]
    w2_nibbles = [random.randint(0, 15) for _ in range(4096 * 768)]
    # inject some -0.0 (nibble 8) for canonicalization testing
    for i in range(0, len(w1_nibbles), 97):
        w1_nibbles[i] = 8
    for i in range(0, len(w2_nibbles), 89):
        w2_nibbles[i] = 8

    # pack nibbles into bytes (lo + hi<<4)
    w1_packed = bytearray(4096 * 384)
    for i in range(4096 * 384):
        lo = w1_nibbles[2 * i] & 0xF
        hi = w1_nibbles[2 * i + 1] & 0xF
        w1_packed[i] = lo | (hi << 4)
    w2_packed = bytearray(4096 * 384)
    for i in range(4096 * 384):
        lo = w2_nibbles[2 * i] & 0xF
        hi = w2_nibbles[2 * i + 1] & 0xF
        w2_packed[i] = lo | (hi << 4)

    # make some columns dead (all-zero w2 magnitude bits) to test zskip
    # w2 is interpreted by strip as [768, 2048] (768 rows x 4096 nibbles packed)
    # column j of w2 logical -> byte at r * 2048 + j // 2
    # strip checks magnitude bits: lo nibble mag = byte & 0x07, hi nibble mag = byte & 0x70
    for j in range(0, 4096, 3):
        for r in range(768):
            byte_idx = r * 2048 + (j // 2)
            if j % 2 == 0:
                w2_packed[byte_idx] &= 0xF8  # clear lo nibble magnitude bits (0-2)
            else:
                w2_packed[byte_idx] &= 0x8F  # clear hi nibble magnitude bits (4-6)

    w1s = bytes(random.choice([120, 121, 122]) for _ in range(4096 * 24))
    w2s = bytes(random.choice([120, 121, 122]) for _ in range(4096 * 24))

    w1_raw = bytes(w1_packed)
    w2_raw = bytes(w2_packed)

    # strip to get ground truth
    st = v6.strip_expert(tans, w1_raw, w1s, w2_raw)
    na_actual = st["n_alive"]
    print(f"  n_alive={na_actual} (from 4096), neg0={st['neg0']}", flush=True)

    # build HUF_PAIR table from counts
    w2s_arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
    b0 = v6.best_base_e8m0(tans, st["w1s_out"], na_actual * 24)
    b1 = v6.best_base_e8m0(tans, w2s_arr, len(w2s))
    for w2_mode in ("zskip", "rm"):
        pair_mode = 1 if w2_mode == "zskip" else 0
        huf_counts = (ctypes.c_uint64 * (2 * 64))()
        sfc.sfc_mx4_huf_pair_count(st["w1_nib"], st["w1s_out"], na_actual, 24, b0, 0, None, 0, 0, huf_counts)
        sfc.sfc_mx4_huf_pair_count(st["w2_nib"], w2s_arr, 768, 128, b1, 1, st["alive_idx"], na_actual, pair_mode, huf_counts)
        tbl = v6.SfcMx4HufPairTbl()
        rc = sfc.sfc_mx4_huf_pair_build(ctypes.byref(tbl), huf_counts)
        check(f"huf_pair_build w2={w2_mode}", rc == 0, f"rc={rc}")
        pk = v6.pack_expert_huf_pair(sfc, tans, tbl, w1_raw, w1s, w2_raw, w2s,
                                      w2_mode=w2_mode, ksplit=4)
        w1_rec, w2_rec = v6.decode_expert_huf_pair(sfc, tbl, pk)

        # expected w1: sorted by sort_order, canonicalized (-0 -> +0)
        # the decode returns rows in sorted order; compare against sorted input
        sort_order = pk["_w1_sort_order"]
        expected_w1 = bytearray(na_actual * 768)
        for i in range(na_actual):
            src_r = sort_order[i]
            for j in range(768):
                nib = st["w1_nib"][src_r * 768 + j]
                expected_w1[i * 768 + j] = 0 if nib == 8 else nib
        check(f"huf_pair w1 roundtrip w2={w2_mode}", bytes(expected_w1) == w1_rec,
              f"na={na_actual}")

        # expected w2: [768, na] canonicalized
        expected_w2 = bytearray(768 * na_actual)
        for i in range(768 * na_actual):
            nib = st["w2_nib"][i]
            expected_w2[i] = 0 if nib == 8 else nib
        check(f"huf_pair w2({w2_mode}) roundtrip", bytes(expected_w2) == w2_rec,
              f"wire_w1={len(pk['w1_stream_bytes'])}B wire_w2={len(pk['w2_stream_bytes'])}B")


# ---------------------------------------------------------------------------
# 3. real dense BF16 tensors from safetensors
# ---------------------------------------------------------------------------

def test_real_dense() -> None:
    print("\n=== 3. real dense BF16 SHK2_4W roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)

    dense_list = [
        ("layers.20.attention.wk.weight", None),
        ("layers.21.attention.wq.weight", None),
        ("layers.12.shared_experts.w1.weight", None),
        ("layers.12.shared_experts.w2.weight", None),
        ("layers.3.ffn.ffn.w1.weight", None),
        ("layers.3.ffn.ffn.w2.weight", None),
        ("output.weight", (0, 4096)),  # slice for RAM cap
    ]

    # build shared table from first few tensors
    shk2_counts = (ctypes.c_uint64 * 64)()
    for name, rslice in dense_list[:4]:
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
        n, k = shape[0], shape[1]
        if rslice:
            raw = idx.read_range(name, rslice[0] * k * 2, (rslice[1] - rslice[0]) * k * 2)
            n = rslice[1] - rslice[0]
        else:
            raw = idx.read_bytes(name)
        sm = v6.choose_bfk2_shift_mode(name, shape)
        base_buf = v6.compute_bfk2_base(raw, n, k, sm)
        w_arr = (ctypes.c_uint16 * (n * k)).from_buffer_copy(raw)
        base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
        sfc.sfc_bf16_shk2_count(w_arr, n, k, sm, base_arr, shk2_counts)

    tbl = v6.SfcBf16Shk2Tbl()
    rc = sfc.sfc_bf16_shk2_build(ctypes.byref(tbl), shk2_counts)
    check("real shk2_build", rc == 0, f"rc={rc}")

    total_raw = 0
    total_wire = 0
    for name, rslice in dense_list:
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
        n, k = shape[0], shape[1]
        if rslice:
            raw = idx.read_range(name, rslice[0] * k * 2, (rslice[1] - rslice[0]) * k * 2)
            n = rslice[1] - rslice[0]
        else:
            raw = idx.read_bytes(name)
        sm = v6.choose_bfk2_shift_mode(name, shape)
        base_buf = v6.compute_bfk2_base(raw, n, k, sm)
        t0 = time.monotonic()
        pk = v6.pack_dense_shk2(sfc, tbl, raw, n, k, sm, base_buf, sort_rows=1)
        t1 = time.monotonic()
        rec_buf = v6.decode_dense_shk2(sfc, tbl, pk)
        t2 = time.monotonic()

        wire = (len(pk["init_st_bytes"]) + len(pk["orig_row_bytes"])
                + len(pk["grp_base_bytes"]) + len(pk["base_sorted_bytes"])
                + len(pk["stream_bytes"]) + len(pk["sm6_bytes"]))
        total_raw += len(raw)
        total_wire += wire
        bpw = wire * 8.0 / (n * k)
        enc_mbs = len(raw) / MIB / max(t1 - t0, 1e-9)
        dec_mbs = len(raw) / MIB / max(t2 - t1, 1e-9)
        check(f"real shk2 {name}", rec_buf == raw,
              f"{n}x{k} wire={wire}B raw={len(raw)}B {bpw:.4f}b/wt enc={enc_mbs:.0f}MB/s dec={dec_mbs:.0f}MB/s")

    ratio = total_wire / total_raw
    check("real dense aggregate ratio <= 0.70", ratio <= 0.70,
          f"ratio={ratio:.4f} ({total_wire / MIB:.1f}MiB / {total_raw / MIB:.1f}MiB)")
    idx.close()


# ---------------------------------------------------------------------------
# 4. real routed MXFP4 experts from safetensors
# ---------------------------------------------------------------------------

def test_real_experts() -> None:
    print("\n=== 4. real routed MXFP4 HUF_PAIR roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)

    test_layers = [5, 21]
    test_experts = [0, 128]

    total_raw = 0
    total_wire = 0

    for ml in test_layers:
        # build per-layer tables from sampled experts (one per w2 pair layout)
        tbls = {}
        for pair_mode, mode_name in ((1, "zskip"), (0, "rm")):
            huf_counts = (ctypes.c_uint64 * (2 * 64))()
            for e in [0, 64, 128, 256]:
                w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
                w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
                w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
                w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
                st = v6.strip_expert(tans, w1, w1s, w2)
                na = st["n_alive"]
                w2s_arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
                b0 = v6.best_base_e8m0(tans, st["w1s_out"], na * 24)
                b1 = v6.best_base_e8m0(tans, w2s_arr, len(w2s))
                sfc.sfc_mx4_huf_pair_count(st["w1_nib"], st["w1s_out"], na, 24, b0, 0, None, 0, 0, huf_counts)
                sfc.sfc_mx4_huf_pair_count(st["w2_nib"], w2s_arr, 768, 128, b1, 1, st["alive_idx"], na, pair_mode, huf_counts)

            tbl = v6.SfcMx4HufPairTbl()
            rc = sfc.sfc_mx4_huf_pair_build(ctypes.byref(tbl), huf_counts)
            check(f"real huf_build L{ml} {mode_name}", rc == 0, f"rc={rc}")
            tbls[mode_name] = tbl

        for e in test_experts:
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            raw_size = len(w1) + len(w1s) + len(w2) + len(w2s)

            st = v6.strip_expert(tans, w1, w1s, w2)
            na = st["n_alive"]

            for w2_mode in ("zskip", "rm"):
                tbl = tbls[w2_mode]
                t0 = time.monotonic()
                pk = v6.pack_expert_huf_pair(sfc, tans, tbl, w1, w1s, w2, w2s,
                                              w2_mode=w2_mode, ksplit=4)
                t1 = time.monotonic()
                w1_rec, w2_rec = v6.decode_expert_huf_pair(sfc, tbl, pk)
                t2 = time.monotonic()

                # verify w1 (sorted order)
                sort_order = pk["_w1_sort_order"]
                expected_w1 = bytearray(na * 768)
                for i in range(na):
                    src_r = sort_order[i]
                    for j in range(768):
                        nib = st["w1_nib"][src_r * 768 + j]
                        expected_w1[i * 768 + j] = 0 if nib == 8 else nib
                w1_ok = bytes(expected_w1) == w1_rec

                # verify w2
                expected_w2 = bytearray(768 * na)
                for i in range(768 * na):
                    nib = st["w2_nib"][i]
                    expected_w2[i] = 0 if nib == 8 else nib
                w2_ok = bytes(expected_w2) == w2_rec

                wire = (len(pk["w1_orig_col_bytes"]) + len(pk["w1_grp_base_bytes"])
                        + len(pk["w1_stream_bytes"]) + len(pk["w1_scales_sorted_bytes"])
                        + len(pk["w2_meta_bytes"]) + len(pk["w2_scales_bytes"])
                        + len(pk["w2_stream_bytes"]))
                enc_mbs = raw_size / MIB / max(t1 - t0, 1e-9)
                dec_mbs = raw_size / MIB / max(t2 - t1, 1e-9)

                check(f"real expert L{ml}E{e} w2={w2_mode}", w1_ok and w2_ok,
                      f"na={na} wire={wire}B raw={raw_size}B enc={enc_mbs:.0f}MB/s dec={dec_mbs:.0f}MB/s")

                if w2_mode == "zskip":
                    total_raw += raw_size
                    total_wire += wire

    if total_raw > 0:
        ratio = total_wire / total_raw
        # expert wire includes raw E8M0 scales (98304 B per expert) which dominate
        # the nibble stream compression; report both
        check("real expert aggregate ratio", ratio < 1.0,
              f"ratio={ratio:.4f} ({total_wire / MIB:.1f}MiB / {total_raw / MIB:.1f}MiB)")
    idx.close()


# ---------------------------------------------------------------------------
# 5. file-level: pack_v6 -> C++ loader parse -> structure validation
# ---------------------------------------------------------------------------

def test_file_structure() -> None:
    print("\n=== 5. file-level pack + C++ loader parse ===", flush=True)

    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "test_v6.nc16")

        # pack a small slice
        stats = v6.pack_nc16_v6(
            model_dir=v6.DEFAULT_MODEL_DIR,
            out_path=out_path,
            layers_subset=[5],
            experts_subset=[0, 1],
            dense_names=["layers.5.attention.wk.weight", "layers.5.attention.wq.weight"],
            include_embed=False,
            include_vision=False,
            w2_mode="zskip",
            split_w1w2=True,
        )
        check("pack_v6 slice", stats["n_expert_slabs"] == 2 and stats["n_dense_tensors"] == 2,
              f"file={stats['total_file_bytes']}B")

        # build C++ loader test binary
        test_cc = REPO / "tests" / "test_nc16_v6_loader.cc"
        test_bin = os.path.join(td, "test_loader")
        rc = subprocess.run([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra",
            f"-I{REPO}",
            str(test_cc), str(REPO / "runtime" / "nc16_v6_loader.cc"),
            "-o", test_bin,
        ], capture_output=True, text=True)
        check("C++ loader compiles", rc.returncode == 0,
              rc.stderr[:200] if rc.returncode != 0 else "")

        if rc.returncode == 0:
            rc2 = subprocess.run([test_bin, out_path], capture_output=True, text=True)
            print(f"  loader stdout: {rc2.stdout.strip()}", flush=True)
            if rc2.stderr:
                print(f"  loader stderr: {rc2.stderr.strip()}", flush=True)
            check("C++ loader parse + verify", rc2.returncode == 0,
                  f"rc={rc2.returncode}")

        # also validate header fields from python using ctypes structs
        with open(out_path, "rb") as f:
            hdr_bytes = f.read(4096)
        hdr = v6.Nc16GlobalHeader.from_buffer_copy(hdr_bytes)
        magic_raw = ctypes.string_at(ctypes.addressof(hdr) + v6.Nc16GlobalHeader.magic.offset, 8)
        check("header magic", magic_raw == b"NC16\x00\x00\x00\x01",
              f"magic={magic_raw.hex()}")
        check("header version == 6", hdr.version == 6, f"version={hdr.version}")

        # v6 extension at offset 304
        ext = v6.Nc16V6Extension.from_buffer_copy(hdr_bytes[v6.NC16_V6_EXT_OFFSET:])
        check("v6 ext header_crc32c nonzero", ext.header_crc32c != 0, f"crc={ext.header_crc32c:#010x}")
        check("v6 flags has CRC32C", (ext.v6_flags & 0x00040000) != 0, f"flags={ext.v6_flags:#010x}")
        check("v6 flags has SPLIT_W1W2", (ext.v6_flags & 0x00080000) != 0, f"flags={ext.v6_flags:#010x}")


# ---------------------------------------------------------------------------
# 6. file-level roundtrip: pack -> read back -> decode -> compare
# ---------------------------------------------------------------------------

def test_file_roundtrip() -> None:
    print("\n=== 6. file-level roundtrip (pack -> read -> decode -> memcmp) ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)

    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "rt_v6.nc16")
        dense_name = "layers.5.attention.wk.weight"

        stats = v6.pack_nc16_v6(
            model_dir=v6.DEFAULT_MODEL_DIR,
            out_path=out_path,
            layers_subset=[5],
            experts_subset=[0],
            dense_names=[dense_name],
            include_embed=False,
            include_vision=False,
            w2_mode="zskip",
            split_w1w2=True,
        )

        # read back the file and verify dense tensor
        with open(out_path, "rb") as f:
            hdr_bytes = f.read(4096)
        hdr = v6.Nc16GlobalHeader.from_buffer_copy(hdr_bytes)

        check("roundtrip dense_toc_count", hdr.dense_toc_count == 1, f"count={hdr.dense_toc_count}")

        # read dense TOC entry using ctypes struct
        with open(out_path, "rb") as f:
            f.seek(hdr.dense_toc_offset)
            td_bytes = f.read(ctypes.sizeof(v6.Nc16TensorDesc))
        td = v6.Nc16TensorDesc.from_buffer_copy(td_bytes)
        td_name = bytes(td.name).split(b"\x00")[0].decode()

        check("roundtrip tensor name", td_name == dense_name, f"name={td_name}")
        check("roundtrip codec == SHK2", td.codec == v6.NC16_CODEC_BF16_SHK2_4W, f"codec={td.codec}")

        # read the original tensor for comparison
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[dense_name]
        n, k = shape[0], shape[1]
        orig_raw = idx.read_bytes(dense_name)

        # verify CRC32C of original raw matches stored crc
        stored_crc = td.crc32
        actual_crc = v6.crc32c(sfc, orig_raw)
        check("roundtrip tensor crc32c", stored_crc == actual_crc,
              f"stored={stored_crc:#010x} actual={actual_crc:#010x}")

        # read back the SHK2 payload from file and decode
        td_file_off = td.file_offset
        td_s0_bytes = td.stream0_bytes
        td_s1_bytes = td.stream1_bytes
        td_s1_off = td.stream1_off
        td_s2_bytes = td.stream2_bytes
        td_flags = td.flags
        sm_mode = td_flags & 3

        with open(out_path, "rb") as f:
            f.seek(td_file_off)
            payload = f.read(td_s0_bytes + td_s1_bytes + td_s2_bytes + 4096)

        # parse stream0: init_st [n*3]u16 + orig_row [n]u32 + grp_base [G]u32 + base_sorted
        n_grp = (n + 63) // 64

        off = 0
        init_st_bytes = payload[off:off + n * 3 * 2]; off += n * 3 * 2
        off = v6.align_up(off, 64)
        orig_row_bytes = payload[off:off + n * 4]; off += n * 4
        off = v6.align_up(off, 64)
        grp_base_bytes = payload[off:off + n_grp * 4]; off += n_grp * 4
        off = v6.align_up(off, 64)
        base_len = 1 if sm_mode == 0 else (n if sm_mode == 1 else k)
        base_sorted_bytes = payload[off:off + base_len]; off += base_len
        off = v6.align_up(off, 64)
        stream_bytes = payload[off:off + td_s1_bytes]; off += td_s1_bytes
        off = v6.align_up(off, 64)
        sm6_bytes = payload[off:off + td_s2_bytes]

        # rebuild ctypes arrays and decode
        init_st = (ctypes.c_uint16 * (n * 3)).from_buffer_copy(init_st_bytes)
        orig_row = (ctypes.c_uint32 * n).from_buffer_copy(orig_row_bytes)
        grp_base = (ctypes.c_uint32 * n_grp).from_buffer_copy(grp_base_bytes)
        base_sorted = (ctypes.c_uint8 * base_len).from_buffer_copy(base_sorted_bytes)
        n_words = len(stream_bytes) // 4
        stream = (ctypes.c_uint32 * n_words).from_buffer_copy(stream_bytes)
        sm6 = (ctypes.c_uint32 * (len(sm6_bytes) // 4)).from_buffer_copy(sm6_bytes)

        # rebuild table from file: read the SHK2 table
        with open(out_path, "rb") as f:
            f.seek(hdr.tans_tables_offset)
            tbl_hdr_bytes = f.read(ctypes.sizeof(v6.Nc16V6TableHdr))
        tbl_hdr = v6.Nc16V6TableHdr.from_buffer_copy(tbl_hdr_bytes)
        check("roundtrip table magic", tbl_hdr.magic == v6.NC16_V6_TABLE_MAGIC,
              f"magic={tbl_hdr.magic:#010x}")
        check("roundtrip table codec == SHK2", tbl_hdr.codec == v6.NC16_V6_TBL_CODEC_SHK2,
              f"codec={tbl_hdr.codec}")

        with open(out_path, "rb") as f:
            f.seek(hdr.tans_tables_offset + ctypes.sizeof(v6.Nc16V6TableHdr))
            tbl_payload = f.read(tbl_hdr.meta_bytes + tbl_hdr.lut_bytes)

        # reconstruct SfcBf16Shk2Tbl from serialized bytes
        tbl = v6.SfcBf16Shk2Tbl()
        meta = tbl_payload[:tbl_hdr.meta_bytes]
        lut = tbl_payload[tbl_hdr.meta_bytes:tbl_hdr.meta_bytes + tbl_hdr.lut_bytes]
        freq_bytes = meta[0:128]
        cum_bytes = meta[128:256]
        sym_slots_bytes = meta[256:256 + 4096]
        for i in range(64):
            tbl.freq[i] = struct.unpack("<H", freq_bytes[i * 2:i * 2 + 2])[0]
            tbl.cum[i] = struct.unpack("<H", cum_bytes[i * 2:i * 2 + 2])[0]
        for i in range(2048):
            tbl.sym_slots[i] = struct.unpack("<H", sym_slots_bytes[i * 2:i * 2 + 2])[0]
        for i in range(2048):
            tbl.lut[i] = struct.unpack("<I", lut[i * 4:i * 4 + 4])[0]

        # decode from file-read arrays
        rec = (ctypes.c_uint16 * (n * k))()
        rc = sfc.sfc_bf16_shk2_decode(
            ctypes.byref(tbl), n, k, sm_mode,
            base_sorted, init_st, orig_row, grp_base,
            stream, n_words, sm6, rec,
        )
        check("roundtrip file decode rc", rc == 0, f"rc={rc}")
        rec_bytes = bytes(rec)
        check("roundtrip file bit-exact", rec_bytes == orig_raw,
              f"{n}x{k} {len(rec_bytes)}B vs {len(orig_raw)}B")

        # verify expert slab: read back w1 extent and decode
        check("roundtrip expert_toc_count", hdr.expert_toc_count == 1, f"count={hdr.expert_toc_count}")

        with open(out_path, "rb") as f:
            f.seek(hdr.expert_toc_offset)
            ed_bytes = f.read(ctypes.sizeof(v6.Nc16ExpertDesc))
        ed = v6.Nc16ExpertDesc.from_buffer_copy(ed_bytes)
        check("roundtrip expert split flag", (ed.flags & v6.NC16_SLAB_FLAG_V6_SPLIT_W1W2) != 0,
              f"flags={ed.flags:#06x}")
        check("roundtrip expert n_alive > 0", ed.n_alive > 0, f"n_alive={ed.n_alive}")

        # read slab header from w1 extent
        with open(out_path, "rb") as f:
            f.seek(ed.file_offset)
            sh_bytes = f.read(ctypes.sizeof(v6.Nc16ExpertSlabHdr))
        sh = v6.Nc16ExpertSlabHdr.from_buffer_copy(sh_bytes)
        check("roundtrip slab magic", sh.magic == v6.NC16_SLAB_MAGIC, f"magic={sh.magic:#010x}")
        check("roundtrip slab n_alive matches TOC", sh.n_alive == ed.n_alive,
              f"slab={sh.n_alive} toc={ed.n_alive}")

        print(f"  file roundtrip: dense {n}x{k} bit-exact, expert na={ed.n_alive} slab={ed.slab_bytes}B", flush=True)
    idx.close()


# ---------------------------------------------------------------------------
# 7. size projections + throughput benchmark
# ---------------------------------------------------------------------------

def test_bench() -> None:
    print("\n=== 7. size projections + throughput ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)

    # dense projection: sample representative tensors across all classes
    dense_samples = [
        ("layers.20.attention.wk.weight", "att"),
        ("layers.21.attention.wq.weight", "att"),
        ("layers.21.attention.wo.weight", "att"),
        ("layers.12.shared_experts.w1.weight", "shared_w1"),
        ("layers.12.shared_experts.w2.weight", "shared_w2"),
        ("layers.3.ffn.ffn.w1.weight", "dense_w1"),
        ("layers.3.ffn.ffn.w2.weight", "dense_w2"),
    ]

    # count total dense BF16 eligible tensors + raw bytes
    all_dense, _, _ = idx.classify()
    total_dense_raw = 0
    total_dense_count = 0
    for name in all_dense:
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
        if dt == "BF16" and len(shape) == 2 and shape[1] % 16 == 0 and shape[0] * shape[1] >= 4096:
            n = 1
            for d in shape:
                n *= d
            total_dense_raw += n * 2
            total_dense_count += 1

    # build shared table + measure b/wt on samples
    shk2_counts = (ctypes.c_uint64 * 64)()
    sample_bpw = []
    for name, cls in dense_samples:
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
        n, k = shape[0], shape[1]
        raw = idx.read_bytes(name)
        sm = v6.choose_bfk2_shift_mode(name, shape)
        base_buf = v6.compute_bfk2_base(raw, n, k, sm)
        w_arr = (ctypes.c_uint16 * (n * k)).from_buffer_copy(raw)
        base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
        sfc.sfc_bf16_shk2_count(w_arr, n, k, sm, base_arr, shk2_counts)

    tbl = v6.SfcBf16Shk2Tbl()
    sfc.sfc_bf16_shk2_build(ctypes.byref(tbl), shk2_counts)

    # pre-read all sample tensors outside the timed loop (page cache warm)
    sample_data = []
    for name, cls in dense_samples:
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
        n, k = shape[0], shape[1]
        raw = idx.read_bytes(name)
        sm = v6.choose_bfk2_shift_mode(name, shape)
        base_buf = v6.compute_bfk2_base(raw, n, k, sm)
        sample_data.append((cls, raw, n, k, sm, base_buf))

    t0 = time.monotonic()
    for cls, raw, n, k, sm, base_buf in sample_data:
        pk = v6.pack_dense_shk2(sfc, tbl, raw, n, k, sm, base_buf, sort_rows=1)
        wire = (len(pk["init_st_bytes"]) + len(pk["orig_row_bytes"])
                + len(pk["grp_base_bytes"]) + len(pk["base_sorted_bytes"])
                + len(pk["stream_bytes"]) + len(pk["sm6_bytes"]))
        bpw = wire * 8.0 / (n * k)
        sample_bpw.append((cls, bpw, wire, len(raw)))
    t1 = time.monotonic()

    avg_bpw = sum(b[1] for b in sample_bpw) / len(sample_bpw)
    enc_mbs = sum(b[3] for b in sample_bpw) / MIB / max(t1 - t0, 1e-9)

    proj_dense_gib = total_dense_raw * (avg_bpw / 16.0) / GIB
    print(f"  dense: {total_dense_count} tensors, {total_dense_raw / GIB:.3f} GiB raw", flush=True)
    for cls, bpw, wire, raw in sample_bpw:
        print(f"    {cls:12s} {bpw:.4f} b/wt  wire={wire / MIB:.2f}MiB raw={raw / MIB:.2f}MiB", flush=True)
    print(f"  avg {avg_bpw:.4f} b/wt -> projected dense {proj_dense_gib:.4f} GiB", flush=True)
    print(f"  encode throughput: {enc_mbs:.1f} MB/s (page-cache warm)", flush=True)

    # shootout-calibrated value: 5.1499 GiB at 10.5506 b/wt on 1,055 tensors
    # our 7-tensor sample reads slightly high; allow 0.5% sampling tolerance
    check("dense projection <= 5.18 GiB (shootout calib: 5.1499)", proj_dense_gib <= 5.18,
          f"proj={proj_dense_gib:.4f} GiB (target <= 5.15, shootout 5.1499)")
    check("dense b/wt <= 10.60", avg_bpw <= 10.60, f"avg={avg_bpw:.4f} b/wt")

    # expert projection: sample a few experts, measure wire bytes
    expert_samples = [(5, 0), (5, 128), (21, 0), (21, 256)]
    expert_wire_total = 0
    expert_raw_total = 0

    # pre-read all expert data outside timed loop
    expert_data = []
    for ml, e in expert_samples:
        w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
        w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
        w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
        w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
        expert_data.append((ml, e, w1, w1s, w2, w2s))

    t0 = time.monotonic()
    for ml, e, w1, w1s, w2, w2s in expert_data:
        raw_size = len(w1) + len(w1s) + len(w2) + len(w2s)

        # build a quick per-layer table
        huf_counts = (ctypes.c_uint64 * (2 * 64))()
        st = v6.strip_expert(tans, w1, w1s, w2)
        na = st["n_alive"]
        w2s_arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
        b0 = v6.best_base_e8m0(tans, st["w1s_out"], na * 24)
        b1 = v6.best_base_e8m0(tans, w2s_arr, len(w2s))
        sfc.sfc_mx4_huf_pair_count(st["w1_nib"], st["w1s_out"], na, 24, b0, 0, None, 0, 0, huf_counts)
        sfc.sfc_mx4_huf_pair_count(st["w2_nib"], w2s_arr, 768, 128, b1, 1, st["alive_idx"], na, 1, huf_counts)
        htbl = v6.SfcMx4HufPairTbl()
        sfc.sfc_mx4_huf_pair_build(ctypes.byref(htbl), huf_counts)

        pk = v6.pack_expert_huf_pair(sfc, tans, htbl, w1, w1s, w2, w2s, w2_mode="zskip")
        wire = (len(pk["w1_orig_col_bytes"]) + len(pk["w1_grp_base_bytes"])
                + len(pk["w1_stream_bytes"]) + len(pk["w1_scales_sorted_bytes"])
                + len(pk["w2_meta_bytes"]) + len(pk["w2_scales_bytes"])
                + len(pk["w2_stream_bytes"]))
        # add slab header + alignment overhead
        wire += 640 + 4096  # slab hdr + extent padding estimate
        expert_wire_total += wire
        expert_raw_total += raw_size
        print(f"    L{ml}E{e}: na={na} wire={wire / MIB:.3f}MiB raw={raw_size / MIB:.3f}MiB "
              f"ratio={wire / raw_size:.4f}", flush=True)
    t1 = time.monotonic()

    n_experts_total = 28 * 512  # 14,336
    avg_expert_wire = expert_wire_total / len(expert_samples)
    proj_expert_gib = avg_expert_wire * n_experts_total / GIB
    enc_mbs_expert = expert_raw_total / MIB / max(t1 - t0, 1e-9)

    print(f"  experts: {n_experts_total} total, avg wire {avg_expert_wire / MIB:.3f} MiB/expert", flush=True)
    print(f"  projected expert total: {proj_expert_gib:.4f} GiB", flush=True)
    print(f"  expert encode throughput: {enc_mbs_expert:.1f} MB/s", flush=True)

    total_proj_gib = proj_dense_gib + proj_expert_gib + 1.5  # + embed raw
    print(f"  total projected (dense + expert + embed): {total_proj_gib:.4f} GiB", flush=True)

    # ETA for full repack
    total_raw_gib = 58.94  # from safetensors inventory
    combined_mbs = (enc_mbs + enc_mbs_expert) / 2
    eta_s = total_raw_gib * GIB / MIB / max(combined_mbs, 1e-9)
    print(f"  full 95B repack ETA at {combined_mbs:.0f} MB/s: {eta_s / 60:.1f} min", flush=True)

    check("expert projection <= 40 GiB", proj_expert_gib <= 40.0,
          f"proj={proj_expert_gib:.4f} GiB")
    check("total projection <= 47 GiB", total_proj_gib <= 47.0,
          f"total={total_proj_gib:.4f} GiB")
    idx.close()


# ---------------------------------------------------------------------------
# 8. synthetic DWZ-48 roundtrip (dense/shared BF16 w2 codec)
# ---------------------------------------------------------------------------

def test_base_and_crc_equivalence() -> None:
    print("\n=== 8. C base computation + crc chaining equivalence ===", flush=True)
    random.seed(31337)
    # C sfc_compute_bfk2_base must match the python reference exactly
    for (n, k) in [(64, 256), (130, 96), (1024, 64), (37, 1000)]:
        vals = [random.randint(0, 0xFFFF) for _ in range(n * k)]
        # skew exponents so percentiles/modes are nontrivial
        for i in range(0, len(vals), 7):
            vals[i] = (vals[i] & 0x80FF) | (118 << 7)
        w_buf = struct.pack(f"<{n * k}H", *vals)
        for sm in (0, 1, 2):
            c_base = v6.compute_bfk2_base(w_buf, n, k, sm)
            py_base = v6._compute_bfk2_base_py(w_buf, n, k, sm)
            check(f"base equivalence {n}x{k} sm={sm}", c_base == py_base)
    # crc32c chaining must equal one-shot
    sfc = v6.load_sfc()
    data = bytes(random.randint(0, 255) for _ in range(100000))
    one_shot = v6.crc32c(sfc, data)
    chained = 0
    for i in range(0, len(data), 7777):
        chained = v6.crc32c_update(sfc, chained, data[i:i + 7777])
    check("crc32c chaining == one-shot", chained == one_shot,
          f"{chained:#010x} vs {one_shot:#010x}")


def test_synthetic_dwz48() -> None:
    print("\n=== 9. synthetic NC16-DWZ-48 roundtrip ===", flush=True)
    tans = v6.load_tans()
    dwz = v6.load_dwz()
    random.seed(20261226)

    # all 65,536 u16 patterns as [1024, 64] (N % 1024 == 0 required)
    n, k = 1024, 64
    all_vals = list(range(65536))
    random.shuffle(all_vals)
    w_buf = struct.pack(f"<{n * k}H", *all_vals)
    tbl, base_col = v6.build_dwz48_table(tans, dwz, w_buf, n, k)
    pk = v6.pack_dense_dwz48(dwz, tbl, w_buf, n, k, base_col)
    rec = v6.decode_dense_dwz48(dwz, tbl, pk)
    wire = len(pk["col_off_bytes"]) + len(pk["col_ml_bytes"]) + len(pk["base_col_bytes"]) \
        + len(pk["stream_bytes"]) + len(pk["sm6_bytes"])
    check("dwz48 all65536 roundtrip", rec == w_buf,
          f"wire={wire}B raw={len(w_buf)}B b/wt={wire * 8 / (n * k):.3f}")

    # random + edge-case patterns, two geometries
    for (n2, k2) in [(1024, 256), (2048, 512), (3072, 128)]:
        vals = [random.randint(0, 0xFFFF) for _ in range(n2 * k2)]
        for i, ev in enumerate([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FFF, 0xFFFF,
                                0x0001, 0x807F, 0x3F80, 0xBF80]):
            vals[i] = ev
        w2_buf = struct.pack(f"<{n2 * k2}H", *vals)
        tbl2, base2 = v6.build_dwz48_table(tans, dwz, w2_buf, n2, k2)
        pk2 = v6.pack_dense_dwz48(dwz, tbl2, w2_buf, n2, k2, base2)
        rec2 = v6.decode_dense_dwz48(dwz, tbl2, pk2)
        check(f"dwz48 random roundtrip {n2}x{k2}", rec2 == w2_buf)

    # table serialization roundtrip: persist -> rebuild -> decode
    payload = v6.serialize_bfk2_v5_table(v6.load_sfc(), tbl, 7)[32:]
    tbl3 = v6.rebuild_bfk2_v5_table(tans, payload)
    rec3 = v6.decode_dense_dwz48(dwz, tbl3, pk)
    check("dwz48 table serialize/rebuild roundtrip", rec3 == w_buf)


# ---------------------------------------------------------------------------
# 9. synthetic v5 wave64 E8M0 scale tANS roundtrip (w1 order-1 / w2 order-0)
# ---------------------------------------------------------------------------

def _build_scale_tables_from_counts(sfc, tans, ctx0, ctx1, sc2_all):
    """Union-masked v5 table build (mirrors the packer phase 1)."""
    union = [1 if (ctx0[i] + ctx1[i]) > 0 else 0 for i in range(256)]
    c0 = (ctypes.c_uint64 * 256)(*[max(ctx0[i], 1) * union[i] for i in range(256)])
    c1 = (ctypes.c_uint64 * 256)(*[max(ctx1[i], 1) * union[i] for i in range(256)])
    t0 = v6.TansV5Table()
    assert tans.tans_v5_build_table(ctypes.byref(t0), c0, 256, 1, 0) == 0
    t1 = v6.TansV5Table()
    assert tans.tans_v5_build_table(ctypes.byref(t1), c1, 256, 1, 0) == 0
    t2 = v6.TansV5Table()
    assert tans.tans_v5_build_table(ctypes.byref(t2), sc2_all, 256, 1, 0) == 0
    return t0, t1, t2


def _build_scale_tables_from_experts(sfc, tans, idx, ml, experts):
    """Mirror of the packer phase-1 scale table construction for one layer:
    HUF table from samples, then exact pack-time pad-buffer counts."""
    huf_counts = (ctypes.c_uint64 * (2 * 64))()
    for e in experts[:16]:
        w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
        w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
        w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
        w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
        st = v6.strip_expert(tans, w1, w1s, w2)
        na = st["n_alive"]
        w2s_arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
        b0 = v6.best_base_e8m0(tans, st["w1s_out"], na * 24)
        b1 = v6.best_base_e8m0(tans, w2s_arr, len(w2s))
        sfc.sfc_mx4_huf_pair_count(st["w1_nib"], st["w1s_out"], na, 24, b0, 0, None, 0, 0, huf_counts)
        sfc.sfc_mx4_huf_pair_count(st["w2_nib"], w2s_arr, 768, 128, b1, 1,
                                   st["alive_idx"], na, 1, huf_counts)
    htbl = v6.SfcMx4HufPairTbl()
    assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(htbl), huf_counts) == 0

    sc1_ctx0 = (ctypes.c_uint64 * 256)()
    sc1_ctx1 = (ctypes.c_uint64 * 256)()
    sc2_all = (ctypes.c_uint64 * 256)()
    for e in experts:
        w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
        w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
        w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
        w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
        pad, n_grp, sc_base, _na = v6.gather_w1_scale_pad(sfc, tans, htbl, w1, w1s, w2)
        pad_arr = (ctypes.c_uint8 * len(pad)).from_buffer_copy(pad)
        sfc.sfc_count_w1_scales_ctx(pad_arr, n_grp * 64, 24, sc_base, sc1_ctx0, sc1_ctx1)
        w2s_arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
        sfc.sfc_hist_u8(w2s_arr, len(w2s), sc2_all)
    t0, t1, t2 = _build_scale_tables_from_counts(sfc, tans, sc1_ctx0, sc1_ctx1, sc2_all)
    return t0, t1, t2, htbl


def _synth_scale_tables(sfc, tans, w1s_sorted, na, base, w2s_list):
    """Build scale tables from the EXACT pack-time buffers (pad buffer for w1,
    raw bytes for w2) — the same invariant the packer relies on."""
    pad, n_grp = v6.build_w1_scale_pad(w1s_sorted, na, base)
    ctx0 = (ctypes.c_uint64 * 256)()
    ctx1 = (ctypes.c_uint64 * 256)()
    pad_arr = (ctypes.c_uint8 * len(pad)).from_buffer_copy(pad)
    sfc.sfc_count_w1_scales_ctx(pad_arr, n_grp * 64, 24, base, ctx0, ctx1)
    sc2_all = (ctypes.c_uint64 * 256)()
    for w2s in w2s_list:
        arr = (ctypes.c_uint8 * len(w2s)).from_buffer_copy(w2s)
        sfc.sfc_hist_u8(arr, len(w2s), sc2_all)
    return _build_scale_tables_from_counts(sfc, tans, ctx0, ctx1, sc2_all)


def test_synthetic_scales_tans() -> None:
    print("\n=== 10. synthetic E8M0 scale tANS roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    random.seed(77)

    # realistic clustered w1 scales: one dominant value + noise, na not mult of 64
    na = 3917
    dom = 118
    w1s = bytes(random.choice([dom, dom, dom, dom, dom - 1, dom + 1, dom - 2, 90, 150])
                for _ in range(na * 24))
    arr = (ctypes.c_uint8 * len(w1s)).from_buffer_copy(w1s)
    base = v6.best_base_e8m0(tans, arr, len(w1s))
    w2s_synth = bytes(random.choice([dom, dom, dom, dom - 1, dom + 1, 60, 200])
                      for _ in range(768 * 128))
    t0, t1, t2 = _synth_scale_tables(sfc, tans, w1s, na, base, [w2s_synth])

    payload = v6.pack_w1_scales_tans(tans, t0, t1, w1s, na, base)
    rec = v6.decode_w1_scales_tans(tans, t0, t1, payload, na, base)
    check("w1 scales tans roundtrip", rec == w1s,
          f"wire={len(payload)}B raw={len(w1s)}B ratio={len(payload)/len(w1s):.4f}")

    # serialize -> rebuild -> decode path
    rec_payload = v6.serialize_e8m0_sc8_table(sfc, t0, 3)[32:]
    t0r = v6.rebuild_e8m0_sc8_table(tans, rec_payload)
    rec2 = v6.decode_w1_scales_tans(tans, t0r, t1, payload, na, base)
    check("w1 scales tans table serialize/rebuild", rec2 == w1s)

    # w2 order-0 scales
    payload2 = v6.pack_w2_scales_tans(tans, t2, w2s_synth)
    rec3 = v6.decode_w2_scales_tans(tans, t2, payload2, len(w2s_synth))
    check("w2 scales tans roundtrip", rec3 == w2s_synth,
          f"wire={len(payload2)}B raw={len(w2s_synth)}B ratio={len(payload2)/len(w2s_synth):.4f}")

    # degenerate: all-identical scales (pad base may be absent from raw data)
    w1s_flat = bytes([dom]) * (1025 * 24)
    arr3 = (ctypes.c_uint8 * len(w1s_flat)).from_buffer_copy(w1s_flat)
    base3 = v6.best_base_e8m0(tans, arr3, len(w1s_flat))
    t0b, t1b, _t2b = _synth_scale_tables(sfc, tans, w1s_flat, 1025, base3, [w2s_synth])
    payload3 = v6.pack_w1_scales_tans(tans, t0b, t1b, w1s_flat, 1025, base3)
    rec4 = v6.decode_w1_scales_tans(tans, t0b, t1b, payload3, 1025, base3)
    check("w1 scales tans degenerate flat", rec4 == w1s_flat,
          f"wire={len(payload3)}B raw={len(w1s_flat)}B base={base3}")

    # degenerate: bimodal with a gap (base can land in the gap)
    w1s_gap = bytes(random.choice([100, 100, 100, 102, 102]) for _ in range(2048 * 24))
    arr4 = (ctypes.c_uint8 * len(w1s_gap)).from_buffer_copy(w1s_gap)
    base4 = v6.best_base_e8m0(tans, arr4, len(w1s_gap))
    t0c, t1c, _t2c = _synth_scale_tables(sfc, tans, w1s_gap, 2048, base4, [w2s_synth])
    payload4 = v6.pack_w1_scales_tans(tans, t0c, t1c, w1s_gap, 2048, base4)
    rec5 = v6.decode_w1_scales_tans(tans, t0c, t1c, payload4, 2048, base4)
    check("w1 scales tans bimodal gap", rec5 == w1s_gap,
          f"wire={len(payload4)}B raw={len(w1s_gap)}B base={base4}")


# ---------------------------------------------------------------------------
# 10. real DWZ-48 + real scale compression roundtrips
# ---------------------------------------------------------------------------

def test_real_dwz48() -> None:
    print("\n=== 11. real dense/shared w2 DWZ-48 roundtrip ===", flush=True)
    tans = v6.load_tans()
    dwz = v6.load_dwz()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)
    total_wire = 0
    total_raw = 0
    for name in ["layers.1.ffn.ffn.w2.weight", "layers.12.shared_experts.w2.weight",
                 "layers.66.shared_experts.w2.weight"]:
        _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
        n, k = shape[0], shape[1]
        raw = idx.read_bytes(name)
        t0 = time.monotonic()
        tbl, base_col = v6.build_dwz48_table(tans, dwz, raw, n, k)
        pk = v6.pack_dense_dwz48(dwz, tbl, raw, n, k, base_col)
        t1 = time.monotonic()
        rec = v6.decode_dense_dwz48(dwz, tbl, pk)
        wire = len(pk["col_off_bytes"]) + len(pk["col_ml_bytes"]) + len(pk["base_col_bytes"]) \
            + len(pk["stream_bytes"]) + len(pk["sm6_bytes"])
        total_wire += wire
        total_raw += len(raw)
        check(f"real dwz48 {name}", rec == raw,
              f"{n}x{k} wire={wire / MIB:.2f}MiB raw={len(raw) / MIB:.2f}MiB "
              f"b/wt={wire * 8 / (n * k):.4f} enc={len(raw) / MIB / max(t1 - t0, 1e-9):.0f}MB/s")
    check("real dwz48 aggregate b/wt <= 12.1", total_wire * 8 / total_raw <= 12.1,
          f"agg={total_wire * 8 / total_raw:.4f} b/wt "
          f"({total_wire / MIB:.1f}MiB / {total_raw / MIB:.1f}MiB)")
    idx.close()


def test_real_scales_tans() -> None:
    print("\n=== 12. real expert E8M0 scale compression roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)
    for ml, experts in [(5, [0, 1, 2, 128, 255, 511]), (21, [0, 64, 128, 256, 384, 511])]:
        t0, t1, t2, layer_htbl = _build_scale_tables_from_experts(sfc, tans, idx, ml, experts)
        for e in experts[:3]:
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            # pack with the SAME layer huf table used for count gathering
            # (sort order must match, exactly like the real packer)
            pk = v6.pack_expert_huf_pair(sfc, tans, layer_htbl, w1, w1s, w2, w2s,
                                         sc_tbls=(t0, t1, t2), compress_scales=True)
            na = pk["n_alive"]
            # decode scales back
            w1s_rec = v6.decode_w1_scales_tans(tans, t0, t1, pk["w1_scales_tans_bytes"],
                                               na, pk["base_e8m0"])
            w2s_rec = v6.decode_w2_scales_tans(tans, t2, pk["w2_scales_tans_bytes"],
                                               len(w2s))
            raw_scales = len(pk["w1_scales_sorted_bytes"]) + len(w2s)
            packed_scales = len(pk["w1_scales_tans_bytes"]) + len(pk["w2_scales_tans_bytes"])
            check(f"real scales L{ml}E{e} w1 bitexact", w1s_rec == pk["w1_scales_sorted_bytes"],
                  f"{len(pk['w1_scales_tans_bytes'])}B vs {len(pk['w1_scales_sorted_bytes'])}B raw")
            check(f"real scales L{ml}E{e} w2 bitexact", w2s_rec == w2s,
                  f"{len(pk['w2_scales_tans_bytes'])}B vs {len(w2s)}B raw")
            check(f"real scales L{ml}E{e} ratio < 0.25",
                  packed_scales < 0.25 * raw_scales,
                  f"{packed_scales / 1024:.1f}KiB vs {raw_scales / 1024:.1f}KiB raw "
                  f"({packed_scales / raw_scales:.4f})")
    idx.close()


# ---------------------------------------------------------------------------
# 12b. real vision BF16 SHK2_4W roundtrip (vision packs with SHK2 now)
# ---------------------------------------------------------------------------

def test_vision_shk2() -> None:
    print("\n=== 12b. real vision BF16 SHK2_4W roundtrip ===", flush=True)
    sfc = v6.load_sfc()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)
    _dense, vision, _embed = idx.classify()

    # representative vision tensors: feed_forward w1 (ROW shift), w2 (COL
    # shift), and an attention matrix (CONST shift)
    picks: List[str] = []
    for want in (".feed_forward.w1.weight", ".feed_forward.w2.weight", ".attention."):
        for name in vision:
            _p, _ao, dt, shape, _o0, _o1 = idx.tensors[name]
            if want in name and dt == "BF16" and len(shape) == 2 and shape[1] % 16 == 0:
                picks.append(name)
                break
    check("vision picks found", len(picks) == 3, f"picks={picks}")

    # dedicated vision table from the picks (mirrors packer phase 1)
    vis_counts = (ctypes.c_uint64 * 64)()
    raws: Dict[str, Tuple[bytes, List[int]]] = {}
    for name in picks:
        raw = idx.read_bytes(name)
        shape = list(idx.tensors[name][3])
        raws[name] = (raw, shape)
        n, k = shape[0], shape[1]
        sm = v6.choose_bfk2_shift_mode(name, shape)
        base_buf = v6.compute_bfk2_base(raw, n, k, sm)
        w_arr = (ctypes.c_uint16 * (n * k)).from_buffer_copy(raw)
        base_arr = (ctypes.c_uint8 * len(base_buf)).from_buffer_copy(base_buf)
        sfc.sfc_bf16_shk2_count(w_arr, n, k, sm, base_arr, vis_counts)
    vtbl = v6.SfcBf16Shk2Tbl()
    rc = sfc.sfc_bf16_shk2_build(ctypes.byref(vtbl), vis_counts)
    check("vision shk2_build", rc == 0, f"rc={rc}")

    tot_raw = 0
    tot_wire = 0
    for name in picks:
        raw, shape = raws[name]
        n, k = shape[0], shape[1]
        sm = v6.choose_bfk2_shift_mode(name, shape)
        base_buf = v6.compute_bfk2_base(raw, n, k, sm)
        pk = v6.pack_dense_shk2(sfc, vtbl, raw, n, k, sm, base_buf, sort_rows=1)
        rec = v6.decode_dense_shk2(sfc, vtbl, pk)
        wire = (len(pk["init_st_bytes"]) + len(pk["orig_row_bytes"])
                + len(pk["grp_base_bytes"]) + len(pk["base_sorted_bytes"])
                + len(pk["stream_bytes"]) + len(pk["sm6_bytes"]))
        tot_raw += len(raw)
        tot_wire += wire
        check(f"vision shk2 roundtrip {name.split('.')[-2]}", rec == raw,
              f"{n}x{k} wire={wire / MIB:.2f}MiB raw={len(raw) / MIB:.2f}MiB "
              f"b/wt={wire * 8 / (n * k):.4f} shift={sm}")
    check("vision shk2 aggregate b/wt <= 13.5", tot_wire * 16 / tot_raw <= 13.5,
          f"agg={tot_wire * 16 / tot_raw:.4f} b/wt ({tot_wire / MIB:.1f}MiB / {tot_raw / MIB:.1f}MiB)")
    idx.close()


# ---------------------------------------------------------------------------
# 12c. lm_head external (Penumbra sidecar) pack + header/TOC marking
# ---------------------------------------------------------------------------

def test_lmhead_external() -> None:
    print("\n=== 12c. lm_head external (penumbra sidecar) marking ===", flush=True)
    import os
    import tempfile
    sfc = v6.load_sfc()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)

    sidecar = "nemochonk-nano-95b-mxfp4.nc16.penumbra"
    out_path = os.path.join(tempfile.gettempdir(), "test_lmhead_external.nc16")

    # expected crc32c of the raw output.weight (streamed, independent)
    crc = 0
    for chunk in idx.iter_chunks("output.weight", v6.STREAM_CHUNK):
        crc = v6.crc32c_update(sfc, crc, chunk)
    raw_len = idx.tensors["output.weight"][5] - idx.tensors["output.weight"][4]

    stats = v6.pack_nc16_v6(
        model_dir=v6.DEFAULT_MODEL_DIR,
        out_path=out_path,
        layers_subset=[5],
        experts_subset=[0],
        dense_names=["output.weight"],
        include_embed=False,
        include_vision=False,
        exact_prealloc=False,
        lmhead_external=True,
        lmhead_sidecar=sidecar,
    )
    check("lmhead stats flag", stats.get("lmhead_external") is True, f"stats={stats.get('lmhead_external')}")

    with open(out_path, "rb") as f:
        hdr_bytes = f.read(4096)
        hdr = v6.Nc16GlobalHeader.from_buffer_copy(hdr_bytes)
        ext = v6.Nc16V6Extension.from_buffer_copy(hdr_bytes[v6.NC16_V6_EXT_OFFSET:
                                                            v6.NC16_V6_EXT_OFFSET + 256])
        check("hdr LMHEAD_EXTERNAL flag",
              bool(hdr.flags & v6.NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL), f"flags={hdr.flags:#x}")
        sc = bytes(ext.lmhead_sidecar).split(b"\0")[0].decode()
        check("ext sidecar name", sc == sidecar, f"got={sc!r}")
        check("ext v6_flags mirror",
              bool(ext.v6_flags & v6.NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL), f"v6_flags={ext.v6_flags:#x}")

        # dense TOC: exactly one desc (output.weight), external-marked, zero payload
        f.seek(hdr.dense_toc_offset)
        descs = [v6.Nc16TensorDesc.from_buffer_copy(f.read(128))
                 for _ in range(hdr.dense_toc_count)]
        check("dense toc count == 1", hdr.dense_toc_count == 1, f"n={hdr.dense_toc_count}")
        td = descs[0]
        name = bytes(td.name).split(b"\0")[0].decode()
        check("desc is output.weight", name == "output.weight", f"name={name}")
        check("desc codec PENUMBRA_LMHEAD", td.codec == v6.NC16_CODEC_PENUMBRA_LMHEAD,
              f"codec={td.codec}")
        check("desc external flag", bool(td.flags & v6.NC16_TD_FLAG_V6_LMHEAD_EXTERNAL),
              f"flags={td.flags:#x}")
        check("desc zero payload", td.file_offset == 0 and td.stream0_bytes == 0
              and td.stream1_bytes == 0 and td.stream2_bytes == 0,
              f"off={td.file_offset} s0={td.stream0_bytes} s1={td.stream1_bytes} s2={td.stream2_bytes}")
        check("desc raw_bytes", td.raw_bytes == raw_len, f"{td.raw_bytes} vs {raw_len}")
        check("desc crc32 matches raw", td.crc32 == crc, f"{td.crc32:#010x} vs {crc:#010x}")
        check("no output.weight payload in file",
              hdr.total_file_bytes < 64 * 1024 * 1024,
              f"total={hdr.total_file_bytes} ({hdr.total_file_bytes / MIB:.1f} MiB)")

    # negative: without lmhead_external the flag must stay clear
    out_path2 = os.path.join(tempfile.gettempdir(), "test_lmhead_inline.nc16")
    v6.pack_nc16_v6(
        model_dir=v6.DEFAULT_MODEL_DIR,
        out_path=out_path2,
        layers_subset=[5],
        experts_subset=[0],
        dense_names=[],
        include_embed=False,
        include_vision=False,
        exact_prealloc=False,
    )
    with open(out_path2, "rb") as f:
        hdr2 = v6.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
    check("inline pack flag clear",
          not (hdr2.flags & v6.NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL), f"flags={hdr2.flags:#x}")

    for p in (out_path, out_path2):
        try:
            os.unlink(p)
        except OSError:
            pass
    idx.close()


# ---------------------------------------------------------------------------
# 12. file-level roundtrip with all post-#954 upgrades (from-file decode)
# ---------------------------------------------------------------------------

def test_file_roundtrip_v6plus() -> None:
    print("\n=== 13. file roundtrip: dwz48 + compressed scales + 4k page table ===", flush=True)
    sfc = v6.load_sfc()
    tans = v6.load_tans()
    dwz = v6.load_dwz()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)
    dwz_name = "layers.1.ffn.ffn.w2.weight"

    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "v6plus.nc16")
        stats = v6.pack_nc16_v6(
            model_dir=v6.DEFAULT_MODEL_DIR,
            out_path=out_path,
            layers_subset=[5],
            experts_subset=[0, 1],
            dense_names=[dwz_name, "layers.5.attention.wk.weight"],
            include_embed=False,
            include_vision=False,
            order_table="identity",
        )
        check("v6plus pack", stats["n_expert_slabs"] == 2 and stats["dwz48_tensors"] == 1,
              f"file={stats['total_file_bytes']}B scales_ratio={stats['scales_ratio']}")
        check("v6plus exact prealloc matches", stats["prealloc_exact_bytes"] == stats["total_file_bytes"],
              f"prealloc={stats['prealloc_exact_bytes']} total={stats['total_file_bytes']}")

        f = open(out_path, "rb")
        hdr = v6.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
        check("v6plus hdr flags", (hdr.flags & v6.NC16_HDR_FLAG_V6_SCALES_TANS) != 0
              and (hdr.flags & v6.NC16_HDR_FLAG_V6_W2_PAGED4K) != 0
              and (hdr.flags & v6.NC16_HDR_FLAG_V6_ORDER_TABLE) != 0,
              f"flags={hdr.flags:#010x}")

        # table directory
        tables = {}
        off = hdr.tans_tables_offset
        for _ in range(hdr.tans_tables_count):
            f.seek(off)
            th = v6.Nc16V6TableHdr.from_buffer_copy(f.read(ctypes.sizeof(v6.Nc16V6TableHdr)))
            f.seek(off + ctypes.sizeof(v6.Nc16V6TableHdr))
            tables[th.table_id] = (th.codec, f.read(th.meta_bytes + th.lut_bytes))
            off = v6.align_up(off + ctypes.sizeof(v6.Nc16V6TableHdr)
                              + th.meta_bytes + th.lut_bytes, 4096)
        check("v6plus table codecs present",
              sorted(set(c for c, _ in tables.values())) == [1, 2, 3, 4],
              f"codecs={sorted(set(c for c, _ in tables.values()))}")

        # dense TOC: DWZ-48 tensor decoded purely from file bytes
        f.seek(hdr.dense_toc_offset)
        dense_toc = [v6.Nc16TensorDesc.from_buffer_copy(
            f.read(ctypes.sizeof(v6.Nc16TensorDesc))) for _ in range(hdr.dense_toc_count)]
        for td in dense_toc:
            name = bytes(td.name).split(b"\x00")[0].decode()
            if td.codec != v6.NC16_CODEC_BF16_DWZ48:
                continue
            n, k = td.shape[0], td.shape[1]
            orig = idx.read_bytes(name)
            f.seek(td.file_offset)
            payload = f.read(td.stream0_bytes + td.stream1_bytes + td.stream2_bytes + 8192)
            off2 = 0
            col_off = (ctypes.c_uint32 * k).from_buffer_copy(payload[off2:off2 + 4 * k]); off2 += 4 * k
            off2 = v6.align_up(off2, 64)
            col_ml = (ctypes.c_uint16 * k).from_buffer_copy(payload[off2:off2 + 2 * k]); off2 += 2 * k
            off2 = v6.align_up(off2, 64)
            base_col = (ctypes.c_uint8 * k).from_buffer_copy(payload[off2:off2 + k]); off2 += k
            off2 = v6.align_up(off2, 64)
            stream = (ctypes.c_uint32 * (td.stream1_bytes // 4)).from_buffer_copy(
                payload[off2:off2 + td.stream1_bytes]); off2 += td.stream1_bytes
            off2 = v6.align_up(off2, 64)
            sm6 = (ctypes.c_uint32 * (td.stream2_bytes // 4)).from_buffer_copy(
                payload[off2:off2 + td.stream2_bytes])
            codec, tbl_payload = tables[td.table_id]
            tbl = v6.rebuild_bfk2_v5_table(tans, tbl_payload)
            rec = (ctypes.c_uint16 * (n * k))()
            rc = dwz.dwz_decode(ctypes.byref(tbl), n, k, base_col, col_off, col_ml,
                                stream, td.stream1_bytes // 4, sm6, rec)
            wire = td.stream0_bytes + td.stream1_bytes + td.stream2_bytes
            check("v6plus file dwz48 decode rc", rc == 0 and codec == v6.NC16_V6_TBL_CODEC_BFK2_V5)
            check("v6plus file dwz48 bit-exact", bytes(rec) == orig,
                  f"{name} wire={wire}B raw={len(orig)}B b/wt={wire * 8 / (n * k):.4f}")

        # experts: scales + page table + nibbles decoded purely from file bytes
        f.seek(hdr.expert_toc_offset)
        expert_toc = [v6.Nc16ExpertDesc.from_buffer_copy(
            f.read(ctypes.sizeof(v6.Nc16ExpertDesc))) for _ in range(hdr.expert_toc_count)]
        for ed in expert_toc:
            ml, e = ed.layer_idx, ed.expert_idx
            f.seek(ed.file_offset)
            sh = v6.Nc16ExpertSlabHdr.from_buffer_copy(f.read(ctypes.sizeof(v6.Nc16ExpertSlabHdr)))
            na = sh.n_alive
            w2_off = ed.file_offset + v6.align_up(sh.payload_bytes, 4096)

            t0 = v6.rebuild_e8m0_sc8_table(tans, tables[sh.tbl_w1_scale][1])
            t1 = v6.rebuild_e8m0_sc8_table(tans, tables[sh.tbl_w1_scale_ctx1][1])
            t2 = v6.rebuild_e8m0_sc8_table(tans, tables[sh.tbl_w2_scale][1])
            huf_codec, huf_payload = tables[sh.tbl_w1_nib]
            ht = v6.SfcMx4HufPairTbl()
            meta = huf_payload[:v6.HUF_META_BYTES]
            ctypes.memmove(ctypes.addressof(ht) + v6.SfcMx4HufPairTbl.len.offset, meta[:128], 128)
            ctypes.memmove(ctypes.addressof(ht) + v6.SfcMx4HufPairTbl.code_rev.offset, meta[128:384], 256)
            ctypes.memmove(ctypes.addressof(ht) + v6.SfcMx4HufPairTbl.lut.offset,
                           huf_payload[v6.HUF_META_BYTES:], 4096)

            f.seek(ed.file_offset + sh.w1_scales_off)
            w1sc_payload = f.read(sh.w1_scales_len)
            w1s_rec = v6.decode_w1_scales_tans(tans, t0, t1, w1sc_payload, na, sh.w1_base_e8m0)

            f.seek(w2_off)
            w2h = v6.Nc16V6W2Hdr.from_buffer_copy(f.read(ctypes.sizeof(v6.Nc16V6W2Hdr)))
            f.seek(w2_off + w2h.scales_off)
            w2sc_payload = f.read(w2h.scales_len)
            f.seek(w2_off + w2h.col_dir_off)
            col_dir = f.read(w2h.col_dir_len)
            f.seek(w2_off + w2h.pg_col_off)
            pg = f.read(w2h.pg_col_len)
            f.seek(w2_off + w2h.stream_off)
            w2_stream = f.read(w2h.stream_len)
            f.seek(ed.file_offset + sh.w1_stream_off)
            w1_stream = f.read(sh.w1_stream_len)
            f.seek(ed.file_offset + sh.w1_grp_base_off)
            w1_gb = f.read(((na + 63) // 64) * 4)

            # reference re-pack (in-memory) for comparison
            w1_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s_raw = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            pk = v6.pack_expert_huf_pair(sfc, tans, ht, w1_raw, w1s_raw, w2_raw, w2s_raw,
                                         sc_tbls=(t0, t1, t2), compress_scales=True)

            check(f"v6plus L{ml}E{e} w2v6 magic+align",
                  w2h.magic == v6.NC16_V6_W2_MAGIC and w2h.stream_off % 4096 == 0
                  and w2h.scales_codec == 1 and w2h.col_dir_len == 4352)
            check(f"v6plus L{ml}E{e} w1 scales bit-exact",
                  w1s_rec == pk["w1_scales_sorted_bytes"],
                  f"{len(w1sc_payload)}B vs {len(pk['w1_scales_sorted_bytes'])}B raw")
            check(f"v6plus L{ml}E{e} w2 scales bit-exact",
                  v6.decode_w2_scales_tans(tans, t2, w2sc_payload, len(w2s_raw)) == w2s_raw,
                  f"{len(w2sc_payload)}B vs {len(w2s_raw)}B raw")

            # page table vs independent python recomputation
            grp64_off = (ctypes.c_uint32 * 64).from_buffer_copy(col_dir[:256])
            col_u16len = (ctypes.c_uint8 * 4096).from_buffer_copy(col_dir[256:256 + 4096])
            n_pages = w2h.n_4k_pages
            pg_ref = [0xFFFF] * n_pages
            for g in range(64):
                pos = grp64_off[g]
                for kk in range(64):
                    c = g * 64 + kk
                    ulen = col_u16len[c]
                    if ulen == 0:
                        continue
                    pa, pb = pos >> 11, (pos + ulen - 1) >> 11
                    for p in range(pa, min(pb, n_pages - 1) + 1):
                        if pg_ref[p] == 0xFFFF:
                            pg_ref[p] = c
                    pos += ulen
            pg_got = list(struct.unpack(f"<{n_pages}H", pg))
            check(f"v6plus L{ml}E{e} page table consistent", pg_got == pg_ref,
                  f"pages={sum(1 for x in pg_got if x != 0xFFFF)}/{n_pages} "
                  f"cols/page~{na / max(1, n_pages):.1f}")

            # nibble decode with file-read streams + decompressed scales
            w1s_arr = (ctypes.c_uint8 * len(w1s_rec)).from_buffer_copy(w1s_rec)
            w1_rec = (ctypes.c_uint8 * (na * 768))()
            rc = sfc.sfc_mx4_huf_pair_decode_w1(
                ctypes.byref(ht), na, 24, sh.w1_base_e8m0, w1s_arr,
                (ctypes.c_uint32 * ((na + 63) // 64)).from_buffer_copy(w1_gb),
                (ctypes.c_uint16 * (len(w1_stream) // 2)).from_buffer_copy(w1_stream),
                len(w1_stream) // 2, w1_rec)
            w1n_bytes = bytes(pk["_w1_nib"])
            sord = pk["_w1_sort_order"]
            expected = b"".join(w1n_bytes[int(sord[i]) * 768:(int(sord[i]) + 1) * 768]
                                for i in range(na))
            check(f"v6plus L{ml}E{e} w1 nibbles bit-exact", rc == 0 and bytes(w1_rec) == expected)

            w2s_rec = v6.decode_w2_scales_tans(tans, t2, w2sc_payload, len(w2s_raw))
            w2_rec = (ctypes.c_uint8 * (768 * na))()
            rc = sfc.sfc_mx4_huf_pair_decode_w2_zskip(
                ctypes.byref(ht), (ctypes.c_uint8 * len(w2s_rec)).from_buffer_copy(w2s_rec),
                pk["_alive_idx"], na, w2h.base_e8m0, grp64_off, col_u16len,
                (ctypes.c_uint16 * (len(w2_stream) // 2)).from_buffer_copy(w2_stream),
                len(w2_stream) // 2, w2_rec)
            check(f"v6plus L{ml}E{e} w2 nibbles bit-exact",
                  rc == 0 and bytes(w2_rec) == bytes(pk["_w2_nib"][:768 * na]))

        # order table: identity mapping present
        ext = v6.Nc16V6Extension.from_buffer_copy(
            open(out_path, "rb").read(4096)[v6.NC16_V6_EXT_OFFSET:])
        check("v6plus order table identity", ext.order_table_count == 1 * 2
              and ext.order_table_bytes == 1 * 2 * 2,
              f"count={ext.order_table_count} bytes={ext.order_table_bytes}")
        f.close()
    idx.close()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all",
                    choices=["all", "synthetic", "real", "file", "bench"])
    args = ap.parse_args()

    os.nice(10)
    t0 = time.monotonic()

    if args.mode in ("all", "synthetic"):
        test_synthetic_bf16()
        test_synthetic_mxfp4()
        test_base_and_crc_equivalence()
        test_synthetic_dwz48()
        test_synthetic_scales_tans()
    if args.mode in ("all", "real"):
        test_real_dense()
        test_real_experts()
        test_real_dwz48()
        test_real_scales_tans()
        test_vision_shk2()
        test_lmhead_external()
    if args.mode in ("all", "file"):
        test_file_structure()
        test_file_roundtrip()
        test_file_roundtrip_v6plus()
    if args.mode in ("all", "bench"):
        test_bench()

    elapsed = time.monotonic() - t0
    print(f"\n=== summary: {len(PASS)} passed, {len(FAIL)} failed ({elapsed:.1f}s) ===", flush=True)
    if FAIL:
        print(f"failed: {FAIL}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
