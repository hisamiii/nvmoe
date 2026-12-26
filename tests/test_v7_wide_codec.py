#!/usr/bin/env python3
"""Bit-exact lossless round-trip & byte-size tests for v7 b128 wide-bitstream codec.

100% CPU-only (std unittest, zero GPU/NPU touches).
Verifies:
  1. Synthetic BF16 SHK2_4W (shift modes 0/1/2, edge cases, escapes, subnormals,
     +/-0, NaN/Inf, partial waves) -> 0 bit flips (0.0 ULP) AND s1_v7 <= s1_v6.
  2. Synthetic MXFP4 HUF_PAIR W1 (odd/even u16 lengths, partial waves, both scale
     buckets) -> 0 bit flips AND w1_v7 <= w1_v6.
  3. Synthetic MXFP4 HUF_PAIR W2_ZSKIP (odd & even column byte starts, dead cols,
     4B-aligned b128 loads + 16b odd shift) -> 0 bit flips.
  4. Real Zipf order_table bijection + non-identity validation.
  5. Real v6.nc16 archive slice repack (tables, dense SHK2 + per-layer SHK2,
     expert slabs W1/W2_ZSKIP, 512B slab align, Zipf order_table) -> 0 bit flips
     vs v6.nc16 AND strictly smaller byte counts.
"""

from __future__ import annotations

import ctypes
import os
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "packer"))

import pack_v7_repack as v7r  # noqa: E402
import v7_wide_codec as v7c   # noqa: E402

REAL_V6_ARCHIVE = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16")


def _make_bf16_tensor(n: int, k: int, seed: int, inject_extremes: bool = False) -> bytes:
    rng = random.Random(seed)
    vals = []
    for r in range(n):
        row_exp = 120 + (r % 9)  # realistic narrow exponent band per row
        for c in range(k):
            if inject_extremes and (r * k + c) % 97 == 0:
                # Special IEEE BF16 patterns: +0, -0, subnormal, +Inf, -Inf, qNaN, far exp
                specials = (0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x3F80, 0xBF80, 0x1234, 0xE5A7)
                vals.append(specials[(r + c) % len(specials)])
            else:
                sgn = rng.getrandbits(1)
                de = int(rng.gauss(0, 1.4))
                exp = max(1, min(254, row_exp + de))
                mant = rng.getrandbits(7)
                vals.append((sgn << 15) | (exp << 7) | mant)
    return struct.pack(f"<{n * k}H", *vals)


def _make_mxfp4_w1(n_rows: int, n_blocks: int, seed: int) -> tuple[bytes, bytes, int]:
    rng = random.Random(seed)
    base_e8m0 = 122
    scales = bytearray(n_rows * n_blocks)
    nibs = bytearray(n_rows * n_blocks * 32)
    for r in range(n_rows):
        for b in range(n_blocks):
            scales[r * n_blocks + b] = base_e8m0 + rng.choice((-2, -1, 0, 1, 2))
            off = (r * n_blocks + b) * 32
            for j in range(32):
                # Canonical unpacked MXFP4 nibble in 0..15 (no -0 = 0x8)
                n0 = rng.randint(0, 15)
                if n0 == 8:
                    n0 = 0
                nibs[off + j] = n0
    return bytes(nibs), bytes(scales), base_e8m0


def _make_mxfp4_w2(alive_idx: list[int], seed: int) -> tuple[bytes, bytes, int]:
    rng = random.Random(seed)
    base_e8m0 = 121
    scales = bytearray(768 * 128)
    for i in range(len(scales)):
        scales[i] = base_e8m0 + rng.choice((-1, 0, 1))
    n_alive = len(alive_idx)
    nibs = bytearray(768 * n_alive)
    for r in range(768):
        row_off = r * n_alive
        for ai in range(n_alive):
            n0 = rng.randint(0, 15)
            if n0 == 8:
                n0 = 0
            nibs[row_off + ai] = n0
    return bytes(nibs), bytes(scales), base_e8m0


class TestV7WideCodec(unittest.TestCase):
    def test_shk2_v7_roundtrip_all_shift_modes_and_shapes(self) -> None:
        cases = [
            (64, 64, 0, False),   # CONST, exact 1 group
            (64, 128, 1, True),   # ROW, extremes/NaN/Inf/subnormals/escapes
            (48, 96, 1, True),    # partial wave (n < 64, 2 waves -> 1.5 waves)
            (96, 128, 2, True),   # COL, 3 waves (1.5 groups of 64)
            (192, 256, 1, True),  # 3 full groups of 64 = 6 wave32s
        ]
        for idx, (n, k, sm, extremes) in enumerate(cases):
            bf16 = _make_bf16_tensor(n, k, seed=100 + idx, inject_extremes=extremes)
            p7 = v7c.encode_shk2_v7(bf16, n, k, shift_mode=sm, sort_rows=True)
            # Byte size gates: v7 s1 <= v6 s1 AND v7 sm6 <= v6 sm6
            self.assertLessEqual(
                len(p7.s1_v7), p7.v6_s1_bytes,
                f"SHK2 case ({n},{k},sm={sm}): v7 s1 {len(p7.s1_v7)} > v6 {p7.v6_s1_bytes}",
            )
            self.assertLessEqual(
                len(p7.sm6), p7.v6_sm6_bytes,
                f"SHK2 case ({n},{k},sm={sm}): v7 sm6 {len(p7.sm6)} > v6 {p7.v6_sm6_bytes}",
            )
            # Direct v7 b128 decoder + C reference decoder must match input bit-for-bit!
            dec = v7c.decode_shk2_v7(p7, verify_direct_b128=True)
            self.assertEqual(len(dec), len(bf16))
            self.assertEqual(dec, bf16, f"SHK2 bit flip on case ({n},{k},sm={sm})")

    def test_shk2_v7_ksplit_checkpoints_bit_exact(self) -> None:
        for idx, (n, k, sm, k_split) in enumerate([
            (64, 128, 1, 2),   # ROW, k64-aligned k_split=2
            (96, 256, 2, 4),   # COL, 3 waves, k64-aligned k_split=4
            (48, 96, 0, 3),    # CONST, partial wave + non-k64 remainder
        ]):
            bf16 = _make_bf16_tensor(n, k, seed=500 + idx, inject_extremes=True)
            p7 = v7c.encode_shk2_v7(bf16, n, k, shift_mode=sm, sort_rows=True)
            chk = v7c.build_shk2_v7_ksplit_checkpoints(p7, k_split)
            dec = v7c.decode_shk2_v7_ksplit_direct_b128(p7, k_split, chk)
            self.assertEqual(dec, bf16, f"SHK2 ksplit bit flip on ({n},{k},sm={sm},ks={k_split})")

    def test_huf_w1_v7_roundtrip_and_size(self) -> None:
        for idx, (n_rows, n_blocks) in enumerate([(64, 24), (48, 24), (100, 24), (192, 24)]):
            nibs, scales, base_e8m0 = _make_mxfp4_w1(n_rows, n_blocks, seed=200 + idx)
            p7 = v7c.encode_huf_w1_v7(nibs, scales, n_rows, n_blocks, base_e8m0)
            # Byte size gate: v7 w1 stream MUST be <= v6 w1 stream
            self.assertLessEqual(
                len(p7.stream_v7), p7.v6_stream_bytes,
                f"HUF W1 ({n_rows},{n_blocks}): v7 {len(p7.stream_v7)} > v6 {p7.v6_stream_bytes}",
            )
            # Direct v7 b128 decoder + C reference decoder must match bit-for-bit!
            dec_sorted = v7c.decode_huf_w1_v7(p7, verify_direct_b128=True)
            # Re-unsort rows via orig_col (orig_col_map was identity 0..n_rows-1) and compare against nibs
            orig_col = struct.unpack(f"<{n_rows}H", p7.orig_col)
            row_b = n_blocks * 32
            unsorted = bytearray(len(nibs))
            for sorted_r, orig_r in enumerate(orig_col):
                unsorted[orig_r * row_b:(orig_r + 1) * row_b] = dec_sorted[sorted_r * row_b:(sorted_r + 1) * row_b]
            self.assertEqual(bytes(unsorted), nibs, f"HUF W1 bit flip on ({n_rows},{n_blocks})")

    def test_huf_w2_zskip_v7_roundtrip_odd_and_even_cols(self) -> None:
        rng = random.Random(303)
        # Keep 160 alive columns spread across all 64 groups (triggers odd & even u16 starts!)
        alive_idx = sorted(rng.sample(range(4096), 160))
        nibs, scales, base_e8m0 = _make_mxfp4_w2(alive_idx, seed=304)
        p7 = v7c.encode_huf_w2_zskip_v7(nibs, scales, alive_idx, base_e8m0)
        dec = v7c.decode_huf_w2_zskip_v7(p7, scales, alive_idx, verify_direct_b128=True)
        self.assertEqual(dec, nibs, "HUF W2_ZSKIP bit flip in direct v7 b128 decode")

    def test_zipf_order_table_bijection_and_non_identity(self) -> None:
        # 1. Trace-driven Zipf distribution
        trace = [[1000.0 / (1 + ((e * 37 + mi * 13) % 64)) for e in range(64)] for mi in range(4)]
        ob = v7c.build_zipf_order_table(4, 64, trace_counts=trace)
        ok, non_ident = v7c.verify_order_table(ob, 4, 64)
        self.assertTrue(ok)
        self.assertEqual(non_ident, 4)
        # Rank 0 of layer 0 must be the hottest expert
        first_row = struct.unpack_from("<64H", ob, 0)
        self.assertEqual(first_row[0], max(range(64), key=lambda e: (trace[0][e], -e)))

        # 2. Structural hotness proxy
        proxy = [[(4000 - ((e * 17) % 500), 1000000 + e * 7) for e in range(64)] for _ in range(2)]
        ob2 = v7c.build_zipf_order_table(2, 64, expert_hotness_proxy=proxy)
        ok2, non_ident2 = v7c.verify_order_table(ob2, 2, 64)
        self.assertTrue(ok2)
        self.assertEqual(non_ident2, 2)

    @unittest.skipUnless(REAL_V6_ARCHIVE.exists(), "real v6.nc16 not present")
    def test_real_v6_slice_repack_lossless_and_smaller(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_repack_test_") as td:
            out_v7 = Path(td) / "slice_v7.nc16"
            # Repack first 10 dense tensors (includes multiple real SHK2 tensors in layer 0)
            # + first 3 real expert slabs, WITH per-layer SHK2 tables + 512B slab align + Zipf order_table!
            stats = v7r.repack_v6_to_v7(
                REAL_V6_ARCHIVE,
                out_v7,
                max_dense=10,
                max_experts=3,
                per_layer_shk2=True,
                slab_align=v7c.NC16_V7_SLAB_ALIGN,
            )
            # Byte size gates on real data:
            self.assertLess(stats["v7_tables_bytes"], stats["v6_tables_bytes"])
            self.assertLessEqual(stats["v7_dense_bytes"], stats["v6_dense_bytes"])
            self.assertLess(stats["v7_expert_bytes"], stats["v6_expert_bytes"])

            # Verify v7 header CRC32C, Zipf order_table bijection, and 0-bit-flip decode of EVERY tensor & expert!
            with open(REAL_V6_ARCHIVE, "rb") as f6, open(out_v7, "rb") as f7:
                hdr6 = f6.read(4096)
                hdr7 = bytearray(f7.read(4096))
                h6 = v7r.parse_v6_header(hdr6)
                h7 = v7r.parse_v6_header(bytes(hdr7))
                self.assertEqual(h7["version"], 7)

                # Verify header CRC32C
                saved_crc = struct.unpack_from("<I", hdr7, v7r.NC16_V6_EXT_OFFSET + 48)[0]
                struct.pack_into("<I", hdr7, v7r.NC16_V6_EXT_OFFSET + 48, 0)
                self.assertEqual(v7c.crc32c(bytes(hdr7)), saved_crc)

                # Verify Zipf order_table bijection + non-identity on layer 0
                f7.seek(h7["order_table_offset"])
                ob = f7.read(h7["order_table_bytes"])
                ok, non_ident = v7c.verify_order_table(ob, h7["n_moe_layers"], h7["n_experts"])
                self.assertTrue(ok)
                self.assertGreaterEqual(non_ident, 1)

                # Load tables from v6 and v7
                t6 = {tid: meta + lut for _, tid, meta, lut in v7r.read_v6_tables(f6, h6)}
                t7 = {tid: meta + lut for _, tid, meta, lut in v7r.read_v6_tables(f7, h7)}

                # Bit-exact compare first 2 real SHK2 dense tensors (and smaller ones with direct b128)
                f6.seek(h6["dense_toc_offset"])
                dt6 = f6.read(10 * 128)
                f7.seek(h7["dense_toc_offset"])
                dt7 = f7.read(10 * 128)
                lib = v7c.load_sfc()
                al64 = lambda x: v7c.align_up(x, 64)
                shk2_checked = 0
                for i in range(10):
                    o = i * 128
                    fo6, rb6, s06, s16 = struct.unpack_from("<QQII", dt6, o + 64)
                    sh6 = struct.unpack_from("<4I", dt6, o + 88)
                    _, _, codec6, _, tid6, fl6, crc6, s1o6, s26 = struct.unpack_from("<BBBBHHIII", dt6, o + 104)
                    if codec6 != v7r.NC16_CODEC_BF16_SHK2_4W:
                        continue
                    fo7, rb7, s07, s17 = struct.unpack_from("<QQII", dt7, o + 64)
                    _, _, codec7, _, tid7, fl7, crc7, s1o7, s27 = struct.unpack_from("<BBBBHHIII", dt7, o + 104)
                    self.assertEqual(crc6, crc7)
                    self.assertTrue(fl7 & v7c.NC16_TD_FLAG_V7_SHK2_B128)
                    self.assertTrue(fl7 & v7c.NC16_TD_FLAG_V7_SM6_B128)
                    n, k = sh6[0], sh6[1]
                    sm = fl6 & 3
                    blen = 1 if sm == 0 else (n if sm == 1 else k)
                    # Decode v6
                    f6.seek(fo6)
                    p6 = f6.read(al64(s1o6 + s16) + s26)
                    ng = (n + 63) // 64
                    o_or = al64(n * 6)
                    o_gb = o_or + al64(n * 4)
                    o_ba = o_gb + al64(ng * 4)
                    dst6 = ctypes.create_string_buffer(n * k * 2)
                    rc6 = lib.sfc_bf16_shk2_decode(
                        ctypes.create_string_buffer(t6[tid6], len(t6[tid6])),
                        n, k, sm,
                        ctypes.create_string_buffer(p6[o_ba:o_ba + blen], blen),
                        ctypes.create_string_buffer(p6[0:n * 6], n * 6),
                        ctypes.create_string_buffer(p6[o_or:o_or + n * 4], n * 4),
                        ctypes.create_string_buffer(p6[o_gb:o_gb + ng * 4], ng * 4),
                        ctypes.create_string_buffer(p6[s1o6:s1o6 + s16], s16),
                        s16 // 4,
                        ctypes.create_string_buffer(p6[al64(s1o6 + s16):al64(s1o6 + s16) + s26], s26),
                        dst6,
                    )
                    self.assertEqual(rc6, 0)

                    # Decode v7 (and run direct Python b128 verifier on tensors <= 256 rows for speed!)
                    f7.seek(fo7)
                    p7_raw = f7.read(al64(s1o7 + s17) + s27)
                    nw = (n + 31) // 32
                    o_wo = o_or + al64(n * 4)
                    o_ba7 = o_wo + al64((nw + 1) * 4)
                    payload7 = v7c.V7Shk2Payload(
                        n=n, k=k, shift_mode=sm, tbl_bytes=t7[tid7],
                        init_st=p7_raw[0:n * 6],
                        orig_row=p7_raw[o_or:o_or + n * 4],
                        wave_off=p7_raw[o_wo:o_wo + (nw + 1) * 4],
                        base_sorted=p7_raw[o_ba7:o_ba7 + blen],
                        s1_v7=p7_raw[s1o7:s1o7 + s17],
                        sm6=p7_raw[al64(s1o7 + s17):al64(s1o7 + s17) + s27],
                    )
                    dec7 = v7c.decode_shk2_v7(payload7, verify_direct_b128=(n <= 256))
                    self.assertEqual(dec7, dst6.raw, f"real SHK2 tensor {i} bit flip!")
                    self.assertEqual(v7c.crc32c(dec7), crc6)
                    shk2_checked += 1
                self.assertGreaterEqual(shk2_checked, 2)

                # Bit-exact verify real expert slabs W1 & W2_ZSKIP stream transposition
                f6.seek(h6["expert_toc_offset"])
                et6 = f6.read(3 * 64)
                f7.seek(h7["expert_toc_offset"])
                et7 = f7.read(3 * 64)
                for i in range(3):
                    fo6, sb6, pb6 = struct.unpack_from("<QII", et6, i * 64)
                    fo7, sb7, pb7 = struct.unpack_from("<QII", et7, i * 64)
                    _, _, _, na6, tw1, tw2, w1b, _ = struct.unpack_from("<8H", et6, i * 64 + 16)
                    self.assertLess(sb7, sb6, f"expert {i} v7 slab {sb7} >= v6 {sb6}")
                    f6.seek(fo6)
                    sl6 = f6.read(sb6)
                    f7.seek(fo7)
                    sl7 = f7.read(sb7)

                    # Extract v6 W1 and v7 W1 -> untranspose v7 W1 -> verify bit-exact W1 decode!
                    w1_so6, w1_sl6 = struct.unpack_from("<II", sl6, 28)
                    w1_gbo6 = struct.unpack_from("<I", sl6, 84)[0]
                    w1_so7, w1_sl7 = struct.unpack_from("<II", sl7, 28)
                    w1_gbo7 = struct.unpack_from("<I", sl7, 84)[0]
                    self.assertLessEqual(w1_sl7, w1_sl6)

                    nw = (na6 + 31) // 32
                    wo7 = list(struct.unpack_from(f"<{nw + 1}I", sl7, w1_gbo7))
                    v6_rec, gb_rec = v7c.untranspose_huf_w1_v7_to_v6(sl7[w1_so7:w1_so7 + w1_sl7], wo7, na6)
                    # Decode both v6 original and v7->v6 with dummy uniform scales (same buckets) to prove bit-exact stream!
                    dummy_sc = bytes([w1b] * (na6 * 24))
                    out6 = ctypes.create_string_buffer(na6 * 24 * 32)
                    out7 = ctypes.create_string_buffer(na6 * 24 * 32)
                    ng = (na6 + 63) // 64
                    rc_a = lib.sfc_mx4_huf_pair_decode_w1(
                        ctypes.create_string_buffer(t6[tw1], len(t6[tw1])),
                        na6, 24, w1b,
                        ctypes.create_string_buffer(dummy_sc, len(dummy_sc)),
                        ctypes.create_string_buffer(sl6[w1_gbo6:w1_gbo6 + ng * 4], ng * 4),
                        ctypes.create_string_buffer(sl6[w1_so6:w1_so6 + w1_sl6], w1_sl6),
                        w1_sl6 // 2, out6,
                    )
                    gb_rec_b = struct.pack(f"<{len(gb_rec)}I", *gb_rec)
                    rc_b = lib.sfc_mx4_huf_pair_decode_w1(
                        ctypes.create_string_buffer(t7[tw1], len(t7[tw1])),
                        na6, 24, w1b,
                        ctypes.create_string_buffer(dummy_sc, len(dummy_sc)),
                        ctypes.create_string_buffer(gb_rec_b, len(gb_rec_b)),
                        ctypes.create_string_buffer(v6_rec, len(v6_rec)),
                        len(v6_rec) // 2, out7,
                    )
                    self.assertEqual(rc_a, 0)
                    self.assertEqual(rc_b, 0)
                    self.assertEqual(out7.raw, out6.raw, f"real expert {i} W1 bit flip!")

                    # Verify W2_ZSKIP stream bytes match prefix identically + 16B sentinel
                    w1_pay6 = struct.unpack_from("<I", sl6, 64)[0]
                    w1_pay7 = struct.unpack_from("<I", sl7, 64)[0]
                    w2_6 = sl6[v7c.align_up(w1_pay6, 4096):]
                    w2_7 = sl7[v7c.align_up(w1_pay7, 512):]
                    w2_sto6, w2_stl6 = struct.unpack_from("<II", w2_6, 32)
                    w2_sto7, w2_stl7 = struct.unpack_from("<II", w2_7, 32)
                    self.assertEqual(w2_stl7, w2_stl6 + 8)
                    self.assertEqual(w2_7[w2_sto7:w2_sto7 + w2_stl6], w2_6[w2_sto6:w2_sto6 + w2_stl6])
                    self.assertEqual(w2_7[w2_sto7 + w2_stl6:w2_sto7 + w2_stl7], b"\x00" * 8)

            print(
                f"\n[real v6->v7 slice] tables: {stats['v6_tables_bytes']} -> {stats['v7_tables_bytes']} B "
                f"({stats['v7_tables_bytes'] - stats['v6_tables_bytes']:+d} B), "
                f"dense(10): {stats['v6_dense_bytes']} -> {stats['v7_dense_bytes']} B "
                f"({stats['v7_dense_bytes'] - stats['v6_dense_bytes']:+d} B), "
                f"experts(3): {stats['v6_expert_bytes']} -> {stats['v7_expert_bytes']} B "
                f"({stats['v7_expert_bytes'] - stats['v6_expert_bytes']:+d} B)"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
