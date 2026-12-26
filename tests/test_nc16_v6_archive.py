#!/usr/bin/env python3
"""v6 archive loader checks against the REAL 47.46 GiB v6.nc16 file on disk.

verifies engine/archive.py parses the real v6 model bit-exactly at the
structure level: global header, v6 extension block + sidecar validation,
NCV6 codec table records, dense TOC (SHK2_4W / DWZ-48 / RAW / external
penumbra lm_head), expert TOC with flags=0xcb split extents, w1 slab header
and W2V6 w2 extent header of real experts, and embedding geometry.

run: /home/q/Development/Scratch/loom-0.3/venv/bin/python3 tests/test_nc16_v6_archive.py
"""
import sys
import ctypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.archive import (
    Nc16Archive,
    Nc16ExpertSlabHdr,
    Nc16V6W2Hdr,
    NC16_VERSION_V6,
    NC16_CODEC_RAW,
    NC16_CODEC_BF16_SHK2_4W,
    NC16_CODEC_BF16_DWZ48,
    NC16_CODEC_PENUMBRA_LMHEAD,
    NC16_SLAB_FLAG_V6_HUF_PAIR_W1,
    NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z,
    NC16_SLAB_FLAG_V6_SPLIT_W1W2,
    NC16_SLAB_FLAG_V6_SCALES_TANS,
    NC16_SLAB_FLAG_V6_W2_PAGED4K,
    NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL,
    NC16_V6_TABLE_MAGIC,
    NC16_V6_W2_MAGIC,
    NC16_V6_TBL_CODEC_SHK2,
    NC16_V6_TBL_CODEC_HUF_PAIR,
    NC16_V6_TBL_CODEC_E8M0_SC8,
    NC16_V6_TBL_CODEC_BFK2_V5,
    NC16_TD_FLAG_V6_LMHEAD_EXTERNAL,
    align_up,
    NC16_PAGE_ALIGN,
)

MODEL = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16")

_failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}", flush=True)
    if not cond:
        _failures.append(name)


def main():
    if not MODEL.is_file():
        print(f"SKIP: {MODEL} not present")
        return 1

    arc = Nc16Archive(MODEL)
    try:
        # --- global header ---
        check("version == 6", arc.version == NC16_VERSION_V6, f"got {arc.version}")
        check("is_v6", arc.is_v6)
        check("not is_v5", not arc.is_v5)
        check("table_log == 11", int(arc.hdr.table_log) == 11, f"got {int(arc.hdr.table_log)}")
        check("n_layers == 72", int(arc.hdr.n_layers) == 72)
        check("n_moe_layers == 28", int(arc.hdr.n_moe_layers) == 28)
        check("n_experts == 512", int(arc.hdr.n_experts) == 512)
        check("expert_toc_count == 14336", int(arc.hdr.expert_toc_count) == 14336,
              f"got {int(arc.hdr.expert_toc_count)}")
        check("dense_toc_count == 1055", int(arc.hdr.dense_toc_count) == 1055,
              f"got {int(arc.hdr.dense_toc_count)}")
        check("lmhead external flag", arc.v6_lmhead_external)

        # --- v6 extension block + sidecar ---
        check("v6_ext parsed", arc.v6_ext is not None)
        if arc.v6_ext is not None:
            check("v6_ext flags mirror hdr",
                  int(arc.v6_ext.v6_flags) == int(arc.hdr.flags),
                  f"ext=0x{int(arc.v6_ext.v6_flags):08x} hdr=0x{int(arc.hdr.flags):08x}")
            check("order_table_count == 14336",
                  int(arc.v6_ext.order_table_count) == 14336,
                  f"got {int(arc.v6_ext.order_table_count)}")
        side = arc.v6_lmhead_sidecar_path()
        check("sidecar path resolved", side is not None, f"got {side}")
        if side is not None:
            check("sidecar file exists", side.is_file(), str(side))
            if side.is_file():
                # sidecar must be big enough to serve output.weight [262144,3072] BF16
                # raw_bytes=1610612736 (1.5 GiB); penumbra sidecar is compressed (~1.06 GiB)
                check("sidecar size sane", side.stat().st_size > 100 * 1024 * 1024,
                      f"{side.stat().st_size} B")

        # --- NCV6 codec tables ---
        check("146 tables parsed", len(arc.luts) == 146, f"got {len(arc.luts)}")
        codec_counts = {}
        for tid, c in arc.table_codec.items():
            codec_counts[c] = codec_counts.get(c, 0) + 1
        check("table codecs present",
              NC16_V6_TBL_CODEC_SHK2 in codec_counts
              and NC16_V6_TBL_CODEC_HUF_PAIR in codec_counts
              and NC16_V6_TBL_CODEC_E8M0_SC8 in codec_counts
              and NC16_V6_TBL_CODEC_BFK2_V5 in codec_counts,
              f"counts={codec_counts}")
        # LUT sizes per codec
        for tid, c in arc.table_codec.items():
            lb = arc.table_lut_bytes[tid]
            if c == NC16_V6_TBL_CODEC_SHK2:
                check(f"SHK2 table {tid} lut 8192 B", lb == 8192, f"got {lb}")
            elif c == NC16_V6_TBL_CODEC_HUF_PAIR:
                check(f"HUF_PAIR table {tid} lut 4096 B", lb == 4096, f"got {lb}")
            if tid > 6:
                break
        # every table's stored lut length matches its declared size
        bad_lut = [tid for tid in arc.luts
                   if len(arc.luts[tid]) != arc.table_lut_bytes.get(tid, -1)]
        check("all lut lengths match declared sizes", not bad_lut, f"bad={bad_lut[:5]}")

        # --- dense TOC census ---
        census = {}
        for name, td in arc.dense_toc.items():
            census[int(td.codec)] = census.get(int(td.codec), 0) + 1
        check("dense codec census 626/396/32/1",
              census.get(NC16_CODEC_RAW) == 626
              and census.get(NC16_CODEC_BF16_SHK2_4W) == 396
              and census.get(NC16_CODEC_BF16_DWZ48) == 32
              and census.get(NC16_CODEC_PENUMBRA_LMHEAD) == 1,
              f"got {census}")

        # output.weight external descriptor
        ow = arc.dense_toc.get("output.weight")
        check("output.weight present", ow is not None)
        if ow is not None:
            check("output.weight codec PENUMBRA", int(ow.codec) == NC16_CODEC_PENUMBRA_LMHEAD)
            check("output.weight external flag",
                  int(ow.flags) & NC16_TD_FLAG_V6_LMHEAD_EXTERNAL)
            check("output.weight streams zero (external)",
                  int(ow.stream0_bytes) == 0 and int(ow.stream1_bytes) == 0
                  and int(ow.stream2_bytes) == 0)
            check("output.weight raw_bytes 1.5 GiB",
                  int(ow.raw_bytes) == 262144 * 3072 * 2,
                  f"got {int(ow.raw_bytes)}")

        # SHK2_4W tensor structure (stream0/1/2 layout)
        shk2_names = [n for n, td in arc.dense_toc.items()
                      if int(td.codec) == NC16_CODEC_BF16_SHK2_4W]
        check("396 SHK2 tensors", len(shk2_names) == 396, f"got {len(shk2_names)}")
        if shk2_names:
            td = arc.dense_toc[shk2_names[0]]
            check("SHK2 tensor has 3 streams",
                  int(td.stream0_bytes) > 0 and int(td.stream1_bytes) > 0
                  and int(td.stream2_bytes) > 0,
                  f"s0={int(td.stream0_bytes)} s1={int(td.stream1_bytes)} s2={int(td.stream2_bytes)}")
            check("SHK2 tensor sorted flag", int(td.flags) & 4)
            check("SHK2 table is SHK2 codec",
                  arc.table_codec.get(int(td.table_id)) == NC16_V6_TBL_CODEC_SHK2,
                  f"tid={int(td.table_id)} codec={arc.table_codec.get(int(td.table_id))}")

        # DWZ-48 tensor structure
        dwz_names = [n for n, td in arc.dense_toc.items()
                     if int(td.codec) == NC16_CODEC_BF16_DWZ48]
        check("32 DWZ-48 tensors", len(dwz_names) == 32, f"got {len(dwz_names)}")
        if dwz_names:
            td = arc.dense_toc[dwz_names[0]]
            n, k = int(td.shape[0]), int(td.shape[1])
            check("DWZ-48 shape [3072,12288]", (n, k) == (3072, 12288), f"got {(n, k)}")
            # stream0 = col_off[K]u32 | col_ml[K]u16 | base_col[K]u8, each 64B-padded
            s0 = int(td.stream0_bytes)
            expect_s0 = (align_up(k * 4, 64) + align_up(k * 2, 64) + align_up(k * 1, 64))
            check("DWZ-48 stream0 size matches col_off|col_ml|base_col",
                  s0 == expect_s0, f"got {s0} expect {expect_s0}")
            check("DWZ-48 flags SHIFT_COL", (int(td.flags) & 3) == 2, f"flags={int(td.flags)}")
            check("DWZ-48 table is BFK2_V5 codec",
                  arc.table_codec.get(int(td.table_id)) == NC16_V6_TBL_CODEC_BFK2_V5,
                  f"tid={int(td.table_id)} codec={arc.table_codec.get(int(td.table_id))}")

        # --- expert TOC: flags=0xcb split extents ---
        check("14336 expert descs", len(arc.expert_toc) == 14336, f"got {len(arc.expert_toc)}")
        flags_set = set(int(ed.flags) for ed in arc.expert_toc[:64])
        check("expert flags uniform 0xcb in first 64",
              flags_set == {0x00CB}, f"got {[hex(f) for f in flags_set]}")
        ed0 = arc.expert_toc[0]
        fl = int(ed0.flags)
        check("slab flag HUF_PAIR_W1", bool(fl & NC16_SLAB_FLAG_V6_HUF_PAIR_W1))
        check("slab flag HUF_PAIR_W2Z", bool(fl & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z))
        check("slab flag SPLIT_W1W2", bool(fl & NC16_SLAB_FLAG_V6_SPLIT_W1W2))
        check("slab flag SCALES_TANS", bool(fl & NC16_SLAB_FLAG_V6_SCALES_TANS))
        check("slab flag W2_PAGED4K", bool(fl & NC16_SLAB_FLAG_V6_W2_PAGED4K))
        check("expert_map complete", len(arc.expert_map) == 14336,
              f"got {len(arc.expert_map)}")

        # --- real expert slab headers: w1 extent + W2V6 w2 extent ---
        n_checked = 0
        for item_id in (0, 1, 100, 5000, 14335):
            ed = arc.expert_toc[item_id]
            off = int(ed.file_offset)
            # w1 extent starts with the 640 B slab header
            sh_raw = arc.uring.read_bytes(off, 640)
            sh = Nc16ExpertSlabHdr.from_buffer_copy(sh_raw)
            check(f"expert {item_id} slab magic", int(sh.magic) == 0x3253434E,
                  f"got 0x{int(sh.magic):08x}")
            check(f"expert {item_id} slab flags 0xcb", int(sh.flags) == 0x00CB,
                  f"got 0x{int(sh.flags):04x}")
            check(f"expert {item_id} n_alive matches toc",
                  int(sh.n_alive) == int(ed.n_alive),
                  f"sh={int(sh.n_alive)} ed={int(ed.n_alive)}")
            check(f"expert {item_id} w1 stream within payload",
                  int(sh.w1_stream_off) + int(sh.w1_stream_len) <= int(sh.payload_bytes),
                  f"off={int(sh.w1_stream_off)} len={int(sh.w1_stream_len)} payload={int(sh.payload_bytes)}")
            # w2 extent follows the 4 KiB-aligned w1 payload
            w1_ext_bytes = align_up(int(sh.payload_bytes), NC16_PAGE_ALIGN)
            w2_off = off + w1_ext_bytes
            check(f"expert {item_id} w2 extent within slab span",
                  w2_off < off + int(ed.slab_bytes),
                  f"w2_off={w2_off} slab_end={off + int(ed.slab_bytes)}")
            w2h_raw = arc.uring.read_bytes(w2_off, 64)
            w2h = Nc16V6W2Hdr.from_buffer_copy(w2h_raw)
            check(f"expert {item_id} W2V6 magic", int(w2h.magic) == NC16_V6_W2_MAGIC,
                  f"got 0x{int(w2h.magic):08x}")
            check(f"expert {item_id} w2 stream 4KiB-aligned",
                  int(w2h.stream_off) % NC16_PAGE_ALIGN == 0,
                  f"stream_off={int(w2h.stream_off)}")
            check(f"expert {item_id} w2 stream within extent",
                  int(w2h.stream_off) + int(w2h.stream_len) <= int(ed.slab_bytes) - w1_ext_bytes,
                  f"stream_off={int(w2h.stream_off)} len={int(w2h.stream_len)}")
            check(f"expert {item_id} w2 scales_codec tANS",
                  int(w2h.scales_codec) == 1, f"got {int(w2h.scales_codec)}")
            check(f"expert {item_id} col_dir_len 4352",
                  int(w2h.col_dir_len) == 4352, f"got {int(w2h.col_dir_len)}")
            n_checked += 1
        check("5 real experts verified end-to-end", n_checked == 5)

        # --- embedding geometry (zero-RAM row read path) ---
        check("embed rows 262144", int(arc.hdr.embed_rows) == 262144)
        check("embed cols 3072", int(arc.hdr.embed_cols) == 3072)
        check("embed stride 6144", int(arc.hdr.embed_row_stride) == 6144)
        row = arc.read_embedding_row_f32(1)
        check("embed row read f32[3072]", row.shape == (3072,), f"got {row.shape}")
        check("embed row finite", bool((row == row).all()))

        # --- dense pool estimate fits cap ---
        est = arc.estimate_dense_pool_bytes(exclude_tensors={"output.weight"})
        check("dense pool estimate <= 6 GiB", est <= 6 * 1024**3,
              f"{est / 1024**3:.3f} GiB")

        s = arc.summary()
        print("summary:", {k: s[k] for k in ("version", "w2_format", "tans_tables",
                                              "dense_tensors", "expert_slabs")}, flush=True)
    finally:
        arc.close()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} checks: {_failures}")
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
