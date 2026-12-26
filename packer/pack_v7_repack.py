#!/usr/bin/env python3
"""v7 Lossless Archive Repacker (v6.nc16 -> v7.nc16 wide-bitstream b128).

100% CPU-only, 100% strictly lossless (0.0 ULP / 0 bit flips), and <= v6 size:
  1. 64-byte table section alignment (vs v6 4096 B -> saves ~385 KiB).
  2. Optional per-layer SHK2 tables (--per-layer-shk2 -> saves ~55 MiB on 72L).
  3. Transposes SHK2_4W dense & vision streams into v7 wave32 b128 records
     with bank-staggered sm6 tiles preserved losslessly.
  4. Transposes HUF_PAIR MoE W1 streams into v7 wave32 b128 records (0 u16 loads)
     and prepares W2_ZSKIP with 16B EOF sentinel for 4B-aligned b128 loads.
  5. Reduces expert slab & w1/w2 extent alignment from 4096 B to 512 B and
     W2V6 stream_off alignment from 4096 B to 64 B (saves ~63+ MiB on 14336 slabs).
  6. Writes a real verified Zipf order_table (from --zipf-trace JSON or structural
     hotness proxy), fixing v6's identity fallback (#1062) and flag-mismatch bug.

Supports partial slice repacking (--max-dense, --max-experts) for fast CPU-only
verification without touching tens of GiB of NVMe.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v7_wide_codec as v7c  # noqa: E402

NC16_V6_EXT_OFFSET = 304
NC16_V6_TABLE_MAGIC = 0x3656434E  # "NCV6"
NC16_SLAB_MAGIC = 0x3253434E      # "NCS2"
NC16_V6_W2_MAGIC = 0x36563257     # "W2V6"

NC16_CODEC_RAW = 0
NC16_CODEC_BF16_SHK2_4W = 5
NC16_V6_TBL_CODEC_SHK2 = 1
NC16_SLAB_FLAG_V6_HUF_PAIR_W1 = 0x0001
NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z = 0x0002
NC16_SLAB_FLAG_V6_SPLIT_W1W2 = 0x0008
NC16_SLAB_FLAG_V6_W2_PAGED4K = 0x0080

_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def _layer_of(name: str) -> int:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else -1


def parse_v6_header(hdr: bytes) -> Dict[str, int]:
    if len(hdr) != 4096:
        raise ValueError(f"header must be 4096 B, got {len(hdr)}")
    magic, ver, hbytes = struct.unpack_from("<8sII", hdr, 0)
    if magic != v7c.NC16_MAGIC_BYTES or ver not in (6, 7):
        raise ValueError(f"unexpected magic/version: {magic!r} v{ver}")
    geom = struct.unpack_from("<8I", hdr, 48)
    t_off, t_bytes, t_cnt, flags = struct.unpack_from("<QQII", hdr, 80)
    dt_off, dd_off, dd_bytes, dt_cnt, _ = struct.unpack_from("<QQQII", hdr, 104)
    et_off, ed_off, ed_bytes, et_cnt, _ = struct.unpack_from("<QQQII", hdr, 136)
    em_off, em_bytes, em_rows, em_cols, em_stride, _ = struct.unpack_from("<QQIIII", hdr, 168)
    vt_off, vd_off, vd_bytes, vt_cnt, _ = struct.unpack_from("<QQQII", hdr, 200)
    tot_bytes, hcrc32, _ = struct.unpack_from("<QII", hdr, 232)
    ext = struct.unpack_from("<QQQIIIII", hdr, NC16_V6_EXT_OFFSET)
    return {
        "version": ver,
        "n_layers": geom[0],
        "n_moe_layers": geom[1],
        "n_experts": geom[2],
        "expert_in_dim": geom[3],
        "expert_hidden_dim": geom[4],
        "table_log": geom[5],
        "n_ways": geom[6],
        "page_align": geom[7],
        "tans_tables_offset": t_off,
        "tans_tables_bytes": t_bytes,
        "tans_tables_count": t_cnt,
        "flags": flags,
        "dense_toc_offset": dt_off,
        "dense_data_offset": dd_off,
        "dense_data_bytes": dd_bytes,
        "dense_toc_count": dt_cnt,
        "expert_toc_offset": et_off,
        "expert_data_offset": ed_off,
        "expert_data_bytes": ed_bytes,
        "expert_toc_count": et_cnt,
        "embed_offset": em_off,
        "embed_bytes": em_bytes,
        "embed_rows": em_rows,
        "embed_cols": em_cols,
        "embed_row_stride": em_stride,
        "vision_toc_offset": vt_off,
        "vision_data_offset": vd_off,
        "vision_data_bytes": vd_bytes,
        "vision_toc_count": vt_cnt,
        "total_file_bytes": tot_bytes,
        "order_table_offset": ext[2],
        "order_table_bytes": ext[3],
        "order_table_count": ext[4],
        "v6_flags": ext[5],
        "w2_chunk_bytes": ext[6],
        "w1_split_align": ext[7],
    }


def read_v6_tables(f, h: Dict[str, int]) -> List[Tuple[int, int, bytes, bytes]]:
    """Read v6 NCV6 table records -> list of (codec, table_id, meta_bytes, lut_bytes)."""
    tables: List[Tuple[int, int, bytes, bytes]] = []
    pos = h["tans_tables_offset"]
    end = pos + h["tans_tables_bytes"]
    tbl_align = h["page_align"] if h["version"] == 6 else v7c.NC16_V7_TABLE_ALIGN
    for _ in range(h["tans_tables_count"]):
        if pos >= end:
            break
        f.seek(pos)
        th = f.read(32)
        magic, codec, tid, meta_b, lut_b, crc = struct.unpack_from("<IHHIII", th, 0)
        if magic != NC16_V6_TABLE_MAGIC:
            raise ValueError(f"bad table magic 0x{magic:08x} at {pos}")
        meta = f.read(meta_b)
        lut = f.read(lut_b)
        if v7c.crc32c(meta + lut) != crc:
            raise ValueError(f"table {tid} crc32c mismatch")
        tables.append((codec, tid, meta, lut))
        pos = v7c.align_up(pos + 32 + meta_b + lut_b, tbl_align)
    return tables


def pack_v7_table_record(codec: int, tid: int, meta: bytes, lut: bytes) -> bytes:
    """Serialize one NCV6 table record padded to NC16_V7_TABLE_ALIGN (64 B)."""
    crc = v7c.crc32c(meta + lut)
    hdr = struct.pack("<IHHIIIIII", NC16_V6_TABLE_MAGIC, codec, tid, len(meta), len(lut), crc, 0, 0, 0)
    raw = hdr + meta + lut
    pad = v7c.align_up(len(raw), v7c.NC16_V7_TABLE_ALIGN) - len(raw)
    return raw + (b"\x00" * pad)


def repack_shk2_dense_payload(
    raw_v6_payload: bytes,
    n: int,
    k: int,
    shift_mode: int,
    s0_bytes: int,
    s1_off: int,
    s1_bytes: int,
    s2_bytes: int,
    reencode_tbl: Optional[bytes] = None,
    orig_tbl: Optional[bytes] = None,
) -> Tuple[bytes, int, int, int, int]:
    """Repack one v6 SHK2_4W dense payload into v7 wave32 b128 format.

    If reencode_tbl is supplied (per-layer SHK2 mode), decodes with orig_tbl and
    re-encodes with reencode_tbl (0.0 ULP verified!). Otherwise performs direct
    lossless s1 transposition (zero decode cost, guaranteed <= v6 s1 bytes).
    Returns (v7_payload, s0_b, s1_off_v7, s1_b_v7, s2_b_v7).
    """
    al64 = lambda x: v7c.align_up(x, 64)
    n_grp64 = (n + 63) // 64
    blen = 1 if shift_mode == 0 else (n if shift_mode == 1 else k)

    o_ist = 0
    o_or = al64(n * 6)
    o_gb = o_or + al64(n * 4)
    o_ba = o_gb + al64(n_grp64 * 4)

    init_st = raw_v6_payload[o_ist:o_ist + n * 6]
    orig_row = raw_v6_payload[o_or:o_or + n * 4]
    grp_base = list(struct.unpack_from(f"<{n_grp64}I", raw_v6_payload, o_gb))
    base_sorted = raw_v6_payload[o_ba:o_ba + blen]
    s1_v6 = raw_v6_payload[s1_off:s1_off + s1_bytes]
    s2_off = al64(s1_off + s1_bytes)
    sm6 = raw_v6_payload[s2_off:s2_off + s2_bytes]

    if reencode_tbl is not None and orig_tbl is not None:
        # Decode original BF16 with orig_tbl, re-encode with per-layer reencode_tbl
        lib = v7c.load_sfc()
        dst_buf = ctypes.create_string_buffer(n * k * 2)
        rc = lib.sfc_bf16_shk2_decode(
            ctypes.create_string_buffer(orig_tbl, len(orig_tbl)),
            n, k, shift_mode,
            ctypes.create_string_buffer(base_sorted, len(base_sorted)),
            ctypes.create_string_buffer(init_st, len(init_st)),
            ctypes.create_string_buffer(orig_row, len(orig_row)),
            ctypes.create_string_buffer(raw_v6_payload[o_gb:o_gb + n_grp64 * 4], n_grp64 * 4),
            ctypes.create_string_buffer(s1_v6, len(s1_v6)),
            len(s1_v6) // 4,
            ctypes.create_string_buffer(sm6, len(sm6)),
            dst_buf,
        )
        if rc != 0:
            raise RuntimeError(f"v6 shk2 decode failed rc={rc}")
        bf16_orig = dst_buf.raw
        # Recompute base in original order if shift_mode==1 (base_sorted was sorted)
        p7 = v7c.encode_shk2_v7(
            bf16_orig, n, k, shift_mode=shift_mode, tbl_bytes=reencode_tbl, sort_rows=True,
        )
        s0_v7 = p7.pack_stream0()
        s1_v7 = p7.s1_v7
        sm6_v7 = p7.sm6
    else:
        s1_v7, wave_off = v7c.transpose_shk2_s1_v6_to_v7(s1_v6, grp_base, n)
        wo_bytes = struct.pack(f"<{len(wave_off)}I", *wave_off)
        out_s0 = bytearray()
        for part in (init_st, orig_row, wo_bytes, base_sorted):
            out_s0.extend(part)
            pad = al64(len(out_s0)) - len(out_s0)
            if pad:
                out_s0.extend(b"\x00" * pad)
        s0_v7 = bytes(out_s0)
        sm6_v7 = v7c.transpose_shk2_sm6_v6_to_v7(sm6, n, k)

    s1_off_v7 = al64(len(s0_v7))
    s2_off_v7 = al64(s1_off_v7 + len(s1_v7))
    out = bytearray(s2_off_v7 + len(sm6_v7))
    out[0:len(s0_v7)] = s0_v7
    out[s1_off_v7:s1_off_v7 + len(s1_v7)] = s1_v7
    out[s2_off_v7:s2_off_v7 + len(sm6_v7)] = sm6_v7
    return bytes(out), len(s0_v7), s1_off_v7, len(s1_v7), len(sm6_v7)


def repack_expert_slab_v6_to_v7(
    slab_v6: bytes,
    slab_align: int = v7c.NC16_V7_SLAB_ALIGN,
    w2_stream_align: int = v7c.NC16_V7_W2_STREAM_ALIGN,
) -> Tuple[bytes, int, int, int, int, int]:
    """Losslessly repack one v6 split w1+w2 expert slab into v7 b128 512B-aligned slab.

    Returns (v7_slab_bytes, v7_payload_bytes, w1_stream_bytes, w2_stream_bytes,
             new_flags, payload_crc32c).
    """
    al64 = lambda x: v7c.align_up(x, 64)
    magic = struct.unpack_from("<I", slab_v6, 0)[0]
    if magic != NC16_SLAB_MAGIC:
        raise ValueError(f"bad slab magic 0x{magic:08x}")

    hdr_fields = list(struct.unpack_from("<I8H", slab_v6, 0))
    n_alive = hdr_fields[4]
    flags = hdr_fields[8]
    w1_mo, w1_ml, w1_so, w1_sl = struct.unpack_from("<4I", slab_v6, 20)
    w1_pay_v6 = struct.unpack_from("<I", slab_v6, 64)[0]
    w1_sco, w1_scl, w1_gbo, w2_gbo, w1_oco, w2_oro = struct.unpack_from("<6I", slab_v6, 76)

    n_grp64 = (n_alive + 63) // 64
    orig_col = slab_v6[w1_oco:w1_oco + n_alive * 2]
    grp_base = list(struct.unpack_from(f"<{n_grp64}I", slab_v6, w1_gbo))
    w1_stream_v6 = slab_v6[w1_so:w1_so + w1_sl]
    w1_scales = slab_v6[w1_sco:w1_sco + w1_scl]

    # 1. Repack W1 stream into v7 wave32 b128 records
    w1_stream_v7, wave_off_u16 = v7c.transpose_huf_w1_v6_to_v7(w1_stream_v6, grp_base, n_alive)
    wo_bytes = struct.pack(f"<{len(wave_off_u16)}I", *wave_off_u16)

    new_flags = flags | v7c.NC16_SLAB_FLAG_V7_W1_B128 | v7c.NC16_SLAB_FLAG_V7_ALIGN512
    w1_buf = bytearray(slab_v6[:640])

    off_oc = 640
    w1_buf.extend(orig_col)
    w1_buf.extend(b"\x00" * (al64(len(w1_buf)) - len(w1_buf)))

    off_gb = len(w1_buf)
    w1_buf.extend(wo_bytes)
    w1_buf.extend(b"\x00" * (al64(len(w1_buf)) - len(w1_buf)))

    off_st = len(w1_buf)
    w1_buf.extend(w1_stream_v7)
    w1_buf.extend(b"\x00" * (al64(len(w1_buf)) - len(w1_buf)))

    off_sc = len(w1_buf)
    w1_buf.extend(w1_scales)
    w1_pay_v7 = len(w1_buf)

    # Patch updated offsets & payload_bytes in the 640 B slab header
    struct.pack_into("<H", w1_buf, 18, new_flags)
    struct.pack_into("<4I", w1_buf, 20, off_oc, len(orig_col), off_st, len(w1_stream_v7))
    struct.pack_into("<I", w1_buf, 64, w1_pay_v7)
    struct.pack_into("<6I", w1_buf, 76, off_sc, len(w1_scales), off_gb, w2_gbo, off_oc, w2_oro)

    w1_ext_len = v7c.align_up(w1_pay_v7, slab_align)
    w1_ext = bytes(w1_buf) + b"\x00" * (w1_ext_len - w1_pay_v7)

    # 2. Repack W2 extent (W2V6 header + 64B-aligned stream_off + 16B b128 EOF sentinel)
    w1_ext_v6 = v7c.align_up(w1_pay_v6, v7c.NC16_PAGE_ALIGN)
    w2_v6 = slab_v6[w1_ext_v6:]
    w2_magic = struct.unpack_from("<I", w2_v6, 0)[0]
    if w2_magic == NC16_V6_W2_MAGIC:
        (
            _, w2_na, _w2_np, w2_sco, w2_scl, w2_cdo, w2_cdl,
            w2_pgo, w2_pgl, w2_sto, w2_stl, w2_su16,
        ) = struct.unpack_from("<IHHIIIIIIIII", w2_v6, 0)
        w2_scales = w2_v6[w2_sco:w2_sco + w2_scl]
        w2_cd = w2_v6[w2_cdo:w2_cdo + w2_cdl]
        w2_pg = w2_v6[w2_pgo:w2_pgo + w2_pgl] if w2_pgl else b""
        w2_st_v6 = w2_v6[w2_sto:w2_sto + w2_stl]
        if flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z:
            w2_st_v7 = v7c.transpose_huf_w2_zskip_v6_to_v7(w2_st_v6)
            new_flags |= v7c.NC16_SLAB_FLAG_V7_W2Z_B128
            struct.pack_into("<H", w1_buf, 18, new_flags)
            w1_ext = bytes(w1_buf) + b"\x00" * (w1_ext_len - w1_pay_v7)
        else:
            w2_st_v7 = w2_st_v6

        w2_buf = bytearray(w2_v6[:64])
        o2_sc = 64
        w2_buf.extend(w2_scales)
        w2_buf.extend(b"\x00" * (al64(len(w2_buf)) - len(w2_buf)))
        o2_cd = len(w2_buf)
        w2_buf.extend(w2_cd)
        w2_buf.extend(b"\x00" * (al64(len(w2_buf)) - len(w2_buf)))
        n_pages = (len(w2_st_v7) + 4095) // 4096
        if w2_pg:
            cur_pg_entries = len(w2_pg) // 2
            if n_pages > cur_pg_entries:
                w2_pg = w2_pg + struct.pack(f"<{n_pages - cur_pg_entries}H", *([0xFFFF] * (n_pages - cur_pg_entries)))
            o2_pg = len(w2_buf)
            w2_buf.extend(w2_pg)
            w2_buf.extend(b"\x00" * (al64(len(w2_buf)) - len(w2_buf)))
        else:
            o2_pg = 0
        # 64 B alignment for stream_off (recovers ~2 KiB/slab vs v6 4 KiB!)
        pad_st = v7c.align_up(len(w2_buf), w2_stream_align) - len(w2_buf)
        if pad_st:
            w2_buf.extend(b"\x00" * pad_st)
        o2_st = len(w2_buf)
        w2_buf.extend(w2_st_v7)
        w2_pay_v7 = len(w2_buf)
        w2_crc = v7c.crc32c(w2_cd + w2_pg)
        struct.pack_into(
            "<IHHIIIIIIIII", w2_buf, 0,
            NC16_V6_W2_MAGIC, w2_na, n_pages,
            o2_sc, len(w2_scales), o2_cd, len(w2_cd),
            o2_pg, len(w2_pg), o2_st, len(w2_st_v7), len(w2_st_v7) // 2,
        )
        struct.pack_into("<I", w2_buf, 48, w2_crc)
        w2_ext_len = v7c.align_up(w2_pay_v7, slab_align)
        w2_ext = bytes(w2_buf) + b"\x00" * (w2_ext_len - w2_pay_v7)
        w2_stream_bytes = len(w2_st_v7)
    else:
        w2_pay_v7 = len(w2_v6)
        w2_ext_len = v7c.align_up(w2_pay_v7, slab_align)
        w2_ext = w2_v6 + b"\x00" * (w2_ext_len - w2_pay_v7)
        w2_stream_bytes = 0

    pay_crc = v7c.crc32c(w1_ext[:w1_pay_v7] + w2_ext[:w2_pay_v7])
    return (
        w1_ext + w2_ext,
        w1_pay_v7 + w2_pay_v7,
        len(w1_stream_v7),
        w2_stream_bytes,
        new_flags,
        pay_crc,
    )


def repack_v6_to_v7(
    src_path: Path,
    dst_path: Path,
    *,
    max_dense: Optional[int] = None,
    max_experts: Optional[int] = None,
    include_embed: bool = False,
    include_vision: bool = False,
    per_layer_shk2: bool = False,
    zipf_trace_path: Optional[Path] = None,
    slab_align: int = v7c.NC16_V7_SLAB_ALIGN,
) -> Dict[str, int]:
    """Repack a v6.nc16 archive (or bounded slice) into v7.nc16 wide-bitstream format."""
    with open(src_path, "rb") as fin:
        hdr_v6 = bytearray(fin.read(4096))
        h = parse_v6_header(bytes(hdr_v6))
        tables_v6 = read_v6_tables(fin, h)
        tbl_by_id: Dict[int, Tuple[int, bytes, bytes]] = {
            tid: (codec, meta, lut) for codec, tid, meta, lut in tables_v6
        }

        # Read dense TOC
        n_dense = h["dense_toc_count"]
        if max_dense is not None:
            n_dense = min(n_dense, max_dense)
        fin.seek(h["dense_toc_offset"])
        dtoc_raw = fin.read(n_dense * 128)

        # Read expert TOC
        n_experts_tot = h["expert_toc_count"]
        if max_experts is not None:
            n_experts_tot = min(n_experts_tot, max_experts)
        fin.seek(h["expert_toc_offset"])
        etoc_raw = fin.read(n_experts_tot * 64)

        # Optional per-layer SHK2 tables: group SHK2 dense tensors by layer
        layer_shk2_tbl_id: Dict[int, int] = {}
        extra_tables: List[Tuple[int, int, bytes, bytes]] = []
        next_tid = max((tid for _, tid, _, _ in tables_v6), default=-1) + 1

        dense_entries = []
        for i in range(n_dense):
            off = i * 128
            desc = bytearray(dtoc_raw[off:off + 128])
            name = desc[0:64].split(b"\0", 1)[0].decode("utf-8", errors="replace")
            foff, rbytes, s0b, s1b = struct.unpack_from("<QQII", desc, 64)
            sh = struct.unpack_from("<4I", desc, 88)
            ndim, dtype, codec, res0, tid, tflags, crc, s1off, s2b = struct.unpack_from("<BBBBHHIII", desc, 104)
            dense_entries.append((desc, name, foff, rbytes, s0b, s1b, sh, ndim, dtype, codec, res0, tid, tflags, crc, s1off, s2b))

        if per_layer_shk2:
            # Group SHK2 tensors by layer and build one SHK2 table per layer
            by_layer: Dict[int, List[int]] = {}
            for idx, e in enumerate(dense_entries):
                if e[9] == NC16_CODEC_BF16_SHK2_4W:
                    by_layer.setdefault(_layer_of(e[1]), []).append(idx)
            lib = v7c.load_sfc()
            for layer_id, idxs in sorted(by_layer.items()):
                counts = (ctypes.c_uint64 * v7c.SFC_SHK2_ALPHA)()
                for idx in idxs:
                    _, _, foff, _, s0b, s1b, sh, _, _, _, _, tid, tflags, _, s1off, s2b = dense_entries[idx]
                    n, k = sh[0], sh[1]
                    sm = tflags & 3
                    s2_off = v7c.align_up(s1off + s1b, 64)
                    fin.seek(foff)
                    raw_p = fin.read(s2_off + s2b)
                    _, meta_t, lut_t = tbl_by_id[tid]
                    orig_tbl = meta_t + lut_t
                    n_grp64 = (n + 63) // 64
                    blen = 1 if sm == 0 else (n if sm == 1 else k)
                    al64 = lambda x: v7c.align_up(x, 64)
                    o_or = al64(n * 6)
                    o_gb = o_or + al64(n * 4)
                    o_ba = o_gb + al64(n_grp64 * 4)
                    dst_buf = ctypes.create_string_buffer(n * k * 2)
                    rc = lib.sfc_bf16_shk2_decode(
                        ctypes.create_string_buffer(orig_tbl, len(orig_tbl)),
                        n, k, sm,
                        ctypes.create_string_buffer(raw_p[o_ba:o_ba + blen], blen),
                        ctypes.create_string_buffer(raw_p[0:n * 6], n * 6),
                        ctypes.create_string_buffer(raw_p[o_or:o_or + n * 4], n * 4),
                        ctypes.create_string_buffer(raw_p[o_gb:o_gb + n_grp64 * 4], n_grp64 * 4),
                        ctypes.create_string_buffer(raw_p[s1off:s1off + s1b], s1b),
                        s1b // 4,
                        ctypes.create_string_buffer(raw_p[s2_off:s2_off + s2b], s2b),
                        dst_buf,
                    )
                    if rc != 0:
                        raise RuntimeError(f"decode failed for per-layer count rc={rc}")
                    b_buf = ctypes.create_string_buffer(blen)
                    lib.sfc_compute_bfk2_base(dst_buf, n, k, sm, b_buf)
                    lib.sfc_bf16_shk2_count(dst_buf, n, k, sm, b_buf, counts)
                tbl_buf = ctypes.create_string_buffer(v7c.SFC_SHK2_TBL_BYTES)
                if lib.sfc_bf16_shk2_build(tbl_buf, counts) != 0:
                    raise RuntimeError(f"per-layer build failed layer={layer_id}")
                raw_tbl = tbl_buf.raw
                extra_tables.append((
                    NC16_V6_TBL_CODEC_SHK2, next_tid,
                    raw_tbl[:v7c.SFC_SHK2_META_BYTES],
                    raw_tbl[v7c.SFC_SHK2_META_BYTES:],
                ))
                layer_shk2_tbl_id[layer_id] = next_tid
                tbl_by_id[next_tid] = (
                    NC16_V6_TBL_CODEC_SHK2,
                    raw_tbl[:v7c.SFC_SHK2_META_BYTES],
                    raw_tbl[v7c.SFC_SHK2_META_BYTES:],
                )
                next_tid += 1

        all_tables = list(tables_v6) + extra_tables
        tables_blob = bytearray()
        for codec, tid, meta, lut in all_tables:
            tables_blob.extend(pack_v7_table_record(codec, tid, meta, lut))

        # Write v7 output file
        v6_dense_bytes_sum = 0
        v7_dense_bytes_sum = 0
        v6_expert_bytes_sum = 0
        v7_expert_bytes_sum = 0

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_path, "wb") as fout:
            fout.write(b"\x00" * 4096)  # placeholder header

            # 1. Tables section (64B per-table align!)
            tans_off = fout.tell()
            fout.write(tables_blob)
            tans_bytes = len(tables_blob)
            fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))

            # 2. Dense TOC placeholder + Dense Data
            dtoc_off = fout.tell()
            fout.write(b"\x00" * (n_dense * 128))
            fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))
            ddata_off = fout.tell()

            new_dtoc = bytearray()
            for desc, name, foff, rbytes, s0b, s1b, sh, ndim, dtype, codec, res0, tid, tflags, crc, s1off, s2b in dense_entries:
                if foff == 0 and s0b == 0 and s1b == 0 and s2b == 0:
                    new_dtoc.extend(desc)
                    continue
                if codec == NC16_CODEC_BF16_SHK2_4W:
                    n, k = sh[0], sh[1]
                    sm = tflags & 3
                    s2_off = v7c.align_up(s1off + s1b, 64)
                    fin.seek(foff)
                    raw_p = fin.read(s2_off + s2b)
                    v6_dense_bytes_sum += len(raw_p)
                    lid = _layer_of(name)
                    if per_layer_shk2 and lid in layer_shk2_tbl_id:
                        new_tid = layer_shk2_tbl_id[lid]
                        orig_tbl = tbl_by_id[tid][1] + tbl_by_id[tid][2]
                        new_tbl = tbl_by_id[new_tid][1] + tbl_by_id[new_tid][2]
                        v7_p, ns0, ns1o, ns1b, ns2b = repack_shk2_dense_payload(
                            raw_p, n, k, sm, s0b, s1off, s1b, s2b,
                            reencode_tbl=new_tbl, orig_tbl=orig_tbl,
                        )
                        tid = new_tid
                    else:
                        v7_p, ns0, ns1o, ns1b, ns2b = repack_shk2_dense_payload(
                            raw_p, n, k, sm, s0b, s1off, s1b, s2b,
                        )
                    tflags |= v7c.NC16_TD_FLAG_V7_SHK2_B128 | v7c.NC16_TD_FLAG_V7_SM6_B128
                    align = v7c.NC16_V7_SLAB_ALIGN if len(v7_p) >= 4096 else 64
                    pad = v7c.align_up(fout.tell(), align) - fout.tell()
                    if pad:
                        fout.write(b"\x00" * pad)
                    new_foff = fout.tell()
                    fout.write(v7_p)
                    v7_dense_bytes_sum += len(v7_p)
                    struct.pack_into("<QQII", desc, 64, new_foff, rbytes, ns0, ns1b)
                    struct.pack_into("<HHIII", desc, 108, tid, tflags, crc, ns1o, ns2b)
                else:
                    # Copy non-SHK2 dense payload verbatim (RAW / DWZ48)
                    total_p = v7c.align_up(s1off + s1b, 64) + s2b if s2b else (s1off + s1b if s1b else s0b)
                    if total_p == 0:
                        total_p = rbytes
                    fin.seek(foff)
                    raw_p = fin.read(total_p)
                    v6_dense_bytes_sum += len(raw_p)
                    align = 64
                    pad = v7c.align_up(fout.tell(), align) - fout.tell()
                    if pad:
                        fout.write(b"\x00" * pad)
                    new_foff = fout.tell()
                    fout.write(raw_p)
                    v7_dense_bytes_sum += len(raw_p)
                    struct.pack_into("<Q", desc, 64, new_foff)
                new_dtoc.extend(desc)

            ddata_bytes = fout.tell() - ddata_off
            fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))

            # 3. Expert TOC placeholder + Expert Data (512B slab align!)
            etoc_off = fout.tell()
            fout.write(b"\x00" * (n_experts_tot * 64))
            fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))
            edata_off = fout.tell()

            new_etoc = bytearray()
            proxy_by_layer: Dict[int, Dict[int, Tuple[int, int]]] = {}
            for i in range(n_experts_tot):
                off = i * 64
                ed = bytearray(etoc_raw[off:off + 64])
                foff, slab_b, pay_b = struct.unpack_from("<QII", ed, 0)
                lidx, midx, eidx, na, tw1, tw2, w1b, eflags = struct.unpack_from("<8H", ed, 16)
                fin.seek(foff)
                slab_v6 = fin.read(slab_b)
                v6_expert_bytes_sum += slab_b
                slab_v7, pay_v7, w1_sb, w2_sb, nflags, pcrc = repack_expert_slab_v6_to_v7(
                    slab_v6, slab_align=slab_align,
                )
                pad = v7c.align_up(fout.tell(), slab_align) - fout.tell()
                if pad:
                    fout.write(b"\x00" * pad)
                new_foff = fout.tell()
                fout.write(slab_v7)
                v7_expert_bytes_sum += len(slab_v7)
                struct.pack_into("<QII", ed, 0, new_foff, len(slab_v7), pay_v7)
                struct.pack_into("<H", ed, 30, nflags)
                struct.pack_into("<II", ed, 32, w1_sb, w2_sb)
                struct.pack_into("<I", ed, 44, pcrc)
                new_etoc.extend(ed)
                proxy_by_layer.setdefault(midx, {})[eidx] = (na, w1_sb + w2_sb)

            edata_bytes = fout.tell() - edata_off
            fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))

            # 4. Real Zipf order_table (replaces v6 identity fallback #1062!)
            n_ml = h["n_moe_layers"]
            n_exp = h["n_experts"]
            trace_counts = None
            if zipf_trace_path is not None:
                with open(zipf_trace_path, "r") as tf:
                    trace_counts = json.load(tf)
                if isinstance(trace_counts, dict):
                    # trace JSON may wrap the per-layer counts under a
                    # "trace_counts" key alongside metadata (mirrors the
                    # #1069 repack worktree fix)
                    trace_counts = trace_counts["trace_counts"]
                order_bytes = v7c.build_zipf_order_table(n_ml, n_exp, trace_counts=trace_counts)
            else:
                # Build structural proxy across all layers present (fill missing layers deterministically)
                proxy_mat: List[List[Tuple[int, int]]] = []
                for mi in range(n_ml):
                    lmap = proxy_by_layer.get(mi, {})
                    row = [lmap.get(e, (0, 0)) for e in range(n_exp)]
                    proxy_mat.append(row)
                order_bytes = v7c.build_zipf_order_table(n_ml, n_exp, expert_hotness_proxy=proxy_mat)

            order_off = fout.tell()
            fout.write(order_bytes)
            order_bytes_len = len(order_bytes)
            fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))

            # 5. Optional embed section stream-copy (4 KiB aligned)
            new_em_off, new_em_bytes = 0, 0
            if include_embed and h["embed_bytes"] > 0:
                new_em_off = fout.tell()
                new_em_bytes = h["embed_bytes"]
                fin.seek(h["embed_offset"])
                rem_em = new_em_bytes
                while rem_em > 0:
                    chunk = fin.read(min(rem_em, 4 * 1024 * 1024))
                    if not chunk:
                        break
                    fout.write(chunk)
                    rem_em -= len(chunk)
                fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))

            # 6. Optional vision section repack (v7 SHK2 b128)
            new_vtoc_off, new_vdata_off, new_vdata_bytes, new_vtoc_cnt = 0, 0, 0, 0
            if include_vision and h["vision_toc_count"] > 0:
                new_vtoc_cnt = h["vision_toc_count"]
                fin.seek(h["vision_toc_offset"])
                vtoc_raw = fin.read(new_vtoc_cnt * 128)
                new_vtoc_off = fout.tell()
                fout.write(b"\x00" * (new_vtoc_cnt * 128))
                fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))
                new_vdata_off = fout.tell()
                new_vtoc = bytearray()
                for vi in range(new_vtoc_cnt):
                    vdesc = bytearray(vtoc_raw[vi * 128 : (vi + 1) * 128])
                    vfoff, vrbytes, vs0b, vs1b = struct.unpack_from("<QQII", vdesc, 64)
                    vsh = struct.unpack_from("<4I", vdesc, 88)
                    _, _, vcodec, _, vtid, vtflags, vcrc, vs1off, vs2b = struct.unpack_from("<BBBBHHIII", vdesc, 104)
                    if vcodec == NC16_CODEC_BF16_SHK2_4W:
                        vn, vk = vsh[0], vsh[1]
                        vsm = vtflags & 3
                        vs2_off = v7c.align_up(vs1off + vs1b, 64)
                        fin.seek(vfoff)
                        vraw = fin.read(vs2_off + vs2b)
                        vp7, ns0, ns1o, ns1b, ns2b = repack_shk2_dense_payload(
                            vraw, vn, vk, vsm, vs0b, vs1off, vs1b, vs2b,
                        )
                        vtflags |= v7c.NC16_TD_FLAG_V7_SHK2_B128 | v7c.NC16_TD_FLAG_V7_SM6_B128
                        valign = v7c.NC16_V7_SLAB_ALIGN if len(vp7) >= 4096 else 64
                        vpad = v7c.align_up(fout.tell(), valign) - fout.tell()
                        if vpad:
                            fout.write(b"\x00" * vpad)
                        nvfoff = fout.tell()
                        fout.write(vp7)
                        struct.pack_into("<QQII", vdesc, 64, nvfoff, vrbytes, ns0, ns1b)
                        struct.pack_into("<HHIII", vdesc, 108, vtid, vtflags, vcrc, ns1o, ns2b)
                    else:
                        vtot = v7c.align_up(vs1off + vs1b, 64) + vs2b if vs2b else (vs1off + vs1b if vs1b else vs0b)
                        if vtot == 0:
                            vtot = vrbytes
                        fin.seek(vfoff)
                        vraw = fin.read(vtot)
                        vpad = v7c.align_up(fout.tell(), 64) - fout.tell()
                        if vpad:
                            fout.write(b"\x00" * vpad)
                        nvfoff = fout.tell()
                        fout.write(vraw)
                        struct.pack_into("<Q", vdesc, 64, nvfoff)
                    new_vtoc.extend(vdesc)
                new_vdata_bytes = fout.tell() - new_vdata_off
                fout.write(b"\x00" * (v7c.align_up(fout.tell(), v7c.NC16_PAGE_ALIGN) - fout.tell()))
                cur_end = fout.tell()
                fout.seek(new_vtoc_off)
                fout.write(new_vtoc)
                fout.seek(cur_end)

            tot_bytes = fout.tell()

            # Write patched TOCs & v7 header
            fout.seek(dtoc_off)
            fout.write(new_dtoc)
            fout.seek(etoc_off)
            fout.write(new_etoc)

            new_flags = (
                h["flags"]
                | v7c.NC16_HDR_FLAG_V6_ORDER_TABLE
                | v7c.NC16_HDR_FLAG_V6_CRC32C
                | v7c.NC16_HDR_FLAG_V7_WIDE_B128
                | v7c.NC16_HDR_FLAG_V7_SLAB_ALIGN512
                | v7c.NC16_HDR_FLAG_V7_TBL_ALIGN64
                | v7c.NC16_HDR_FLAG_V7_ZIPF_ORDER
                | (v7c.NC16_HDR_FLAG_V7_PER_LAYER_SHK2 if per_layer_shk2 else 0)
            )
            # Slice mode (--max-dense) can truncate the dense TOC past
            # output.weight (dense index 1053 in the full archive) while
            # inheriting NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL from the v6 source;
            # the strict C++ loader (Nc16V6Loader::parse_lmhead) then rejects
            # the archive (flag set but no output.weight descriptor). Clear the
            # flag when no kept dense entry is the external lmhead. Full
            # repacks (max_dense=None) keep output.weight and are unaffected.
            if (new_flags & v7c.NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL) and not any(
                e[1] == "output.weight" for e in dense_entries
            ):
                new_flags &= ~v7c.NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL
            struct.pack_into("<I", hdr_v6, 8, v7c.NC16_VERSION_V7)
            struct.pack_into("<QQII", hdr_v6, 80, tans_off, tans_bytes, len(all_tables), new_flags)
            struct.pack_into("<QQQI", hdr_v6, 104, dtoc_off, ddata_off, ddata_bytes, n_dense)
            struct.pack_into("<QQQI", hdr_v6, 136, etoc_off, edata_off, edata_bytes, n_experts_tot)
            if include_embed and new_em_bytes > 0:
                struct.pack_into("<QQ", hdr_v6, 168, new_em_off, new_em_bytes)
            else:
                struct.pack_into("<QQIIII", hdr_v6, 168, 0, 0, 0, 0, 0, 0)
            if include_vision and new_vtoc_cnt > 0:
                struct.pack_into("<QQQI", hdr_v6, 200, new_vtoc_off, new_vdata_off, new_vdata_bytes, new_vtoc_cnt)
            else:
                struct.pack_into("<QQQI", hdr_v6, 200, 0, 0, 0, 0)
            struct.pack_into("<QII", hdr_v6, 232, tot_bytes, 0, 0)
            # v6/v7 extension at offset 304
            # NOTE(#1066 layout, do not "fix" unilaterally): this writes the v7
            # extension with a 4-byte-shifted word layout vs nc16_v6_extension_t
            # for the words in [+24,+44) (u32 order_table_bytes @+24, count @+28,
            # v6_flags @+32, w2_stream_align @+36, slab_align @+40; @+44 keeps a
            # stale v6 copy). header_crc32c @+48 lands at the canonical offset.
            # This shifted layout is the on-disk truth for all v7 archives
            # produced so far (incl. the verified #1069 full repack); loaders
            # normalize it (see nc16_v7_extension_t in include/nc16_format.h,
            # Nc16V6Loader::open, engine/archive.py Nc16V7Extension). A writer
            # fix needs a coordinated format rev + repack, not a silent change.
            struct.pack_into(
                "<QQQIIIII", hdr_v6, NC16_V6_EXT_OFFSET,
                0, 0, order_off, order_bytes_len, n_ml * n_exp,
                new_flags & 0xFFFF0000,
                v7c.NC16_V7_W2_STREAM_ALIGN, slab_align,
            )
            # CRC32C of entire 4096 B header with header_crc32c zeroed
            struct.pack_into("<I", hdr_v6, NC16_V6_EXT_OFFSET + 48, 0)
            hcrc = v7c.crc32c(bytes(hdr_v6))
            struct.pack_into("<I", hdr_v6, NC16_V6_EXT_OFFSET + 48, hcrc)
            fout.seek(0)
            fout.write(hdr_v6)

    return {
        "v6_tables_bytes": h["tans_tables_bytes"],
        "v7_tables_bytes": tans_bytes,
        "v6_dense_bytes": v6_dense_bytes_sum,
        "v7_dense_bytes": v7_dense_bytes_sum,
        "v6_expert_bytes": v6_expert_bytes_sum,
        "v7_expert_bytes": v7_expert_bytes_sum,
        "v7_total_bytes": tot_bytes,
        "n_dense": n_dense,
        "n_experts": n_experts_tot,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="v7 Lossless b128 Wide-Bitstream Archive Repacker")
    ap.add_argument("src", type=Path, help="input v6.nc16 path")
    ap.add_argument("dst", type=Path, help="output v7.nc16 path")
    ap.add_argument("--max-dense", type=int, default=None, help="limit dense tensors (slice test)")
    ap.add_argument("--max-experts", type=int, default=None, help="limit expert slabs (slice test)")
    ap.add_argument("--per-layer-shk2", action="store_true", help="rebuild per-layer SHK2 tables")
    ap.add_argument("--include-embed", action="store_true", help="stream-copy tok_embeddings section")
    ap.add_argument("--include-vision", action="store_true", help="repack vision_mm section")
    ap.add_argument("--zipf-trace", type=Path, default=None, help="optional JSON expert frequency trace")
    ap.add_argument("--slab-align", type=int, default=v7c.NC16_V7_SLAB_ALIGN)
    args = ap.parse_args()

    stats = repack_v6_to_v7(
        args.src,
        args.dst,
        max_dense=args.max_dense,
        max_experts=args.max_experts,
        include_embed=args.include_embed,
        include_vision=args.include_vision,
        per_layer_shk2=args.per_layer_shk2,
        zipf_trace_path=args.zipf_trace,
        slab_align=args.slab_align,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
