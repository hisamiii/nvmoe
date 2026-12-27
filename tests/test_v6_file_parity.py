#!/usr/bin/env python3
"""cpu-only v6.nc16 file parity + abi + probe-geometry regression suite.

proves, with zero gpu/npu access:
  1. ctypes abi mirrors in engine/runtime_bridge.py match the compiled c++
     structs (sizes + key field offsets, cross-checked against a g++ offsetof
     program during the static audit)
  2. the probe workspace geometry fix in the decode-step split (runtime/nc16_decode_internal.h + TUs): the
     k-split combine mode>=2 streams write range fits inside the probe ws
     allocation (regression gate for the 2ecace42 amdgpu wedge, where the
     probe ctx gave streams a 12,288 B slice but the combine writes 36,864 B)
  3. real-file SHK2_4W (codec 5) decode parity vs safetensors ground truth
     for CONST/ROW/COL shift modes, incl. stream0 layout vs the c++ dispatch
     offset math and table rebuild from the on-disk NCV6 record
  4. real-file DWZ-48 (codec 10) decode parity vs ground truth, incl. stream0
     layout, sm6 sizing, col_off bounds and BFK2_V5 table lut rebuild

usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \\
    /home/q/Downloads/bin/python3 tests/test_v6_file_parity.py
"""

from __future__ import annotations

import ctypes
import gc
import random
import re
import struct
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "packer"))

# patch out the io_uring reader with plain pread (cpu-only, no .so dependency)
import engine.runtime_bridge as RB  # noqa: E402


class FakeUring:
    def __init__(self, path, use_o_direct=True, queue_depth=128):
        import os
        self.fd = os.open(str(path), os.O_RDONLY)

    def read_bytes(self, off, n):
        import os
        return os.pread(self.fd, int(n), int(off))

    def read_into_ptr(self, off, n, ptr, direct=False):
        raise NotImplementedError

    def close(self):
        import os
        os.close(self.fd)


RB.UringReader = FakeUring

from engine import archive as A  # noqa: E402
from engine.archive import Nc16Archive  # noqa: E402
import pack_v6 as v6  # noqa: E402

MODEL = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16"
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


def al(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


# modular decode-step split (replaces the monolithic runtime/nc16_decode_step.cc)
DECODE_SPLIT_SOURCES = [
    "nc16_decode_internal.h",
    "nc16_decode_core.cc",
    "nc16_k1_fast.cc",
    "nc16_v6_moe.cc",
    "nc16_v6_dense.cc",
    "nc16_gdp_dsa.cc",
    "nc16_block_record.cc",
    "nc16_verify_k.cc",
    "nc16_penumbra.cc",
    "nc16_probe.cc",
]


def _read_decode_source() -> str:
    """Concatenate the modular decode-step split (internal header + TUs).

    runtime/nc16_decode_step.cc was split into these cohesive translation units
    sharing nc16_decode_internal.h; the source-level parity checks below track
    the real code across the split (behavior-identical refactor).
    """
    return "\n".join(
        (REPO / "runtime" / name).read_text() for name in DECODE_SPLIT_SOURCES
    )


# ---------------------------------------------------------------------------
# 1. abi mirrors vs compiled c++ structs
# ---------------------------------------------------------------------------

def test_abi() -> None:
    print("\n=== 1. ctypes abi mirrors vs compiled c++ (g++ offsetof cross-check) ===", flush=True)
    check("sizeof(Nc16DenseLinDesc)==72", ctypes.sizeof(RB.Nc16DenseLinDesc) == 72,
          f"got {ctypes.sizeof(RB.Nc16DenseLinDesc)}")
    check("sizeof(Nc16DecodeKernels)==1104", ctypes.sizeof(RB.Nc16DecodeKernels) == 1104,
          f"got {ctypes.sizeof(RB.Nc16DecodeKernels)}")
    check("sizeof(Nc16WsLayout)==1200", ctypes.sizeof(RB.Nc16WsLayout) == 1200,
          f"got {ctypes.sizeof(RB.Nc16WsLayout)}")
    exp_k = {
        "k1_ksplit_combine": 568,
        "sfc_bf16_shk2_gemv": 672,
        "sfc_mx4_huf_pair_w1": 680,
        "sfc_mx4_huf_pair_w2_zskip": 688,
        "sfc_mx4_huf_pair_w2_rm": 696,
        "nc16_dwz48_w2_zskip": 704,
        "nc16_v6_transpose_w2_scales": 712,
        # appended by the flight-unified-pre merges (81192f7 tap capture,
        # dc3e95c ncab v2); all prior offsets unchanged, cross-checked vs
        # g++ offsetof (sizeof grows 720 -> 736).
        "tap_copy": 720,
        "abliterate_v2": 728,
        # appended by v6 1-CB megakernel fast path (all prior offsets unchanged;
        # sizeof grows 736 -> 768).
        "v6_shk2_multi": 736,
        "v6_shk2_ksplit": 744,
        "k1_huf_pair_w1_batch": 752,
        "k1_huf_pair_w2_zskip_batch": 760,
        # appended by the v7 wave32 b128 wide-bitstream dispatch layer
        # (feat/v7-runtime-plumb; all prior offsets unchanged, sizeof 768 -> 824).
        "v7_shk2_multi_b128": 768,
        "v7_shk2_ksplit_b128": 776,
        "v7_huf_pair_w1_b128": 784,
        "v7_huf_pair_w2_zskip_b128": 792,
        "v7_shk2_verify_k4_b128": 800,
        "v7_shk2_verify_k8_b128": 808,
        "v7_shk2_verify_k16_b128": 816,
    }
    for f, off in exp_k.items():
        got = getattr(RB.Nc16DecodeKernels, f).offset
        check(f"kernels.{f} offset=={off}", got == off, f"got {got}")
    exp_w = {"streams": 0, "upd": 368, "k1_ks_partial": 896, "k1_w2_desc": 1088,
             # v6 HUF_PAIR MoE slices appended after k1_w2_desc (all prior
             # offsets unchanged); cross-checked vs g++ offsetof above.
             # v6_huf_desc_w2 is the second exp_desc bank (sizeof 1184 -> 1200)
             # that keeps the w1 desc rows alive while the w2 dispatches of the
             # same token command buffer clobber their own bank.
             "v6_top_ids": 1104, "v6_top_w": 1120, "v6_huf_desc": 1136,
             "v6_w2_xpose": 1152, "v6_alive_idx": 1168,
             "v6_huf_desc_w2": 1184}
    for f, off in exp_w.items():
        got = getattr(RB.Nc16WsLayout, f).offset
        check(f"ws.{f} offset=={off}", got == off, f"got {got}")


# ---------------------------------------------------------------------------
# 2. probe workspace geometry regression (the 2ecace42 wedge gate)
# ---------------------------------------------------------------------------

def _parse_probe_constants(src: str) -> dict:
    """Parse the anonymous-namespace kV6Probe* constexprs and eval them safely."""
    consts = {}
    for m in re.finditer(r"constexpr uint64_t (kV6Probe\w+)\s*=\s*([^;]+);", src, re.S):
        name, expr = m.group(1), " ".join(m.group(2).split())
        expr = expr.replace("ULL", "").replace("ull", "")
        if not re.fullmatch(r"[0-9A-Za-z_+\-*/() ]+", expr):
            raise ValueError(f"unsafe expr for {name}: {expr!r}")
        consts[name] = eval(expr, {"__builtins__": {}}, dict(consts))  # noqa: S307
    return consts


def _parse_moe_constants(src: str) -> dict:
    """Parse the kV6Moe* constexprs (uint32_t and uint64_t) and eval safely."""
    consts = {}
    pat = re.compile(
        r"constexpr uint(?:32|64)_t (kV6Moe\w+)\s*=\s*([^;]+);", re.S)
    for m in pat.finditer(src):
        name, expr = m.group(1), " ".join(m.group(2).split())
        # strip C integer-literal suffixes: ULL, ull, and trailing u/U on
        # decimal or hex literals (e.g. 0x36563257u, 4096ULL)
        expr = expr.replace("ULL", "").replace("ull", "")
        expr = re.sub(r"(?<=[0-9a-fA-F])[uU]\b", "", expr)
        if not re.fullmatch(r"[0-9A-Za-z_+\-*/()x ]+", expr):
            raise ValueError(f"unsafe expr for {name}: {expr!r}")
        consts[name] = eval(expr, {"__builtins__": {}}, dict(consts))  # noqa: S307
    return consts


def test_probe_geometry() -> None:
    print("\n=== 2. probe ws geometry regression (2ecace42 wedge gate) ===", flush=True)
    src = _read_decode_source()
    c = _parse_probe_constants(src)
    need = {"kV6ProbeKs", "kV6ProbeNOut", "kV6ProbePartialLen", "kV6ProbeStreamsLen",
            "kV6ProbeUpdLen", "kV6ProbeYCap", "kV6ProbeYOff"}
    check("probe constants parse", need <= set(c), f"got {sorted(c)}")
    if not (need <= set(c)):
        return
    ks, n_out = c["kV6ProbeKs"], c["kV6ProbeNOut"]
    partial, streams_len = c["kV6ProbePartialLen"], c["kV6ProbeStreamsLen"]
    upd_len, y_cap, y_off = c["kV6ProbeUpdLen"], c["kV6ProbeYCap"], c["kV6ProbeYOff"]
    ws_bytes = al(y_off + y_cap, 4096)

    check("probe ks==128 n_out==3072", ks == 128 and n_out == 3072, f"ks={ks} n_out={n_out}")
    check("partial len == 128*3072*4", partial == 128 * 3072 * 4, f"{partial}")
    # the wedge: combine mode>=2 writes streams[3][n_out] f32 = 3*3072*4 bytes.
    combine_write = 3 * n_out * 4
    check("streams len == 3*3072*4 (36864)", streams_len == combine_write,
          f"streams_len={streams_len} need={combine_write}")
    check("streams len != old buggy 12288", streams_len != n_out * 4,
          f"old 2ecace42 value {n_out * 4} would OOB-write {combine_write - n_out * 4} B")
    check("combine mode>=2 write range fits ws",
          partial + combine_write <= ws_bytes,
          f"[{partial},{partial + combine_write}) vs ws_bytes={ws_bytes}")
    check("upd slice fits ws", partial + streams_len + upd_len <= ws_bytes,
          f"end={partial + streams_len + upd_len} ws_bytes={ws_bytes}")
    check("y_off == partial+streams+upd", y_off == partial + streams_len + upd_len,
          f"y_off={y_off}")
    check("y staging range fits ws", y_off + y_cap <= ws_bytes,
          f"[{y_off},{y_off + y_cap}) vs ws_bytes={ws_bytes}")

    # the ctx must actually wire the slices to these constants (tracks real code)
    flat = " ".join(src.split())
    check("ctx wires k1_ks_partial slice",
          "c->ws.k1_ks_partial = nc16_buf_slice_t{0ULL, kV6ProbePartialLen};" in flat)
    check("ctx wires streams slice",
          "c->ws.streams = nc16_buf_slice_t{kV6ProbePartialLen, kV6ProbeStreamsLen};" in flat)
    check("ctx wires upd slice",
          "c->ws.upd = nc16_buf_slice_t{kV6ProbePartialLen + kV6ProbeStreamsLen, kV6ProbeUpdLen};" in flat)
    check("ctx wires kvalues_mxfp4 fallback",
          "c->kvalues_mxfp4 = nc16_buf_slice_t{0ULL, 64ULL};" in flat)
    check("probe ws_bytes covers y region",
          "nc16_align_up(kV6ProbeYOff + kV6ProbeYCap, 4096ULL)" in flat)
    check("probe rejects y over capacity",
          "if (y_bytes > kV6ProbeYCap)" in flat)


# ---------------------------------------------------------------------------
# 3. real-file SHK2_4W (codec 5) decode parity vs safetensors ground truth
# ---------------------------------------------------------------------------

def _rebuild_shk2_tbl(arc: Nc16Archive, tid: int):
    meta = arc.table_meta[tid]
    lut_u8 = bytes(arc.luts[tid])
    check(f"tid{tid} table codec==SHK2", arc.table_codec.get(tid) == A.NC16_V6_TBL_CODEC_SHK2,
          f"codec={arc.table_codec.get(tid)}")
    check(f"tid{tid} meta==4352 B", len(meta) == 4352, f"got {len(meta)}")
    check(f"tid{tid} staged lut==8192 B", arc.table_lut_bytes.get(tid) == 8192 and len(lut_u8) >= 8192,
          f"staged={arc.table_lut_bytes.get(tid)} raw={len(lut_u8)}")
    tbl = v6.SfcBf16Shk2Tbl()
    for i in range(64):
        tbl.freq[i] = struct.unpack_from("<H", meta, i * 2)[0]
        tbl.cum[i] = struct.unpack_from("<H", meta, 128 + i * 2)[0]
    for i in range(2048):
        tbl.sym_slots[i] = struct.unpack_from("<H", meta, 256 + i * 2)[0]
        tbl.lut[i] = struct.unpack_from("<I", lut_u8, i * 4)[0]
    return tbl


def test_shk2_file_parity(arc: Nc16Archive, sfc, idx) -> None:
    print("\n=== 3. real-file SHK2_4W codec-5 decode parity (CONST/ROW/COL) ===", flush=True)
    tbl = _rebuild_shk2_tbl(arc, 0)
    cases = [
        ("layers.0.attention.wq.weight", A.NC16_BFK2_SHIFT_CONST),
        ("layers.1.ffn.ffn.w1.weight", A.NC16_BFK2_SHIFT_ROW),
        ("layers.12.routed_expert_down_proj.weight", A.NC16_BFK2_SHIFT_COL),
    ]
    for name, sm_expect in cases:
        if name not in arc.dense_toc or name not in idx.tensors:
            check(f"shk2 {name} present", False, "missing in nc16 toc or safetensors index")
            continue
        td = arc.dense_toc[name]
        n, k = int(td.shape[0]), int(td.shape[1])
        sm = int(td.flags) & A.NC16_BFK2_SHIFT_MASK
        check(f"shk2 {name} codec==5 tid==0",
              int(td.codec) == A.NC16_CODEC_BF16_SHK2_4W and int(td.table_id) == 0,
              f"codec={int(td.codec)} tid={int(td.table_id)}")
        check(f"shk2 {name} shift_mode=={sm_expect}", sm == sm_expect, f"flags=0x{int(td.flags):x}")
        gt_shape = idx.tensors[name][3]
        check(f"shk2 {name} shape matches ground truth", list(gt_shape) == [n, k],
              f"nc16=({n},{k}) st={list(gt_shape)}")

        foff = int(td.file_offset)
        s0 = arc.uring.read_bytes(foff, int(td.stream0_bytes))
        s1 = arc.uring.read_bytes(foff + int(td.stream1_off), int(td.stream1_bytes))
        s2_off = A.tensor_stream2_off(td)
        s2 = arc.uring.read_bytes(foff + s2_off, int(td.stream2_bytes))

        # stream0 layout: init_st[3n]u16, orig_row[n]u32, grp_base[G]u32, base_sorted[B]u8
        n_grp = (n + 63) // 64
        base_len = 1 if sm == 0 else (n if sm == 1 else k)
        off = 0
        ist_b = s0[off:off + n * 6]; off = al(off + n * 6, 64)
        orow_b = s0[off:off + n * 4]; off = al(off + n * 4, 64)
        gb_b = s0[off:off + n_grp * 4]; off = al(off + n_grp * 4, 64)
        base_b = s0[off:off + base_len]; off = al(off + base_len, 64)
        check(f"shk2 {name} stream0 end == stream1_off", off == int(td.stream1_off),
              f"parsed={off} toc={int(td.stream1_off)}")
        check(f"shk2 {name} stream0 fills s0_bytes", off <= int(td.stream0_bytes),
              f"need={off} s0={int(td.stream0_bytes)}")
        if sm == 0:
            check(f"shk2 {name} const base == reserved0", base_b[0] == int(td.reserved0),
                  f"base={base_b[0]} res0={int(td.reserved0)}")

        init_st = (ctypes.c_uint16 * (n * 3)).from_buffer_copy(ist_b)
        orig_row = (ctypes.c_uint32 * n).from_buffer_copy(orow_b)
        grp_base = (ctypes.c_uint32 * n_grp).from_buffer_copy(gb_b)
        base_sorted = (ctypes.c_uint8 * base_len).from_buffer_copy(base_b)
        n_words = len(s1) // 4
        stream = (ctypes.c_uint32 * n_words).from_buffer_copy(s1)
        sm6 = (ctypes.c_uint32 * (len(s2) // 4)).from_buffer_copy(s2)

        # data-dependent bounds the gpu kernel assumes
        check(f"shk2 {name} orig_row in range", max(orig_row) < n, f"max={max(orig_row)} n={n}")
        # init_st packs 4 x 11-bit tANS states into 3 u16 per row
        # (packer/shannon_fast_codec.c all_st[r*3+0..2]); raw u16 words legitimately
        # reach 65535, so check the unpacked states and the 3 spare bits of w2.
        max_st = 0
        w2_max = 0
        for i in range(n):
            w0 = init_st[i * 3]
            w1 = init_st[i * 3 + 1]
            w2 = init_st[i * 3 + 2]
            if w2 > w2_max:
                w2_max = w2
            st0 = w0 & 2047
            st1 = (w0 >> 11) | ((w1 & 63) << 5)
            st2 = (w1 >> 6) | ((w2 & 1) << 10)
            st3 = (w2 >> 1) & 2047
            m = st0 if st0 > st1 else st1
            if st2 > m:
                m = st2
            if st3 > m:
                m = st3
            if m > max_st:
                max_st = m
        check(f"shk2 {name} unpacked tANS states < 2048 (lut range)", max_st < 2048,
              f"max={max_st}")
        check(f"shk2 {name} init_st spare bits zero", w2_max < 8192, f"max w2={w2_max}")
        check(f"shk2 {name} grp_base in stream", max(grp_base) < n_words,
              f"max={max(grp_base)} words={n_words}")
        check(f"shk2 {name} sm6 size", len(s2) == n_grp * (k // 16) * 768,
              f"got {len(s2)} want {n_grp * (k // 16) * 768}")

        packed = {
            "n": n, "k": k, "shift_mode": sm,
            "_base_sorted": base_sorted, "_init_st": init_st, "_orig_row": orig_row,
            "_grp_base": grp_base, "_stream": stream, "stream_words": n_words, "_sm6": sm6,
        }
        t0 = time.monotonic()
        rec = v6.decode_dense_shk2(sfc, tbl, packed)
        dt = time.monotonic() - t0
        gt = idx.read_bytes(name)
        check(f"shk2 {name} bit-exact vs safetensors", rec == gt,
              f"{n}x{k} dec={len(gt) / MIB / max(dt, 1e-9):.0f} MB/s")
        check(f"shk2 {name} crc32c matches toc", int(td.crc32) == v6.crc32c(sfc, gt),
              f"toc={int(td.crc32):#010x}")
        del rec, gt, s0, s1, s2, stream, sm6, init_st, orig_row, grp_base, base_sorted
        gc.collect()


# ---------------------------------------------------------------------------
# 4. real-file DWZ-48 (codec 10) decode parity vs safetensors ground truth
# ---------------------------------------------------------------------------

def _rebuild_bfk2v5_tbl(arc: Nc16Archive, tid: int):
    meta = arc.table_meta[tid]
    lut_u8 = bytes(arc.luts[tid])
    check(f"tid{tid} table codec==BFK2_V5", arc.table_codec.get(tid) == A.NC16_V6_TBL_CODEC_BFK2_V5,
          f"codec={arc.table_codec.get(tid)}")
    check(f"tid{tid} meta==1152 B", len(meta) == 1152, f"got {len(meta)}")
    check(f"tid{tid} staged lut==4096 B", arc.table_lut_bytes.get(tid) == 4096 and len(lut_u8) >= 4096,
          f"staged={arc.table_lut_bytes.get(tid)} raw={len(lut_u8)}")
    # dwz_decode reads only tbl->lut (packer/dense_w2_zskip_codec.c:307)
    tbl = v6.Bfk2V5Table()
    for i in range(1024):
        tbl.lut[i] = struct.unpack_from("<I", lut_u8, i * 4)[0]
    return tbl


def test_dwz48_file_parity(arc: Nc16Archive, dwz, sfc, idx) -> None:
    print("\n=== 4. real-file DWZ-48 codec-10 decode parity ===", flush=True)
    cases = [
        ("layers.1.ffn.ffn.w2.weight", 114),
        ("layers.5.shared_experts.w2.weight", 133),
    ]
    for name, tid in cases:
        if name not in arc.dense_toc or name not in idx.tensors:
            check(f"dwz48 {name} present", False, "missing in nc16 toc or safetensors index")
            continue
        td = arc.dense_toc[name]
        n, k = int(td.shape[0]), int(td.shape[1])
        check(f"dwz48 {name} codec==10 tid=={tid}",
              int(td.codec) == A.NC16_CODEC_BF16_DWZ48 and int(td.table_id) == tid,
              f"codec={int(td.codec)} tid={int(td.table_id)}")
        check(f"dwz48 {name} n%1024==0 (kernel precondition)", n % 1024 == 0, f"n={n}")
        tbl = _rebuild_bfk2v5_tbl(arc, int(td.table_id))

        foff = int(td.file_offset)
        s0 = arc.uring.read_bytes(foff, int(td.stream0_bytes))
        s1 = arc.uring.read_bytes(foff + int(td.stream1_off), int(td.stream1_bytes))
        s2_off = A.tensor_stream2_off(td)
        s2 = arc.uring.read_bytes(foff + s2_off, int(td.stream2_bytes))

        # stream0 layout: col_off[K]u32, col_ml[K]u16, base_col[K]u8
        off = 0
        coff_b = s0[off:off + k * 4]; off = al(off + k * 4, 64)
        cml_b = s0[off:off + k * 2]; off = al(off + k * 2, 64)
        base_b = s0[off:off + k]; off = al(off + k, 64)
        check(f"dwz48 {name} stream0 end == stream1_off", off == int(td.stream1_off),
              f"parsed={off} toc={int(td.stream1_off)}")

        col_off = (ctypes.c_uint32 * k).from_buffer_copy(coff_b)
        col_ml = (ctypes.c_uint16 * k).from_buffer_copy(cml_b)
        base_col = (ctypes.c_uint8 * k).from_buffer_copy(base_b)
        n_words = len(s1) // 4
        stream = (ctypes.c_uint32 * n_words).from_buffer_copy(s1)
        sm6 = (ctypes.c_uint32 * (len(s2) // 4)).from_buffer_copy(s2)

        n_tiles = (n // 64) // 16
        check(f"dwz48 {name} sm6 size == K*n_tiles*768", len(s2) == k * n_tiles * 768,
              f"got {len(s2)} want {k * n_tiles * 768}")
        check(f"dwz48 {name} col_off within stream", max(col_off) < n_words,
              f"max={max(col_off)} words={n_words}")

        packed = {
            "n": n, "k": k,
            "_base": base_col, "_col_off": col_off, "_col_ml": col_ml,
            "_stream": stream, "stream_words": n_words, "_sm6": sm6,
        }
        t0 = time.monotonic()
        rec = v6.decode_dense_dwz48(dwz, tbl, packed)
        dt = time.monotonic() - t0
        gt = idx.read_bytes(name)
        check(f"dwz48 {name} bit-exact vs safetensors", rec == gt,
              f"{n}x{k} dec={len(gt) / MIB / max(dt, 1e-9):.0f} MB/s")
        check(f"dwz48 {name} crc32c matches toc", int(td.crc32) == v6.crc32c(sfc, gt),
              f"toc={int(td.crc32):#010x}")
        del rec, gt, s0, s1, s2, stream, sm6, col_off, col_ml, base_col
        gc.collect()


# ---------------------------------------------------------------------------
# 5. v6 HUF_PAIR MoE geometry: kV6Moe* constants vs .loom kernel signatures
# ---------------------------------------------------------------------------

def _parse_loom_kernel(src: str, export_name: str) -> dict:
    """Extract grid.x, scalar-arg count and buffer count for one exported kernel."""
    # find the kernel.def block for this export
    m = re.search(
        r"kernel\.def[^\n]*export\(\"" + re.escape(export_name) + r"\"\)"
        r".*?kernel\.launch\.config workgroups\(%c(\d+),",
        src, re.S)
    if not m:
        return {}
    grid_x = int(m.group(1))
    # count scalar (index) args and buffer args in the launch(...) param list
    lm = re.search(
        r"kernel\.def[^\n]*export\(\"" + re.escape(export_name) + r"\"\)"
        r".*?\} launch\((.*?)\) \{", src, re.S)
    if not lm:
        return {"grid_x": grid_x}
    params = lm.group(1)
    n_index = len(re.findall(r": index", params))
    n_buffer = len(re.findall(r": buffer", params))
    return {"grid_x": grid_x, "n_index": n_index, "n_buffer": n_buffer}


def _extract_fn(src: str, signature: str) -> str:
    """Extract one c++ member function body by brace counting (line comments
    stripped first so braces inside them cannot skew the count)."""
    i = src.find(signature)
    if i < 0:
        return ""
    body = "\n".join(ln.split("//")[0] for ln in src[i:].splitlines())
    j = body.find("{")
    if j < 0:
        return ""
    depth = 0
    for k in range(j, len(body)):
        if body[k] == "{":
            depth += 1
        elif body[k] == "}":
            depth -= 1
            if depth == 0:
                return body[: k + 1]
    return ""


def _simulate_gpu_xpose(raw: bytes, n_slots: int, grid_x: int) -> bytes:
    """Bit-exact cpu mirror of the loom kernel nc16_v6_transpose_w2_scales
    (kernels/gpu/nc16_sfc_mxfp4.loom): same pass-1/pass-2 index math at u32
    granularity, same 128-row tiles, same [128][33] lds staging. also asserts
    every global/lds index stays in bounds and every src/dst u32 word is
    touched exactly once (coverage == zero-oob == zero-duplicate proof)."""
    stride = 768 * 128
    assert len(raw) == n_slots * stride, f"raw {len(raw)} != {n_slots}x{stride}"
    assert grid_x >= 1
    out = bytearray(n_slots * stride)
    src_read = set()
    dst_written = set()
    for slot in range(n_slots):
        base = slot * stride
        lds = [[0] * 33 for _ in range(128)]  # col 32 = pad, never touched
        for wg_x in range(grid_x):
            tile = wg_x
            while tile < 6:
                r0 = tile * 128
                # pass 1: w = tid + 256*i ; row_l = w//32 ; sg = w%32
                for i in range(16):
                    for tid in range(256):
                        w = tid + 256 * i
                        row_l, sg = divmod(w, 32)
                        row = r0 + row_l
                        assert 0 <= row < 768 and 0 <= sg < 32 and row_l < 128
                        o = base + row * 128 + sg * 4
                        lds[row_l][sg] = int.from_bytes(raw[o:o + 4], "little")
                        src_read.add((slot, row, sg))
                # kernel.barrier<workgroup>
                # pass 2: u = tid + 256*iu ; g = u//32 ; rg = u%32
                for iu in range(4):
                    for tid in range(256):
                        u = tid + 256 * iu
                        g, rg = divmod(u, 32)
                        assert 0 <= g < 32 and 0 <= rg < 32
                        s = [lds[rg * 4 + k][g] for k in range(4)]
                        word = tile * 32 + rg
                        assert 0 <= word < 192
                        for lane in range(4):
                            sb = 4 * g + lane
                            assert 0 <= sb < 128
                            ow = 0
                            for k in range(4):
                                ow |= ((s[k] >> (8 * lane)) & 0xFF) << (8 * k)
                            o = base + sb * 768 + word * 4
                            out[o:o + 4] = ow.to_bytes(4, "little")
                            dst_written.add((slot, sb, word))
                # kernel.barrier<workgroup> (lds reuse across tiles)
                tile += grid_x
    assert len(src_read) == n_slots * 768 * 32, f"src coverage {len(src_read)}"
    assert len(dst_written) == n_slots * 128 * 192, f"dst coverage {len(dst_written)}"
    return bytes(out)


def test_v6_moe_geometry() -> None:
    print("\n=== 5. v6 HUF_PAIR MoE geometry (kV6Moe* vs .loom signatures) ===", flush=True)
    cc_src = _read_decode_source()
    loom_src = (REPO / "kernels" / "gpu" / "nc16_sfc_mxfp4.loom").read_text()
    c = _parse_moe_constants(cc_src)

    need = {"kV6MoeMaxSubset", "kV6MoeDescInts", "kV6MoeW1GridX", "kV6MoeW2ZGridX",
            "kV6MoeW2RmGridX", "kV6MoeXposeGridX", "kV6MoeW1ScalesBytes", "kV6MoeW2ScalesBytes",
            "kV6MoeAliveStrideBytes", "kV6MoeRmMetaBytesPerKs", "kV6MoeW2V6Magic",
            "kV6MoeMaxKSplit", "kV6MoeHActBytesPerSlot", "kV6MoeSlotOutBytesPerSlot"}
    check("moe constants parse", need <= set(c), f"missing={sorted(need - set(c))}")
    if not (need <= set(c)):
        return

    # --- constant sanity (derived from packer/pack_v6.py + kernel ABIs) ---
    check("max subset == 10 (<= topk)", c["kV6MoeMaxSubset"] == 10, f"{c['kV6MoeMaxSubset']}")
    check("desc ints == 8 (exp_desc row stride)", c["kV6MoeDescInts"] == 8)
    check("w1 scales bytes == 64*24*64 (98304)",
          c["kV6MoeW1ScalesBytes"] == 64 * 24 * 64 == 98304, f"{c['kV6MoeW1ScalesBytes']}")
    check("w2 scales bytes == 768*128 (98304)",
          c["kV6MoeW2ScalesBytes"] == 768 * 128 == 98304, f"{c['kV6MoeW2ScalesBytes']}")
    check("alive stride == 4096*2+32 (8224)",
          c["kV6MoeAliveStrideBytes"] == 4096 * 2 + 32 == 8224, f"{c['kV6MoeAliveStrideBytes']}")
    check("rm meta per ks == 768*2+12*4 (1584)",
          c["kV6MoeRmMetaBytesPerKs"] == 768 * 2 + 12 * 4 == 1584, f"{c['kV6MoeRmMetaBytesPerKs']}")
    check("w2v6 magic == 0x36563257", c["kV6MoeW2V6Magic"] == 0x36563257,
          f"{c['kV6MoeW2V6Magic']:#x}")
    check("max ksplit == 16", c["kV6MoeMaxKSplit"] == 16)
    check("xpose grid.x == 6 (768 rows / 128-row tiles)",
          c["kV6MoeXposeGridX"] == 6 == 768 // 128, f"{c['kV6MoeXposeGridX']}")
    check("h_act per slot == 4096*4 (16384)",
          c["kV6MoeHActBytesPerSlot"] == 4096 * 4, f"{c['kV6MoeHActBytesPerSlot']}")
    check("slot_out per slot == 768*4 (3072)",
          c["kV6MoeSlotOutBytesPerSlot"] == 768 * 4, f"{c['kV6MoeSlotOutBytesPerSlot']}")

    # --- cross-check grid.x + arg counts against the .loom kernel signatures ---
    k_w1 = _parse_loom_kernel(loom_src, "sfc_mx4_huf_pair_w1")
    k_w2z = _parse_loom_kernel(loom_src, "sfc_mx4_huf_pair_w2_zskip")
    k_w2r = _parse_loom_kernel(loom_src, "sfc_mx4_huf_pair_w2_rm")
    k_xp = _parse_loom_kernel(loom_src, "nc16_v6_transpose_w2_scales")

    check("loom w1 parsed", bool(k_w1), f"{k_w1}")
    check("loom w2_zskip parsed", bool(k_w2z), f"{k_w2z}")
    check("loom w2_rm parsed", bool(k_w2r), f"{k_w2r}")
    check("loom xpose parsed", bool(k_xp), f"{k_xp}")
    if k_w1:
        check("w1 grid.x: cc==loom==16",
              c["kV6MoeW1GridX"] == k_w1.get("grid_x") == 16,
              f"cc={c['kV6MoeW1GridX']} loom={k_w1.get('grid_x')}")
        check("w1 scalar args == 4", k_w1.get("n_index") == 4, f"{k_w1.get('n_index')}")
        check("w1 buffer args == 9", k_w1.get("n_buffer") == 9, f"{k_w1.get('n_buffer')}")
    if k_w2z:
        check("w2_zskip grid.x: cc==loom==4",
              c["kV6MoeW2ZGridX"] == k_w2z.get("grid_x") == 4,
              f"cc={c['kV6MoeW2ZGridX']} loom={k_w2z.get('grid_x')}")
        check("w2_zskip scalar args == 5", k_w2z.get("n_index") == 5, f"{k_w2z.get('n_index')}")
        check("w2_zskip buffer args == 10", k_w2z.get("n_buffer") == 10, f"{k_w2z.get('n_buffer')}")
    if k_w2r:
        check("w2_rm grid.x: cc==loom==3",
              c["kV6MoeW2RmGridX"] == k_w2r.get("grid_x") == 3,
              f"cc={c['kV6MoeW2RmGridX']} loom={k_w2r.get('grid_x')}")
        check("w2_rm scalar args == 7", k_w2r.get("n_index") == 7, f"{k_w2r.get('n_index')}")
        check("w2_rm buffer args == 11", k_w2r.get("n_buffer") == 11, f"{k_w2r.get('n_buffer')}")
    if k_xp:
        check("xpose grid.x: cc==loom==6",
              c["kV6MoeXposeGridX"] == k_xp.get("grid_x") == 6,
              f"cc={c['kV6MoeXposeGridX']} loom={k_xp.get('grid_x')}")
        check("xpose scalar args == 1 (n_slots)", k_xp.get("n_index") == 1,
              f"{k_xp.get('n_index')}")
        check("xpose buffer args == 2 (src, dst)", k_xp.get("n_buffer") == 2,
              f"{k_xp.get('n_buffer')}")

    # --- the C++ dispatch sites must use these constants (tracks real code) ---
    flat = " ".join(cc_src.split())
    check("cc dispatches w1 with kV6MoeW1GridX, 4 sc, 9 bufs",
          "Dispatch(kernels.sfc_mx4_huf_pair_w1, kV6MoeW1GridX, 1, 1, sc, 4," in flat
          and "offs, lens, 9, bar)" in flat)
    check("cc dispatches w2_zskip with kV6MoeW2ZGridX, 5 sc, 10 bufs",
          "Dispatch(kernels.sfc_mx4_huf_pair_w2_zskip, kV6MoeW2ZGridX, 1, 1," in flat
          and "sc, 5, bufs, offs, lens, 10, bar)" in flat)
    check("cc dispatches w2_rm with kV6MoeW2RmGridX, ksplit, 7 sc, 11 bufs",
          "Dispatch(kernels.sfc_mx4_huf_pair_w2_rm, kV6MoeW2RmGridX, ksplit, 1," in flat
          and "sc, 7, bufs, offs, lens, 11, bar)" in flat)
    check("cc dispatches xpose with kV6MoeXposeGridX, count, 1 sc, 2 bufs",
          "Dispatch(kernels.nc16_v6_transpose_w2_scales, kV6MoeXposeGridX, count, 1," in flat
          and "sc, 1, bufs, offs, lens, 2, /*barrier_after=*/1)" in flat)

    # --- zero-sync regression gate: the v6 w2 dispatch must stay 100% single-cb
    # (no host submit_and_wait, no batch_begin reopen, no cpu transpose call) ---
    w2_body = _extract_fn(cc_src, "int DecodeContext::DispatchMoeV6HufPairW2(")
    check("DispatchMoeV6HufPairW2 body extracted",
          "want_z" in w2_body and "DispatchMoeV6E8m0Scales" in w2_body,
          f"len={len(w2_body)}")
    if w2_body:
        w2_flat = " ".join(w2_body.split())
        check("v6 w2 path: no nc16_hal_batch_submit_and_wait (zero mid-token syncs)",
              "nc16_hal_batch_submit_and_wait" not in w2_flat)
        check("v6 w2 path: no nc16_hal_batch_begin reopen",
              "nc16_hal_batch_begin" not in w2_flat)
        check("v6 w2 path: no cpu V6TransposeW2Scales call site",
              "V6TransposeW2Scales(" not in w2_flat)
        check("v6 w2 path: cb-internal barrier before the transpose dispatch",
              "nc16_hal_batch_barrier(hal)" in w2_flat)
        check("v6 w2 path: transpose binding src=v5_w2_scales dst=v6_w2_xpose",
              "ws.v5_w2_scales.off + (uint64_t)base * kV6MoeW2ScalesBytes" in w2_flat
              and "ws.v6_w2_xpose.off + (uint64_t)base * kV6MoeW2ScalesBytes" in w2_flat)
    check("cc guards v6_w2_xpose slice >= (base+count)*w2_scales_bytes",
          "ws.v6_w2_xpose.len < (uint64_t)(base + count) * kV6MoeW2ScalesBytes" in flat)
    check("cc guards v5_w2_scales slice >= (base+count)*w2_scales_bytes",
          "ws.v5_w2_scales.len < (uint64_t)(base + count) * kV6MoeW2ScalesBytes" in flat)

    # --- bit-exact index-formula proof: cpu mirror of the loom kernel's
    # pass-1/pass-2 math vs the cpu reference transpose, every grid.x variant ---
    rng = random.Random(0xC0FFEE)
    n_sim_slots = 3
    sim_raw = bytes(rng.randrange(256) for _ in range(n_sim_slots * 768 * 128))
    sim_ref = bytearray(n_sim_slots * 768 * 128)
    for slot in range(n_sim_slots):
        b = slot * 768 * 128
        for row in range(768):
            r128 = row * 128
            for sb in range(128):
                sim_ref[b + sb * 768 + row] = sim_raw[b + r128 + sb]
    for gx in (1, 2, 3, 6):
        sim_out = _simulate_gpu_xpose(sim_raw, n_sim_slots, gx)
        check(f"xpose kernel sim bit-exact vs cpu reference (grid_x={gx})",
              sim_out == bytes(sim_ref))
    del sim_raw, sim_ref, sim_out

    # --- workspace worst-case write extents vs production slice sizes ---
    # model_engine.py stages these slices; re-derive and compare.
    me_src = (REPO / "engine" / "model_engine.py").read_text()
    n_experts = 256  # nemo-chonk nano 95b-a7b: 256 routed experts per moe layer
    max_sub = c["kV6MoeMaxSubset"]
    # v6_huf_desc: n_experts * 8 i32 = n_experts*32 bytes; kernel indexes by
    # global eid < n_experts, row stride 8 i32 -> worst write = n_experts*32.
    desc_need = n_experts * c["kV6MoeDescInts"] * 4
    check("model_engine v6_huf_desc slice >= n_experts*32",
          f'("v6_huf_desc", self.cfg.n_experts * 8 * 4)' in me_src,
          f"need={desc_need}")
    # v6_w2_xpose: max_sub * 768*128 (zskip transposed scales per slot)
    xpose_need = max_sub * c["kV6MoeW2ScalesBytes"]
    check("model_engine v6_w2_xpose slice == 10*768*128",
          '("v6_w2_xpose", 10 * 768 * 128)' in me_src, f"need={xpose_need}")
    # v6_alive_idx: max_sub * (4096*2+32) (rm alive cols + over-read pad)
    alive_need = max_sub * c["kV6MoeAliveStrideBytes"]
    check("model_engine v6_alive_idx slice == 10*(4096*2+32)",
          '("v6_alive_idx", 10 * (4096 * 2 + 32))' in me_src, f"need={alive_need}")
    # v6_top_ids / v6_top_w: max_sub * 4 each
    check("model_engine v6_top_ids slice == 10*4", '("v6_top_ids", 10 * 4)' in me_src)
    check("model_engine v6_top_w slice == 10*4", '("v6_top_w", 10 * 4)' in me_src)
    # the xpose kernel does u32 loads/stores on both bindings: every ws slice
    # offset must be 4-aligned (model_engine aligns each slice to 256 B).
    check("model_engine aligns every ws slice offset to 256 B (u32-safe xpose binds)",
          "cur = align_up(cur + nbytes, 256)" in me_src)

    # slot_out worst case: max_sub slots * max_ksplit * 768*4 per slot.
    # the w2 dispatch guards ws.slot_out.len >= (base+count)*max_ksplit*slot_out.
    slot_out_need = max_sub * c["kV6MoeMaxKSplit"] * c["kV6MoeSlotOutBytesPerSlot"]
    check("cc guards slot_out >= (base+count)*max_ksplit*slot_out",
          "ws.slot_out.len < (uint64_t)(base + count) * kV6MoeMaxKSplit *" in flat,
          f"worst={slot_out_need}")
    # h_act worst case: max_sub * 4096*4 (w1 zero + w1 store + w2 read)
    h_act_need = max_sub * c["kV6MoeHActBytesPerSlot"]
    check("cc guards h_act >= (base+count)*h_act_per_slot",
          "ws.h_act.len < (uint64_t)(base + count) * kV6MoeHActBytesPerSlot" in flat,
          f"worst={h_act_need}")

    # --- e8m0 LUT bind bounds: merged [ctx0|ctx1|w2|zero] 4096 B slot ---
    # the w1 e8m0 decode binds lut_offs[ctx0] with len 2048 -> [ctx0|ctx1].
    # the w2 e8m0 decode binds lut_offs[w2] with len 2048 -> [w2|zero pad].
    # both must stay inside the 4096 B merged slot staged by archive.py.
    check("cc validates lut_offs[ctx1] == lut_offs[ctx0]+1024",
          "lut_offs[tbl1] != lut_offs[tbl] + 1024ULL" in flat)
    check("cc validates lut_offs[ctx0]+2048 <= dense_buf_bytes",
          "lut_offs[tbl] + 2048ULL > dense_buf_bytes" in flat)
    check("archive stages e8m0 triple as one 4096 B slot [ctx0|ctx1|w2|zero]",
          "NC16_PAGE_ALIGN, {t0: 0, t1: 1024, t2: 2048}" in
          (REPO / "engine" / "archive.py").read_text())


# ---------------------------------------------------------------------------
# 6. real-file v6 MoE expert parity: HUF_PAIR + E8M0_SC8 + W2V6 vs safetensors
# ---------------------------------------------------------------------------

def _rebuild_huf_pair_tbl(arc: Nc16Archive, tid: int):
    payload = arc.table_meta[tid] + bytes(arc.luts[tid][: arc.table_lut_bytes[tid]])
    check(f"tid{tid} codec==HUF_PAIR", arc.table_codec[tid] == A.NC16_V6_TBL_CODEC_HUF_PAIR)
    ht = v6.SfcMx4HufPairTbl()
    meta = payload[: v6.HUF_META_BYTES]
    ctypes.memmove(ctypes.addressof(ht) + v6.SfcMx4HufPairTbl.len.offset, meta[:128], 128)
    ctypes.memmove(ctypes.addressof(ht) + v6.SfcMx4HufPairTbl.code_rev.offset, meta[128:384], 256)
    ctypes.memmove(ctypes.addressof(ht) + v6.SfcMx4HufPairTbl.lut.offset,
                   payload[v6.HUF_META_BYTES:], 4096)
    return ht


def test_v6_moe_file_parity(arc: Nc16Archive, sfc, tans, idx) -> None:
    print("\n=== 6. real-file v6 MoE expert parity (HUF_PAIR + E8M0_SC8 + W2V6) ===",
          flush=True)

    # --- e8m0 triple convention + merged LUT slot staging on the real file ---
    triples = arc.v6_e8m0_triples()
    check("e8m0 triples == 28", len(triples) == 28, f"got {len(triples)}")
    n_e8 = sum(1 for c in arc.table_codec.values() if c == A.NC16_V6_TBL_CODEC_E8M0_SC8)
    check("e8m0 records == 84", n_e8 == 84, f"got {n_e8}")
    plan = arc._lut_slot_plan()
    trip_slots = [p for p in plan if len(p[0]) == 3]
    check("plan triple slots == 28", len(trip_slots) == 28, f"got {len(trip_slots)}")
    check("triple slot bytes == 4096", all(p[1] == 4096 for p in trip_slots))
    check("triple rel offsets {ctx0:0, ctx1:1024, w2:2048}",
          all(p[2] == {p[0][0]: 0, p[0][1]: 1024, p[0][2]: 2048} for p in trip_slots))

    def tbl_payload(tid):
        return arc.table_meta[tid] + bytes(arc.luts[tid][: arc.table_lut_bytes[tid]])

    # pick 3 experts in 3 different moe layers
    picks = []
    seen_layers = set()
    for i, ed in enumerate(arc.expert_toc):
        ml = int(ed.moe_idx)
        if ml in seen_layers:
            continue
        seen_layers.add(ml)
        picks.append(i)
        if len(picks) == 3:
            break
    check("picked 3 experts in distinct moe layers", len(picks) == 3, f"items={picks}")
    c6 = _parse_moe_constants(_read_decode_source())

    for i in picks:
        ed = arc.expert_toc[i]
        ml = int(ed.moe_idx)
        e = int(ed.expert_idx)
        real_layer = int(arc.hdr.moe_layer_map[ml])
        tag = f"L{ml}E{e}"
        foff = int(ed.file_offset)
        sh = A.Nc16ExpertSlabHdr.from_buffer_copy(arc.uring.read_bytes(foff, 640))
        check(f"{tag} slab magic", int(sh.magic) == A.NC16_SLAB_MAGIC, f"{int(sh.magic):#x}")
        na = int(sh.n_alive)
        flags = int(sh.flags)
        check(f"{tag} flags==0xcb (HUF_PAIR_W1|W2Z|SPLIT|SCALES_TANS|W2_PAGED4K)",
              flags == 0xCB, f"flags={flags:#x}")
        t0, t1, t2 = int(sh.tbl_w1_scale), int(sh.tbl_w1_scale_ctx1), int(sh.tbl_w2_scale)
        trip = [t for t in triples if t[0] == t0]
        check(f"{tag} tbl ids match an e8m0 triple",
              len(trip) == 1 and trip[0] == (t0, t1, t2), f"({t0},{t1},{t2})")
        check(f"{tag} tbl_w1_nib codec==HUF_PAIR",
              arc.table_codec.get(int(sh.tbl_w1_nib)) == A.NC16_V6_TBL_CODEC_HUF_PAIR,
              f"tbl_w1_nib={int(sh.tbl_w1_nib)}")

        # split extents: w1 extent then W2V6 header at 4k-aligned offset
        w1_ext = al(int(sh.payload_bytes), 4096)
        w2_off = foff + w1_ext
        check(f"{tag} w2 extent within slab",
              w2_off + 64 <= foff + int(ed.slab_bytes),
              f"w2_off={w2_off} slab_end={foff + int(ed.slab_bytes)}")
        w2h = A.Nc16V6W2Hdr.from_buffer_copy(arc.uring.read_bytes(w2_off, 64))
        check(f"{tag} W2V6 magic", int(w2h.magic) == A.NC16_V6_W2_MAGIC, f"{int(w2h.magic):#x}")
        check(f"{tag} w2 stream 4k aligned", int(w2h.stream_off) % 4096 == 0,
              f"stream_off={int(w2h.stream_off)}")
        check(f"{tag} w2 scales_codec==1 (tans)", int(w2h.scales_codec) == 1,
              f"codec={int(w2h.scales_codec)}")
        check(f"{tag} w2 header n_alive matches slab", int(w2h.n_alive) == na,
              f"{int(w2h.n_alive)} vs {na}")

        # rebuild tables from on-disk records
        ht = _rebuild_huf_pair_tbl(arc, int(sh.tbl_w1_nib))
        e0 = v6.rebuild_e8m0_sc8_table(tans, tbl_payload(t0))
        e1 = v6.rebuild_e8m0_sc8_table(tans, tbl_payload(t1))
        e2 = v6.rebuild_e8m0_sc8_table(tans, tbl_payload(t2))

        # --- w1 scales: file payload -> tANS decode -> compare vs reference ---
        w1sc = arc.uring.read_bytes(foff + int(sh.w1_scales_off), int(sh.w1_scales_len))
        w1s_rec = v6.decode_w1_scales_tans(tans, e0, e1, w1sc, na, int(sh.w1_base_e8m0))

        # --- w2 scales: file payload -> tANS decode -> raw [768,128] ---
        w2sc = arc.uring.read_bytes(w2_off + int(w2h.scales_off), int(w2h.scales_len))
        w2s_rec = v6.decode_w2_scales_tans(tans, e2, w2sc, 768 * 128)

        # --- reference re-pack from safetensors ground truth ---
        pref = f"layers.{real_layer}.experts.{e}"
        w1_raw = idx.read_bytes(f"{pref}.w1.weight")
        w1s_raw = idx.read_bytes(f"{pref}.w1.weight_scale")
        w2_raw = idx.read_bytes(f"{pref}.w2.weight")
        w2s_raw = idx.read_bytes(f"{pref}.w2.weight_scale")
        pk = v6.pack_expert_huf_pair(sfc, tans, ht, w1_raw, w1s_raw, w2_raw, w2s_raw,
                                     sc_tbls=(e0, e1, e2), compress_scales=True)
        check(f"{tag} n_alive matches re-pack", na == pk["n_alive"], f"{na} vs {pk['n_alive']}")
        check(f"{tag} w1 scales bit-exact vs re-pack",
              w1s_rec == pk["w1_scales_sorted_bytes"], f"{len(w1s_rec)}B")
        check(f"{tag} w2 scales bit-exact vs safetensors gt", w2s_rec == w2s_raw,
              f"{len(w2s_rec)}B")
        check(f"{tag} w2 scales == re-pack", w2s_rec == pk["w2_scales_bytes"])

        # --- w1 nibbles from the real file stream via the sfc decode ---
        w1_stream = arc.uring.read_bytes(foff + int(sh.w1_stream_off), int(sh.w1_stream_len))
        w1_gb = arc.uring.read_bytes(foff + int(sh.w1_grp_base_off), ((na + 63) // 64) * 4)
        w1s_arr = (ctypes.c_uint8 * len(w1s_rec)).from_buffer_copy(w1s_rec)
        w1_rec = (ctypes.c_uint8 * (na * 768))()
        rc = sfc.sfc_mx4_huf_pair_decode_w1(
            ctypes.byref(ht), na, 24, int(sh.w1_base_e8m0), w1s_arr,
            (ctypes.c_uint32 * ((na + 63) // 64)).from_buffer_copy(w1_gb),
            (ctypes.c_uint16 * (len(w1_stream) // 2)).from_buffer_copy(w1_stream),
            len(w1_stream) // 2, w1_rec)
        w1n_bytes = bytes(pk["_w1_nib"])
        sord = pk["_w1_sort_order"]
        expected = b"".join(w1n_bytes[int(sord[i]) * 768:(int(sord[i]) + 1) * 768]
                            for i in range(na))
        check(f"{tag} w1 nibbles bit-exact", rc == 0 and bytes(w1_rec) == expected,
              f"rc={rc} na={na}")

        # --- w2 nibbles from the real file stream (zskip path) ---
        col_dir = arc.uring.read_bytes(w2_off + int(w2h.col_dir_off), int(w2h.col_dir_len))
        check(f"{tag} col_dir len == 4352", int(w2h.col_dir_len) == 4352,
              f"{int(w2h.col_dir_len)}")
        grp64_off = (ctypes.c_uint32 * 64).from_buffer_copy(col_dir[:256])
        col_u16len = (ctypes.c_uint8 * 4096).from_buffer_copy(col_dir[256:256 + 4096])
        w2_stream = arc.uring.read_bytes(w2_off + int(w2h.stream_off), int(w2h.stream_len))
        w2_rec = (ctypes.c_uint8 * (768 * na))()
        rc = sfc.sfc_mx4_huf_pair_decode_w2_zskip(
            ctypes.byref(ht), (ctypes.c_uint8 * len(w2s_rec)).from_buffer_copy(w2s_rec),
            pk["_alive_idx"], na, int(w2h.base_e8m0), grp64_off, col_u16len,
            (ctypes.c_uint16 * (len(w2_stream) // 2)).from_buffer_copy(w2_stream),
            len(w2_stream) // 2, w2_rec)
        check(f"{tag} w2 nibbles bit-exact",
              rc == 0 and bytes(w2_rec) == bytes(pk["_w2_nib"][:768 * na]), f"rc={rc}")

        # --- merged-LUT staging equivalence: [ctx0|ctx1] == kernel 2048 B bind ---
        lut0 = bytes(arc.luts[t0][:1024])
        lut1 = bytes(arc.luts[t1][:1024])
        lut2 = bytes(arc.luts[t2][:1024])
        staged = lut0 + lut1 + lut2 + b"\x00" * 1024
        check(f"{tag} merged slot [ctx0|ctx1|w2|0] == 4096B", len(staged) == 4096)
        check(f"{tag} kernel w1 bind [0:2048] == ctx0|ctx1", staged[0:2048] == lut0 + lut1)
        check(f"{tag} kernel w2 bind [2048:4096] == w2|zero",
              staged[2048:3072] == lut2 and staged[3072:4096] == b"\x00" * 1024)

        # --- zskip CPU transpose equivalence: T[sb*768+row] == raw[row*128+sb] ---
        raw = w2s_rec
        xpose = bytearray(768 * 128)
        for row in range(768):
            for sb in range(128):
                xpose[sb * 768 + row] = raw[row * 128 + sb]
        # spot-check against the kernel address formula 768*scb_base + 768*sb + orig_row
        ok = all(xpose[sb * 768 + row] == raw[row * 128 + sb]
                 for row in (0, 1, 383, 767) for sb in (0, 1, 64, 127))
        check(f"{tag} zskip transpose formula spot-check", ok)
        # full bit-exact proof on real decoded scales: cpu mirror of the gpu
        # transpose kernel's pass-1/pass-2 index math vs the cpu reference.
        sim = _simulate_gpu_xpose(bytes(raw), 1, c6["kV6MoeXposeGridX"])
        check(f"{tag} gpu xpose kernel sim bit-exact vs cpu reference (real scales)",
              sim == bytes(xpose))

        del w1_raw, w2_raw, w1s_raw, w2s_raw, pk, ht, e0, e1, e2
        gc.collect()


# ---------------------------------------------------------------------------

def main() -> int:
    print(f"model: {MODEL}", flush=True)
    test_abi()
    test_probe_geometry()
    test_v6_moe_geometry()

    arc = Nc16Archive(MODEL, use_o_direct=False)
    check("archive version==6", arc.version == 6, f"v={arc.version}")
    check("dense toc count==1055", len(arc.dense_toc) == 1055, f"got {len(arc.dense_toc)}")
    sfc = v6.load_sfc()
    dwz = v6.load_dwz()
    tans = v6.load_tans()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)
    test_shk2_file_parity(arc, sfc, idx)
    test_dwz48_file_parity(arc, dwz, sfc, idx)
    test_v6_moe_file_parity(arc, sfc, tans, idx)
    idx.close()
    arc.close()

    print(f"\n==== summary: {len(PASS)} passed, {len(FAIL)} failed ====", flush=True)
    for f in FAIL:
        print(f"  FAILED: {f}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
