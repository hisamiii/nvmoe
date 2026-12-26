#!/usr/bin/env python3
"""cpu-only v6.nc16 file parity + abi + probe-geometry regression suite.

proves, with zero gpu/npu access:
  1. ctypes abi mirrors in engine/runtime_bridge.py match the compiled c++
     structs (sizes + key field offsets, cross-checked against a g++ offsetof
     program during the static audit)
  2. the probe workspace geometry fix in runtime/nc16_decode_step.cc: the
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


# ---------------------------------------------------------------------------
# 1. abi mirrors vs compiled c++ structs
# ---------------------------------------------------------------------------

def test_abi() -> None:
    print("\n=== 1. ctypes abi mirrors vs compiled c++ (g++ offsetof cross-check) ===", flush=True)
    check("sizeof(Nc16DenseLinDesc)==72", ctypes.sizeof(RB.Nc16DenseLinDesc) == 72,
          f"got {ctypes.sizeof(RB.Nc16DenseLinDesc)}")
    check("sizeof(Nc16DecodeKernels)==712", ctypes.sizeof(RB.Nc16DecodeKernels) == 712,
          f"got {ctypes.sizeof(RB.Nc16DecodeKernels)}")
    check("sizeof(Nc16WsLayout)==1104", ctypes.sizeof(RB.Nc16WsLayout) == 1104,
          f"got {ctypes.sizeof(RB.Nc16WsLayout)}")
    exp_k = {
        "k1_ksplit_combine": 568,
        "sfc_bf16_shk2_gemv": 672,
        "sfc_mx4_huf_pair_w1": 680,
        "sfc_mx4_huf_pair_w2_zskip": 688,
        "sfc_mx4_huf_pair_w2_rm": 696,
        "nc16_dwz48_w2_zskip": 704,
    }
    for f, off in exp_k.items():
        got = getattr(RB.Nc16DecodeKernels, f).offset
        check(f"kernels.{f} offset=={off}", got == off, f"got {got}")
    exp_w = {"streams": 0, "upd": 368, "k1_ks_partial": 896}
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


def test_probe_geometry() -> None:
    print("\n=== 2. probe ws geometry regression (2ecace42 wedge gate) ===", flush=True)
    src = (REPO / "runtime" / "nc16_decode_step.cc").read_text()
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

def main() -> int:
    print(f"model: {MODEL}", flush=True)
    test_abi()
    test_probe_geometry()

    arc = Nc16Archive(MODEL, use_o_direct=False)
    check("archive version==6", arc.version == 6, f"v={arc.version}")
    check("dense toc count==1055", len(arc.dense_toc) == 1055, f"got {len(arc.dense_toc)}")
    sfc = v6.load_sfc()
    dwz = v6.load_dwz()
    idx = v6.SafetensorsIndex(v6.DEFAULT_MODEL_DIR)
    test_shk2_file_parity(arc, sfc, idx)
    test_dwz48_file_parity(arc, dwz, sfc, idx)
    idx.close()
    arc.close()

    print(f"\n==== summary: {len(PASS)} passed, {len(FAIL)} failed ====", flush=True)
    for f in FAIL:
        print(f"  FAILED: {f}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
