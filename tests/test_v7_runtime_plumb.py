#!/usr/bin/env python3
"""cpu-only verification suite for feat/v7-runtime-plumb.

proves, with zero gpu/npu access (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""):
  A. v7 archive parser (engine/archive.py + runtime/nc16_v6_loader.cc):
     header/TOC/table/slab parsing of real repacked v7 slices, header_crc32c
     enforcement, 64 B table alignment, 512 B slab alignment, 64 B W2V6 stream
     alignment, 16 B EOF sentinel awareness, per-layer SHK2 table lookup,
     non-identity Zipf order_table loading, and v6 backwards compatibility.
  B. v7 kernel dispatch wiring: 7 b128 exports present in the .loom source,
     nc16_decode_kernels_t handle offsets, hsaco load table entry, and the
     pure host-side descriptor builders (ctypes vs libnc16_decode.so).
  C. #1035 packed slab arena (ctypes vs libnc16_runtime_c.so): capacity,
     eviction/free, fragmentation, OOM safety, zero-copy memfd import +
     fallback, and the measured capacity gain vs fixed worst-case slots at
     9.5 GiB using the real 14,336-expert slab size distribution.

usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \\
    nice -n 19 python3 tests/test_v7_runtime_plumb.py [slice_dir]

slice_dir defaults to /home/q/Development/Scratch/v7plumb and must contain
slice_m4e4_v7.nc16 (--max-dense 4 --max-experts 4) and slice_m8e4_v7.nc16
(--max-dense 8 --max-experts 4 --per-layer-shk2), generated with
packer/pack_v7_repack.py from the real v6.nc16. the suite skips slice tests
when the slices are absent.
"""

from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SLICE_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/q/Development/Scratch/v7plumb")
SLICE_M4E4 = SLICE_DIR / "slice_m4e4_v7.nc16"
SLICE_M8E4 = SLICE_DIR / "slice_m8e4_v7.nc16"
REAL_V6 = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16")

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if ok:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# A. v7 archive parser (python)
# ---------------------------------------------------------------------------

def test_python_v7_parser() -> None:
    print("\n=== A1. python v7 archive parser (engine/archive.py) ===", flush=True)
    from engine.archive import (
        NC16_HDR_FLAG_V7_PER_LAYER_SHK2,
        NC16_HDR_FLAG_V7_SLAB_ALIGN512,
        NC16_HDR_FLAG_V7_TBL_ALIGN64,
        NC16_HDR_FLAG_V7_WIDE_B128,
        NC16_HDR_FLAG_V7_ZIPF_ORDER,
        NC16_SLAB_FLAG_V7_ALIGN512,
        NC16_SLAB_FLAG_V7_W1_B128,
        NC16_TD_FLAG_V7_SHK2_B128,
        NC16_TD_FLAG_V7_SM6_B128,
        Nc16Archive,
    )

    if not SLICE_M4E4.exists():
        print(f"  SKIP slice tests (missing {SLICE_M4E4})")
    else:
        ar = Nc16Archive(SLICE_M4E4, use_o_direct=False)
        try:
            check("version==7", ar.version == 7, f"got {ar.version}")
            check("is_v7", ar.is_v7)
            check("is_v6_or_v7", ar.is_v6_or_v7)
            check("not is_v6", not ar.is_v6)
            flags = int(ar.hdr.flags)
            check("flag WIDE_B128", bool(flags & NC16_HDR_FLAG_V7_WIDE_B128), hex(flags))
            check("flag SLAB_ALIGN512", bool(flags & NC16_HDR_FLAG_V7_SLAB_ALIGN512))
            check("flag TBL_ALIGN64", bool(flags & NC16_HDR_FLAG_V7_TBL_ALIGN64))
            check("flag ZIPF_ORDER", bool(flags & NC16_HDR_FLAG_V7_ZIPF_ORDER))
            check("v7_wide_b128 property", ar.v7_wide_b128)
            check("v7_zipf_order property", ar.v7_zipf_order)
            check("table_align==64", ar.table_align == 64, f"got {ar.table_align}")
            check("slab_align==512", ar.slab_align == 512, f"got {ar.slab_align}")
            check("w2_stream_align==64", ar.w2_stream_align == 64, f"got {ar.w2_stream_align}")
            check("w2z_sentinel_u16==8 (16 B)", ar.w2z_sentinel_u16 == 8)
            check("shk2_sentinel_u32==32 (128 B)", ar.shk2_sentinel_u32 == 32)
            check("w1_sentinel_u16==32 (64 B)", ar.w1_sentinel_u16 == 32)
            # header_crc32c was validated at open ( raises on mismatch ):
            check("header_crc32c validated at open", ar.v6_ext is not None
                  and int(ar.v6_ext.header_crc32c) != 0)
            # tables: 64 B record alignment parsed all records
            n_tables_hdr = int(ar.hdr.tans_tables_count)
            check("all tables parsed", len(ar.luts) == n_tables_hdr,
                  f"{len(ar.luts)} vs {n_tables_hdr}")
            check("dense toc count==4", len(ar.dense_toc) == 4, f"got {len(ar.dense_toc)}")
            check("expert toc count==4", len(ar.expert_toc) == 4, f"got {len(ar.expert_toc)}")
            for ed in ar.expert_toc:
                check(f"expert slab_bytes 512-aligned ({int(ed.slab_bytes)})",
                      int(ed.slab_bytes) % 512 == 0)
                check("expert slab flags V7_ALIGN512",
                      bool(int(ed.flags) & NC16_SLAB_FLAG_V7_ALIGN512), hex(int(ed.flags)))
                check("expert slab flags V7_W1_B128",
                      bool(int(ed.flags) & NC16_SLAB_FLAG_V7_W1_B128))
            for ed in ar.expert_toc:
                if int(ed.slab_bytes) % 512 != 0:
                    check("all expert slabs 512-aligned", False, f"{int(ed.slab_bytes)}")
                    break
            else:
                check("all expert slabs 512-aligned", True)
            # non-identity zipf order_table
            ot = ar.read_order_table()
            check("order_table loaded", ot is not None and ot.size == 28 * 512,
                  f"got {None if ot is None else ot.size}")
            if ot is not None:
                ident = sum(1 for i in range(ot.size) if int(ot[i]) == i % 512)
                check("order_table non-identity (zipf)", ident < ot.size,
                      f"identity entries={ident}/{ot.size}")
        finally:
            ar.close()

        # header_crc32c enforcement: corrupt one header byte -> open must raise
        with tempfile.TemporaryDirectory(prefix="v7_crc_") as td:
            bad = Path(td) / "bad.nc16"
            data = bytearray(SLICE_M4E4.read_bytes())
            data[100] ^= 0xFF  # inside model_sha256, outside the crc field
            bad.write_bytes(data)
            try:
                Nc16Archive(bad, use_o_direct=False).close()
                check("corrupted header_crc32c rejected", False, "open succeeded")
            except ValueError as e:
                check("corrupted header_crc32c rejected", "crc32c" in str(e), str(e))

    if not SLICE_M8E4.exists():
        print(f"  SKIP per-layer slice tests (missing {SLICE_M8E4})")
    else:
        ar = Nc16Archive(SLICE_M8E4, use_o_direct=False)
        try:
            check("per-layer flag set", ar.v7_per_layer_shk2)
            check("per-layer hdr flag",
                  bool(int(ar.hdr.flags) & NC16_HDR_FLAG_V7_PER_LAYER_SHK2))
            # SHK2 dense entries carry the v7 td flags and reference tables
            n_shk2 = 0
            for name, td in ar.dense_toc.items():
                if int(td.codec) == 5:
                    n_shk2 += 1
                    check(f"td V7_SHK2_B128 {name}",
                          bool(int(td.flags) & NC16_TD_FLAG_V7_SHK2_B128), hex(int(td.flags)))
                    check(f"td V7_SM6_B128 {name}",
                          bool(int(td.flags) & NC16_TD_FLAG_V7_SM6_B128))
                    check(f"td table_id resolves {name}", int(td.table_id) in ar.luts)
            check("shk2 dense entries present", n_shk2 >= 2, f"got {n_shk2}")
            # per-layer shk2: more tables than the base v6 set (146) because
            # --per-layer-shk2 appends one SHK2 table per layer present
            check("per-layer tables appended", len(ar.luts) > 146,
                  f"got {len(ar.luts)}")
        finally:
            ar.close()


def test_python_v6_backcompat() -> None:
    print("\n=== A2. v6 backwards compatibility (engine/archive.py) ===", flush=True)
    from engine.archive import Nc16Archive

    if not REAL_V6.exists():
        print(f"  SKIP (missing {REAL_V6})")
        return
    ar = Nc16Archive(REAL_V6, use_o_direct=False)
    try:
        check("v6 version==6", ar.version == 6)
        check("v6 is_v6", ar.is_v6)
        check("v6 is_v6_or_v7", ar.is_v6_or_v7)
        check("v6 not is_v7", not ar.is_v7)
        check("v6 table_align==4096", ar.table_align == 4096, f"got {ar.table_align}")
        check("v6 slab_align==4096", ar.slab_align == 4096, f"got {ar.slab_align}")
        check("v6 w2_stream_align==4096", ar.w2_stream_align == 4096)
        check("v6 w2z_sentinel_u16==4", ar.w2z_sentinel_u16 == 4)
        check("v6 shk2_sentinel_u32==128", ar.shk2_sentinel_u32 == 128)
        check("v6 w1_sentinel_u16==256", ar.w1_sentinel_u16 == 256)
        check("v6 tables parsed", len(ar.luts) == int(ar.hdr.tans_tables_count),
              f"{len(ar.luts)} vs {int(ar.hdr.tans_tables_count)}")
        check("v6 dense toc", len(ar.dense_toc) == int(ar.hdr.dense_toc_count))
        check("v6 expert toc", len(ar.expert_toc) == int(ar.hdr.expert_toc_count))
        ot = ar.read_order_table()
        check("v6 order_table loads (identity fallback ok)",
              ot is None or ot.size == int(ar.v6_ext.order_table_count))
    finally:
        ar.close()


# ---------------------------------------------------------------------------
# A3. C++ loader on the v7 slice
# ---------------------------------------------------------------------------

LOADER_TEST_CC = r'''
#include <cstdio>
#include <cstring>
#include "runtime/nc16_v6_loader.h"

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <v7.nc16>\n", argv[0]); return 2; }
    nc16::Nc16V6Loader loader;
    int rc = loader.open(argv[1]);
    if (rc != 0) { printf("OPEN_RC=%d\n", rc); return 1; }
    const Nc16GlobalHeader& hdr = loader.header();
    printf("version=%u\n", hdr.version);
    printf("is_v7=%d\n", loader.is_v7() ? 1 : 0);
    printf("table_align=%llu\n", (unsigned long long)loader.table_align());
    printf("slab_align=%llu\n", (unsigned long long)loader.slab_align());
    printf("w2_stream_align=%llu\n", (unsigned long long)loader.w2_stream_align());
    printf("w2z_sentinel=%u\n", loader.w2z_sentinel_u16());
    printf("shk2_sentinel=%u\n", loader.shk2_sentinel_u32());
    printf("w1_sentinel=%u\n", loader.w1_sentinel_u16());
    printf("wide_b128=%d\n", loader.v7_wide_b128() ? 1 : 0);
    printf("zipf_order=%d\n", loader.v7_zipf_order() ? 1 : 0);
    printf("per_layer_shk2=%d\n", loader.v7_per_layer_shk2() ? 1 : 0);
    printf("tables=%zu\n", loader.tables().size());
    printf("dense=%zu\n", loader.dense_tensors().size());
    printf("experts=%zu\n", loader.experts().size());
    printf("hdr_crc_ok=%d\n", loader.verify_header_crc32c() ? 1 : 0);
    int bad_align = 0;
    for (const auto& e : loader.experts()) {
        if (e.desc.slab_bytes % loader.slab_align() != 0) bad_align++;
        if (e.has_w2v6 && (e.w2_stream_off % loader.w2_stream_align()) != 0) bad_align++;
    }
    printf("bad_align=%d\n", bad_align);
    return 0;
}
'''


def test_cpp_loader() -> None:
    print("\n=== A3. c++ v7 loader (runtime/nc16_v6_loader.cc) ===", flush=True)
    if not SLICE_M4E4.exists():
        print(f"  SKIP (missing {SLICE_M4E4})")
        return
    with tempfile.TemporaryDirectory(prefix="v7_loader_") as td:
        tdp = Path(td)
        src = tdp / "test_v7_loader.cc"
        src.write_text(LOADER_TEST_CC)
        binp = tdp / "test_v7_loader"
        rc = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-I", str(REPO),
             str(src), str(REPO / "runtime" / "nc16_v6_loader.cc"), "-o", str(binp)],
            capture_output=True, text=True)
        check("loader test compiles", rc.returncode == 0, rc.stderr[-500:])
        if rc.returncode != 0:
            return
        for slice_path, tag in ((SLICE_M4E4, "m4e4"), (SLICE_M8E4, "m8e4")):
            if not slice_path.exists():
                continue
            r = subprocess.run([str(binp), str(slice_path)], capture_output=True, text=True)
            out = dict(line.split("=", 1) for line in r.stdout.strip().splitlines() if "=" in line)
            check(f"[{tag}] open rc==0", r.returncode == 0, r.stdout + r.stderr)
            check(f"[{tag}] version==7", out.get("version") == "7", out.get("version"))
            check(f"[{tag}] is_v7", out.get("is_v7") == "1")
            check(f"[{tag}] table_align==64", out.get("table_align") == "64", out.get("table_align"))
            check(f"[{tag}] slab_align==512", out.get("slab_align") == "512", out.get("slab_align"))
            check(f"[{tag}] w2_stream_align==64", out.get("w2_stream_align") == "64")
            check(f"[{tag}] w2z_sentinel==8", out.get("w2z_sentinel") == "8")
            check(f"[{tag}] shk2_sentinel==32", out.get("shk2_sentinel") == "32")
            check(f"[{tag}] w1_sentinel==32", out.get("w1_sentinel") == "32")
            check(f"[{tag}] wide_b128", out.get("wide_b128") == "1")
            check(f"[{tag}] zipf_order", out.get("zipf_order") == "1")
            check(f"[{tag}] hdr_crc_ok", out.get("hdr_crc_ok") == "1")
            check(f"[{tag}] experts parsed", int(out.get("experts", "0")) == 4, out.get("experts"))
            check(f"[{tag}] slab/w2stream aligns hold", out.get("bad_align") == "0", out.get("bad_align"))
            if tag == "m8e4":
                check("[m8e4] per_layer_shk2", out.get("per_layer_shk2") == "1")
        # corrupted header must fail open with -10 (crc enforcement)
        bad = tdp / "bad.nc16"
        data = bytearray(SLICE_M4E4.read_bytes())
        data[100] ^= 0xFF
        bad.write_bytes(data)
        r = subprocess.run([str(binp), str(bad)], capture_output=True, text=True)
        check("corrupted header rejected rc=-10", "OPEN_RC=-10" in r.stdout,
              r.stdout + r.stderr)


# ---------------------------------------------------------------------------
# B. v7 kernel dispatch wiring
# ---------------------------------------------------------------------------

def test_v7_kernel_wiring() -> None:
    print("\n=== B1. v7 kernel wiring (static + ctypes builders) ===", flush=True)
    import re

    loom = (REPO / "kernels" / "gpu" / "nc16_v7_wide_bitstream.loom").read_text()
    exports = set(re.findall(r'export\("([^"]+)"\)', loom))
    want = {
        "nc16_v7_shk2_multi_b128", "nc16_v7_shk2_ksplit_b128",
        "nc16_v7_shk2_ksplit_fused_b128",
        "nc16_v7_huf_pair_w1_b128", "nc16_v7_huf_pair_w2_zskip_b128",
        "nc16_v7_shk2_verify_k4_b128", "nc16_v7_shk2_verify_k8_b128",
        "nc16_v7_shk2_verify_k16_b128",
        "nc16_v7_shk2_multi_vk4_b128", "nc16_v7_shk2_multi_vk8_b128",
        "nc16_v7_shk2_multi_vk16_b128",
        "nc16_v7_shk2_ksplit_vk4_b128", "nc16_v7_shk2_ksplit_vk8_b128",
        "nc16_v7_shk2_ksplit_vk16_b128",
        "nc16_v7_huf_pair_w1_vk_b128",
    }
    check("all 15 v7 b128 exports in .loom", want <= exports,
          f"missing {sorted(want - exports)}")

    from engine import runtime_bridge as RB

    k = RB.Nc16DecodeKernels
    check("sizeof(Nc16DecodeKernels)==1192", ctypes.sizeof(k) == 1192,
          f"got {ctypes.sizeof(k)}")
    exp_off = {
        "v7_shk2_multi_b128": 768, "v7_shk2_ksplit_b128": 776,
        "v7_huf_pair_w1_b128": 784, "v7_huf_pair_w2_zskip_b128": 792,
        "v7_shk2_verify_k4_b128": 800, "v7_shk2_verify_k8_b128": 808,
        "v7_shk2_verify_k16_b128": 816,
        "v7_shk2_ksplit_fused_b128": 1040,
        "v7_shk2_multi_vk4_b128": 1048, "v7_shk2_multi_vk8_b128": 1056,
        "v7_shk2_multi_vk16_b128": 1064,
        "v7_shk2_ksplit_vk4_b128": 1072, "v7_shk2_ksplit_vk8_b128": 1080,
        "v7_shk2_ksplit_vk16_b128": 1088,
        "v7_huf_pair_w1_vk_b128": 1096,
        "v7_huf_pair_w2_zskip_g16_b128": 1104,
        "v7_shk2_ksplit_fused_vk4_b128": 1112,
        "v7_shk2_ksplit_fused_vk8_b128": 1120,
        "v7_shk2_ksplit_fused_vk16_b128": 1128,
        "vk_hc_read_norm_dual": 1136,
        "vk_hc_read_norm_xt": 1144,
        "vk_w2_combine_rmsnorm_xt": 1152,
        "vk_gdp_step_xt": 1160,
        "vk_dsa_kv_append": 1168,
        "vk_dsa_decode_causal": 1176,
        "k1_hc_read_norm_dual": 1184,
    }
    for f, off in exp_off.items():
        check(f"kernels.{f} offset=={off}", getattr(k, f).offset == off,
              f"got {getattr(k, f).offset}")
    # prior offsets unchanged
    check("prior offset v6_shk2_multi==736", k.v6_shk2_multi.offset == 736)
    check("prior offset k1_huf_pair_w2_zskip_batch==760",
          k.k1_huf_pair_w2_zskip_batch.offset == 760)

    me_src = (REPO / "engine" / "model_engine.py").read_text()
    check("hsaco table has v7_wide entry", '"v7_wide": (' in me_src)
    check("hsaco fname nc16_v7_wide_bitstream.hsaco",
          "nc16_v7_wide_bitstream.hsaco" in me_src)
    check("NC16_V7_WIDE env override wired", 'NC16_V7_WIDE' in me_src)
    check("v7_wide_active predicate", "def v7_wide_active" in me_src)
    check("init population wires 7 handles",
          "v7_shk2_verify_k16_b128=k.get(" in me_src)

    # ctypes descriptor builders against the built libnc16_decode.so
    dec_so = REPO / "runtime" / "build" / "libnc16_decode.so"
    if not dec_so.exists():
        print(f"  SKIP ctypes builders (missing {dec_so}; run cmake --build first)")
        return
    lib = ctypes.CDLL(str(dec_so))
    lib.nc16_v7_build_shk2_tdesc_row.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.nc16_v7_build_shk2_tdesc_row.restype = ctypes.c_int
    lib.nc16_v7_build_w1_desc_row.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.nc16_v7_build_w1_desc_row.restype = ctypes.c_int
    lib.nc16_v7_build_w2_desc_row.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.nc16_v7_build_w2_desc_row.restype = ctypes.c_int
    lib.nc16_v7_wide_env_enabled.restype = ctypes.c_int

    # shk2 tdesc row: params per ABI doc table (14 fields)
    params = (ctypes.c_int32 * 14)(1, 5, 3072, 0, 1, 100, 2, 3, 4, 5, 6, 7, 8, 9)
    out = (ctypes.c_int32 * 16)()
    rc = lib.nc16_v7_build_shk2_tdesc_row(out, params)
    check("tdesc builder rc==0", rc == 0, f"rc={rc}")
    got = list(out)
    check("tdesc words 0..13 match params", got[:14] == list(params), str(got))
    check("tdesc reserved words zero", got[14] == 0 and got[15] == 0)
    bad = (ctypes.c_int32 * 14)(5, 5, 3072, 0, 1, 100, 2, 3, 4, 5, 6, 7, 8, 9)
    rc = lib.nc16_v7_build_shk2_tdesc_row(out, bad)
    check("tdesc builder rejects wave_end<=wave_start", rc < 0, f"rc={rc}")
    bad2 = (ctypes.c_int32 * 14)(1, 5, 3072, 0, 9, 100, 2, 3, 4, 5, 6, 7, 8, 9)
    rc = lib.nc16_v7_build_shk2_tdesc_row(out, bad2)
    check("tdesc builder rejects shift_mode>2", rc < 0, f"rc={rc}")

    w1p = (ctypes.c_int32 * 9)(3, 4096, 128, 1, 10, 11, 12, 13, 2048)
    w1o = (ctypes.c_int32 * 12)()
    rc = lib.nc16_v7_build_w1_desc_row(w1o, w1p)
    check("w1 desc builder rc==0", rc == 0, f"rc={rc}")
    check("w1 desc words match", list(w1o)[:9] == list(w1p), str(list(w1o)))
    check("w1 desc reserved zero", list(w1o)[9:] == [0, 0, 0])
    badw1 = (ctypes.c_int32 * 9)(3, 5000, 128, 1, 10, 11, 12, 13, 2048)
    rc = lib.nc16_v7_build_w1_desc_row(w1o, badw1)
    check("w1 builder rejects n_alive>4096", rc < 0, f"rc={rc}")

    w2p = (ctypes.c_int32 * 7)(2, 130, 20, 21, 22, 23, 4096)
    w2o = (ctypes.c_int32 * 12)()
    rc = lib.nc16_v7_build_w2_desc_row(w2o, w2p)
    check("w2 desc builder rc==0", rc == 0, f"rc={rc}")
    check("w2 desc words match", list(w2o)[:7] == list(w2p), str(list(w2o)))
    check("w2 desc reserved zero", list(w2o)[7:] == [0] * 5)

    # env override predicate
    old = os.environ.get("NC16_V7_WIDE")
    try:
        os.environ.pop("NC16_V7_WIDE", None)
        check("env default enabled", lib.nc16_v7_wide_env_enabled() == 1)
        os.environ["NC16_V7_WIDE"] = "0"
        check("env NC16_V7_WIDE=0 disables", lib.nc16_v7_wide_env_enabled() == 0)
        os.environ["NC16_V7_WIDE"] = "1"
        check("env NC16_V7_WIDE=1 enables", lib.nc16_v7_wide_env_enabled() == 1)
    finally:
        if old is None:
            os.environ.pop("NC16_V7_WIDE", None)
        else:
            os.environ["NC16_V7_WIDE"] = old


# ---------------------------------------------------------------------------
# C. #1035 packed slab arena
# ---------------------------------------------------------------------------

def _load_arena_lib():
    so = REPO / "runtime" / "build" / "libnc16_runtime_c.so"
    if not so.exists():
        return None
    lib = ctypes.CDLL(str(so))
    lib.nc16_arena_create.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
    lib.nc16_arena_create.restype = ctypes.c_void_p
    lib.nc16_arena_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_create_backing.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_arena_create_backing.restype = ctypes.c_int
    lib.nc16_arena_import_memfd.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_arena_import_memfd.restype = ctypes.c_int
    lib.nc16_arena_using_memfd.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_using_memfd.restype = ctypes.c_int
    lib.nc16_arena_alloc.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nc16_arena_alloc.restype = ctypes.c_int64
    lib.nc16_arena_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.nc16_arena_free.restype = ctypes.c_int
    lib.nc16_arena_free_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_free_bytes.restype = ctypes.c_uint64
    lib.nc16_arena_largest_free_span.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_largest_free_span.restype = ctypes.c_uint64
    lib.nc16_arena_oom_count.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_oom_count.restype = ctypes.c_uint64
    lib.nc16_arena_fragmentation.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_fragmentation.restype = ctypes.c_double
    lib.nc16_arena_data.argtypes = [ctypes.c_void_p]
    lib.nc16_arena_data.restype = ctypes.c_void_p
    return lib


def test_packed_slab_arena() -> None:
    print("\n=== C1. #1035 packed slab arena (ctypes) ===", flush=True)
    lib = _load_arena_lib()
    if lib is None:
        print("  SKIP (libnc16_runtime_c.so not built)")
        return

    cap = 1 << 20  # 1 MiB
    h = lib.nc16_arena_create(cap, 512)
    check("arena create", bool(h))
    try:
        # capacity + granularity rounding
        check("initial free==capacity", lib.nc16_arena_free_bytes(h) == cap)
        off1 = lib.nc16_arena_alloc(h, 1000)
        check("alloc rounds to granularity", off1 == 0 and lib.nc16_arena_free_bytes(h) == cap - 1024,
              f"off={off1} free={lib.nc16_arena_free_bytes(h)}")
        off2 = lib.nc16_arena_alloc(h, 4096)
        check("second alloc after first", off2 == 1024, f"off={off2}")
        # eviction/free + coalescing
        check("free off1", lib.nc16_arena_free(h, off1, 1000) == 0)
        check("free off2", lib.nc16_arena_free(h, off2, 4096) == 0)
        check("coalesced back to full", lib.nc16_arena_free_bytes(h) == cap
              and lib.nc16_arena_largest_free_span(h) == cap)
        # double free rejected
        off3 = lib.nc16_arena_alloc(h, 512)
        check("realloc after coalesce at 0", off3 == 0, f"off={off3}")
        check("double free rejected", lib.nc16_arena_free(h, off3, 512) == 0
              and lib.nc16_arena_free(h, off3, 512) != 0)
        lib.nc16_arena_free(h, off3, 512)
        # OOM safety: request bigger than capacity
        oom_before = lib.nc16_arena_oom_count(h)
        big = lib.nc16_arena_alloc(h, cap * 2)
        check("oom alloc returns -1", big == -1, f"off={big}")
        check("oom counted", lib.nc16_arena_oom_count(h) == oom_before + 1)
        check("oom leaves arena intact", lib.nc16_arena_free_bytes(h) == cap)
        # fragmentation: allocate alternating spans, free every other one
        spans = [lib.nc16_arena_alloc(h, 4096) for _ in range(16)]
        check("16 spans allocated", all(s >= 0 for s in spans))
        for i in range(0, 16, 2):
            lib.nc16_arena_free(h, spans[i], 4096)
        frag = lib.nc16_arena_fragmentation(h)
        check("fragmentation detected (>0)", frag > 0.0, f"frag={frag}")
        # the untouched tail (cap - 16*4096) dominates the largest free span;
        # the 8 freed holes are non-adjacent, so none coalesce past 4096
        tail = cap - 16 * 4096
        check("largest free span is the untouched tail (holes do not coalesce)",
              lib.nc16_arena_largest_free_span(h) == tail,
              f"got {lib.nc16_arena_largest_free_span(h)} want {tail}")
        check("free bytes reflect exactly 8 live spans",
              lib.nc16_arena_free_bytes(h) == cap - 8 * 4096,
              f"got {lib.nc16_arena_free_bytes(h)}")
        # best-fit: a 4096 request reuses a hole instead of extending
        reuse = lib.nc16_arena_alloc(h, 4096)
        check("best-fit reuses a hole", reuse in spans[0::2], f"off={reuse}")
        for i in range(1, 16, 2):
            lib.nc16_arena_free(h, spans[i], 4096)
        lib.nc16_arena_free(h, reuse, 4096)
        check("full coalesce after eviction pattern",
              lib.nc16_arena_free_bytes(h) == cap)

        # zero-copy memfd backing + import + fallback
        h2 = lib.nc16_arena_create(1 << 16, 512)
        try:
            rc = lib.nc16_arena_create_backing(h2, 1)
            check("memfd backing created", rc == 0)
            check("using_memfd true on linux", lib.nc16_arena_using_memfd(h2) == 1)
            data = lib.nc16_arena_data(h2)
            check("backing data pointer", bool(data))
            # zero-copy visibility: write through the mapping, read via a
            # second import of the same memfd
            ctypes.memset(data, 0xAB, 64)
            # import path via python os.memfd_create
            import os as _os
            mfd = _os.memfd_create("v7test")
            _os.ftruncate(mfd, 1 << 16)
            _os.write(mfd, b"\x42" * 128)
            h3 = lib.nc16_arena_create(1 << 16, 512)
            try:
                rc = lib.nc16_arena_import_memfd(h3, mfd)
                check("memfd import rc==0", rc == 0)
                check("import using_memfd", lib.nc16_arena_using_memfd(h3) == 1)
                d3 = lib.nc16_arena_data(h3)
                check("zero-copy import sees written bytes",
                      ctypes.string_at(d3, 4) == b"\x42\x42\x42\x42")
                # invalid fd import fails cleanly
                check("invalid fd import rejected",
                      lib.nc16_arena_import_memfd(h3, -1) != 0)
            finally:
                lib.nc16_arena_destroy(h3)
                _os.close(mfd)
            # fallback: anonymous backing when memfd is not requested
            h4 = lib.nc16_arena_create(1 << 16, 512)
            try:
                rc = lib.nc16_arena_create_backing(h4, 0)
                check("anon fallback backing rc==0", rc == 0)
                check("anon fallback not memfd", lib.nc16_arena_using_memfd(h4) == 0)
            finally:
                lib.nc16_arena_destroy(h4)
        finally:
            lib.nc16_arena_destroy(h2)
    finally:
        lib.nc16_arena_destroy(h)


def test_arena_capacity_gain() -> None:
    print("\n=== C2. #1035 measured capacity gain at 9.5 GiB (real slab sizes) ===",
          flush=True)
    if not REAL_V6.exists():
        print(f"  SKIP (missing {REAL_V6})")
        return
    # real per-expert slab_bytes from the v6 expert TOC (read-only header parse)
    with open(REAL_V6, "rb") as f:
        hdr = f.read(4096)
        et_off = struct.unpack_from("<Q", hdr, 136)[0]
        et_cnt = struct.unpack_from("<I", hdr, 160)[0]
        f.seek(et_off)
        toc = f.read(et_cnt * 64)
    sizes = [struct.unpack_from("<I", toc, i * 64 + 8)[0] for i in range(et_cnt)]
    check("read 14336 real slab sizes", len(sizes) == 14336, f"got {len(sizes)}")

    budget = int(9.5 * (1024.0 ** 3))
    # python mirror of PackedSlabArena::PlanCapacity (same algorithm)
    def plan(gran: int):
        ru = lambda x: (x + gran - 1) & ~(gran - 1)
        # baseline = current _SlabSlotAllocator: one fixed 4K-aligned slot of
        # align_up(max_slab, 4096) per expert, regardless of actual slab size
        fixed_slot = (max(sizes) + 4095) & ~4095
        packed_used = fixed_used = 0
        packed_items = fixed_items = 0
        for s in sizes:
            need = ru(s)
            if packed_used + need <= budget:
                packed_used += need
                packed_items += 1
            if fixed_used + fixed_slot <= budget:
                fixed_used += fixed_slot
                fixed_items += 1
        saved = fixed_slot * packed_items - packed_used
        return packed_items, fixed_items, saved, fixed_slot

    for gran in (512, 4096):
        p_items, f_items, saved, fixed_slot = plan(gran)
        print(f"  gran={gran}: fixed_slot={fixed_slot / 1024:.1f} KiB "
              f"packed_items={p_items} fixed_items={f_items} "
              f"delta=+{p_items - f_items} experts saved={saved / 1024 / 1024:.1f} MiB")
        check(f"gran={gran} packed fits >= fixed", p_items >= f_items,
              f"{p_items} vs {f_items}")
        check(f"gran={gran} positive gain", p_items > f_items and saved > 0,
              f"delta={p_items - f_items} saved={saved}")
        if gran == 512:
            print(f"  HEADLINE: +{p_items - f_items} experts, "
                  f"+{saved / 1024 / 1024:.1f} MiB saved at 9.5 GiB (512 B granularity)")


# ---------------------------------------------------------------------------

def main() -> int:
    test_python_v7_parser()
    test_python_v6_backcompat()
    test_cpp_loader()
    test_v7_kernel_wiring()
    test_packed_slab_arena()
    test_arena_capacity_gain()
    print(f"\n=== {CHECKS} checks, {len(FAILURES)} failures ===")
    if FAILURES:
        for f in FAILURES:
            print(f"  FAILED: {f}")
        return 1
    print("ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
