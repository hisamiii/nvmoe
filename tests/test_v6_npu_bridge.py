#!/usr/bin/env python3
"""CPU-only verification suite for the v6.np16 NPU prefill -> GPU v6 decode bridge.

Covers (no /dev/kfd, no /dev/dri/render*, no /dev/accel/accel0 is ever opened):
  1. Handoff wire layout + HandoffHeader ABI (256 B) and section alignment.
  2. Bit-exact serialize/deserialize round-trip of the FD-isolated handoff:
     final 3-stream hidden + 32-layer GDP FP32 recurrent state + 8-layer DSA
     FP8 KV pages + prompt position + last-token logits; CRC corruption detected.
  3. v6 .nc16 native TOC/metadata parsing via the C++ zero-CPU ring probe
     (nc16_zcpu_probe_file_path): version detect, NCV6 codec-table counts
     (SHK2 / HUF_PAIR / E8M0_SC8 / BFK2_V5), dense codec counts (SHK2_4W /
     DWZ-48 / HUF_PAIR / Penumbra), and v6 slab-flag counts (SPLIT_W1W2 /
     W2_PAGED4K / SCALES_TANS). Tested on a synthetic in-memory v6 file and,
     when present, the real v6.nc16 + v5.nc16 (v5 kept working).
  4. #1011 cold_active cascade gate logic (nc16_zcpu_cold_active).
  5. Real expert-slab extent lookup (nc16_zcpu_expert_extent_path): v6 split
     w1/w2 extents vs v5 contiguous slabs (real files when present).
  6. FD-isolation guard: /dev/kfd and /dev/accel/accel0 never coexist in one
     process (mocked violation detection + clean scans).
  7. prefill_backend auto|npu|gpu resolution matrix (backward-compatible).
  8. FD-isolated subprocess handoff over a zero-copy memfd with a mock NPU
     child: parent never holds an accel/kfd fd, child exits cleanly, and the
     state round-trips bit-exact.
  9. NemoChonkEngine.import_handoff_state bit-exactness on the cpu_mock backend
     (streams + 32L GDP FP32 round-trip through the engine's own serializer).

Run: python3 tests/test_v6_npu_bridge.py   (exit 0 = all pass)
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import struct
import sys
import tempfile
from unittest import mock

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from engine import npu_prefill_bridge as B

ZCPU_SO = ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"
REAL_V6 = pathlib.Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16"
)
REAL_V5 = pathlib.Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16"
)

_FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        _FAILURES.append(name)


def device_fds():
    out = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if any(d in t for d in ("/dev/kfd", "/dev/dri", "/dev/accel")):
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# ctypes mirrors of the C ABI (must match runtime/npu_zero_cpu_ring.h).
# ---------------------------------------------------------------------------
class ZcpuFileInfo(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32), ("n_layers", ctypes.c_uint32),
        ("n_moe_layers", ctypes.c_uint32), ("n_experts", ctypes.c_uint32),
        ("dense_toc_count", ctypes.c_uint32), ("expert_toc_count", ctypes.c_uint32),
        ("tans_tables_count", ctypes.c_uint32), ("total_file_bytes", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("v6_n_shk2_tables", ctypes.c_uint32), ("v6_n_huf_pair_tables", ctypes.c_uint32),
        ("v6_n_e8m0_sc8_tables", ctypes.c_uint32), ("v6_n_bfk2_v5_tables", ctypes.c_uint32),
        ("v6_n_shk2_4w", ctypes.c_uint32), ("v6_n_dwz48", ctypes.c_uint32),
        ("v6_n_huf_pair_w1", ctypes.c_uint32), ("v6_n_huf_pair_w2z", ctypes.c_uint32),
        ("v6_n_huf_pair_w2rm", ctypes.c_uint32), ("v6_n_penumbra", ctypes.c_uint32),
        ("v6_lmhead_external", ctypes.c_uint32), ("v6_n_split_w1w2", ctypes.c_uint32),
        ("v6_n_w2_paged4k", ctypes.c_uint32), ("v6_n_w2_chunked", ctypes.c_uint32),
        ("v6_n_scales_tans", ctypes.c_uint32), ("v6_n_huf_pair_w1_slabs", ctypes.c_uint32),
        ("v6_n_huf_pair_w2z_slabs", ctypes.c_uint32), ("v6_n_huf_pair_w2rm_slabs", ctypes.c_uint32),
        ("v5_n_w1_quad8", ctypes.c_uint32), ("v5_n_w2_zskip_1l", ctypes.c_uint32),
        ("v5_n_w2_rowmajor", ctypes.c_uint32), ("v5_n_w1_scales_ord1", ctypes.c_uint32),
        ("v5_n_w2_scales_v5", ctypes.c_uint32),
    ]


class Zcpu72lCfg(ctypes.Structure):
    _fields_ = [
        ("batch_tokens", ctypes.c_uint32), ("cold_slabs_total", ctypes.c_uint32),
        ("cold_slab_bytes", ctypes.c_uint64), ("use_sparse_w2_fetch", ctypes.c_uint32),
        ("sparse_w2_keep_frac", ctypes.c_double), ("use_fast_silu_gdp", ctypes.c_uint32),
        ("measure_npu_only", ctypes.c_uint32), ("kernel_dir", ctypes.c_char_p),
    ]


def load_zcpu():
    if not ZCPU_SO.is_file():
        return None
    lib = ctypes.CDLL(str(ZCPU_SO))
    lib.nc16_zcpu_probe_file_path.restype = ctypes.c_int
    lib.nc16_zcpu_probe_file_path.argtypes = [ctypes.c_char_p, ctypes.POINTER(ZcpuFileInfo)]
    lib.nc16_zcpu_cold_active.restype = ctypes.c_int
    lib.nc16_zcpu_cold_active.argtypes = [ctypes.POINTER(Zcpu72lCfg)]
    lib.nc16_zcpu_expert_extent_path.restype = ctypes.c_int
    lib.nc16_zcpu_expert_extent_path.argtypes = [
        ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ]
    return lib


# ---------------------------------------------------------------------------
# Synthetic minimal v6.nc16 builder (for parser edge-case tests).
# ---------------------------------------------------------------------------
NC16_MAGIC = b"NC16\x00\x00\x00\x01"
NC16_V6_TABLE_MAGIC = 0x3656434E  # "NCV6"
NC16_PAGE = 4096


def _align(x, a):
    return (x + a - 1) & ~(a - 1)


def build_synthetic_v6(path: pathlib.Path) -> None:
    """Builds a minimal but structurally valid v6.nc16 exercising the probe:
    2 NCV6 codec tables (1 SHK2 + 1 HUF_PAIR), 3 dense tensors (SHK2_4W, DWZ-48,
    Penumbra), 2 expert descriptors (SPLIT_W1W2|W2_PAGED4K|SCALES_TANS|HUF_W1|HUF_W2Z).
    Offsets match the C structs in include/nc16_format.h exactly.
    """
    # --- nc16_global_header_t field offsets (4096 B total) ---
    # magic[8]@0 version@8 header_bytes@12 model_sha256[32]@16
    # n_layers@48 n_moe_layers@52 n_experts@56 expert_in_dim@60 expert_hidden_dim@64
    # table_log@68 n_ways@72 page_align@76
    # tans_tables_offset@80 tans_tables_bytes@88 tans_tables_count@96 flags@100
    # dense_toc_offset@104 dense_data_offset@112 dense_data_bytes@120 dense_toc_count@128
    # expert_toc_offset@136 expert_data_offset@144 expert_data_bytes@152 expert_toc_count@160
    # total_file_bytes@232

    # Layout (4 KiB aligned sections).
    tables_off = NC16_PAGE
    shk2_meta, shk2_lut = 4352, 8192
    huf_meta, huf_lut = 384, 4096
    t0 = tables_off
    t1 = _align(t0 + 32 + shk2_meta + shk2_lut, NC16_PAGE)
    tables_end = _align(t1 + 32 + huf_meta + huf_lut, NC16_PAGE)
    dense_toc_off = tables_end
    n_dense = 3
    expert_toc_off = _align(dense_toc_off + n_dense * 128, NC16_PAGE)
    n_expert = 2
    total = _align(expert_toc_off + n_expert * 64, NC16_PAGE)

    buf = bytearray(total)

    buf[0:8] = NC16_MAGIC
    struct.pack_into("<I", buf, 8, 6)          # version = 6
    struct.pack_into("<I", buf, 12, 4096)      # header_bytes
    struct.pack_into("<I", buf, 48, 72)        # n_layers
    struct.pack_into("<I", buf, 52, 28)        # n_moe_layers
    struct.pack_into("<I", buf, 56, 512)       # n_experts
    struct.pack_into("<Q", buf, 80, tables_off)                 # tans_tables_offset
    struct.pack_into("<Q", buf, 88, tables_end - tables_off)    # tans_tables_bytes
    struct.pack_into("<I", buf, 96, 2)         # tans_tables_count
    struct.pack_into("<I", buf, 100, 0x00800000)  # flags: LMHEAD_EXTERNAL
    struct.pack_into("<Q", buf, 104, dense_toc_off)  # dense_toc_offset
    struct.pack_into("<I", buf, 128, n_dense)       # dense_toc_count
    struct.pack_into("<Q", buf, 136, expert_toc_off)  # expert_toc_offset
    struct.pack_into("<I", buf, 160, n_expert)       # expert_toc_count
    struct.pack_into("<Q", buf, 232, total)          # total_file_bytes

    # NCV6 table records (32 B hdr): magic@0 codec@4(u16) table_id@6(u16) meta_bytes@8 lut_bytes@12
    def write_table(off, codec, tid, meta_b, lut_b):
        struct.pack_into("<I", buf, off, NC16_V6_TABLE_MAGIC)
        struct.pack_into("<H", buf, off + 4, codec)
        struct.pack_into("<H", buf, off + 6, tid)
        struct.pack_into("<I", buf, off + 8, meta_b)
        struct.pack_into("<I", buf, off + 12, lut_b)

    write_table(t0, 1, 0, shk2_meta, shk2_lut)   # SHK2
    write_table(t1, 2, 1, huf_meta, huf_lut)     # HUF_PAIR

    # Dense TOC descriptors (128 B): name[64]@0 file_offset@64 raw_bytes@72
    # stream0@80 stream1@84 shape[4]@88 ndim@104 dtype@105 codec@106
    codecs = [5, 10, 9]  # SHK2_4W, DWZ48, PENUMBRA_LMHEAD
    for i, c in enumerate(codecs):
        off = dense_toc_off + i * 128
        name = b"tensor%d" % i
        buf[off:off + len(name)] = name
        struct.pack_into("<B", buf, off + 106, c)  # codec

    # Expert TOC descriptors (64 B): file_offset@0 slab_bytes@8 payload@12
    # layer_idx@16 moe_idx@18 expert_idx@20 n_alive@22 ... flags@30
    v6flags = 0x0008 | 0x0080 | 0x0040 | 0x0001 | 0x0002  # SPLIT|PAGED4K|SCALES_TANS|HUF_W1|HUF_W2Z
    for i in range(n_expert):
        off = expert_toc_off + i * 64
        struct.pack_into("<H", buf, off + 18, i)   # moe_idx
        struct.pack_into("<H", buf, off + 20, 0)   # expert_idx
        struct.pack_into("<H", buf, off + 30, v6flags)  # flags

    path.write_bytes(bytes(buf))


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------
def test_layout_and_abi() -> None:
    check("HandoffHeader is 256 B", ctypes.sizeof(B.HandoffHeader) == 256,
          f"got {ctypes.sizeof(B.HandoffHeader)}")
    lay = B.compute_handoff_layout(n_kv_tokens=16, vocab_size=1024, has_logits=True)
    check("gdp_bytes == 32L FP32 (30.19 MiB)", lay.gdp_bytes == 31653888, f"{lay.gdp_bytes}")
    check("streams 256-aligned", lay.streams_off % 256 == 0)
    check("gdp 256-aligned", lay.gdp_off % 256 == 0)
    check("dsa_kv 256-aligned", lay.dsa_kv_off % 256 == 0)
    check("total 4 KiB-aligned", lay.total_bytes % 4096 == 0)
    check("gdp layer elems", B.GDP_LAYER_ELEMS == 247296, f"{B.GDP_LAYER_ELEMS}")


def test_serialization_bitexact() -> None:
    rng = np.random.default_rng(7)
    streams = rng.standard_normal((3, 3072)).astype(np.float32)
    gdp = rng.standard_normal(32 * B.GDP_LAYER_ELEMS).astype(np.float32)
    kv = rng.integers(0, 256, size=(8, 16, 512), dtype=np.uint8)
    logits = rng.standard_normal(4096).astype(np.float32)
    blob = B.serialize_handoff(streams, gdp, kv, prompt_len=123, logits_f32=logits)
    st = B.deserialize_handoff(blob)
    check("round-trip prompt_len", st.prompt_len == 123)
    check("round-trip streams bit-exact", np.array_equal(st.streams, streams))
    check("round-trip gdp bit-exact", np.array_equal(st.gdp_state_f32, gdp))
    check("round-trip dsa_kv bit-exact", np.array_equal(st.dsa_kv_fp8, kv))
    check("round-trip logits bit-exact", np.array_equal(st.logits, logits))

    # no-logits / no-kv variant
    blob2 = B.serialize_handoff(streams, gdp, np.zeros((8, 0, 512), np.uint8), prompt_len=5)
    st2 = B.deserialize_handoff(blob2)
    check("no-logits variant", st2.logits is None and st2.n_kv_tokens == 0 and st2.prompt_len == 5)
    check("no-logits gdp bit-exact", np.array_equal(st2.gdp_state_f32, gdp))

    # CRC corruption detected
    bad = bytearray(blob)
    bad[B.HANDOFF_HEADER_BYTES + 10] ^= 0xFF
    try:
        B.deserialize_handoff(bytes(bad))
        check("CRC corruption detected", False)
    except ValueError:
        check("CRC corruption detected", True)

    # bad magic detected
    badm = bytearray(blob)
    badm[0:8] = b"XXXXXXXX"
    try:
        B.deserialize_handoff(bytes(badm))
        check("bad magic detected", False)
    except ValueError:
        check("bad magic detected", True)


def test_v6_probe_synthetic() -> None:
    lib = load_zcpu()
    if lib is None:
        check("v6 probe synthetic (lib present)", False, f"{ZCPU_SO} missing")
        return
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "mini.v6.nc16"
        build_synthetic_v6(p)
        before = device_fds()
        info = ZcpuFileInfo()
        rc = lib.nc16_zcpu_probe_file_path(str(p).encode(), ctypes.byref(info))
        check("synthetic v6 probe rc==0", rc == 0, f"rc={rc}")
        check("synthetic v6 version==6", info.version == 6, f"v={info.version}")
        check("synthetic v6 n_layers==72", info.n_layers == 72)
        check("synthetic v6 tables==2", info.tans_tables_count == 2)
        check("synthetic v6 shk2_tables==1", info.v6_n_shk2_tables == 1)
        check("synthetic v6 huf_pair_tables==1", info.v6_n_huf_pair_tables == 1)
        check("synthetic v6 dense_toc==3", info.dense_toc_count == 3)
        check("synthetic v6 shk2_4w==1", info.v6_n_shk2_4w == 1)
        check("synthetic v6 dwz48==1", info.v6_n_dwz48 == 1)
        check("synthetic v6 penumbra==1", info.v6_n_penumbra == 1)
        check("synthetic v6 lmhead_external==1", info.v6_lmhead_external == 1)
        check("synthetic v6 expert_toc==2", info.expert_toc_count == 2)
        check("synthetic v6 split_w1w2==2", info.v6_n_split_w1w2 == 2)
        check("synthetic v6 w2_paged4k==2", info.v6_n_w2_paged4k == 2)
        check("synthetic v6 scales_tans==2", info.v6_n_scales_tans == 2)
        check("synthetic v6 huf_w1_slabs==2", info.v6_n_huf_pair_w1_slabs == 2)
        check("synthetic v6 huf_w2z_slabs==2", info.v6_n_huf_pair_w2z_slabs == 2)
        check("synthetic v6 probe opened 0 device fds", device_fds() == before == [])

        # bad magic rejected
        badp = pathlib.Path(td) / "bad.nc16"
        badp.write_bytes(b"XXXXXXXX" + bytes(4096))
        rc2 = lib.nc16_zcpu_probe_file_path(str(badp).encode(), ctypes.byref(ZcpuFileInfo()))
        check("bad magic rejected", rc2 != 0, f"rc={rc2}")

        # wrong version (v4) rejected
        wv = pathlib.Path(td) / "v4.nc16"
        b = bytearray(p.read_bytes())
        struct.pack_into("<I", b, 8, 4)  # version = 4
        wv.write_bytes(bytes(b))
        rc3 = lib.nc16_zcpu_probe_file_path(str(wv).encode(), ctypes.byref(ZcpuFileInfo()))
        check("wrong version rejected", rc3 != 0, f"rc={rc3}")


def test_v6_probe_real() -> None:
    lib = load_zcpu()
    if lib is None:
        check("v6 probe real (lib present)", False, f"{ZCPU_SO} missing")
        return
    if not REAL_V6.is_file():
        print(f"[SKIP] real v6.nc16 not present at {REAL_V6}")
    else:
        before = device_fds()
        info = ZcpuFileInfo()
        rc = lib.nc16_zcpu_probe_file_path(str(REAL_V6).encode(), ctypes.byref(info))
        check("real v6 probe rc==0", rc == 0, f"rc={rc}")
        check("real v6 version==6", info.version == 6)
        check("real v6 dense_toc==1055", info.dense_toc_count == 1055, f"{info.dense_toc_count}")
        check("real v6 expert_toc==14336", info.expert_toc_count == 14336, f"{info.expert_toc_count}")
        check("real v6 has SHK2 tables", info.v6_n_shk2_tables > 0, f"{info.v6_n_shk2_tables}")
        check("real v6 has HUF_PAIR tables", info.v6_n_huf_pair_tables > 0, f"{info.v6_n_huf_pair_tables}")
        check("real v6 has E8M0_SC8 tables", info.v6_n_e8m0_sc8_tables > 0, f"{info.v6_n_e8m0_sc8_tables}")
        check("real v6 has BFK2_V5 tables", info.v6_n_bfk2_v5_tables > 0, f"{info.v6_n_bfk2_v5_tables}")
        check("real v6 has SHK2_4W dense", info.v6_n_shk2_4w > 0, f"{info.v6_n_shk2_4w}")
        check("real v6 has DWZ-48 dense", info.v6_n_dwz48 > 0, f"{info.v6_n_dwz48}")
        check("real v6 all slabs split_w1w2", info.v6_n_split_w1w2 == info.expert_toc_count,
              f"{info.v6_n_split_w1w2}/{info.expert_toc_count}")
        check("real v6 all slabs w2_paged4k", info.v6_n_w2_paged4k == info.expert_toc_count)
        check("real v6 probe 0 device fds", device_fds() == before == [])
        print(f"       v6 tables: shk2={info.v6_n_shk2_tables} huf={info.v6_n_huf_pair_tables} "
              f"e8m0={info.v6_n_e8m0_sc8_tables} bfk2={info.v6_n_bfk2_v5_tables}; "
              f"dense shk2_4w={info.v6_n_shk2_4w} dwz48={info.v6_n_dwz48}")

    if not REAL_V5.is_file():
        print(f"[SKIP] real v5.nc16 not present at {REAL_V5}")
    else:
        before = device_fds()
        info = ZcpuFileInfo()
        rc = lib.nc16_zcpu_probe_file_path(str(REAL_V5).encode(), ctypes.byref(info))
        check("real v5 probe rc==0 (v5 kept working)", rc == 0, f"rc={rc}")
        check("real v5 version==5", info.version == 5)
        check("real v5 has QUAD8 slabs", info.v5_n_w1_quad8 > 0, f"{info.v5_n_w1_quad8}")
        check("real v5 has ZSKIP_1L slabs", info.v5_n_w2_zskip_1l > 0, f"{info.v5_n_w2_zskip_1l}")
        check("real v5 probe 0 device fds", device_fds() == before == [])


def test_cold_active_gate() -> None:
    lib = load_zcpu()
    if lib is None:
        check("cold_active gate (lib present)", False, f"{ZCPU_SO} missing")
        return
    cases = [
        ("cold (slabs>0, not npu_only)", 100, 0, 1),
        ("warm npu_only", 100, 1, 0),
        ("warm no slabs", 0, 0, 0),
        ("null-ish zero cfg", 0, 0, 0),
    ]
    for label, cold, meas, expect in cases:
        c = Zcpu72lCfg()
        c.cold_slabs_total = cold
        c.measure_npu_only = meas
        got = lib.nc16_zcpu_cold_active(ctypes.byref(c))
        check(f"cold_active {label}", got == expect, f"got={got} expect={expect}")


def test_expert_extent_real() -> None:
    lib = load_zcpu()
    if lib is None:
        check("expert_extent (lib present)", False, f"{ZCPU_SO} missing")
        return

    def extent(path, moe, exp):
        w1o = ctypes.c_uint64(0); w1b = ctypes.c_uint32(0)
        w2o = ctypes.c_uint64(0); w2b = ctypes.c_uint32(0)
        rc = lib.nc16_zcpu_expert_extent_path(
            str(path).encode(), moe, exp,
            ctypes.byref(w1o), ctypes.byref(w1b), ctypes.byref(w2o), ctypes.byref(w2b))
        return rc, w1o.value, w1b.value, w2o.value, w2b.value

    if REAL_V6.is_file():
        before = device_fds()
        rc, w1o, w1b, w2o, w2b = extent(REAL_V6, 0, 0)
        check("v6 expert(0,0) rc==0", rc == 0, f"rc={rc}")
        check("v6 expert(0,0) split w1/w2", w1o != w2o and w2o > w1o,
              f"w1_off={w1o} w2_off={w2o}")
        check("v6 w2 follows w1 at 4K boundary", (w2o - w1o) == w1b, f"w2o-w1o={w2o-w1o} w1b={w1b}")
        rc2, *_ = extent(REAL_V6, 27, 511)
        check("v6 expert(27,511) rc==0", rc2 == 0, f"rc={rc2}")
        rc3, *_ = extent(REAL_V6, 28, 0)
        check("v6 nonexistent expert rejected", rc3 < 0, f"rc={rc3}")
        check("v6 expert_extent 0 device fds", device_fds() == before == [])
    else:
        print(f"[SKIP] real v6.nc16 not present for expert_extent")

    if REAL_V5.is_file():
        rc, w1o, w1b, w2o, w2b = extent(REAL_V5, 0, 0)
        check("v5 expert(0,0) rc==0", rc == 0, f"rc={rc}")
        check("v5 expert(0,0) contiguous (w1==w2)", w1o == w2o and w1b == w2b,
              f"w1_off={w1o} w2_off={w2o}")
    else:
        print(f"[SKIP] real v5.nc16 not present for expert_extent")


def test_fd_isolation_guard() -> None:
    check("guard clean on self", B.fd_isolation_violation() is None)
    B.assert_fd_isolated()
    check("scan_device_fds returns dict", set(B.scan_device_fds().keys()) == {"kfd", "accel", "dri"})

    both = {"kfd": ["/dev/kfd"], "accel": ["/dev/accel/accel0"], "dri": []}
    with mock.patch.object(B, "scan_device_fds", return_value=both):
        v = B.fd_isolation_violation()
        check("violation detected when kfd+accel coexist", v is not None and "REDLINE" in v)
        try:
            B.assert_fd_isolated()
            check("assert_fd_isolated raises on violation", False)
        except RuntimeError:
            check("assert_fd_isolated raises on violation", True)

    with mock.patch.object(B, "scan_device_fds",
                           return_value={"kfd": ["/dev/kfd"], "accel": [], "dri": []}):
        check("kfd-only clean (decode phase)", B.fd_isolation_violation() is None)
    with mock.patch.object(B, "scan_device_fds",
                           return_value={"kfd": [], "accel": ["/dev/accel/accel0"], "dri": []}):
        check("accel-only clean (prefill child phase)", B.fd_isolation_violation() is None)


def test_prefill_backend_resolution() -> None:
    def resolve(requested, npu_mode, npu_avail):
        opted = npu_avail and (requested == "npu" or (requested == "auto" and npu_mode == "xdna"))
        eff = "npu" if opted else ("gpu" if requested == "auto" else requested)
        try:
            return B.resolve_prefill_backend(eff, npu_available=npu_avail, gpu_available=True)
        except (RuntimeError, ValueError):
            return "gpu"

    cases = [
        ("auto", "mock", True, "gpu"), ("auto", "mock", False, "gpu"),
        ("auto", "xdna", True, "npu"), ("auto", "xdna", False, "gpu"),
        ("npu", "mock", True, "npu"), ("npu", "mock", False, "gpu"),
        ("gpu", "xdna", True, "gpu"), ("gpu", "mock", True, "gpu"),
    ]
    ok = all(resolve(r, m, a) == e for r, m, a, e in cases)
    check("prefill_backend resolution matrix (8/8)", ok)
    # direct resolve_prefill_backend contract
    check("resolve auto+npu->npu", B.resolve_prefill_backend("auto", True) == "npu")
    check("resolve auto no-npu->gpu", B.resolve_prefill_backend("auto", False) == "gpu")
    try:
        B.resolve_prefill_backend("bogus", True)
        check("resolve bogus raises", False)
    except ValueError:
        check("resolve bogus raises", True)


def test_fd_isolated_subprocess_handoff() -> None:
    """Mock NPU child writes a known handoff into the memfd; parent proves it
    never held an accel/kfd fd and the state round-trips bit-exact."""
    rng = np.random.default_rng(1234)
    streams = rng.standard_normal((3, 3072)).astype(np.float32)
    gdp = rng.standard_normal(32 * B.GDP_LAYER_ELEMS).astype(np.float32)
    kv = rng.integers(0, 256, size=(8, 8, 512), dtype=np.uint8)
    logits = rng.standard_normal(1024).astype(np.float32)
    lay = B.compute_handoff_layout(n_kv_tokens=8, vocab_size=1024, has_logits=True)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        # Mock child pack module (writes known state, records its own device fds).
        (tdp / "mock_pack.py").write_text(
            "import os, sys, numpy as np\n"
            "sys.path.insert(0, os.environ['NC16_REPO_ROOT'])\n"
            "from engine import npu_prefill_bridge as B\n"
            "def pack(fd):\n"
            "    rng = np.random.default_rng(1234)\n"
            "    s = rng.standard_normal((3,3072)).astype(np.float32)\n"
            "    g = rng.standard_normal(32*B.GDP_LAYER_ELEMS).astype(np.float32)\n"
            "    k = rng.integers(0,256,size=(8,8,512),dtype=np.uint8)\n"
            "    l = rng.standard_normal(1024).astype(np.float32)\n"
            "    blob = B.serialize_handoff(s,g,k,prompt_len=77,logits_f32=l)\n"
            "    with open(os.environ['NC16_CHILD_FD_REPORT'],'w') as f: f.write(repr(B.scan_device_fds()))\n"
            "    os.lseek(fd,0,os.SEEK_SET); os.write(fd,blob); os.fsync(fd)\n"
        )
        child_report = tdp / "child_fds.txt"
        env_extra = {
            "NC16_REPO_ROOT": str(ROOT),
            "NC16_NPU_CHILD_PACK_FN": "mock_pack:pack",
            "NC16_CHILD_FD_REPORT": str(child_report),
            "PYTHONPATH": os.environ.get("PYTHONPATH", "") + ":" + str(tdp) + ":" + str(ROOT),
        }
        before = device_fds()
        orch = B.FdIsolatedNpuPrefill(timeout_sec=60)
        res = orch.run_isolated(
            total_bytes=lay.total_bytes,
            child_argv=[sys.executable, "-m", "engine.npu_prefill_bridge"],
            env_extra=env_extra,
        )
        check("child exit rc==0", res.child_exit_code == 0, f"rc={res.child_exit_code}")
        check("parent held 0 accel fds during child", res.parent_accel_fds_during == [])
        check("parent held 0 kfd fds after", res.parent_kfd_fds_after == [])
        check("isolation_clean", res.isolation_clean)
        st = res.state
        check("handoff prompt_len==77", st.prompt_len == 77)
        check("handoff streams bit-exact", np.array_equal(st.streams, streams))
        check("handoff gdp bit-exact", np.array_equal(st.gdp_state_f32, gdp))
        check("handoff kv bit-exact", np.array_equal(st.dsa_kv_fp8, kv))
        check("handoff logits bit-exact", np.array_equal(st.logits, logits))
        if child_report.is_file():
            child_fds = eval(child_report.read_text())
            check("child held 0 device fds (mock)", child_fds["accel"] == [] and child_fds["kfd"] == [])
        check("parent 0 device fds throughout", device_fds() == before == [])


def test_engine_import_handoff() -> None:
    try:
        from engine.model_engine import NemoChonkEngine
    except Exception as e:  # pragma: no cover
        check("engine import", False, str(e))
        return
    eng = NemoChonkEngine(backend="cpu_mock", npu_prefill_mode="mock", prefill_backend="auto")
    check("engine auto+mock -> gpu (backward compat)", eng.prefill_backend == "gpu",
          eng.prefill_backend)

    rng = np.random.default_rng(3)
    streams = rng.standard_normal((3, 3072)).astype(np.float32)
    gdp = rng.standard_normal(32 * B.GDP_LAYER_ELEMS).astype(np.float32)
    kv = rng.integers(0, 256, size=(8, 4, 512), dtype=np.uint8)
    blob = B.serialize_handoff(streams, gdp, kv, prompt_len=16)
    st = B.deserialize_handoff(blob)
    before = device_fds()
    mode = eng.import_handoff_state(st, list(range(16)))
    check("import_handoff_state mode", mode == "fd_isolated_npu", mode)
    check("import seq_len==16", eng.seq_len == 16)
    check("import streams bit-exact", np.array_equal(eng._cpu_streams, streams))
    back = eng.serialize_gdp_state_fp32_bytes()
    check("import gdp bit-exact via engine serializer",
          np.array_equal(np.frombuffer(back, dtype=np.float32), gdp))
    check("engine import 0 device fds", device_fds() == before == [])
    eng.npu_driver.close()


def main() -> int:
    print("=== v6 npu bridge CPU-only verification suite ===")
    print(f"device fds at start: {device_fds()}")
    test_layout_and_abi()
    test_serialization_bitexact()
    test_v6_probe_synthetic()
    test_v6_probe_real()
    test_cold_active_gate()
    test_expert_extent_real()
    test_fd_isolation_guard()
    test_prefill_backend_resolution()
    test_fd_isolated_subprocess_handoff()
    test_engine_import_handoff()
    print(f"device fds at end: {device_fds()}")
    if _FAILURES:
        print(f"\n{len(_FAILURES)} FAILURES: {_FAILURES}")
        return 1
    print("\nALL V6 NPU BRIDGE CPU-ONLY TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
