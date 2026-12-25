#!/usr/bin/env python3
"""Comprehensive NC16-v5 Bit-Exact Verification & Cold-DRAM Benchmark Suite.

Verifies all three #860 production breakthroughs + #882 F01/F03/F07/F09/F12 fixes:
  1. CPU Synthetic + F12 -0.0 Canonicalization + F03 clamped_relu2 checks
  2. Real NemoChonk-Nano-95B weights across ALL 4 dense BF16 classes & 16 routed
     MXFP4 experts comparing v3 vs v4 vs v5 (0 bit error, exact sizing!)
  3. Production dual-ema+rls cache policy (with 4-tok burst guard & #882 F07 fixes)
     verified on hotcold_28L_decode.npz + H_28L_decode.npy
  4. Live gfx1151 GPU --sanitizer=all parity for all 7 kernels in nc16_tans_v5.loom
  5. Live gfx1151 cold-DRAM (>156 MB >> 32 MB MALL, DPM=auto) latency & GB/s bench

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
    /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_v5.py --mode cpu
  /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_v5.py --mode gpu
  /home/q/Downloads/thenoise/bin/python3 tests/test_nc16_v5.py --mode bench
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKER_DIR = REPO_ROOT / "packer"
GPU_DIR = REPO_ROOT / "kernels" / "gpu"
RUNTIME_LIB = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"
PROBE_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")

sys.path.insert(0, str(PACKER_DIR))
sys.path.insert(0, str(GPU_DIR))

import pack_nc16 as pnc  # noqa: E402
import tans_ref as ref  # noqa: E402

LOOM_TOOLS = Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_COMPILE = LOOM_TOOLS / "loom-compile" / "loom-compile"
LOOM_RUN = LOOM_TOOLS / "loom-run" / "loom-run"
LOOM_BENCH = LOOM_TOOLS / "loom-benchmark" / "loom-benchmark"
V5_LOOM = GPU_DIR / "nc16_tans_v5.loom"

KVALUES_F32 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)
GIB = 1024.0 ** 3
MIB = 1024.0 ** 2


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def clamped_relu2_np(x: np.ndarray) -> np.ndarray:
    pos = np.maximum(x, 0.0)
    clamped = 16.0 * np.tanh(pos * 0.0625)
    return np.where(x > 0.0, clamped * clamped, 0.0).astype(np.float32)


def e8m0_to_f32_half_np(e: np.ndarray) -> np.ndarray:
    e_u = e.astype(np.uint32)
    bits = np.where(e_u < 2, np.uint32(2097152) << e_u, (e_u - 1) << 23)
    return bits.view(np.float32)


def assert_gpu_idle_and_dpm_auto() -> None:
    dpm_paths = list(Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level"))
    for p in dpm_paths:
        val = p.read_text().strip()
        assert val == "auto", f"DPM must be 'auto', got '{val}' at {p}"
    busy_paths = list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
    for p in busy_paths:
        val = int(p.read_text().strip())
        assert val == 0, f"GPU not idle: gpu_busy_percent={val} at {p}"
    proc = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True)
    pids = [s for s in proc.stdout.strip().split() if s and int(s) != os.getpid()]
    assert not pids, f"/dev/kfd busy by PIDs: {pids}"


# ---------------------------------------------------------------------------
# 1. CPU Synthetic Edge-Case, F12 Canonicalization & F03 Verification
# ---------------------------------------------------------------------------

def test_cpu_synthetic_v5() -> int:
    lib = pnc.load_codec()
    rng = np.random.default_rng(20261225)
    n_checks = 0

    # F03 clamped_relu2 sanity: at z=20.0, clamped=184.21 (NOT 400.0)
    z_test = np.array([-5.0, 0.0, 4.0, 12.0, 20.0, 40.0], dtype=np.float32)
    c_test = clamped_relu2_np(z_test)
    assert c_test[0] == 0.0 and c_test[1] == 0.0
    assert abs(float(c_test[4]) - 184.2122) < 1e-2, f"F03 clamped_relu2(20) mismatch: {c_test[4]}"
    assert float(c_test[5]) < 256.0, f"F03 clamped_relu2(40) must stay < 256, got {c_test[5]}"
    n_checks += 1

    # 1A. Dense BF16 Shift+K2 across ALL 3 shift modes (CONST, ROW, COL), sorted & unsorted,
    # non-multiple-of-64 N, ALL 256 exponents + exact +0.0 / -0.0 preservation!
    n, k = 130, 256
    w_f32 = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    w_bf16 = ref.f32_to_bf16_u16(w_f32)
    # Inject decayed rows (like ReLU^2 dead neurons in shared_experts)
    w_bf16[5, :] = ref.f32_to_bf16_u16(rng.normal(0.0, 1e-6, size=k).astype(np.float32))
    w_bf16[129, :] = ref.f32_to_bf16_u16(rng.normal(0.0, 1e-5, size=k).astype(np.float32))
    # Inject every exponent 0..255 + exact +0.0 and -0.0
    for e in range(256):
        r, c = 10 + (e // k), e % k
        w_bf16[r, c] = np.uint16((int(w_bf16[r, c]) & 0x807F) | (e << 7))
    w_bf16[1, 0] = np.uint16(0x0000)  # +0.0
    w_bf16[1, 1] = np.uint16(0x8000)  # -0.0

    for sm in (pnc.NC16_BFK2_SHIFT_CONST, pnc.NC16_BFK2_SHIFT_ROW, pnc.NC16_BFK2_SHIFT_COL):
        base = pnc.compute_bfk2_base(w_bf16, sm)
        counts = np.zeros(64, dtype=np.uint64)
        lib.tans_bf16_v5_count_syms(w_bf16.ctypes.data, n, k, sm, base.ctypes.data, counts.ctypes.data)
        tbl = pnc.build_bf16_v5_table(lib, counts, pnc.NC16_V5_BFK2_MIN_FREQ)

        # Verify rebuild from norm_freq matches LUT bit-for-bit
        tbl2 = pnc.TansBf16V5Table()
        assert lib.tans_bf16_v5_build_from_norm(ctypes.byref(tbl2), tbl.norm_freq) == 0
        assert bytes(tbl2.lut) == bytes(tbl.lut)

        for sort_rows in (0, 1):
            rm2, gb, st, sm6, base_s = pnc.pack_bf16_v5_c(lib, tbl, w_bf16, sm, base, sort_rows=sort_rows)
            rec = np.empty_like(w_bf16)
            rc = lib.tans_decode_bf16_v5(
                ctypes.byref(tbl), n, k, sm, base_s.ctypes.data,
                rm2.ctypes.data, gb.ctypes.data, st.ctypes.data, st.size,
                sm6.ctypes.data, rec.ctypes.data,
            )
            assert rc == 0 and np.array_equal(rec, w_bf16), (
                f"BF16 Shift+K2 mismatch (sm={sm}, sort={sort_rows}): "
                f"diff={int((rec != w_bf16).sum())}"
            )
            assert rec[1, 0] == np.uint16(0x0000) and rec[1, 1] == np.uint16(0x8000)
            n_checks += 1

    # 1B. Wave64 order-1 & order-0 table_log=8 E8M0 scale round-trip
    sc_w1 = rng.choice([120, 121, 119, 122, 0, 1, 254, 255], size=(240, 64),
                       p=[0.50, 0.45, 0.02, 0.01, 0.005, 0.005, 0.005, 0.005]).astype(np.uint8)
    b_sc = 120
    sc_ctx0 = np.zeros(256, dtype=np.uint64)
    sc_ctx1 = np.zeros(256, dtype=np.uint64)
    for t in range(sc_w1.shape[0]):
        if (t % 24) > 0:
            gt = sc_w1[t - 1] > b_sc
            sc_ctx1 += np.bincount(sc_w1[t, gt], minlength=256).astype(np.uint64)
            sc_ctx0 += np.bincount(sc_w1[t, ~gt], minlength=256).astype(np.uint64)
        else:
            sc_ctx0 += np.bincount(sc_w1[t], minlength=256).astype(np.uint64)
    u_mask = (sc_ctx0 + sc_ctx1) > 0
    t_sc0 = pnc.build_v5_scale_table(lib, np.where(u_mask, np.maximum(sc_ctx0, 1), 0), 1)
    t_sc1 = pnc.build_v5_scale_table(lib, np.where(u_mask, np.maximum(sc_ctx1, 1), 0), 1)
    init_st, sc_st = pnc.pack_v5_scales_w64_c(lib, t_sc0, t_sc1, sc_w1, n_blk_reset=24, base_e8m0=b_sc)
    dec_sc = np.empty_like(sc_w1)
    assert lib.tans_v5_decode_scales_w64(
        ctypes.byref(t_sc0), ctypes.byref(t_sc1), sc_w1.shape[0], 24, b_sc,
        init_st.ctypes.data, sc_st.ctypes.data, sc_st.size, dec_sc.ctypes.data,
    ) == 0
    assert np.array_equal(dec_sc, sc_w1), "Wave64 order-1 E8M0 scale decode mismatch!"
    n_checks += 1

    init_st0, sc_st0 = pnc.pack_v5_scales_w64_c(lib, t_sc0, t_sc0, sc_w1, n_blk_reset=0, base_e8m0=255)
    dec_sc0 = np.empty_like(sc_w1)
    assert lib.tans_v5_decode_scales_w64(
        ctypes.byref(t_sc0), ctypes.byref(t_sc0), sc_w1.shape[0], 0, 255,
        init_st0.ctypes.data, sc_st0.ctypes.data, sc_st0.size, dec_sc0.ctypes.data,
    ) == 0
    assert np.array_equal(dec_sc0, sc_w1), "Wave64 order-0 E8M0 scale decode mismatch!"
    n_checks += 1

    # 1C. Routed MXFP4 v5 + EXPLICIT #882 F12 -0.0 (nibble 8 -> 0) canonicalization!
    na = 3917
    aidx = np.sort(rng.choice(4096, size=na, replace=False)).astype(np.uint16)
    w1n_raw = rng.integers(0, 16, size=(na, 768), dtype=np.uint8)
    w2n_raw = rng.integers(0, 16, size=(768, na), dtype=np.uint8)
    # Intentionally keep nibble 8 (-0.0) in raw inputs to verify F12 internal canonicalization!
    assert int((w1n_raw == 8).sum()) > 100 and int((w2n_raw == 8).sum()) > 100
    w1n_exp = np.where(w1n_raw == 8, 0, w1n_raw).astype(np.uint8)
    w2n_exp = np.where(w2n_raw == 8, 0, w2n_raw).astype(np.uint8)
    w1s = rng.choice([120, 121, 118, 124], size=(na, 24), p=[0.5, 0.45, 0.025, 0.025]).astype(np.uint8)
    w2s = rng.choice([120, 121, 119, 125], size=(768, 128), p=[0.5, 0.45, 0.025, 0.025]).astype(np.uint8)
    b1 = int(lib.nc16_best_base_e8m0(w1s.ctypes.data, w1s.size))
    b2 = int(lib.nc16_best_base_e8m0(w2s.ctypes.data, w2s.size))

    mask15 = (np.arange(16) != 8).astype(np.uint64)
    uni15 = np.ones(16, dtype=np.uint64) * mask15
    qt1 = pnc.build_v5_quad_table(lib, uni15, uni15, uni15, uni15, 1)
    qt2 = pnc.build_v5_quad_table(lib, uni15, uni15, uni15, uni15, 1)
    # Rebuild quad table from norm_freq[64]
    nf64 = (ctypes.c_int16 * 64)()
    for b in range(4):
        for s in range(16):
            nf64[b * 16 + s] = qt1.bkt[b].norm_freq[s]
    qt1_chk = pnc.TansV5QuadTable()
    assert lib.tans_v5_build_quad_from_norm(ctypes.byref(qt1_chk), nf64) == 0
    assert bytes(qt1_chk.lut_combined) == bytes(qt1.lut_combined)
    n_checks += 1

    # w1 pack with uncanonicalized nibble 8 present -> F12 canonicalizes internally
    w1_rst, w1_oc, w1_gb, w1_st, sord, neg0_w1 = pnc.pack_v5_w1_c(
        lib, qt1, w1n_raw, w1s, b1, orig_col_map=aidx
    )
    assert neg0_w1 == int((w1n_raw == 8).sum()), f"F12 w1 neg0 count mismatch: {neg0_w1}"
    n_grp = (na + 63) // 64
    w1s_pad = np.full((n_grp * 64, 24), b1, dtype=np.uint8)
    w1s_pad[:na] = w1s[sord]
    w1s_coal = np.ascontiguousarray(w1s_pad.reshape(n_grp, 64, 24).transpose(0, 2, 1))
    dw1 = np.empty_like(w1n_exp)
    assert lib.tans_v5_decode_w1_w64_u16(
        ctypes.byref(qt1), na, 24, b1, w1s_coal.ctypes.data,
        w1_rst.ctypes.data, w1_gb.ctypes.data, w1_st.ctypes.data, w1_st.size, dw1.ctypes.data,
    ) == 0
    assert np.array_equal(dw1, w1n_exp[sord]) and np.array_equal(w1_oc, aidx[sord])
    n_checks += 1

    # w2 ZSKIP-1L with uncanonicalized nibble 8 present -> F12 canonicalizes internally
    g64, clen, w2_st_1l, neg0_1l = pnc.pack_v5_w2_zskip_1l_c(lib, qt2, w2n_raw, w2s, aidx, b2)
    assert neg0_1l == int((w2n_raw == 8).sum()), f"F12 w2_1l neg0 count mismatch: {neg0_1l}"
    dw2_1l = np.empty_like(w2n_exp)
    assert lib.tans_v5_decode_w2_zskip_1l(
        ctypes.byref(qt2), w2s.ctypes.data, aidx.ctypes.data, na, b2,
        g64.ctypes.data, clen.ctypes.data, w2_st_1l.ctypes.data, w2_st_1l.size, dw2_1l.ctypes.data,
    ) == 0
    assert np.array_equal(dw2_1l, w2n_exp), "W2-ZSKIP-1L v5 synthetic mismatch!"
    n_checks += 1

    # w2 ROWMAJOR with uncanonicalized nibble 8 present -> F12 canonicalizes internally
    w2_rst, w2_orow, w2_gb, w2_st_rm, neg0_rm = pnc.pack_v5_w2_rm_c(lib, qt2, w2n_raw, w2s, aidx, b2)
    assert neg0_rm == int((w2n_raw == 8).sum()), f"F12 w2_rm neg0 count mismatch: {neg0_rm}"
    dw2_rm = np.empty_like(w2n_exp)
    assert lib.tans_v5_decode_w2_rm_w64_u16(
        ctypes.byref(qt2), w2s.ctypes.data, aidx.ctypes.data, na, b2,
        w2_rst.ctypes.data, w2_orow.ctypes.data, w2_gb.ctypes.data,
        w2_st_rm.ctypes.data, w2_st_rm.size, dw2_rm.ctypes.data,
    ) == 0
    assert np.array_equal(dw2_rm, w2n_exp), "W2-ROWMAJOR v5 synthetic mismatch!"
    n_checks += 1

    print(
        f"[PASS] test_cpu_synthetic_v5 ({n_checks} checks, 0 bit error: "
        f"BF16 Shift+K2 const/row/col sorted+unsorted, E8M0 ord1+ord0, F12 -0.0 canon, F03 clamped_relu2)",
        flush=True,
    )
    return n_checks


# ---------------------------------------------------------------------------
# 2. Real-Weight .nc16 v5 Archive Round-Trip + v3 vs v4 vs v5 Comparison
# ---------------------------------------------------------------------------

def verify_v5_archive(
    nc16_path: Path,
    model_dir: str,
    tensor_max_rows: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(model_dir)
    tensor_max_rows = tensor_max_rows or {}

    with open(nc16_path, "rb") as f:
        hdr_raw = f.read(4096)
        hdr = pnc.Nc16GlobalHeader.from_buffer_copy(hdr_raw)
        assert bytes(hdr.magic) == pnc.NC16_MAGIC
        assert hdr.version == pnc.NC16_VERSION_V5 == 5
        saved_crc = hdr.header_crc32
        hdr_chk = pnc.Nc16GlobalHeader.from_buffer_copy(hdr_raw)
        hdr_chk.header_crc32 = 0
        assert pnc.crc32_bytes(lib, bytes(hdr_chk)) == saved_crc

        # Reconstruct ALL tANS tables purely from on-disk norm_freq + CRC verify!
        f.seek(hdr.tans_tables_offset)
        th_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
        tables: List = []
        n_bf_tables = 0
        for tid in range(hdr.tans_tables_count):
            th_b = f.read(th_sz)
            th = pnc.Nc16TansTableHdr.from_buffer_copy(th_b)
            lut_b = f.read(th.dtable_bytes)
            assert th.dtable_bytes == pnc.NC16_LUT_BYTES
            assert pnc.crc32_bytes(lib, bytes(th.norm_freq) + lut_b) == th.crc32
            pad = pnc.align_up(th_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN) - (th_sz + th.dtable_bytes)
            if pad:
                f.read(pad)

            if th.flags == pnc.NC16_TANS_FLAG_BF16_SHIFT_K2:
                n_bf_tables += 1
                t = pnc.TansBf16V5Table()
                assert lib.tans_bf16_v5_build_from_norm(ctypes.byref(t), th.norm_freq) == 0
                assert bytes(t.lut) == lut_b, f"table {tid} BF16 Shift+K2 LUT mismatch"
                tables.append(t)
            elif th.flags == pnc.NC16_TANS_FLAG_MXFP4_QUAD8:
                qt = pnc.TansV5QuadTable()
                assert lib.tans_v5_build_quad_from_norm(ctypes.byref(qt), th.norm_freq) == 0
                assert bytes(qt.lut_combined) == lut_b, f"table {tid} MXFP4 quad8 LUT mismatch"
                tables.append(qt)
            elif th.flags == pnc.NC16_TANS_FLAG_E8M0_SC8:
                st = pnc.TansV5Table()
                assert lib.tans_v5_build_table_from_norm(ctypes.byref(st), th.norm_freq, th.alphabet_size, 0) == 0
                assert bytes(st.lut) == lut_b[:1024], f"table {tid} E8M0 sc8 ctx0 LUT mismatch"
                tables.append((st, lut_b))
            else:
                raise AssertionError(f"Unexpected v5 table flag: {th.flags}")

        assert n_bf_tables <= 1, f"Expected single shared 4 KiB BF16 Shift+K2 table, got {n_bf_tables}"

        # Verify ALL dense tensors bit-for-bit against safetensors
        f.seek(hdr.dense_toc_offset)
        td_sz = ctypes.sizeof(pnc.Nc16TensorDesc)
        dense_descs = [
            pnc.Nc16TensorDesc.from_buffer_copy(f.read(td_sz))
            for _ in range(hdr.dense_toc_count)
        ]
        dense_sizes: Dict[str, int] = {}
        dense_raw_sizes: Dict[str, int] = {}
        for td in dense_descs:
            name = td.name.decode("utf-8")
            _p, _ao, dt_str, shape, _o0, _o1 = idx.tensors[name]
            if name in tensor_max_rows and len(shape) == 2:
                mr = min(int(tensor_max_rows[name]), int(shape[0]))
                eb = 2 if dt_str == "BF16" else (4 if dt_str == "F32" else 1)
                orig = idx.read_range(name, 0, mr * int(shape[1]) * eb)
                shape = [mr, int(shape[1])]
            else:
                orig = idx.read_bytes(name)
            assert pnc.crc32_bytes(lib, orig) == td.crc32

            if td.codec == pnc.NC16_CODEC_RAW:
                f.seek(td.file_offset)
                got = f.read(td.stream0_bytes)
                assert got == orig, f"RAW dense mismatch: {name}"
                dense_sizes[name] = td.stream0_bytes
            elif td.codec == pnc.NC16_CODEC_BF16_SHIFT_K2:
                n, k = int(td.shape[0]), int(td.shape[1])
                n_grp = (n + 63) // 64
                sm_mode = int(td.flags) & pnc.NC16_BFK2_SHIFT_MASK
                f.seek(td.file_offset)
                b0 = f.read(td.stream0_bytes)
                rm_bytes = n * 8
                gb_off = pnc.align_up(rm_bytes, pnc.NC16_STREAM_ALIGN)
                gb_bytes = n_grp * 4
                sh_off = pnc.align_up(gb_off + gb_bytes, pnc.NC16_STREAM_ALIGN)
                sh_len = 1 if sm_mode == pnc.NC16_BFK2_SHIFT_CONST else (n if sm_mode == pnc.NC16_BFK2_SHIFT_ROW else k)
                rm2 = np.frombuffer(b0[:rm_bytes], dtype=np.uint32).copy()
                gb = np.frombuffer(b0[gb_off : gb_off + gb_bytes], dtype=np.uint32).copy()
                base_s = np.frombuffer(b0[sh_off : sh_off + sh_len], dtype=np.uint8).copy()
                f.seek(td.file_offset + td.stream1_off)
                st = np.frombuffer(f.read(td.stream1_bytes), dtype=np.uint32).copy()
                f.seek(td.file_offset + pnc.tensor_stream2_off(td))
                sm6 = np.frombuffer(f.read(td.stream2_bytes), dtype=np.uint32).copy()
                rec = np.empty((n, k), dtype=np.uint16)
                rc = lib.tans_decode_bf16_v5(
                    ctypes.byref(tables[td.table_id]), n, k, sm_mode, base_s.ctypes.data,
                    rm2.ctypes.data, gb.ctypes.data, st.ctypes.data, st.size,
                    sm6.ctypes.data, rec.ctypes.data,
                )
                assert rc == 0 and rec.tobytes() == orig, f"BF16 Shift+K2 decode mismatch: {name}"
                dense_sizes[name] = pnc.tensor_stream2_off(td) + td.stream2_bytes
            else:
                raise AssertionError(f"Unexpected v5 dense codec {td.codec} for {name}")
            dense_raw_sizes[name] = len(orig)

        # Verify ALL routed MXFP4 v5 slabs bit-for-bit against safetensors
        f.seek(hdr.expert_toc_offset)
        ed_sz = ctypes.sizeof(pnc.Nc16ExpertDesc)
        exp_descs = [
            pnc.Nc16ExpertDesc.from_buffer_copy(f.read(ed_sz))
            for _ in range(hdr.expert_toc_count)
        ]
        slab_bytes_list: List[int] = []
        max_zskip_col_len = 0
        for ed in exp_descs:
            f.seek(ed.file_offset)
            payload = f.read(ed.payload_bytes)
            assert pnc.crc32_bytes(lib, payload) == ed.crc32
            sh = pnc.Nc16ExpertSlabHdr.from_buffer_copy(payload[:640])
            assert sh.magic == pnc.NC16_SLAB_MAGIC
            assert sh.flags & pnc.NC16_SLAB_FLAG_W1_V5_QUAD8
            assert sh.flags & pnc.NC16_SLAB_FLAG_W1_SCALES_ORD1
            assert sh.flags & pnc.NC16_SLAB_FLAG_W2_SCALES_V5
            slab_bytes_list.append(int(ed.slab_bytes))

            ml, e = int(sh.layer_idx), int(sh.expert_idx)
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            _bm, na, alive_idx, w1n_ref, w1sa_ref, w2n_ref, _neg0 = pnc.strip_expert_c(lib, w1, w1s, w2)
            assert na == int(sh.n_alive)
            w1n_ref2 = w1n_ref.reshape(na, 768)
            w1sa_ref2 = w1sa_ref.reshape(na, 24)
            w2n_ref2 = w2n_ref.reshape(768, na)
            w2sa_ref2 = np.frombuffer(w2s, dtype=np.uint8).reshape(768, 128)

            # Decode w1 order-1 scales
            n_grp = (na + 63) // 64
            w1sc_b = payload[sh.w1_scales_off : sh.w1_scales_off + sh.w1_scales_len]
            w1sc_init = np.frombuffer(w1sc_b[:64], dtype=np.uint8).copy()
            w1sc_st = np.frombuffer(w1sc_b[64:], dtype=np.uint16).copy()
            sc1_t0, sc1_lut_b = tables[sh.tbl_w1_scale]
            sc1_t1, _ = tables[sh.tbl_w1_scale_ctx1]
            # Verify paired GPU LUT embeds ctx1 right after ctx0
            assert bytes(sc1_t1.lut) == sc1_lut_b[1024:2048]
            w1s_coal = np.empty((n_grp * 24, 64), dtype=np.uint8)
            assert lib.tans_v5_decode_scales_w64(
                ctypes.byref(sc1_t0), ctypes.byref(sc1_t1), n_grp * 24, 24, sh.w1_base_e8m0,
                w1sc_init.ctypes.data, w1sc_st.ctypes.data, w1sc_st.size, w1s_coal.ctypes.data,
            ) == 0

            # Decode w1 nibbles
            w1_rst = np.frombuffer(payload[sh.w1_meta_off : sh.w1_meta_off + sh.w1_meta_len], dtype=np.uint32).copy()
            w1_oc = np.frombuffer(payload[sh.w1_orig_col_off : sh.w1_orig_col_off + na * 2], dtype=np.uint16).copy()
            w1_gb = np.frombuffer(payload[sh.w1_grp_base_off : sh.w1_grp_base_off + n_grp * 4], dtype=np.uint32).copy()
            w1_st = np.frombuffer(payload[sh.w1_stream_off : sh.w1_stream_off + sh.w1_stream_len], dtype=np.uint16).copy()
            w1n_dec = np.empty((na, 768), dtype=np.uint8)
            assert lib.tans_v5_decode_w1_w64_u16(
                ctypes.byref(tables[sh.tbl_w1_nib]), na, 24, sh.w1_base_e8m0,
                w1s_coal.ctypes.data, w1_rst.ctypes.data, w1_gb.ctypes.data,
                w1_st.ctypes.data, w1_st.size, w1n_dec.ctypes.data,
            ) == 0
            # Un-sort by w1_oc -> compare bit-for-bit against alive_idx order!
            inv_pos = np.searchsorted(alive_idx, w1_oc)
            assert np.array_equal(alive_idx[inv_pos], w1_oc)
            w1n_unsort = np.empty_like(w1n_ref2)
            w1n_unsort[inv_pos] = w1n_dec
            assert np.array_equal(w1n_unsort, w1n_ref2), f"v5 w1 nibbles mismatch L{ml} E{e}"
            w1s_dec_rows = w1s_coal.reshape(n_grp, 24, 64).transpose(0, 2, 1).reshape(n_grp * 64, 24)[:na]
            w1s_unsort = np.empty_like(w1sa_ref2)
            w1s_unsort[inv_pos] = w1s_dec_rows
            assert np.array_equal(w1s_unsort, w1sa_ref2), f"v5 w1 scales mismatch L{ml} E{e}"

            # Decode w2 scales
            w2sc_b = payload[sh.w2_scales_off : sh.w2_scales_off + sh.w2_scales_len]
            w2sc_init = np.frombuffer(w2sc_b[:64], dtype=np.uint8).copy()
            w2sc_st = np.frombuffer(w2sc_b[64:], dtype=np.uint16).copy()
            sc2_t, _ = tables[sh.tbl_w2_scale]
            w2s_dec = np.empty((1536, 64), dtype=np.uint8)
            assert lib.tans_v5_decode_scales_w64(
                ctypes.byref(sc2_t), ctypes.byref(sc2_t), 1536, 0, 255,
                w2sc_init.ctypes.data, w2sc_st.ctypes.data, w2sc_st.size, w2s_dec.ctypes.data,
            ) == 0
            w2s_dec2 = w2s_dec.reshape(768, 128)
            assert np.array_equal(w2s_dec2, w2sa_ref2), f"v5 w2 scales mismatch L{ml} E{e}"

            # Decode w2 nibbles (ZSKIP-1L or ROWMAJOR)
            w2_st = np.frombuffer(payload[sh.w2_stream_off : sh.w2_stream_off + sh.w2_stream_len], dtype=np.uint16).copy()
            w2n_dec = np.empty((768, na), dtype=np.uint8)
            if sh.flags & pnc.NC16_SLAB_FLAG_W2_V5_ZSKIP_1L:
                co_b = payload[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len]
                assert len(co_b) == 256 + 4096
                g64 = np.frombuffer(co_b[:256], dtype=np.uint32).copy()
                clen = np.frombuffer(co_b[256:], dtype=np.uint8).copy()
                max_zskip_col_len = max(max_zskip_col_len, int(clen.max()))
                assert lib.tans_v5_decode_w2_zskip_1l(
                    ctypes.byref(tables[sh.tbl_w2_nib]), w2s_dec2.ctypes.data,
                    alive_idx.ctypes.data, na, sh.w2_base_e8m0,
                    g64.ctypes.data, clen.ctypes.data, w2_st.ctypes.data, w2_st.size, w2n_dec.ctypes.data,
                ) == 0
            elif sh.flags & pnc.NC16_SLAB_FLAG_W2_V5_ROWMAJOR:
                w2_rst = np.frombuffer(payload[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len], dtype=np.uint32).copy()
                w2_orow = np.frombuffer(payload[sh.w2_orig_row_off : sh.w2_orig_row_off + 768 * 2], dtype=np.uint16).copy()
                w2_gb = np.frombuffer(payload[sh.w2_grp_base_off : sh.w2_grp_base_off + 12 * 4], dtype=np.uint32).copy()
                assert lib.tans_v5_decode_w2_rm_w64_u16(
                    ctypes.byref(tables[sh.tbl_w2_nib]), w2s_dec2.ctypes.data,
                    alive_idx.ctypes.data, na, sh.w2_base_e8m0,
                    w2_rst.ctypes.data, w2_orow.ctypes.data, w2_gb.ctypes.data,
                    w2_st.ctypes.data, w2_st.size, w2n_dec.ctypes.data,
                ) == 0
            else:
                raise AssertionError(f"Missing v5 w2 flag: {sh.flags}")
            assert np.array_equal(w2n_dec, w2n_ref2), f"v5 w2 nibbles mismatch L{ml} E{e}"

    idx.close()
    return {
        "dense_sizes": dense_sizes,
        "dense_raw_sizes": dense_raw_sizes,
        "avg_slab_bytes": float(np.mean(slab_bytes_list)),
        "max_zskip_col_len": max_zskip_col_len,
        "n_experts": len(slab_bytes_list),
    }


def test_cpu_real_weights_v3_v4_v5() -> dict:
    # Covers ALL 4 real dense BF16 classes (attn_gdp, ffn_w1, ffn_w2, output_head) + 1D raw
    dense_subset = [
        "layers.3.ffn.ffn.w1.weight",
        "layers.3.ffn.ffn.w2.weight",
        "layers.12.shared_experts.w1.weight",
        "layers.12.shared_experts.w2.weight",
        "layers.21.attention.wq.weight",
        "layers.20.attention.wk.weight",
        "layers.21.attention.wo.weight",
        "output.weight",
        "norm.weight",
        "layers.5.gate.weight",
        "layers.5.router_biases",
    ]
    max_rows = {"output.weight": 16384}
    layers = [5, 21, 41, 66]
    experts = [0, 128, 256, 384]  # 16 real routed MXFP4 experts across 4 depth bands

    tmp_dir = Path(tempfile.mkdtemp(prefix="nc16_v5_test_"))
    try:
        p_v3 = tmp_dir / "subset_v3.nc16"
        p_v4_1l = tmp_dir / "subset_v4_1l.nc16"
        p_v4_rm = tmp_dir / "subset_v4_rm.nc16"
        p_v5_1l = tmp_dir / "subset_v5_1l.nc16"
        p_v5_rm = tmp_dir / "subset_v5_rm.nc16"

        common = dict(
            model_dir=pnc.DEFAULT_MODEL_DIR,
            layers_subset=layers,
            experts_subset=experts,
            dense_names=dense_subset,
            tensor_max_rows=max_rows,
            include_embed=False,
            include_vision=False,
            workers=8,
        )
        s_v3 = pnc.pack_nc16(out_path=str(p_v3), fmt="v3", **common)
        s_v4_1l = pnc.pack_nc16(out_path=str(p_v4_1l), fmt="v4", w2_mode="zskip1l", **common)
        s_v4_rm = pnc.pack_nc16(out_path=str(p_v4_rm), fmt="v4", w2_mode="rowmajor", **common)
        s_v5_1l = pnc.pack_nc16(out_path=str(p_v5_1l), fmt="v5", w2_mode="zskip1l", **common)
        s_v5_rm = pnc.pack_nc16(out_path=str(p_v5_rm), fmt="v5", w2_mode="rowmajor", **common)

        r_v5_1l = verify_v5_archive(p_v5_1l, pnc.DEFAULT_MODEL_DIR, tensor_max_rows=max_rows)
        r_v5_rm = verify_v5_archive(p_v5_rm, pnc.DEFAULT_MODEL_DIR, tensor_max_rows=max_rows)

        def read_dense_sizes(path: Path) -> Tuple[Dict[str, int], Dict[str, int]]:
            ds, dr = {}, {}
            with open(path, "rb") as f:
                hdr = pnc.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
                f.seek(hdr.dense_toc_offset)
                td_sz = ctypes.sizeof(pnc.Nc16TensorDesc)
                for _ in range(hdr.dense_toc_count):
                    td = pnc.Nc16TensorDesc.from_buffer_copy(f.read(td_sz))
                    nm = td.name.decode("utf-8")
                    dr[nm] = int(td.raw_bytes)
                    if td.codec == pnc.NC16_CODEC_RAW:
                        ds[nm] = int(td.stream0_bytes)
                    else:
                        ds[nm] = int(pnc.tensor_stream2_off(td)) + int(td.stream2_bytes)
            return ds, dr

        def project_dense_gib(ds: Dict[str, int], dr: Dict[str, int]) -> Tuple[float, Dict[str, float]]:
            # Exact NemoChonk-Nano 1,055-tensor dense class raw sizes (GiB):
            #   ffn_w1=0.9375, ffn_w2=0.9375, attn_gdp+2D=4.4004, output=1.5000, raw_1d=0.0344
            r_w1 = (dr["layers.3.ffn.ffn.w1.weight"] + dr["layers.12.shared_experts.w1.weight"]) / (
                ds["layers.3.ffn.ffn.w1.weight"] + ds["layers.12.shared_experts.w1.weight"]
            )
            r_w2 = (dr["layers.3.ffn.ffn.w2.weight"] + dr["layers.12.shared_experts.w2.weight"]) / (
                ds["layers.3.ffn.ffn.w2.weight"] + ds["layers.12.shared_experts.w2.weight"]
            )
            r_att = (dr["layers.21.attention.wq.weight"] + dr["layers.20.attention.wk.weight"] + dr["layers.21.attention.wo.weight"]) / (
                ds["layers.21.attention.wq.weight"] + ds["layers.20.attention.wk.weight"] + ds["layers.21.attention.wo.weight"]
            )
            r_out = dr["output.weight"] / ds["output.weight"]
            tot = 0.9375 / r_w1 + 0.9375 / r_w2 + 4.4004 / r_att + 1.5000 / r_out + 0.0344
            return tot, {"w1": r_w1, "w2": r_w2, "att": r_att, "out": r_out}

        def dense_ratio(stats_d: dict) -> float:
            return stats_d["dense_raw_bytes"] / stats_d["dense_packed_bytes"]

        ds3, dr3 = read_dense_sizes(p_v3)
        ds4, dr4 = read_dense_sizes(p_v4_1l)
        ds5, dr5 = r_v5_1l["dense_sizes"], r_v5_1l["dense_raw_sizes"]
        v3_dense_gib, cls_v3 = project_dense_gib(ds3, dr3)
        v4_dense_gib, cls_v4 = project_dense_gib(ds4, dr4)
        v5_dense_gib, cls_v5 = project_dense_gib(ds5, dr5)

        avg_v3 = s_v3["expert_slab_bytes"] / 16.0
        avg_v4_1l = s_v4_1l["expert_slab_bytes"] / 16.0
        avg_v4_rm = s_v4_rm["expert_slab_bytes"] / 16.0
        avg_v5_1l = r_v5_1l["avg_slab_bytes"]
        avg_v5_rm = r_v5_rm["avg_slab_bytes"]

        # Scale from live full-model v3 (43.50 GiB across 14,336 experts)
        scale_28l = 43.50 / (avg_v3 * 14336 / GIB)
        exp_v3_gib = 43.50
        exp_v4_1l_gib = avg_v4_1l * 14336 / GIB * scale_28l
        exp_v4_rm_gib = avg_v4_rm * 14336 / GIB * scale_28l
        exp_v5_1l_gib = avg_v5_1l * 14336 / GIB * scale_28l
        exp_v5_rm_gib = avg_v5_rm * 14336 / GIB * scale_28l

        # Full archive (dense + experts + ~2.075 GiB Shift+K2 vision + ~0.994 GiB Shift+K2 embed)
        tot_v5_rm_gib = v5_dense_gib + exp_v5_rm_gib + 2.075 + 0.994
        tot_v5_1l_gib = v5_dense_gib + exp_v5_1l_gib + 2.075 + 0.994

        out = {
            "dense_subset_raw_MB": round(s_v5_1l["dense_raw_bytes"] / 1e6, 2),
            "dense_subset_v3_MB": round(s_v3["dense_packed_bytes"] / 1e6, 2),
            "dense_subset_v4_MB": round(s_v4_1l["dense_packed_bytes"] / 1e6, 2),
            "dense_subset_v5_MB": round(s_v5_1l["dense_packed_bytes"] / 1e6, 2),
            "dense_v5_ratio": round(dense_ratio(s_v5_1l), 4),
            "dense_v5_b_per_wt": round(16.0 / dense_ratio(s_v5_1l), 3),
            "dense_ram_v3_GiB": round(v3_dense_gib, 3),
            "dense_ram_v4_GiB": round(v4_dense_gib, 3),
            "dense_ram_v5_GiB": round(v5_dense_gib, 3),
            "class_ratios_v5": {k: round(v, 4) for k, v in cls_v5.items()},
            "class_ratios_v4": {k: round(v, 4) for k, v in cls_v4.items()},
            "avg_slab_v3_MB": round(avg_v3 / 1e6, 4),
            "avg_slab_v4_1L_MB": round(avg_v4_1l / 1e6, 4),
            "avg_slab_v4_RM_MB": round(avg_v4_rm / 1e6, 4),
            "avg_slab_v5_1L_MB": round(avg_v5_1l / 1e6, 4),
            "avg_slab_v5_RM_MB": round(avg_v5_rm / 1e6, 4),
            "proj_28L_v3_GiB": round(exp_v3_gib, 2),
            "proj_28L_v4_1L_GiB": round(exp_v4_1l_gib, 2),
            "proj_28L_v4_RM_GiB": round(exp_v4_rm_gib, 2),
            "proj_28L_v5_1L_GiB": round(exp_v5_1l_gib, 2),
            "proj_28L_v5_RM_GiB": round(exp_v5_rm_gib, 2),
            "proj_total_v5_1L_GiB": round(tot_v5_1l_gib, 2),
            "proj_total_v5_RM_GiB": round(tot_v5_rm_gib, 2),
            "max_zskip_col_u16len": r_v5_1l["max_zskip_col_len"],
        }
        print(
            f"[PASS] real-weight .nc16 v5 round-trip (0 bit error across all 4 dense classes + 16 experts):\n"
            f"  dense subset ({out['dense_subset_raw_MB']} MB raw): "
            f"v3={out['dense_subset_v3_MB']} -> v4={out['dense_subset_v4_MB']} -> v5={out['dense_subset_v5_MB']} MB "
            f"({out['dense_v5_ratio']:.4f}x, {out['dense_v5_b_per_wt']:.3f} b/wt)\n"
            f"  dense hot RAM (exact class-weighted): v3={out['dense_ram_v3_GiB']:.3f} -> "
            f"v4={out['dense_ram_v4_GiB']:.3f} -> v5={out['dense_ram_v5_GiB']:.3f} GiB "
            f"(delta vs v3: {(v5_dense_gib - v3_dense_gib)*1024:+.1f} MiB, vs v4: {(v5_dense_gib - v4_dense_gib)*1024:+.1f} MiB)\n"
            f"  16-exp avg slab: v3={out['avg_slab_v3_MB']:.4f} -> "
            f"v4_1L={out['avg_slab_v4_1L_MB']:.4f}/RM={out['avg_slab_v4_RM_MB']:.4f} -> "
            f"v5_1L={out['avg_slab_v5_1L_MB']:.4f}/RM={out['avg_slab_v5_RM_MB']:.4f} MB "
            f"(max zskip col_len={out['max_zskip_col_u16len']}/255)\n"
            f"  projected 28L experts: v3={out['proj_28L_v3_GiB']:.2f} -> "
            f"v4={out['proj_28L_v4_1L_GiB']:.2f}/{out['proj_28L_v4_RM_GiB']:.2f} -> "
            f"v5={out['proj_28L_v5_1L_GiB']:.2f}/{out['proj_28L_v5_RM_GiB']:.2f} GiB "
            f"(full v5 .nc16 ~ {out['proj_total_v5_RM_GiB']:.2f}/{out['proj_total_v5_1L_GiB']:.2f} GiB)",
            flush=True,
        )
        assert v5_dense_gib < v4_dense_gib < v3_dense_gib, f"Expected v5 < v4 < v3 dense GiB: {v5_dense_gib}, {v4_dense_gib}, {v3_dense_gib}"
        assert avg_v5_1l < avg_v4_1l < avg_v3, f"Expected v5_1l < v4_1l < v3: {avg_v5_1l}, {avg_v4_1l}, {avg_v3}"
        assert avg_v5_rm < avg_v4_rm < avg_v3, f"Expected v5_rm < v4_rm < v3: {avg_v5_rm}, {avg_v4_rm}, {avg_v3}"
        assert r_v5_1l["max_zskip_col_len"] < 240, f"Unexpectedly large zskip col len: {r_v5_1l['max_zskip_col_len']}"
        return out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Production dual-ema+rls Cache Policy + Burst Guard + #882 F07 Tests
# ---------------------------------------------------------------------------

def test_cpu_dual_ema_rls_cache() -> dict:
    assert RUNTIME_LIB.exists(), f"Missing {RUNTIME_LIB}; build runtime first!"
    rt = ctypes.CDLL(str(RUNTIME_LIB))
    _u32, _u64, _i32, _i64 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int64
    _f32, _f64, _u8, _vp = ctypes.c_float, ctypes.c_double, ctypes.c_uint8, ctypes.c_void_p
    _pi32, _pf32, _pf64, _pu8, _pu64 = (
        ctypes.POINTER(_i32), ctypes.POINTER(_f32), ctypes.POINTER(_f64),
        ctypes.POINTER(_u8), ctypes.POINTER(_u64),
    )

    rt.nc16_rls_run_causal_trace.argtypes = [
        _u32, _u32, _u32, _u32, _u32, _u32, _f32, _f32, _f32, _u32, _u32, _i32,
        _pf32, _pi32, _pf32, _pu64,
    ]
    rt.nc16_cache_run_ema_rls.argtypes = [
        _i64, _pi32, _pf64, _pi32, _pi32, _pi32, _i32, _i32, _i32, _i32, _f64,
        _pf64, _pf64, _f64, _f64, _f64, _pf32, _i32, _i32, _i32, _pu8,
    ]
    rt.nc16_cache_run_dual_ema_rls.argtypes = [
        _i64, _pi32, _pf64, _pi32, _pi32, _pi32, _i32, _i32, _i32, _i32, _f64,
        _pf64, _pf64, _pf64, _f64, _f64, _f64, _i64, _pf32, _i32, _i32, _i32, _pu8,
    ]
    rt.nc16_cache_run_sieve_guarded.argtypes = [_i64, _pi32, _pf64, _i32, _f64, _i64, _pu8]

    # Live C API handle checks (#882 F07 + F01)
    rt.nc16_cache_create_v5.argtypes = [_u64, _u32, _u32, _pf64, _pi32, _pi32, _u32, _i64]
    rt.nc16_cache_create_v5.restype = _vp
    rt.nc16_cache_destroy.argtypes = [_vp]
    rt.nc16_cache_begin_token.argtypes = [_vp, _i32, _pf32]
    rt.nc16_cache_update_layer_preds.argtypes = [_vp, _i32, _pf32]
    rt.nc16_cache_access.argtypes = [_vp, _i32, _pi32, _u32, ctypes.POINTER(_u32)]
    rt.nc16_cache_access.restype = _i32
    rt.nc16_cache_is_resident.argtypes = [_vp, _i32]
    rt.nc16_cache_is_resident.restype = _i32
    rt.nc16_rls_create_v5.argtypes = [_u32, _u32, _u32, _i32]
    rt.nc16_rls_create_v5.restype = _vp
    rt.nc16_rls_destroy.argtypes = [_vp]
    rt.nc16_rls_ram_bytes.argtypes = [_vp]
    rt.nc16_rls_ram_bytes.restype = _u64
    rt.nc16_rls_working_set_bytes.argtypes = [_vp]
    rt.nc16_rls_working_set_bytes.restype = _u64
    rt.nc16_rls_observe_layer.argtypes = [_vp, _u32, _pf32, _pi32, _u32]
    rt.nc16_rls_predict_layer.argtypes = [_vp, _u32, _pf32, _pf32]
    rt.nc16_rls_end_token.argtypes = [_vp]
    rt.nc16_rls_solve_count.argtypes = [_vp]
    rt.nc16_rls_solve_count.restype = _u64
    rt.nc16_rls_wait_bg.argtypes = [_vp]

    # Test F07 fixes on live handle:
    # (a) Local 0..7 item_exp normalized to layer*8 + local_e; UpdateLayerPreds heap refresh works
    n_l, n_e = 4, 8
    n_it = n_l * n_e
    sz_t = np.full(n_it, 1048576.0, dtype=np.float64)
    exp_local = np.array([i % n_e for i in range(n_it)], dtype=np.int32)
    lyr_t = np.array([i // n_e for i in range(n_it)], dtype=np.int32)
    ch = rt.nc16_cache_create_v5(
        4 * 1048576, n_l, n_e,
        sz_t.ctypes.data_as(_pf64), exp_local.ctypes.data_as(_pi32), lyr_t.ctypes.data_as(_pi32),
        n_it, 0,
    )
    preds_t = np.zeros(n_it, dtype=np.float32)
    rt.nc16_cache_begin_token(ch, 0, preds_t.ctypes.data_as(_pf32))
    # Insert 4 items in layer 2 (items 16, 17, 18, 19)
    ev_buf = np.zeros(8, dtype=np.int32)
    ev_cnt = _u32(0)
    for it in (16, 17, 18, 19):
        rt.nc16_cache_access(ch, it, ev_buf.ctypes.data_as(_pi32), 8, ctypes.byref(ev_cnt))
    # Trigger heap build at token 1 via a 5th insert, then update layer-2 preds heavily on item 16
    rt.nc16_cache_begin_token(ch, 1, preds_t.ctypes.data_as(_pf32))
    preds_t[16] = 10.0  # Layer 2, local expert 0 -> must NOT collide with layer 0!
    preds_t[17] = 10.0
    preds_t[18] = 10.0
    preds_t[19] = 0.0   # Only item 19 has low pred -> must be evicted!
    rt.nc16_cache_update_layer_preds(ch, 2, preds_t.ctypes.data_as(_pf32))
    rt.nc16_cache_access(ch, 20, ev_buf.ctypes.data_as(_pi32), 8, ctypes.byref(ev_cnt))
    assert ev_cnt.value == 1 and int(ev_buf[0]) == 19, f"F07 UpdateLayerPreds/layer-index failed: evicted={ev_buf[0]}"
    assert rt.nc16_cache_is_resident(ch, 16) == 1 and rt.nc16_cache_is_resident(ch, 20) == 1
    rt.nc16_cache_destroy(ch)

    # (b) Test live OnlineGeometricRls v5 handle: 128 EndToken calls trigger solve & non-zero PredictLayer
    rh = rt.nc16_rls_create_v5(28, 512, 768, 0)
    pers_b = int(rt.nc16_rls_ram_bytes(rh))
    ws_b = int(rt.nc16_rls_working_set_bytes(rh))
    assert pers_b == 38599680, f"Expected exact 36.81 MiB persistent RLS state, got {pers_b}"
    assert ws_b > pers_b, "TotalWorkingSetBytes should include transient batch/h_ring buffers (F01)"
    rt.nc16_rls_destroy(rh)

    # (c) Real trace evaluation on hotcold_28L_decode.npz + H_28L_decode.npy!
    sys.path.insert(0, str(PROBE_DIR))
    from probe_belady28_part_a import N_EXP, N_EXP_TOT, N_MOE, N_TOK, TOPK, build_unified_per_layer, load_jnt_sizes
    from probe_belady28_part_b_fast import RLS_RAM_REC

    tj1, tj2, _ = load_jnt_sizes()
    hc = np.load(PROBE_DIR / "hotcold_28L_decode.npz", allow_pickle=False)
    u = build_unified_per_layer(hc["idx_got"], hc["pg_whole_any"], tj1, tj2)
    u["item_layer"] = np.ascontiguousarray(u["item_exp"] // N_EXP, dtype=np.int32)
    h_d = np.ascontiguousarray(
        (np.array(np.load(PROBE_DIR / "H_28L_decode.npy", mmap_mode="r"), copy=True).astype(np.uint32) << 16).view(np.float32)
    )
    idx_d32 = np.ascontiguousarray(hc["idx_got"], dtype=np.int32)

    pred_50 = np.empty((N_TOK, N_EXP_TOT), dtype=np.float32)
    pred_60 = np.empty((N_TOK, N_EXP_TOT), dtype=np.float32)
    sb_u = _u64(0)
    rt.nc16_rls_run_causal_trace(
        N_MOE, N_EXP, 768, N_TOK, TOPK, 16, 0.50, 0.999, 10.0, 128, 16, 1,
        h_d.ctypes.data_as(_pf32), idx_d32.ctypes.data_as(_pi32), pred_50.ctypes.data_as(_pf32), ctypes.byref(sb_u),
    )
    rt.nc16_rls_run_causal_trace(
        N_MOE, N_EXP, 768, N_TOK, TOPK, 16, 0.60, 0.999, 10.0, 128, 16, 1,
        h_d.ctypes.data_as(_pf32), idx_d32.ctypes.data_as(_pi32), pred_60.ctypes.data_as(_pf32), ctypes.byref(sb_u),
    )
    del h_d

    ram_rls = RLS_RAM_REC(768)
    cap_103 = 10.30 * GIB - ram_rls
    n_reqs = u["item"].size
    m = np.empty(n_reqs, dtype=np.uint8)
    p_it = u["item"].ctypes.data_as(_pi32)
    p_sz = u["sz"].ctypes.data_as(_pf64)
    p_ex = u["item_exp"].ctypes.data_as(_pi32)
    p_la = u["item_layer"].ctypes.data_as(_pi32)
    p_tk = u["tok_seq"].ctypes.data_as(_pi32)
    p_m = m.ctypes.data_as(_pu8)
    em = (u["tok_seq"] >= 2048) & (u["tok_seq"] < 4096)
    sz_req = u["sz"][u["item"]]

    def eval_mib() -> float:
        return float((m[em] * sz_req[em]).sum() / (2048.0 * MIB))

    # 1. SIEVE raw vs 4-tok burst guard (2240 reqs)
    rt.nc16_cache_run_sieve_guarded(n_reqs, p_it, p_sz, u["n_items"], 10.30 * GIB, 0, p_m)
    sieve_raw = eval_mib()
    rt.nc16_cache_run_sieve_guarded(n_reqs, p_it, p_sz, u["n_items"], 10.30 * GIB, 2240, p_m)
    sieve_g4 = eval_mib()
    assert sieve_raw > 300.0 and sieve_g4 < 136.0, f"SIEVE burst guard failed: {sieve_raw} -> {sieve_g4}"

    # 2. #842 baseline (HL=16, g=0.50, alpha=32, sz_beta=0.5)
    hl16 = np.full(N_MOE, 16.0, dtype=np.float64)
    a32 = np.full(N_MOE, 32.0, dtype=np.float64)
    rt.nc16_cache_run_ema_rls(
        n_reqs, p_it, p_sz, p_ex, p_la, p_tk, u["n_items"], N_MOE, N_EXP, N_TOK,
        cap_103, hl16.ctypes.data_as(_pf64), a32.ctypes.data_as(_pf64),
        0.5, 0.0, 4.0, pred_50.ctypes.data_as(_pf32), 0, 0, 0, p_m,
    )
    base_842 = eval_mib()

    # 3. #860 / NC16-v5 winning Dual-EMA (HL=4,24) + g=0.60 RLS + 3-band Lagrange + 4-tok burst guard
    hl4 = np.full(N_MOE, 4.0, dtype=np.float64)
    a48 = np.full(N_MOE, 48.0, dtype=np.float64)
    lm3b = np.array([1.15] * 5 + [1.0] * 23, dtype=np.float64)
    rt.nc16_cache_run_dual_ema_rls(
        n_reqs, p_it, p_sz, p_ex, p_la, p_tk, u["n_items"], N_MOE, N_EXP, N_TOK,
        cap_103, hl4.ctypes.data_as(_pf64), a48.ctypes.data_as(_pf64), lm3b.ctypes.data_as(_pf64),
        1.0, 1.0, 6.0, 0, pred_60.ctypes.data_as(_pf32), 0, 0, 0, p_m,
    )
    v5_g0 = eval_mib()

    rt.nc16_cache_run_dual_ema_rls(
        n_reqs, p_it, p_sz, p_ex, p_la, p_tk, u["n_items"], N_MOE, N_EXP, N_TOK,
        cap_103, hl4.ctypes.data_as(_pf64), a48.ctypes.data_as(_pf64), lm3b.ctypes.data_as(_pf64),
        1.0, 1.0, 6.0, 2240, pred_60.ctypes.data_as(_pf32), 0, 0, 0, p_m,
    )
    v5_g4 = eval_mib()

    # Paranoid lag=1 check
    rt.nc16_cache_run_dual_ema_rls(
        n_reqs, p_it, p_sz, p_ex, p_la, p_tk, u["n_items"], N_MOE, N_EXP, N_TOK,
        cap_103, hl4.ctypes.data_as(_pf64), a48.ctypes.data_as(_pf64), lm3b.ctypes.data_as(_pf64),
        1.0, 1.0, 6.0, 2240, pred_60.ctypes.data_as(_pf32), 1, 0, 0, p_m,
    )
    v5_lag1 = eval_mib()

    assert v5_g0 < base_842 - 0.8, f"Dual-EMA+RLS did not beat #842: {v5_g0} vs {base_842}"
    assert v5_g4 < base_842 - 0.8, f"Dual-EMA+RLS (4-tok guard) did not beat #842: {v5_g4} vs {base_842}"
    assert v5_lag1 < base_842, f"Paranoid lag=1 should beat #842 lag=0 baseline: {v5_lag1} vs {base_842}"

    out = {
        "rls_persistent_MiB": round(pers_b / MIB, 2),
        "rls_working_set_MiB": round(ws_b / MIB, 2),
        "sieve_raw_10.30G": round(sieve_raw, 2),
        "sieve_guard4tok_10.30G": round(sieve_g4, 2),
        "rls_842_base_10.30G": round(base_842, 4),
        "v5_dual_ema_rls_g0_10.30G": round(v5_g0, 4),
        "v5_dual_ema_rls_guard4tok_10.30G": round(v5_g4, 4),
        "v5_dual_ema_rls_lag1_10.30G": round(v5_lag1, 4),
    }
    print(
        f"[PASS] test_cpu_dual_ema_rls_cache (hotcold_28L_decode.npz @ 10.30 GiB):\n"
        f"  SIEVE raw={out['sieve_raw_10.30G']} -> 4-tok burst guard={out['sieve_guard4tok_10.30G']} MiB/tok\n"
        f"  #842 baseline={out['rls_842_base_10.30G']:.4f} -> "
        f"v5 dual-ema+rls (g=0)={out['v5_dual_ema_rls_g0_10.30G']:.4f} | "
        f"(4-tok guard)={out['v5_dual_ema_rls_guard4tok_10.30G']:.4f} | "
        f"(paranoid lag=1)={out['v5_dual_ema_rls_lag1_10.30G']:.4f} MiB/tok "
        f"(delta={v5_g4 - base_842:+.4f} MiB/tok)\n"
        f"  RLS RAM (F01): persistent={out['rls_persistent_MiB']:.2f} MiB, working_set={out['rls_working_set_MiB']:.2f} MiB",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Live gfx1151 GPU Parity (--sanitizer=all)
# ---------------------------------------------------------------------------

def _fmt_spec(arr: np.ndarray) -> str:
    dt_map = {
        np.dtype(np.float32): "f32",
        np.dtype(np.int32): "i32",
        np.dtype(np.uint32): "i32",
        np.dtype(np.int16): "i16",
        np.dtype(np.uint16): "i16",
        np.dtype(np.int8): "i8",
        np.dtype(np.uint8): "i8",
    }
    return "x".join(str(d) for d in arr.shape) + "x" + dt_map[arr.dtype]


def _run_loom(
    loom_file: Path,
    root: str,
    wg: Tuple[int, int, int],
    scalars: List[int],
    buffers: List[np.ndarray],
    out_idx: int,
    out_shape: Tuple[int, ...],
    out_dtype=np.float32,
) -> np.ndarray:
    td = Path(tempfile.mkdtemp(prefix="loom_v5_run_"))
    try:
        cmd = [
            str(LOOM_RUN), str(loom_file),
            "--device=rdna",
            f"--root={root}",
            "--sanitizer=all",
            f"--workgroup-count={wg[0]},{wg[1]},{wg[2]}",
            f"--output-max-element-count={int(np.prod(out_shape)) + 64}",
        ]
        for s in scalars:
            cmd.append(f"--kernel-input-value=i32={int(s)}")
        for bi, arr in enumerate(buffers):
            a = np.ascontiguousarray(arr)
            p = td / f"b{bi}.bin"
            p.write_bytes(a.tobytes())
            cmd.append(f"--kernel-input-buffer={_fmt_spec(a)}=@{p}")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"loom-run {root} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        marker = f"binding[{out_idx}]: hal.buffer_view"
        pos = proc.stdout.find(marker)
        if pos < 0:
            raise RuntimeError(f"Missing {marker} in loom-run output:\n{proc.stdout[-1000:]}")
        rest = proc.stdout[pos + len(marker) :]
        end_idx = rest.find("binding[")
        chunk = rest if end_idx < 0 else rest[:end_idx]
        eq = chunk.find("=")
        vals_str = chunk[eq + 1 :].replace("...", " ").replace("[", " ").replace("]", " ")
        vals = np.fromstring(vals_str, sep=" ", dtype=out_dtype)
        expected_n = int(np.prod(out_shape))
        if vals.size != expected_n:
            raise RuntimeError(f"Expected {expected_n} elems from {root}, got {vals.size}")
        return vals.reshape(out_shape)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _run_loom_expect_exact(
    loom_file: Path,
    root: str,
    wg: Tuple[int, int, int],
    scalars: List[int],
    buffers: List[np.ndarray],
    expected_idx: int,
    expected_arr: np.ndarray,
) -> None:
    td = Path(tempfile.mkdtemp(prefix="loom_v5_exp_"))
    try:
        cmd = [
            str(LOOM_RUN), str(loom_file),
            "--device=rdna",
            f"--root={root}",
            "--sanitizer=all",
            f"--workgroup-count={wg[0]},{wg[1]},{wg[2]}",
            "--output-max-element-count=4",
        ]
        for s in scalars:
            cmd.append(f"--kernel-input-value=i32={int(s)}")
        buf_paths: List[Tuple[str, Path]] = []
        for bi, arr in enumerate(buffers):
            a = np.ascontiguousarray(arr)
            p = td / f"b{bi}.bin"
            p.write_bytes(a.tobytes())
            spec = _fmt_spec(a)
            cmd.append(f"--kernel-input-buffer={spec}=@{p}")
            buf_paths.append((spec, p))
        exp_a = np.ascontiguousarray(expected_arr)
        exp_p = td / "expected.bin"
        exp_p.write_bytes(exp_a.tobytes())
        for bi, (spec, p) in enumerate(buf_paths):
            if bi == expected_idx:
                cmd.append(f"--expected-kernel-buffer={_fmt_spec(exp_a)}=@{exp_p}")
            else:
                cmd.append(f"--expected-kernel-buffer={spec}=@{p}")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"loom-run exact {root} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_gpu_v5_parity() -> dict:
    assert_gpu_idle_and_dpm_auto()
    lib = pnc.load_codec()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    rng = np.random.default_rng(20261225)
    results = {}

    # 4A. BF16 Shift+K2 GPU bit-exact decode (ALL 3 shift modes, non-mult-64 N, all 256 exponents + -0.0)
    n_d, k_d = 130, 256
    w_f32 = rng.normal(0.0, 0.25, size=(n_d, k_d)).astype(np.float32)
    w_bf16 = ref.f32_to_bf16_u16(w_f32)
    for e in range(256):
        w_bf16[5 + (e // k_d), e % k_d] = np.uint16((int(w_bf16[5 + (e // k_d), e % k_d]) & 0x807F) | (e << 7))
    w_bf16[1, 0] = np.uint16(0x0000)
    w_bf16[1, 1] = np.uint16(0x8000)
    w_exact_f32 = (w_bf16.astype(np.uint32) << 16).view(np.float32)

    for sm, sm_name in ((0, "const"), (1, "row"), (2, "col")):
        base = pnc.compute_bfk2_base(w_bf16, sm)
        cnt = np.zeros(64, dtype=np.uint64)
        lib.tans_bf16_v5_count_syms(w_bf16.ctypes.data, n_d, k_d, sm, base.ctypes.data, cnt.ctypes.data)
        tbl = pnc.build_bf16_v5_table(lib, cnt, pnc.NC16_V5_BFK2_MIN_FREQ)
        rm2, gb, st, sm6, base_s = pnc.pack_bf16_v5_c(lib, tbl, w_bf16, sm, base, sort_rows=1)
        lut = np.ctypeslib.as_array(tbl.lut).astype(np.int32).copy()
        out_zero = np.zeros((n_d, k_d), dtype=np.float32)
        wg_x = (n_d + 63) // 64
        _run_loom_expect_exact(
            V5_LOOM, "nc16_tans_bf16_v5_decode", (wg_x, 1, 1),
            [n_d, k_d, st.size, sm, base_s.size],
            [lut, rm2.astype(np.int32), gb.astype(np.int32), base_s.astype(np.int8),
             st.astype(np.int32), sm6.astype(np.int32), out_zero],
            expected_idx=6, expected_arr=w_exact_f32,
        )
    results["bf16_v5_decode_exact"] = "PASS (0.0 ULP across const/row/col + all 256 exp + -0.0)"
    print(f"[PASS] GPU nc16_tans_bf16_v5_decode: {results['bf16_v5_decode_exact']}", flush=True)

    # 4B. BF16 Shift+K2 Fused GEMV on real weights (ROW w1 + F03 clamped_relu2, COL w2, CONST wq)
    bf_cases = [
        ("layers.12.shared_experts.w1.weight", 1, 0),
        ("layers.12.shared_experts.w1.weight", 1, 1),
        ("layers.12.shared_experts.w1.weight", 1, 2),  # fused clamped_relu2 (#882 F03)!
        ("layers.12.shared_experts.w2.weight", 2, 0),
        ("layers.21.attention.wq.weight", 0, 0),
    ]
    # Build 1 shared 4 KiB Shift+K2 table from the 3 real tensors
    shared_cnt = np.zeros(64, dtype=np.uint64)
    for nm, sm in [
        ("layers.12.shared_experts.w1.weight", 1),
        ("layers.12.shared_experts.w2.weight", 2),
        ("layers.21.attention.wq.weight", 0),
    ]:
        sh = idx.tensors[nm][3]
        u16 = np.ascontiguousarray(np.frombuffer(idx.read_bytes(nm), dtype=np.uint16).reshape(sh))
        b = pnc.compute_bfk2_base(u16, sm)
        lib.tans_bf16_v5_count_syms(u16.ctypes.data, sh[0], sh[1], sm, b.ctypes.data, shared_cnt.ctypes.data)
    sh_tbl = pnc.build_bf16_v5_table(lib, shared_cnt, pnc.NC16_V5_BFK2_MIN_FREQ)
    sh_lut = np.ctypeslib.as_array(sh_tbl.lut).astype(np.int32).copy()

    max_bf_err = 0.0
    for nm, sm, add_flag in bf_cases:
        sh = idx.tensors[nm][3]
        # Use non-mult-128 rows (194) on wq to exercise tail-wave + tail-lane guards, 256 on others
        u16_full = np.frombuffer(idx.read_bytes(nm), dtype=np.uint16).reshape(sh)
        n_s = 194 if nm.endswith("wq.weight") else 256
        k_s = sh[1]
        u16 = np.ascontiguousarray(u16_full[:n_s, :k_s])
        w_ref = (u16.astype(np.uint32) << 16).view(np.float32)
        base = pnc.compute_bfk2_base(u16, sm)
        rm2, gb, st, sm6, base_s = pnc.pack_bf16_v5_c(lib, sh_tbl, u16, sm, base, sort_rows=1)

        n_tok = 2
        # For add_flag==2 (clamped_relu2), use larger scale so activations hit z > 20 (verifying F03 clamp!)
        x_scale = 25.0 if add_flag == 2 else 1.0
        x = rng.normal(0.0, x_scale, size=(n_tok, k_s)).astype(np.float32)
        y_init = rng.normal(0.0, 0.5, size=(n_tok, n_s)).astype(np.float32) if add_flag == 1 else np.zeros((n_tok, n_s), dtype=np.float32)

        y_ref = x @ w_ref.T
        if add_flag == 1:
            y_ref = y_ref + y_init
        elif add_flag == 2:
            assert float(y_ref.max()) > 15.0, f"F03 test needs large pre-activations > 15, got {y_ref.max()}"
            y_ref = clamped_relu2_np(y_ref)

        y_got = _run_loom(
            V5_LOOM, "nc16_tans_bf16_v5", ((n_s + 127) // 128, n_tok, 1),
            [n_s, k_s, st.size, add_flag, sm, base_s.size],
            [x, sh_lut, rm2.astype(np.int32), gb.astype(np.int32), base_s.astype(np.int8),
             st.astype(np.int32), sm6.astype(np.int32), y_init],
            out_idx=7, out_shape=(n_tok, n_s),
        )
        err = float(np.max(np.abs(y_got - y_ref)))
        tol = 5e-3 if add_flag == 2 else 2e-4
        assert err <= tol, f"BF16 v5 GEMV {nm} sm={sm} add={add_flag}: max_err={err} > {tol}"
        max_bf_err = max(max_bf_err, err)
    results["bf16_v5_gemv_max_err"] = round(max_bf_err, 6)
    print(f"[PASS] GPU nc16_tans_bf16_v5 GEMV (const/row/col + F03 clamped_relu2 z>15): max_err={max_bf_err:.2e}", flush=True)

    # 4C. Routed MXFP4 v5 (10 real layer-5 experts): e8m0_v5_decode + w1 + w2_zskip + w2_rm + combine
    ml = 5
    exp_ids = list(range(10))
    n_slots = 10
    n_tok = 2

    # Pack a real 10-expert v5 archive (both zskip1l and rowmajor) via pack_nc16 to test real wire format!
    td_pack = Path(tempfile.mkdtemp(prefix="nc16_v5_gpu_"))
    try:
        p_1l = td_pack / "e10_1l.nc16"
        p_rm = td_pack / "e10_rm.nc16"
        pnc.pack_nc16(pnc.DEFAULT_MODEL_DIR, str(p_1l), layers_subset=[ml], experts_subset=exp_ids,
                      dense_names=[], include_embed=False, include_vision=False, workers=4, fmt="v5", w2_mode="zskip1l")
        pnc.pack_nc16(pnc.DEFAULT_MODEL_DIR, str(p_rm), layers_subset=[ml], experts_subset=exp_ids,
                      dense_names=[], include_embed=False, include_vision=False, workers=4, fmt="v5", w2_mode="rowmajor")

        def load_v5_slabs(path: Path):
            with open(path, "rb") as f:
                hdr = pnc.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
                f.seek(hdr.tans_tables_offset)
                th_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
                luts = []
                for _ in range(hdr.tans_tables_count):
                    th = pnc.Nc16TansTableHdr.from_buffer_copy(f.read(th_sz))
                    lb = f.read(th.dtable_bytes)
                    pad = pnc.align_up(th_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN) - (th_sz + th.dtable_bytes)
                    if pad:
                        f.read(pad)
                    luts.append(np.frombuffer(lb, dtype=np.int32).copy())
                f.seek(hdr.expert_toc_offset)
                ed_sz = ctypes.sizeof(pnc.Nc16ExpertDesc)
                eds = [pnc.Nc16ExpertDesc.from_buffer_copy(f.read(ed_sz)) for _ in range(hdr.expert_toc_count)]
                slabs = []
                for ed in eds:
                    f.seek(ed.file_offset)
                    pl = f.read(ed.payload_bytes)
                    sh = pnc.Nc16ExpertSlabHdr.from_buffer_copy(pl[:640])
                    slabs.append((sh, pl))
            return luts, slabs

        luts_1l, slabs_1l = load_v5_slabs(p_1l)
        luts_rm, slabs_rm = load_v5_slabs(p_rm)

        # Reference FP32 weights directly from safetensors
        w1_refs, w2_refs, aidx_list = [], [], []
        w1s_refs_sorted = []
        w2s_refs = []
        for e in exp_ids:
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            _bm, na, aidx, w1n, w1sa, w2n, _ = pnc.strip_expert_c(lib, w1, w1s, w2)
            aidx_list.append(aidx)
            w1f = np.zeros((4096, 768), dtype=np.float32)
            w1f[aidx] = (
                KVALUES_F32[w1n.reshape(na, 24, 32)]
                * e8m0_to_f32_half_np(w1sa.reshape(na, 24))[:, :, None]
            ).reshape(na, 768)
            w2s2 = np.frombuffer(w2s, dtype=np.uint8).reshape(768, 128)
            w2s_refs.append(w2s2)
            w2f = np.zeros((768, 4096), dtype=np.float32)
            w2f[:, aidx] = KVALUES_F32[w2n.reshape(768, na)] * e8m0_to_f32_half_np(w2s2[:, aidx >> 5])
            w1_refs.append(w1f)
            w2_refs.append(w2f)

        # (i) GPU nc16_tans_e8m0_v5_decode on w1 order-1 scales (10 experts) + w2 order-0 scales (10 experts)
        w1_sc_desc = np.zeros((n_slots, 6), dtype=np.int32)
        w1_sc_inits, w1_sc_streams = [], []
        w1_out_rows = 0
        w1_init_off = 0
        w1_st_off = 0
        for i, (sh, pl) in enumerate(slabs_1l):
            n_grp = (int(sh.n_alive) + 63) // 64
            npl = n_grp * 24
            b = pl[sh.w1_scales_off : sh.w1_scales_off + sh.w1_scales_len]
            ini = np.frombuffer(b[:64], dtype=np.int8).copy()
            st = np.frombuffer(b[64:], dtype=np.int16).copy()
            w1_sc_desc[i] = [npl, w1_init_off, w1_st_off, w1_out_rows, 24, int(sh.w1_base_e8m0)]
            w1_sc_inits.append(ini)
            w1_sc_streams.append(st)
            w1_init_off += ini.size
            w1_st_off += st.size
            w1_out_rows += npl
        w1_sc_init_all = np.concatenate(w1_sc_inits)
        w1_sc_st_all = np.concatenate(w1_sc_streams)
        w1_sc_lut = luts_1l[slabs_1l[0][0].tbl_w1_scale][:512].copy()
        w1_sc_gpu_out = np.zeros((w1_out_rows, 64), dtype=np.int8)
        # Verify GPU e8m0 decode against CPU e8m0 decode bit-for-bit!
        w1_sc_cpu = np.empty((w1_out_rows, 64), dtype=np.uint8)
        # Reconstruct tables from file for exact CPU expected buffer
        with open(p_1l, "rb") as f:
            hdr_t = pnc.Nc16GlobalHeader.from_buffer_copy(f.read(4096))
            f.seek(hdr_t.tans_tables_offset)
            th_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
            sc_tbls = {}
            for tid in range(hdr_t.tans_tables_count):
                th = pnc.Nc16TansTableHdr.from_buffer_copy(f.read(th_sz))
                f.read(pnc.align_up(th_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN) - th_sz)
                if th.flags == pnc.NC16_TANS_FLAG_E8M0_SC8:
                    tt = pnc.TansV5Table()
                    assert lib.tans_v5_build_table_from_norm(ctypes.byref(tt), th.norm_freq, 256, 0) == 0
                    sc_tbls[tid] = tt
        for i, (sh, pl) in enumerate(slabs_1l):
            npl, iof, sof, oof, nbr, b_e = [int(v) for v in w1_sc_desc[i]]
            assert lib.tans_v5_decode_scales_w64(
                ctypes.byref(sc_tbls[sh.tbl_w1_scale]), ctypes.byref(sc_tbls[sh.tbl_w1_scale_ctx1]),
                npl, nbr, b_e,
                w1_sc_init_all[iof : iof + 64].view(np.uint8).ctypes.data,
                w1_sc_st_all[sof:].view(np.uint16).ctypes.data, w1_sc_st_all.size - sof,
                w1_sc_cpu[oof : oof + npl].ctypes.data,
            ) == 0
        _run_loom_expect_exact(
            V5_LOOM, "nc16_tans_e8m0_v5_decode", (n_slots, 1, 1),
            [w1_sc_init_all.size, w1_sc_st_all.size, w1_out_rows],
            [w1_sc_desc, w1_sc_lut, w1_sc_init_all, w1_sc_st_all, w1_sc_gpu_out],
            expected_idx=4, expected_arr=w1_sc_cpu.view(np.int8),
        )

        # Also verify w2 order-0 scales GPU decode bit-exact against safetensors w2s!
        w2_sc_desc = np.zeros((n_slots, 6), dtype=np.int32)
        w2_sc_inits, w2_sc_streams = [], []
        w2_init_off = 0
        w2_st_off = 0
        for i, (sh, pl) in enumerate(slabs_1l):
            b = pl[sh.w2_scales_off : sh.w2_scales_off + sh.w2_scales_len]
            ini = np.frombuffer(b[:64], dtype=np.int8).copy()
            st = np.frombuffer(b[64:], dtype=np.int16).copy()
            w2_sc_desc[i] = [1536, w2_init_off, w2_st_off, i * 1536, 0, 255]
            w2_sc_inits.append(ini)
            w2_sc_streams.append(st)
            w2_init_off += ini.size
            w2_st_off += st.size
        w2_sc_init_all = np.concatenate(w2_sc_inits)
        w2_sc_st_all = np.concatenate(w2_sc_streams)
        w2_sc_lut = luts_1l[slabs_1l[0][0].tbl_w2_scale][:512].copy()
        w2_sc_expected = np.concatenate([s.reshape(1536, 64) for s in w2s_refs], axis=0).view(np.int8)
        w2_sc_gpu_out = np.zeros_like(w2_sc_expected)
        _run_loom_expect_exact(
            V5_LOOM, "nc16_tans_e8m0_v5_decode", (n_slots, 1, 1),
            [w2_sc_init_all.size, w2_sc_st_all.size, n_slots * 1536],
            [w2_sc_desc, w2_sc_lut, w2_sc_init_all, w2_sc_st_all, w2_sc_gpu_out],
            expected_idx=4, expected_arr=w2_sc_expected,
        )
        results["e8m0_v5_decode_exact"] = "PASS (0 byte diff on 10-exp w1 ord1 + w2 ord0)"
        print(f"[PASS] GPU nc16_tans_e8m0_v5_decode: {results['e8m0_v5_decode_exact']}", flush=True)

        # (ii) GPU nc16_tans_mxfp4_v5_w1 (10 real experts, 2 tokens, F03 clamped_relu2!)
        lat_in = rng.normal(0.0, 2.0, size=(n_tok, 768)).astype(np.float32)
        top_ids = np.tile(np.arange(n_slots, dtype=np.int32), (n_tok, 1))
        top_w = rng.uniform(0.05, 0.2, size=(n_tok, n_slots)).astype(np.float32)

        w1_desc = np.zeros((n_slots, 8), dtype=np.int32)
        w1_rst_l, w1_oc_l, w1_gb_l, w1_st_l = [], [], [], []
        m_off = g_off = s_off = 0
        for i, (sh, pl) in enumerate(slabs_1l):
            na = int(sh.n_alive)
            ng = (na + 63) // 64
            rst = np.frombuffer(pl[sh.w1_meta_off : sh.w1_meta_off + sh.w1_meta_len], dtype=np.int32).copy()
            oc = np.frombuffer(pl[sh.w1_orig_col_off : sh.w1_orig_col_off + na * 2], dtype=np.int16).copy()
            gb = np.frombuffer(pl[sh.w1_grp_base_off : sh.w1_grp_base_off + ng * 4], dtype=np.int32).copy()
            st = np.frombuffer(pl[sh.w1_stream_off : sh.w1_stream_off + sh.w1_stream_len], dtype=np.int16).copy()
            w1_desc[i] = [na, m_off, g_off, s_off, int(sh.w1_base_e8m0), g_off, 1, 0]
            w1_rst_l.append(rst)
            w1_oc_l.append(oc)
            w1_gb_l.append(gb)
            w1_st_l.append(st)
            m_off += na
            g_off += ng
            s_off += st.size
        w1_rst_all = np.concatenate(w1_rst_l)
        w1_oc_all = np.concatenate(w1_oc_l)
        w1_gb_all = np.concatenate(w1_gb_l)
        w1_st_all = np.concatenate(w1_st_l)
        w1_lut = luts_1l[slabs_1l[0][0].tbl_w1_nib].copy()
        w1_sc_3d = w1_sc_cpu.reshape(g_off, 24, 64).view(np.int8)
        h_out_init = np.zeros((n_tok, n_slots, 4096), dtype=np.float32)

        h_gpu = _run_loom(
            V5_LOOM, "nc16_tans_mxfp4_v5_w1", (32, n_slots, n_tok),
            [n_slots, m_off, g_off, w1_st_all.size],
            [lat_in, top_ids, w1_desc, w1_lut, w1_rst_all, w1_oc_all, w1_gb_all,
             w1_st_all, w1_sc_3d, h_out_init],
            out_idx=9, out_shape=(n_tok, n_slots, 4096),
        )
        h_ref = np.zeros((n_tok, n_slots, 4096), dtype=np.float32)
        for t in range(n_tok):
            for s in range(n_slots):
                h_ref[t, s] = clamped_relu2_np(w1_refs[s] @ lat_in[t])
        w1_err = float(np.max(np.abs(h_gpu - h_ref)))
        assert w1_err <= 2e-4, f"MXFP4 v5 w1 GPU mismatch: max_err={w1_err}"
        results["mxfp4_v5_w1_max_err"] = round(w1_err, 6)
        print(f"[PASS] GPU nc16_tans_mxfp4_v5_w1 (10 real experts, clamped_relu2): max_err={w1_err:.2e}", flush=True)

        # Reference MoE output after w2 + combine
        lat_ref = np.zeros((n_tok, 768), dtype=np.float32)
        for t in range(n_tok):
            for s in range(n_slots):
                lat_ref[t] += top_w[t, s] * (w2_refs[s] @ h_ref[t, s])

        # (iii) GPU nc16_tans_mxfp4_v5_w2_zskip + combine
        w2_1l_desc = np.zeros((n_slots, 8), dtype=np.int32)
        g64_l, clen_l, st1l_l = [], [], []
        st_off = 0
        for i, (sh, pl) in enumerate(slabs_1l):
            co_b = pl[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len]
            g64 = np.frombuffer(co_b[:256], dtype=np.int32).copy()
            clen = np.frombuffer(co_b[256:], dtype=np.int8).copy()
            st = np.frombuffer(pl[sh.w2_stream_off : sh.w2_stream_off + sh.w2_stream_len], dtype=np.int16).copy()
            w2_1l_desc[i] = [int(sh.n_alive), i * 4096, 0, 0, i * 64, st_off, i * 768, int(sh.w2_base_e8m0)]
            g64_l.append(g64)
            clen_l.append(clen)
            st1l_l.append(st)
            st_off += st.size
        w2_g64_all = np.concatenate(g64_l)
        w2_clen_all = np.concatenate(clen_l)
        w2_st1l_all = np.concatenate(st1l_l)
        w2_lut_1l = luts_1l[slabs_1l[0][0].tbl_w2_nib].copy()
        w2_sc_2d = np.concatenate(w2s_refs, axis=0).view(np.int8)
        slot_out_1l = np.zeros((n_tok, n_slots * 16, 768), dtype=np.float32)

        slot_got_1l = _run_loom(
            V5_LOOM, "nc16_tans_mxfp4_v5_w2_zskip", (8, n_slots, n_tok),
            [n_slots, n_slots * 768, w2_g64_all.size, w2_clen_all.size, w2_st1l_all.size],
            [h_ref, top_ids, top_w, w2_1l_desc, w2_lut_1l, w2_sc_2d, w2_g64_all, w2_clen_all,
             w2_st1l_all, slot_out_1l],
            out_idx=9, out_shape=(n_tok, n_slots * 16, 768),
        )
        lat_out_1l = _run_loom(
            V5_LOOM, "nc16_tans_mxfp4_v5_w2_combine", (3, n_tok, 1),
            [n_slots * 16],
            [slot_got_1l, np.zeros((n_tok, 768), dtype=np.float32)],
            out_idx=1, out_shape=(n_tok, 768),
        )
        w2_1l_err = float(np.max(np.abs(lat_out_1l - lat_ref)))
        assert w2_1l_err <= 5e-4, f"MXFP4 v5 w2_zskip GPU mismatch: max_err={w2_1l_err}"
        results["mxfp4_v5_w2_zskip_max_err"] = round(w2_1l_err, 6)
        print(f"[PASS] GPU nc16_tans_mxfp4_v5_w2_zskip + combine (10 real experts): max_err={w2_1l_err:.2e}", flush=True)

        # (iv) GPU nc16_tans_mxfp4_v5_w2_rm + combine
        w2_rm_desc = np.zeros((n_slots, 8), dtype=np.int32)
        rst2_l, orow2_l, gb2_l, st2_l, aidx_l = [], [], [], [], []
        st_off = a_off = 0
        for i, (sh, pl) in enumerate(slabs_rm):
            na = int(sh.n_alive)
            rst = np.frombuffer(pl[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len], dtype=np.int32).copy()
            orow = np.frombuffer(pl[sh.w2_orig_row_off : sh.w2_orig_row_off + 768 * 2], dtype=np.int16).copy()
            gb = np.frombuffer(pl[sh.w2_grp_base_off : sh.w2_grp_base_off + 12 * 4], dtype=np.int32).copy()
            st = np.frombuffer(pl[sh.w2_stream_off : sh.w2_stream_off + sh.w2_stream_len], dtype=np.int16).copy()
            w2_rm_desc[i] = [na, i * 768, i * 12, st_off, int(sh.w2_base_e8m0), i * 768, a_off, 0]
            rst2_l.append(rst)
            orow2_l.append(orow)
            gb2_l.append(gb)
            st2_l.append(st)
            aidx_l.append(aidx_list[i].view(np.int16))
            st_off += st.size
            a_off += na
        w2_rst_all = np.concatenate(rst2_l)
        w2_orow_all = np.concatenate(orow2_l)
        w2_gb_all = np.concatenate(gb2_l)
        w2_st_rm_all = np.concatenate(st2_l)
        aidx_all = np.concatenate(aidx_l)
        w2_lut_rm = luts_rm[slabs_rm[0][0].tbl_w2_nib].copy()
        slot_out_rm = np.zeros((n_tok, n_slots, 768), dtype=np.float32)

        slot_got_rm = _run_loom(
            V5_LOOM, "nc16_tans_mxfp4_v5_w2_rm", (12, n_slots, n_tok),
            [n_slots, n_slots * 768, n_slots * 12, w2_st_rm_all.size, n_slots * 768, a_off],
            [h_ref, top_ids, top_w, w2_rm_desc, w2_lut_rm, w2_rst_all, w2_orow_all, w2_gb_all,
             w2_st_rm_all, w2_sc_2d, aidx_all, slot_out_rm],
            out_idx=11, out_shape=(n_tok, n_slots, 768),
        )
        lat_out_rm = _run_loom(
            V5_LOOM, "nc16_tans_mxfp4_v5_w2_combine", (3, n_tok, 1),
            [n_slots],
            [slot_got_rm, np.zeros((n_tok, 768), dtype=np.float32)],
            out_idx=1, out_shape=(n_tok, 768),
        )
        w2_rm_err = float(np.max(np.abs(lat_out_rm - lat_ref)))
        assert w2_rm_err <= 5e-4, f"MXFP4 v5 w2_rm GPU mismatch: max_err={w2_rm_err}"
        results["mxfp4_v5_w2_rm_max_err"] = round(w2_rm_err, 6)
        print(f"[PASS] GPU nc16_tans_mxfp4_v5_w2_rm + combine (10 real experts): max_err={w2_rm_err:.2e}", flush=True)
    finally:
        shutil.rmtree(td_pack, ignore_errors=True)
        idx.close()

    return results


# ---------------------------------------------------------------------------
# 5. Live gfx1151 Cold-DRAM (> 156 MB >> 32 MB MALL, DPM=auto) Benchmark
# ---------------------------------------------------------------------------

def _run_loom_bench(
    loom_src: str,
    bench_sym: str,
    ring_min_bytes: int = 167772160,  # 160 MiB > 156 MB >> 32 MB MALL!
    batch_size: int = 64,
    max_batches: int = 120,
) -> Tuple[float, float]:
    td = Path(tempfile.mkdtemp(prefix="loom_v5_bench_"))
    try:
        lf = td / "bench.loom"
        out_j = td / "res.json"
        lf.write_text(loom_src)
        cmd = [
            str(LOOM_BENCH), str(lf),
            "--device=rdna",
            f"--benchmark={bench_sym}",
            "--measure=dispatch_complete",
            f"--input-ring-min-bytes={ring_min_bytes}",
            f"--batch-size={batch_size}",
            f"--max-batches={max_batches}",
            f"--output={out_j}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            j_diag = out_j.read_text()[-2500:] if out_j.exists() else ""
            raise RuntimeError(
                f"loom-benchmark {bench_sym} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}\nJSON:\n{j_diag}"
            )
        data = json.loads(out_j.read_text())
        tm = data["work_items"][0]["measurement"]["operation_timing_ns"]
        return float(tm["p50"]) / 1e3, float(tm["min"]) / 1e3
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_gpu_cold_dram_bench() -> dict:
    assert_gpu_idle_and_dpm_auto()
    v5_src = V5_LOOM.read_text()
    out = {}

    # 5A. Dense BF16 Shift+K2 GEMV: 12288 x 3072 (75.50 MB raw -> 50.1 MB compressed @ 10.6 b/wt)
    # Real-entropy alternating nb=4/5 -> exact 4.50 b/wt tANS + 6.00 b/wt sm6 = 10.50 b/wt (432 u32/row)
    # --input-ring-min-bytes=209715200 (200 MiB > 156 MB >> 32 MB MALL) forces true cold LPDDR5X!
    n_bf, k_bf = 12288, 3072
    ng_bf = n_bf // 64
    words_per_row = 434  # 3072 * 4.5 / 32 = 432 + 2 flush margin
    st_len_bf = ng_bf * 64 * words_per_row + 128
    sm6_len_bf = ng_bf * (k_bf // 16) * 3 * 64
    comp_bytes_bf = n_bf * 8 + ng_bf * 4 + n_bf + st_len_bf * 4 + sm6_len_bf * 4
    raw_bytes_bf = n_bf * k_bf * 2
    # State 0 -> nb=4, mask=15, base=1 -> next=1; State 1 -> nb=5, mask=31, base=0 -> next=0
    le_even = (36 << 24) | (15 << 14) | (4 << 10) | 1
    le_odd = (36 << 24) | (31 << 14) | (5 << 10) | 0

    bf_case = f"""
kernel.def target(@nc16_v5_w64) @bench_init_bf16_v5(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %ng_arg: index, %meta_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %meta_b, %gb_b, %lut_b = buffer.assume.noalias %meta_arg, %gb_arg, %lut_arg : buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %c1024 = index.constant 1024 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta_b[%o0] : buffer -> view<[%n_arg]x2xi32>
    %z0 = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c10 = scalar.constant 10 : i32
    %m1 = scalar.shli %r32, %c10 : i32
    view.store %z0, %mv[%row_ok, %c0] : i32, view<[%n_arg]x2xi32>
    view.store %m1, %mv[%row_ok, %c1] : i32, view<[%n_arg]x2xi32>
  }}
  %ok_g = index.cmp ult, %row, %ng_arg : index
  scf.if %ok_g {{
    %g_ok = index.assume %row [ge(%row, 0), lt(%row, %ng_arg)] : index
    %gv = buffer.view %gb_b[%o0] : buffer -> view<[%ng_arg]xi32>
    %gi = index.cast %g_ok : index to i32
    %str = scalar.constant {words_per_row * 64} : i32
    %off = scalar.muli %gi, %str : i32
    view.store %off, %gv[%g_ok] : i32, view<[%ng_arg]xi32>
  }}
  %ok_l = index.cmp ult, %row, %c1024 : index
  scf.if %ok_l {{
    %l_ok = index.assume %row [range(%row, 0, 1023)] : index
    %lv = buffer.view %lut_b[%o0] : buffer -> view<1024xi32>
    %rem = index.rem %l_ok, %c2 : index
    %is_e = index.cmp eq, %rem, %c0 : index
    %ve = scalar.constant {le_even} : i32
    %vo = scalar.constant {le_odd} : i32
    %vl = scf.select %is_e, %ve, %vo : i32
    view.store %vl, %lv[%l_ok] : i32, view<1024xi32>
  }}
  kernel.return
}}

check.case public @case_bf16_v5_cold {{
  %n_c = check.literal value({n_bf}) : index
  %ng_c = check.literal value({ng_bf}) : index
  %k_c = check.literal value({k_bf}) : index
  %t_c = check.literal value(1) : index
  %sl_c = check.literal value({st_len_bf}) : index
  %add0 = check.literal value(0) : i32
  %sm1 = check.literal value(1) : i32
  %x = check.generate.fill value(0.25) : tensor<1x{k_bf}xf32>
  %lut = check.generate.fill value(0) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{n_bf}x2xi32>
  %gb = check.generate.fill value(0) : tensor<{ng_bf}xi32>
  %base = check.generate.fill value(123) : tensor<{n_bf}xi8>
  %st = check.generate.fill value(0) : tensor<{st_len_bf}xi32>
  %sm6 = check.generate.fill value(0) : tensor<{sm6_len_bf}xi32>
  %y = check.generate.fill value(0.0) : tensor<1x{n_bf}xf32>
  kernel.launch @bench_init_bf16_v5[%n_c](%n_c, %ng_c, %meta, %gb, %lut)
      : [index](index, index, tensor<{n_bf}x2xi32>, tensor<{ng_bf}xi32>, tensor<1024xi32>)
  kernel.launch @nc16_tans_bf16_v5[%n_c, %t_c](%n_c, %k_c, %sl_c, %add0, %sm1, %n_c, %x, %lut, %meta, %gb, %base, %st, %sm6, %y)
      : [index, index](index, index, index, i32, i32, index,
          tensor<1x{k_bf}xf32>, tensor<1024xi32>, tensor<{n_bf}x2xi32>, tensor<{ng_bf}xi32>,
          tensor<{n_bf}xi8>, tensor<{st_len_bf}xi32>, tensor<{sm6_len_bf}xi32>, tensor<1x{n_bf}xf32>)
  check.return
}}
check.benchmark<@case_bf16_v5_cold> @bench_bf16_v5_cold
"""
    p50_bf, min_bf = _run_loom_bench(v5_src + bf_case, "@bench_bf16_v5_cold", ring_min_bytes=209715200)
    out["bf16_v5_12288x3072"] = {
        "comp_MB": round(comp_bytes_bf / 1e6, 2),
        "raw_MB": round(raw_bytes_bf / 1e6, 2),
        "p50_us": round(p50_bf, 1),
        "min_us": round(min_bf, 1),
        "dram_GB_s": round((comp_bytes_bf / 1e9) / (p50_bf / 1e6), 1),
        "eff_raw_GB_s": round((raw_bytes_bf / 1e9) / (p50_bf / 1e6), 1),
    }
    print(
        f"[BENCH] nc16_tans_bf16_v5 (12288x3072 cold DRAM >200 MB): "
        f"p50={p50_bf:.1f} us (min={min_bf:.1f}) | "
        f"DRAM={out['bf16_v5_12288x3072']['dram_GB_s']} GB/s | "
        f"eff_raw={out['bf16_v5_12288x3072']['eff_raw_GB_s']} GB/s",
        flush=True,
    )

    # 5B. Routed MXFP4 v5 w1 (10 experts, na=4008, real ~3.75 b/nib -> 182 u16/row)
    # 4-state cycle: 0->1 (nb=4), 1->2 (nb=4), 2->3 (nb=4), 3->0 (nb=3) => exact 3.75 b/nib!
    n_exp = 10
    na_b = 4008
    ng_e = (na_b + 63) // 64  # 63
    tot_rows = n_exp * na_b
    tot_grps = n_exp * ng_e
    w1_u16_per_row = 182
    st_per_exp = ng_e * 64 * w1_u16_per_row + 256
    tot_st_u16 = n_exp * st_per_exp
    w1_comp_bytes = tot_rows * 6 + tot_grps * 4 + tot_st_u16 * 2 + tot_grps * 24 * 64
    w1_raw_bytes = n_exp * (4096 * 384 + 4096 * 24)
    mx_s0 = (2 << 24) | (15 << 14) | (4 << 10) | 1
    mx_s1 = (2 << 24) | (15 << 14) | (4 << 10) | 2
    mx_s2 = (2 << 24) | (15 << 14) | (4 << 10) | 3
    mx_s3 = (2 << 24) | (7 << 14) | (3 << 10) | 0

    w1_case = f"""
kernel.def target(@nc16_v5_w64) @bench_init_w1_v5() {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ids_arg: buffer, %desc_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %ids_b, %desc_b, %gb_b, %lut_b = buffer.assume.noalias %ids_arg, %desc_arg, %gb_arg, %lut_arg
      : buffer, buffer, buffer, buffer
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c10 = index.constant 10 : index
  %c63 = index.constant 63 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %is_e = index.cmp ult, %tid, %c10 : index
  scf.if %is_e {{
    %ei = index.assume %tid [range(%tid, 0, 9)] : index
    %e_i = index.cast %ei : index to i32
    %ids_v = buffer.view %ids_b[%o0] : buffer -> view<1x10xi32>
    view.store %e_i, %ids_v[%c0, %ei] : i32, view<1x10xi32>
    %dv = buffer.view %desc_b[%o0] : buffer -> view<10x8xi32>
    %na_c = scalar.constant {na_b} : i32
    %ng_c = scalar.constant {ng_e} : i32
    %sp_c = scalar.constant {st_per_exp} : i32
    %b120 = scalar.constant 120 : i32
    %z0 = scalar.constant 0 : i32
    %m_off = scalar.muli %e_i, %na_c : i32
    %g_off = scalar.muli %e_i, %ng_c : i32
    %s_off = scalar.muli %e_i, %sp_c : i32
    view.store %na_c, %dv[%ei, %c0] : i32, view<10x8xi32>
    view.store %m_off, %dv[%ei, %c1] : i32, view<10x8xi32>
    view.store %g_off, %dv[%ei, %c2] : i32, view<10x8xi32>
    view.store %s_off, %dv[%ei, %c3] : i32, view<10x8xi32>
    view.store %b120, %dv[%ei, %c4] : i32, view<10x8xi32>
    view.store %g_off, %dv[%ei, %c5] : i32, view<10x8xi32>
    view.store %z0, %dv[%ei, %c6] : i32, view<10x8xi32>
    view.store %z0, %dv[%ei, %c7] : i32, view<10x8xi32>
  }}
  %gb_v = buffer.view %gb_b[%o0] : buffer -> view<{tot_grps}xi32>
  %str_g = scalar.constant {w1_u16_per_row * 64} : i32
  %lt63 = index.cmp ult, %tid, %c63 : index
  scf.if %lt63 {{
    %g_ok = index.assume %tid [range(%tid, 0, 62)] : index
    %gi = index.cast %g_ok : index to i32
    %off = scalar.muli %gi, %str_g : i32
    scf.for %e = [%c0 to %c10 step %c1] {{
      %e_ok = index.assume %e [range(%e, 0, 9)] : index
      %idx_r = index.madd %e_ok, %c63, %g_ok : index
      %idx = index.assume %idx_r [range(%idx_r, 0, {tot_grps - 1})] : index
      view.store %off, %gb_v[%idx] : i32, view<{tot_grps}xi32>
    }}
  }}
  %lut_v = buffer.view %lut_b[%o0] : buffer -> view<1024xi32>
  %rem4 = index.rem %tid, %c4 : index
  %q0 = index.cmp eq, %rem4, %c0 : index
  %q1 = index.cmp eq, %rem4, %c1 : index
  %q2 = index.cmp eq, %rem4, %c2 : index
  %v0 = scalar.constant {mx_s0} : i32
  %v1 = scalar.constant {mx_s1} : i32
  %v2 = scalar.constant {mx_s2} : i32
  %v3 = scalar.constant {mx_s3} : i32
  %v23 = scf.select %q2, %v2, %v3 : i32
  %v123 = scf.select %q1, %v1, %v23 : i32
  %v_l = scf.select %q0, %v0, %v123 : i32
  scf.for %b = [%c0 to %c4 step %c1] {{
    %ix_r = index.madd %b, %c256, %tid : index
    %ix = index.assume %ix_r [range(%ix_r, 0, 1023)] : index
    view.store %v_l, %lut_v[%ix] : i32, view<1024xi32>
  }}
  kernel.return
}}

check.case public @case_w1_v5_cold {{
  %c1 = check.literal value(1) : index
  %c10 = check.literal value(10) : index
  %mr = check.literal value({tot_rows}) : index
  %tg = check.literal value({tot_grps}) : index
  %sl = check.literal value({tot_st_u16}) : index
  %lat = check.generate.fill value(0.5) : tensor<1x768xf32>
  %ids = check.generate.fill value(0) : tensor<1x10xi32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value(0) : tensor<1024xi32>
  %rst = check.generate.fill value(0) : tensor<{tot_rows}xi32>
  %oc = check.generate.fill value(0) : tensor<{tot_rows}xi16>
  %gb = check.generate.fill value(0) : tensor<{tot_grps}xi32>
  %st = check.generate.fill value(0) : tensor<{tot_st_u16}xi16>
  %sc = check.generate.fill value(120) : tensor<{tot_grps}x24x64xi8>
  %ho = check.generate.fill value(0.0) : tensor<1x10x4096xf32>
  kernel.launch @bench_init_w1_v5[](%ids, %desc, %gb, %lut)
      : [](tensor<1x10xi32>, tensor<10x8xi32>, tensor<{tot_grps}xi32>, tensor<1024xi32>)
  kernel.launch @nc16_tans_mxfp4_v5_w1[%c10, %c1](%c10, %mr, %tg, %sl, %lat, %ids, %desc, %lut, %rst, %oc, %gb, %st, %sc, %ho)
      : [index, index](index, index, index, index,
          tensor<1x768xf32>, tensor<1x10xi32>, tensor<10x8xi32>, tensor<1024xi32>,
          tensor<{tot_rows}xi32>, tensor<{tot_rows}xi16>, tensor<{tot_grps}xi32>,
          tensor<{tot_st_u16}xi16>, tensor<{tot_grps}x24x64xi8>, tensor<1x10x4096xf32>)
  check.return
}}
check.benchmark<@case_w1_v5_cold> @bench_w1_v5_cold
"""
    p50_w1, min_w1 = _run_loom_bench(v5_src + w1_case, "@bench_w1_v5_cold", ring_min_bytes=167772160)
    out["mxfp4_v5_w1_10exp"] = {
        "comp_MB": round(w1_comp_bytes / 1e6, 2),
        "raw_MB": round(w1_raw_bytes / 1e6, 2),
        "p50_us": round(p50_w1, 1),
        "min_us": round(min_w1, 1),
        "dram_GB_s": round((w1_comp_bytes / 1e9) / (p50_w1 / 1e6), 1),
        "eff_raw_GB_s": round((w1_raw_bytes / 1e9) / (p50_w1 / 1e6), 1),
    }
    print(
        f"[BENCH] nc16_tans_mxfp4_v5_w1 (10 exp cold DRAM >160 MB): "
        f"p50={p50_w1:.1f} us (min={min_w1:.1f}) | "
        f"DRAM={out['mxfp4_v5_w1_10exp']['dram_GB_s']} GB/s | "
        f"eff_raw={out['mxfp4_v5_w1_10exp']['eff_raw_GB_s']} GB/s",
        flush=True,
    )

    # 5C. Routed MXFP4 v5 w2 ZSKIP-1L (10 experts, real 16.7% active ReLU^2 sparsity!)
    col_u16 = 181  # exact 3.75 b/nib * 768 / 16 + 1 init u16
    col_u16_i8 = col_u16 - 256 if col_u16 >= 128 else col_u16  # signed i8 literal (-75 == 0xB5 == 181u8)
    st_w2_exp = 4096 * col_u16 + 4
    tot_w2_st = n_exp * st_w2_exp
    active_frac = 1.0 / 6.0
    w2_active_bytes = n_exp * (4096 * active_frac * col_u16 * 2 + 4096 + 256 + 768 * 128)
    w2_raw_bytes = n_exp * (768 * 2048 + 768 * 128)

    w2_zskip_case = f"""
kernel.def target(@nc16_v5_w64) @bench_init_w2z_v5() {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %ids_arg: buffer, %desc_arg: buffer, %g64_arg: buffer, %lut_arg: buffer) {{
  %h_b, %ids_b, %desc_b, %g64_b, %lut_b = buffer.assume.noalias
      %h_arg, %ids_arg, %desc_arg, %g64_arg, %lut_arg
      : buffer, buffer, buffer, buffer, buffer
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c10 = index.constant 10 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %is_e = index.cmp ult, %tid, %c10 : index
  scf.if %is_e {{
    %ei = index.assume %tid [range(%tid, 0, 9)] : index
    %e_i = index.cast %ei : index to i32
    %ids_v = buffer.view %ids_b[%o0] : buffer -> view<1x10xi32>
    view.store %e_i, %ids_v[%c0, %ei] : i32, view<1x10xi32>
    %dv = buffer.view %desc_b[%o0] : buffer -> view<10x8xi32>
    %c4096_i = scalar.constant 4096 : i32
    %c64_i = scalar.constant 64 : i32
    %c768_i = scalar.constant 768 : i32
    %sp_i = scalar.constant {st_w2_exp} : i32
    %b120 = scalar.constant 120 : i32
    %cl_off = scalar.muli %e_i, %c4096_i : i32
    %g_off = scalar.muli %e_i, %c64_i : i32
    %s_off = scalar.muli %e_i, %sp_i : i32
    %sc_off = scalar.muli %e_i, %c768_i : i32
    view.store %c4096_i, %dv[%ei, %c0] : i32, view<10x8xi32>
    view.store %cl_off, %dv[%ei, %c1] : i32, view<10x8xi32>
    view.store %g_off, %dv[%ei, %c4] : i32, view<10x8xi32>
    view.store %s_off, %dv[%ei, %c5] : i32, view<10x8xi32>
    view.store %sc_off, %dv[%ei, %c6] : i32, view<10x8xi32>
    view.store %b120, %dv[%ei, %c7] : i32, view<10x8xi32>
  }}
  %g64_v = buffer.view %g64_b[%o0] : buffer -> view<640xi32>
  %g_str = scalar.constant {64 * col_u16} : i32
  %lt64 = index.cmp ult, %tid, %c64 : index
  scf.if %lt64 {{
    %g_ok = index.assume %tid [range(%tid, 0, 63)] : index
    %gi = index.cast %g_ok : index to i32
    %off = scalar.muli %gi, %g_str : i32
    scf.for %e = [%c0 to %c10 step %c1] {{
      %e_ok = index.assume %e [range(%e, 0, 9)] : index
      %ix_r = index.madd %e_ok, %c64, %g_ok : index
      %ix = index.assume %ix_r [range(%ix_r, 0, 639)] : index
      view.store %off, %g64_v[%ix] : i32, view<640xi32>
    }}
  }}
  %h_v = buffer.view %h_b[%o0] : buffer -> view<1x10x4096xf32>
  %one_f = scalar.constant 1.0 : f32
  %z0_f = scalar.constant 0.0 : f32
  scf.for %e = [%c0 to %c10 step %c1] {{
    %e_ok = index.assume %e [range(%e, 0, 9)] : index
    scf.for %g = [%c0 to %c16 step %c1] {{
      %c_r = index.madd %g, %c256, %tid : index
      %c_ok = index.assume %c_r [range(%c_r, 0, 4095)] : index
      %rem = index.rem %c_ok, %c6 : index
      %act = index.cmp eq, %rem, %c0 : index
      %val = scf.select %act, %one_f, %z0_f : f32
      view.store %val, %h_v[%c0, %e_ok, %c_ok] : f32, view<1x10x4096xf32>
    }}
  }}
  %lut_v = buffer.view %lut_b[%o0] : buffer -> view<1024xi32>
  %rem4 = index.rem %tid, %c4 : index
  %q0 = index.cmp eq, %rem4, %c0 : index
  %q1 = index.cmp eq, %rem4, %c1 : index
  %q2 = index.cmp eq, %rem4, %c2 : index
  %v0 = scalar.constant {mx_s0} : i32
  %v1 = scalar.constant {mx_s1} : i32
  %v2 = scalar.constant {mx_s2} : i32
  %v3 = scalar.constant {mx_s3} : i32
  %v23 = scf.select %q2, %v2, %v3 : i32
  %v123 = scf.select %q1, %v1, %v23 : i32
  %v_l = scf.select %q0, %v0, %v123 : i32
  scf.for %b = [%c0 to %c4 step %c1] {{
    %ix_r = index.madd %b, %c256, %tid : index
    %ix = index.assume %ix_r [range(%ix_r, 0, 1023)] : index
    view.store %v_l, %lut_v[%ix] : i32, view<1024xi32>
  }}
  kernel.return
}}

check.case public @case_w2z_v5_cold {{
  %c1 = check.literal value(1) : index
  %c10 = check.literal value(10) : index
  %c160 = check.literal value(160) : index
  %sc_r = check.literal value(7680) : index
  %g64_n = check.literal value(640) : index
  %cl_n = check.literal value(40960) : index
  %st_n = check.literal value({tot_w2_st}) : index
  %h = check.generate.fill value(0.0) : tensor<1x10x4096xf32>
  %ids = check.generate.fill value(0) : tensor<1x10xi32>
  %tw = check.generate.fill value(0.1) : tensor<1x10xf32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value(0) : tensor<1024xi32>
  %sc = check.generate.fill value(120) : tensor<7680x128xi8>
  %g64 = check.generate.fill value(0) : tensor<640xi32>
  %cl = check.generate.fill value({col_u16_i8}) : tensor<40960xi8>
  %st = check.generate.fill value(0) : tensor<{tot_w2_st}xi16>
  %so = check.generate.fill value(0.0) : tensor<1x160x768xf32>
  %lo = check.generate.fill value(0.0) : tensor<1x768xf32>
  kernel.launch @bench_init_w2z_v5[](%h, %ids, %desc, %g64, %lut)
      : [](tensor<1x10x4096xf32>, tensor<1x10xi32>, tensor<10x8xi32>, tensor<640xi32>, tensor<1024xi32>)
  kernel.launch @nc16_tans_mxfp4_v5_w2_zskip[%c10, %c1](%c10, %sc_r, %g64_n, %cl_n, %st_n, %h, %ids, %tw, %desc, %lut, %sc, %g64, %cl, %st, %so)
      : [index, index](index, index, index, index, index,
          tensor<1x10x4096xf32>, tensor<1x10xi32>, tensor<1x10xf32>, tensor<10x8xi32>, tensor<1024xi32>,
          tensor<7680x128xi8>, tensor<640xi32>, tensor<40960xi8>, tensor<{tot_w2_st}xi16>, tensor<1x160x768xf32>)
  kernel.launch @nc16_tans_mxfp4_v5_w2_combine[%c1](%c160, %so, %lo)
      : [index](index, tensor<1x160x768xf32>, tensor<1x768xf32>)
  check.return
}}
check.benchmark<@case_w2z_v5_cold> @bench_w2z_v5_cold
"""
    p50_w2z, min_w2z = _run_loom_bench(v5_src + w2_zskip_case, "@bench_w2z_v5_cold", ring_min_bytes=167772160)
    out["mxfp4_v5_w2_zskip_10exp"] = {
        "active_MB": round(w2_active_bytes / 1e6, 2),
        "raw_MB": round(w2_raw_bytes / 1e6, 2),
        "p50_us": round(p50_w2z, 1),
        "min_us": round(min_w2z, 1),
        "dram_GB_s": round((w2_active_bytes / 1e9) / (p50_w2z / 1e6), 1),
        "eff_raw_GB_s": round((w2_raw_bytes / 1e9) / (p50_w2z / 1e6), 1),
    }
    print(
        f"[BENCH] nc16_tans_mxfp4_v5_w2_zskip + combine (10 exp, 16.7% active, cold DRAM >160 MB): "
        f"p50={p50_w2z:.1f} us (min={min_w2z:.1f}) | "
        f"DRAM={out['mxfp4_v5_w2_zskip_10exp']['dram_GB_s']} GB/s | "
        f"eff_raw={out['mxfp4_v5_w2_zskip_10exp']['eff_raw_GB_s']} GB/s",
        flush=True,
    )

    # 5D. Routed MXFP4 v5 w2 ROWMAJOR (10 experts, cold DRAM >160 MB)
    rm_u16_per_row = 945
    rm_st_exp = 12 * 64 * rm_u16_per_row + 256
    tot_rm_st = n_exp * rm_st_exp
    rm_comp_bytes = n_exp * (768 * 6 + 12 * 4 + rm_st_exp * 2 + 768 * 128 + na_b * 2)

    w2_rm_case = f"""
kernel.def target(@nc16_v5_w64) @bench_init_w2rm_v5() {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ids_arg: buffer, %desc_arg: buffer, %orow_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %ids_b, %desc_b, %orow_b, %gb_b, %lut_b = buffer.assume.noalias
      %ids_arg, %desc_arg, %orow_arg, %gb_arg, %lut_arg
      : buffer, buffer, buffer, buffer, buffer
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c10 = index.constant 10 : index
  %c12 = index.constant 12 : index
  %c256 = index.constant 256 : index
  %c768 = index.constant 768 : index
  %o0 = index.constant 0 : offset
  %is_e = index.cmp ult, %tid, %c10 : index
  scf.if %is_e {{
    %ei = index.assume %tid [range(%tid, 0, 9)] : index
    %e_i = index.cast %ei : index to i32
    %ids_v = buffer.view %ids_b[%o0] : buffer -> view<1x10xi32>
    view.store %e_i, %ids_v[%c0, %ei] : i32, view<1x10xi32>
    %dv = buffer.view %desc_b[%o0] : buffer -> view<10x8xi32>
    %na_c = scalar.constant {na_b} : i32
    %c768_i = scalar.constant 768 : i32
    %c12_i = scalar.constant 12 : i32
    %sp_i = scalar.constant {rm_st_exp} : i32
    %b120 = scalar.constant 120 : i32
    %z0 = scalar.constant 0 : i32
    %r_off = scalar.muli %e_i, %c768_i : i32
    %g_off = scalar.muli %e_i, %c12_i : i32
    %s_off = scalar.muli %e_i, %sp_i : i32
    %a_off = scalar.muli %e_i, %na_c : i32
    view.store %na_c, %dv[%ei, %c0] : i32, view<10x8xi32>
    view.store %r_off, %dv[%ei, %c1] : i32, view<10x8xi32>
    view.store %g_off, %dv[%ei, %c2] : i32, view<10x8xi32>
    view.store %s_off, %dv[%ei, %c3] : i32, view<10x8xi32>
    view.store %b120, %dv[%ei, %c4] : i32, view<10x8xi32>
    view.store %r_off, %dv[%ei, %c5] : i32, view<10x8xi32>
    view.store %a_off, %dv[%ei, %c6] : i32, view<10x8xi32>
    view.store %z0, %dv[%ei, %c7] : i32, view<10x8xi32>
  }}
  %or_v = buffer.view %orow_b[%o0] : buffer -> view<7680xi16>
  scf.for %e = [%c0 to %c10 step %c1] {{
    %e_ok = index.assume %e [range(%e, 0, 9)] : index
    scf.for %g = [%c0 to %c3 step %c1] {{
      %r_r = index.madd %g, %c256, %tid : index
      %r_ok = index.assume %r_r [range(%r_r, 0, 767)] : index
      %ix_r = index.madd %e_ok, %c768, %r_ok : index
      %ix = index.assume %ix_r [range(%ix_r, 0, 7679)] : index
      %ri = index.cast %r_ok : index to i32
      %r16 = scalar.trunci %ri : i32 to i16
      view.store %r16, %or_v[%ix] : i16, view<7680xi16>
    }}
  }}
  %gb_v = buffer.view %gb_b[%o0] : buffer -> view<120xi32>
  %lt12 = index.cmp ult, %tid, %c12 : index
  %str_g = scalar.constant {rm_u16_per_row * 64} : i32
  scf.if %lt12 {{
    %g_ok = index.assume %tid [range(%tid, 0, 11)] : index
    %gi = index.cast %g_ok : index to i32
    %off = scalar.muli %gi, %str_g : i32
    scf.for %e = [%c0 to %c10 step %c1] {{
      %e_ok = index.assume %e [range(%e, 0, 9)] : index
      %ix_r = index.madd %e_ok, %c12, %g_ok : index
      %ix = index.assume %ix_r [range(%ix_r, 0, 119)] : index
      view.store %off, %gb_v[%ix] : i32, view<120xi32>
    }}
  }}
  %lut_v = buffer.view %lut_b[%o0] : buffer -> view<1024xi32>
  %rem4 = index.rem %tid, %c4 : index
  %q0 = index.cmp eq, %rem4, %c0 : index
  %q1 = index.cmp eq, %rem4, %c1 : index
  %q2 = index.cmp eq, %rem4, %c2 : index
  %v0 = scalar.constant {mx_s0} : i32
  %v1 = scalar.constant {mx_s1} : i32
  %v2 = scalar.constant {mx_s2} : i32
  %v3 = scalar.constant {mx_s3} : i32
  %v23 = scf.select %q2, %v2, %v3 : i32
  %v123 = scf.select %q1, %v1, %v23 : i32
  %v_l = scf.select %q0, %v0, %v123 : i32
  scf.for %b = [%c0 to %c4 step %c1] {{
    %ix_r = index.madd %b, %c256, %tid : index
    %ix = index.assume %ix_r [range(%ix_r, 0, 1023)] : index
    view.store %v_l, %lut_v[%ix] : i32, view<1024xi32>
  }}
  kernel.return
}}

check.case public @case_w2rm_v5_cold {{
  %c1 = check.literal value(1) : index
  %c10 = check.literal value(10) : index
  %mr = check.literal value(7680) : index
  %tg = check.literal value(120) : index
  %sl = check.literal value({tot_rm_st}) : index
  %ta = check.literal value({n_exp * na_b}) : index
  %h = check.generate.fill value(0.25) : tensor<1x10x4096xf32>
  %ids = check.generate.fill value(0) : tensor<1x10xi32>
  %tw = check.generate.fill value(0.1) : tensor<1x10xf32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value(0) : tensor<1024xi32>
  %rst = check.generate.fill value(0) : tensor<7680xi32>
  %orow = check.generate.fill value(0) : tensor<7680xi16>
  %gb = check.generate.fill value(0) : tensor<120xi32>
  %st = check.generate.fill value(0) : tensor<{tot_rm_st}xi16>
  %sc = check.generate.fill value(120) : tensor<7680x128xi8>
  %ai = check.generate.fill value(0) : tensor<{n_exp * na_b}xi16>
  %so = check.generate.fill value(0.0) : tensor<1x10x768xf32>
  %lo = check.generate.fill value(0.0) : tensor<1x768xf32>
  kernel.launch @bench_init_w2rm_v5[](%ids, %desc, %orow, %gb, %lut)
      : [](tensor<1x10xi32>, tensor<10x8xi32>, tensor<7680xi16>, tensor<120xi32>, tensor<1024xi32>)
  kernel.launch @nc16_tans_mxfp4_v5_w2_rm[%c10, %c1](%c10, %mr, %tg, %sl, %mr, %ta, %h, %ids, %tw, %desc, %lut, %rst, %orow, %gb, %st, %sc, %ai, %so)
      : [index, index](index, index, index, index, index, index,
          tensor<1x10x4096xf32>, tensor<1x10xi32>, tensor<1x10xf32>, tensor<10x8xi32>, tensor<1024xi32>,
          tensor<7680xi32>, tensor<7680xi16>, tensor<120xi32>, tensor<{tot_rm_st}xi16>,
          tensor<7680x128xi8>, tensor<{n_exp * na_b}xi16>, tensor<1x10x768xf32>)
  kernel.launch @nc16_tans_mxfp4_v5_w2_combine[%c1](%c10, %so, %lo)
      : [index](index, tensor<1x10x768xf32>, tensor<1x768xf32>)
  check.return
}}
check.benchmark<@case_w2rm_v5_cold> @bench_w2rm_v5_cold
"""
    p50_w2rm, min_w2rm = _run_loom_bench(v5_src + w2_rm_case, "@bench_w2rm_v5_cold", ring_min_bytes=167772160)
    out["mxfp4_v5_w2_rm_10exp"] = {
        "comp_MB": round(rm_comp_bytes / 1e6, 2),
        "raw_MB": round(w2_raw_bytes / 1e6, 2),
        "p50_us": round(p50_w2rm, 1),
        "min_us": round(min_w2rm, 1),
        "dram_GB_s": round((rm_comp_bytes / 1e9) / (p50_w2rm / 1e6), 1),
        "eff_raw_GB_s": round((w2_raw_bytes / 1e9) / (p50_w2rm / 1e6), 1),
    }
    print(
        f"[BENCH] nc16_tans_mxfp4_v5_w2_rm + combine (10 exp cold DRAM >160 MB): "
        f"p50={p50_w2rm:.1f} us (min={min_w2rm:.1f}) | "
        f"DRAM={out['mxfp4_v5_w2_rm_10exp']['dram_GB_s']} GB/s | "
        f"eff_raw={out['mxfp4_v5_w2_rm_10exp']['eff_raw_GB_s']} GB/s",
        flush=True,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="NC16-v5 bit-exact verification & cold-DRAM bench")
    ap.add_argument("--mode", choices=("cpu", "gpu", "bench", "all"), default="cpu")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    summary = {}
    if args.mode in ("cpu", "all"):
        summary["cpu_synthetic_checks"] = test_cpu_synthetic_v5()
        summary["cpu_real_weights"] = test_cpu_real_weights_v3_v4_v5()
        summary["cpu_cache"] = test_cpu_dual_ema_rls_cache()
    if args.mode in ("gpu", "all"):
        summary["gpu_parity"] = test_gpu_v5_parity()
    if args.mode in ("bench", "all"):
        summary["gpu_bench"] = run_gpu_cold_dram_bench()

    summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    summary["peak_rss_GiB"] = round(rss_gib(), 3)
    print(f"\n[ALL PASS] mode={args.mode} | elapsed={summary['elapsed_s']}s | peak_rss={summary['peak_rss_GiB']:.3f} GiB", flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
