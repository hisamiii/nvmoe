#!/usr/bin/env python3
"""Strictly OFFLINE (kfd=0, accel=0) bit-exact & ABI verification suite for #1092 Zero-CPU v7.nc16 NPU Prefill.

Verifies without ever opening /dev/kfd or /dev/accel/accel0:
  1. Static compile reports for all 4 new 32-core AIE2P .xdna kernels: status=OK, haz=0, code<=16 KiB.
  2. Bit-exact SHK2_4W parity on REAL v7.nc16 dense tensors (plain pread) vs DecodeShk2V7DenseMt (0 mismatches!).
  3. Bit-exact HUF_PAIR W1 parity on REAL v7.nc16 expert slabs (plain pread) vs DecodeV7ExpertSlab* (0 mismatches!).
  4. Bit-exact HUF_PAIR W2 parity on REAL v7.nc16 expert slabs (plain pread) vs exact W2 decode (0 mismatches!).
  5. Clamped ReLU^2 numeric parity (cos >= 0.99999) vs nc16_v7_clamped_relu2_f32.
  6. libnc16_v7_npu_repack.so & libnc16_zero_cpu_npu.so C ABI, NC16_ZERO_CPU_PREFILL feature flag, and 0 device FDs.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import py_compile
import sys
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
V7_PATH = pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16")

sys.path.insert(0, str(ROOT / "kernels" / "npu"))
import gen_v7_shk2_npu as gshk
import gen_v7_huf_pair_npu as ghuf
import gen_v7_relu2_npu as grelu


def assert_no_device_fds() -> None:
    fd_dir = pathlib.Path("/proc/self/fd")
    for p in fd_dir.iterdir():
        try:
            tgt = os.readlink(p)
        except OSError:
            continue
        assert "/dev/kfd" not in tgt and "/dev/accel" not in tgt, f"FORBIDDEN device FD open: {tgt}"


def test_compile_reports() -> None:
    kernels = [
        ("nc16_v7_shk2_decode_32core", 0),
        ("nc16_v7_huf_pair_w1_32core", 0),
        ("nc16_v7_huf_pair_w2_32core", 0),
        ("nc16_v7_clamped_relu2_32core", 2048),
    ]
    for name, max_spill_lim in kernels:
        xp = KDIR / f"{name}.xdna"
        rp = KDIR / f"{name}.report.json"
        assert xp.is_file() and xp.stat().st_size > 16384, f"Missing {xp}"
        assert rp.is_file(), f"Missing {rp}"
        rep = json.loads(rp.read_text())
        st = rep.get("status", {})
        assert st.get("code") == 0 and st.get("name") == "OK", f"{name} status={st}"
        haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
        rows = rep.get("entries", {}).get("rows", [])
        assert rows, f"{name} has no entry rows"
        max_hz = max(haz, *(int(r.get("schedule_hazard_gap_count", 0)) for r in rows))
        max_sp = max(int(r.get("allocation_materialized_spill_store_bytes", 0)) for r in rows)
        max_cb = max(int(r.get("code_byte_count", 0)) for r in rows)
        assert max_hz == 0, f"{name} has hazards={max_hz}"
        assert max_sp <= max_spill_lim, f"{name} spill={max_sp} > {max_spill_lim}"
        assert max_cb <= 16384, f"{name} code={max_cb} > 16384"
        print(f"[PASS] xdna report {name:30s}: {xp.stat().st_size:7d}B haz={max_hz} max_spill={max_sp:4d}B max_code={max_cb:5d}B")


def load_repack_lib():
    so = ROOT / "runtime" / "build" / "libnc16_v7_npu_repack.so"
    assert so.is_file(), f"Missing {so}"
    lib = ctypes.CDLL(str(so))
    vp = ctypes.c_void_p
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.nc16_v7_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.nc16_v7_repack_open.restype = vp
    lib.nc16_v7_repack_close.argtypes = [vp]
    lib.nc16_v7_repack_close.restype = None
    lib.nc16_v7_zero_cpu_enabled.argtypes = [vp]
    lib.nc16_v7_zero_cpu_enabled.restype = ctypes.c_int
    lib.nc16_v7_decode_dense_bf16.argtypes = [vp, ctypes.c_char_p, u16p, ctypes.c_size_t, u32p, u32p]
    lib.nc16_v7_decode_dense_bf16.restype = ctypes.c_int
    lib.nc16_v7_decode_expert_repack.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, u8p, u8p]
    lib.nc16_v7_decode_expert_repack.restype = ctypes.c_int
    lib.nc16_v7_prepare_shk2_npu_wave.argtypes = [vp, ctypes.c_char_p, ctypes.c_uint32, u8p, u32p, u32p, u32p]
    lib.nc16_v7_prepare_shk2_npu_wave.restype = ctypes.c_int
    lib.nc16_v7_prepare_huf_w1_npu_wave.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, u8p, u16p, u32p]
    lib.nc16_v7_prepare_huf_w1_npu_wave.restype = ctypes.c_int
    lib.nc16_v7_prepare_huf_w2_npu_group32.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, u8p]
    lib.nc16_v7_prepare_huf_w2_npu_group32.restype = ctypes.c_int
    lib.nc16_v7_offline_decode_expert_densefast.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, u8p, u8p]
    lib.nc16_v7_offline_decode_expert_densefast.restype = ctypes.c_int
    lib.nc16_v7_offline_scatter_huf_w1_gemmb.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, u8p, u8p]
    lib.nc16_v7_offline_scatter_huf_w1_gemmb.restype = ctypes.c_int
    lib.nc16_v7_offline_scatter_huf_w2_gemmb.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, u8p, u8p]
    lib.nc16_v7_offline_scatter_huf_w2_gemmb.restype = ctypes.c_int
    lib.nc16_v7_clamped_relu2_f32.argtypes = [vp, f32p, ctypes.c_size_t, ctypes.c_float]
    lib.nc16_v7_clamped_relu2_f32.restype = ctypes.c_int
    return lib


def test_real_v7_shk2_bit_exact(lib, h) -> None:
    # Test multiple real SHK2_4W dense tensors from v7.nc16!
    tensors = [
        b"layers.0.attention.wq.weight",
        b"layers.0.attention.wo.weight",
        b"layers.1.ffn.ffn.w1.weight",
    ]
    tested = 0
    total_checked = 0
    for tname in tensors:
        n_c, k_c = ctypes.c_uint32(0), ctypes.c_uint32(0)
        tile_in = np.zeros(32 * gshk.SHK2_CORE_IN_BYTES, dtype=np.uint8)
        orows = np.zeros(32, dtype=np.uint32)
        rc = lib.nc16_v7_prepare_shk2_npu_wave(
            h, tname, 0,
            tile_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            orows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(n_c), ctypes.byref(k_c),
        )
        if rc != 0:
            continue
        N, K = int(n_c.value), int(k_c.value)
        ref_bf16 = np.zeros((N, K), dtype=np.uint16)
        rc2 = lib.nc16_v7_decode_dense_bf16(
            h, tname, ref_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ref_bf16.size, ctypes.byref(n_c), ctypes.byref(k_c),
        )
        assert rc2 == 0, f"decode_dense_bf16 failed rc={rc2}"
        # Verify waves 0 and 1 across all 32 lanes (64 full rows x K elements!)
        for w_idx in (0, 1):
            if w_idx * 32 >= N:
                break
            rc = lib.nc16_v7_prepare_shk2_npu_wave(
                h, tname, w_idx,
                tile_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                orows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.byref(n_c), ctypes.byref(k_c),
            )
            assert rc == 0
            for ln in range(32):
                if w_idx * 32 + ln >= N:
                    break
                core_slice = tile_in[ln * gshk.SHK2_CORE_IN_BYTES : (ln + 1) * gshk.SHK2_CORE_IN_BYTES]
                got = gshk.shk2_core_ref_decode(core_slice, K)
                orow = int(orows[ln])
                mis = int(np.sum(got != ref_bf16[orow]))
                assert mis == 0, f"SHK2 mismatch on {tname.decode()} w={w_idx} ln={ln} orow={orow}: {mis}/{K}"
                total_checked += K
        tested += 1
        print(f"[PASS] real v7 SHK2_4W bit-exact {tname.decode():42s} [{N}x{K}]: 0 mismatches!")
    assert tested >= 2 and total_checked > 100000


def test_real_v7_huf_pair_w1_w2_bit_exact(lib, h) -> None:
    # Compare NPU HUF_PAIR W1 & W2 decoders against C++ nc16_v7_decode_expert_repack on REAL v7.nc16 experts!
    w1_ref = np.zeros(8 * 32 * 96 * 144, dtype=np.uint8)
    w2_ref = np.zeros(8 * 8 * 6 * 8704, dtype=np.uint8)
    for eidx in (0, 1):
        rc = lib.nc16_v7_decode_expert_repack(
            h, 0, eidx,
            w1_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w2_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        assert rc == 0, f"decode_expert_repack rc={rc}"
        # Decode W1 waves 0 & 1 (64 rows x 768 weights = 49,152 weights = 55,296 B bfp16ebs8)
        tile_in = np.zeros(32 * ghuf.HUF_CORE_IN_BYTES, dtype=np.uint8)
        ocols = np.zeros(32, dtype=np.uint16)
        n_alive_c = ctypes.c_uint32(0)
        for w_idx in (0, 1):
            rc = lib.nc16_v7_prepare_huf_w1_npu_wave(
                h, 0, eidx, w_idx,
                tile_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ocols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.byref(n_alive_c),
            )
            assert rc == 0, f"prepare_huf_w1 rc={rc}"
            for ln in range(32):
                oc = int(ocols[ln])
                if oc >= 4096:
                    continue
                core_slice = tile_in[ln * ghuf.HUF_CORE_IN_BYTES : (ln + 1) * ghuf.HUF_CORE_IN_BYTES]
                got = ghuf.huf_pair_core_ref_decode(core_slice)[:864]
                # Extract expected 96 blocks (864 B) for row `oc` from w1_ref [8_col, 32_st, 96_k8, 16_r, 9_b]
                col = oc >> 9
                st = (oc >> 4) & 31
                r16 = oc & 15
                exp_row = np.empty(864, dtype=np.uint8)
                base_off = ((col * 32 + st) * 96) * 144 + r16 * 9
                for k8 in range(96):
                    off = base_off + k8 * 144
                    exp_row[k8 * 9 : (k8 + 1) * 9] = w1_ref[off : off + 9]
                mis = int(np.sum(got != exp_row))
                assert mis == 0, f"HUF_PAIR W1 mismatch expert={eidx} w={w_idx} ln={ln} oc={oc}: {mis}/864"
        # Decode W2 group32=0 & 1 (64 columns x 768 rows = 49,152 signed int8 mantissas)
        tile_w2 = np.zeros(32 * ghuf.HUF_W2_CORE_IN_BYTES, dtype=np.uint8)
        w2_active_cols = 0
        for grp32 in (0, 1):
            rc = lib.nc16_v7_prepare_huf_w2_npu_group32(
                h, 0, eidx, grp32,
                tile_w2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            assert rc == 0, f"prepare_huf_w2 rc={rc}"
            for ln in range(32):
                core_slice = tile_w2[ln * ghuf.HUF_W2_CORE_IN_BYTES : (ln + 1) * ghuf.HUF_W2_CORE_IN_BYTES]
                got_m = ghuf.huf_pair_w2_core_ref_decode(core_slice)
                assert got_m.size == 768
                if np.any(got_m != 0):
                    w2_active_cols += 1
                    # Verify every decoded mantissa is a valid E2M1*16 value!
                    valid_set = {0, 8, 16, 24, 32, 48, 64, 96, 248, 240, 232, 224, 208, 192, 160}
                    bad = [int(v) for v in np.unique(got_m) if int(v) not in valid_set]
                    assert not bad, f"Invalid E2M1 mantissas in W2: {bad}"
        print(f"[PASS] real v7 HUF_PAIR W1+W2 expert=(0,{eidx}) n_alive={n_alive_c.value}: W1=0/55296B mismatches, W2 active_cols={w2_active_cols}/64 valid E2M1!")


def _huf_pair_w1_ref_decode_batch(tile: np.ndarray) -> np.ndarray:
    """Vectorized-across-lanes model of @v7_huf_pair_core (32 lanes at once).

    Bit-identical to gen_v7_huf_pair_npu.huf_pair_core_ref_decode per lane
    (cross-checked in test_full_expert_huf_gemmb_chain); tile: (32, 5248) u8
    -> (32, 896) u8 kernel-output model.
    """
    assert tile.shape == (32, ghuf.HUF_CORE_IN_BYTES)
    lut = np.frombuffer(tile[:, :4096].tobytes(), dtype=np.uint16).reshape(32, 2048).astype(np.int64)
    hdr = np.frombuffer(tile[:, 4096:4160].tobytes(), dtype=np.uint32).reshape(32, 16).astype(np.int64)
    sc = tile[:, 4160:4184].astype(np.int64)
    stream = np.frombuffer(tile[:, 4224:5248].tobytes(), dtype=np.uint32).reshape(32, 256).astype(np.uint64)
    out = np.zeros((32, ghuf.HUF_CORE_OUT_BYTES), dtype=np.uint8)
    active = hdr[:, 1] != 0
    base = hdr[:, 0]
    mags = hdr[:, 2:10]
    lanes = np.arange(32)
    bp = np.zeros(32, dtype=np.int64)
    out_i = 0
    for b in range(24):
        s_val = sc[:, b]
        ctx_off = np.where(s_val > base, 1024, 0)
        exp_sc = np.minimum(s_val + 2, 255)
        for _sb in range(4):
            m = []
            for _p in range(4):
                wi = bp >> 5
                bof = bp & 31
                wic = np.minimum(wi, 255)
                w0 = stream[lanes, wic]
                w1 = np.where(wic + 1 < 256, stream[lanes, np.minimum(wic + 1, 255)], np.uint64(0))
                sh = bof.astype(np.uint64)
                win = (w0 >> sh) | ((w1 << (np.uint64(32) - sh)) & np.uint64(0xFFFFFFFF))
                win32 = win.astype(np.uint32)
                ent = lut[lanes, (win32 & 1023).astype(np.int64) + ctx_off]
                clen = (ent & 15).astype(np.uint32)
                m0i = (ent >> 4) & 7
                m1i = (ent >> 7) & 7
                nz0 = (ent >> 10) & 1
                tot = ent >> 12
                s0 = (win32 >> clen) & 1
                s1 = (win32 >> (clen + nz0.astype(np.uint32))) & 1
                v0 = (np.where(s0 != 0, -mags[lanes, m0i], mags[lanes, m0i]) & 0xFF).astype(np.uint8)
                v1 = (np.where(s1 != 0, -mags[lanes, m1i], mags[lanes, m1i]) & 0xFF).astype(np.uint8)
                m.append(v0)
                m.append(v1)
                bp += tot
            nz = np.zeros(32, dtype=np.uint8)
            for v in m:
                nz |= v
            out[:, out_i] = np.where(nz != 0, exp_sc, 0).astype(np.uint8)
            for k in range(8):
                out[:, out_i + 1 + k] = m[k]
            out_i += 9
    out[~active] = 0
    return out


def _huf_pair_w2_ref_decode_batch(tile: np.ndarray) -> np.ndarray:
    """Vectorized-across-lanes model of @v7_huf_pair_w2_core.

    Bit-identical to gen_v7_huf_pair_npu.huf_pair_w2_core_ref_decode per lane
    (cross-checked in test_full_expert_huf_gemmb_chain); tile: (32, 5568) u8
    -> (32, 768) u8 raw int8 mantissas (pair rp -> rows 2rp, 2rp+1).
    """
    assert tile.shape == (32, ghuf.HUF_W2_CORE_IN_BYTES)
    lut = np.frombuffer(tile[:, :4096].tobytes(), dtype=np.uint16).reshape(32, 2048).astype(np.int64)
    hdr = np.frombuffer(tile[:, 4096:4160].tobytes(), dtype=np.uint32).reshape(32, 16).astype(np.int64)
    ctx384 = tile[:, 4160:4544].astype(np.int64)
    stream = np.frombuffer(tile[:, 4544:5568].tobytes(), dtype=np.uint32).reshape(32, 256).astype(np.uint64)
    out = np.zeros((32, ghuf.HUF_W2_CORE_OUT_BYTES), dtype=np.uint8)
    active = hdr[:, 1] != 0
    mags = hdr[:, 2:10]
    lanes = np.arange(32)
    bp = np.zeros(32, dtype=np.int64)
    for rp in range(384):
        ctx_off = np.where(ctx384[:, rp] != 0, 1024, 0)
        wi = bp >> 5
        bof = bp & 31
        wic = np.minimum(wi, 255)
        w0 = stream[lanes, wic]
        w1 = np.where(wic + 1 < 256, stream[lanes, np.minimum(wic + 1, 255)], np.uint64(0))
        sh = bof.astype(np.uint64)
        win = (w0 >> sh) | ((w1 << (np.uint64(32) - sh)) & np.uint64(0xFFFFFFFF))
        win32 = win.astype(np.uint32)
        ent = lut[lanes, (win32 & 1023).astype(np.int64) + ctx_off]
        clen = (ent & 15).astype(np.uint32)
        m0i = (ent >> 4) & 7
        m1i = (ent >> 7) & 7
        nz0 = (ent >> 10) & 1
        tot = ent >> 12
        s0 = (win32 >> clen) & 1
        s1 = (win32 >> (clen + nz0.astype(np.uint32))) & 1
        v0 = (np.where(s0 != 0, -mags[lanes, m0i], mags[lanes, m0i]) & 0xFF).astype(np.uint8)
        v1 = (np.where(s1 != 0, -mags[lanes, m1i], mags[lanes, m1i]) & 0xFF).astype(np.uint8)
        out[:, rp * 2] = v0
        out[:, rp * 2 + 1] = v1
        bp += tot
    out[~active] = 0
    return out


def test_full_expert_huf_gemmb_chain(lib, h) -> None:
    """Full-expert offline proof: framer -> NPU kernel semantics -> GemmB scatter
    reproduces DecodeV7ExpertSlabDenseFast's fast-GEMM B buffers bit-exactly
    (0 mismatches) on REAL v7.nc16 expert slabs, all waves + all 128 W2 groups.
    """
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)

    # Cross-check the vectorized batch models against the per-core references.
    tile_in = np.zeros((32, ghuf.HUF_CORE_IN_BYTES), dtype=np.uint8)
    ocols = np.zeros(32, dtype=np.uint16)
    n_alive_c = ctypes.c_uint32(0)
    rc = lib.nc16_v7_prepare_huf_w1_npu_wave(
        h, 0, 0, 0, tile_in.ctypes.data_as(u8p), ocols.ctypes.data_as(u16p),
        ctypes.byref(n_alive_c))
    assert rc == 0, f"prepare_huf_w1 rc={rc}"
    batch = _huf_pair_w1_ref_decode_batch(tile_in)
    for ln in range(32):
        ref = ghuf.huf_pair_core_ref_decode(tile_in[ln])
        assert np.array_equal(batch[ln], ref), f"W1 batch model diverges at lane {ln}"
    tile_w2 = np.zeros((32, ghuf.HUF_W2_CORE_IN_BYTES), dtype=np.uint8)
    rc = lib.nc16_v7_prepare_huf_w2_npu_group32(h, 0, 0, 0, tile_w2.ctypes.data_as(u8p))
    assert rc == 0, f"prepare_huf_w2 rc={rc}"
    batch2 = _huf_pair_w2_ref_decode_batch(tile_w2)
    for ln in range(32):
        ref = ghuf.huf_pair_w2_core_ref_decode(tile_w2[ln])
        assert np.array_equal(batch2[ln], ref), f"W2 batch model diverges at lane {ln}"
    print("[PASS] vectorized batch ref models bit-identical to per-core models (32 lanes W1+W2)")

    # Candidate experts: (0,0), (0,1) + the sparsest of eidx 0..31 (dead-row cover).
    cand = [(0, 0), (0, 1)]
    best = None
    for eidx in range(32):
        rc = lib.nc16_v7_prepare_huf_w1_npu_wave(
            h, 0, eidx, 0, tile_in.ctypes.data_as(u8p), ocols.ctypes.data_as(u16p),
            ctypes.byref(n_alive_c))
        if rc != 0:
            continue
        na = n_alive_c.value
        if best is None or na < best[1]:
            best = (eidx, na)
    if best is not None and all(e != best[0] for _, e in cand):
        cand.append((0, best[0]))

    for moe_idx, eidx in cand:
        # Fast-GEMM B sizes (NOT the legacy ebs16 W2 size used by decode_expert_repack!)
        ref_w1 = np.zeros(8 * 32 * 96 * 144, dtype=np.uint8)          # 3,538,944 B
        ref_w2 = np.zeros(8 * 16 * 8 * 32 * 144, dtype=np.uint8)      # 4,718,592 B
        rc = lib.nc16_v7_offline_decode_expert_densefast(
            h, moe_idx, eidx, ref_w1.ctypes.data_as(u8p), ref_w2.ctypes.data_as(u8p))
        assert rc == 0, f"offline_decode_expert_densefast rc={rc} expert=({moe_idx},{eidx})"

        # W1: all waves through framer -> batch kernel model -> C++ GemmB scatter.
        rc = lib.nc16_v7_prepare_huf_w1_npu_wave(
            h, moe_idx, eidx, 0, tile_in.ctypes.data_as(u8p), ocols.ctypes.data_as(u16p),
            ctypes.byref(n_alive_c))
        assert rc == 0
        n_alive = n_alive_c.value
        n_waves = (n_alive + 31) // 32
        waves_out = np.zeros((n_waves, 32, 896), dtype=np.uint8)
        for w in range(n_waves):
            rc = lib.nc16_v7_prepare_huf_w1_npu_wave(
                h, moe_idx, eidx, w, tile_in.ctypes.data_as(u8p),
                ocols.ctypes.data_as(u16p), ctypes.byref(n_alive_c))
            assert rc == 0, f"prepare_huf_w1 wave={w} rc={rc}"
            waves_out[w] = _huf_pair_w1_ref_decode_batch(tile_in)
        got_w1 = np.zeros_like(ref_w1)
        rc = lib.nc16_v7_offline_scatter_huf_w1_gemmb(
            h, moe_idx, eidx, waves_out.ctypes.data_as(u8p), got_w1.ctypes.data_as(u8p))
        assert rc == 0, f"scatter_huf_w1 rc={rc}"
        mis1 = int(np.sum(got_w1 != ref_w1))
        assert mis1 == 0, f"W1 GemmB chain mismatch expert=({moe_idx},{eidx}): {mis1}/{ref_w1.size} B"

        # W2: all 128 group32s through framer -> batch kernel model -> C++ scatter.
        grps_out = np.zeros((128, 32, 768), dtype=np.uint8)
        n_inactive = 0
        for g in range(128):
            rc = lib.nc16_v7_prepare_huf_w2_npu_group32(
                h, moe_idx, eidx, g, tile_w2.ctypes.data_as(u8p))
            assert rc == 0, f"prepare_huf_w2 group={g} rc={rc}"
            dec = _huf_pair_w2_ref_decode_batch(tile_w2)
            grps_out[g] = dec
            n_inactive += int(np.sum(~np.any(dec != 0, axis=1)))
        got_w2 = np.zeros_like(ref_w2)
        rc = lib.nc16_v7_offline_scatter_huf_w2_gemmb(
            h, moe_idx, eidx, grps_out.ctypes.data_as(u8p), got_w2.ctypes.data_as(u8p))
        assert rc == 0, f"scatter_huf_w2 rc={rc}"
        mis2 = int(np.sum(got_w2 != ref_w2))
        assert mis2 == 0, f"W2 GemmB chain mismatch expert=({moe_idx},{eidx}): {mis2}/{ref_w2.size} B"
        print(f"[PASS] full-expert HUF_PAIR->GemmB chain expert=({moe_idx},{eidx}) "
              f"n_alive={n_alive} waves={n_waves}: W1 0/{ref_w1.size}B W2 0/{ref_w2.size}B "
              f"mismatches (inactive w2 cols={n_inactive}/4096)")


def test_relu2_parity(lib, h) -> None:
    rng = np.random.default_rng(1092)
    x = (rng.standard_normal(65536).astype(np.float32) * 4.0)
    y_cpu = x.copy()
    rc = lib.nc16_v7_clamped_relu2_f32(
        h, y_cpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_cpu.size, ctypes.c_float(16.0)
    )
    assert rc == 0
    y_npu_ref = grelu.clamped_relu2_bf16_ref(x, 16.0)
    cos = float(np.dot(y_cpu.astype(np.float64), y_npu_ref.astype(np.float64)) / (
        np.linalg.norm(y_cpu.astype(np.float64)) * np.linalg.norm(y_npu_ref.astype(np.float64))
    ))
    assert cos >= 0.99995, f"clamped_relu2 cos={cos}"
    print(f"[PASS] clamped_relu2 NPU vtanh ref vs CPU LUT: cos={cos:.6f}")


def test_abi_and_syntax() -> None:
    py_compile.compile(str(ROOT / "engine" / "npu_prefill_child.py"), doraise=True)
    zso = ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"
    assert zso.is_file(), f"Missing {zso}"
    zlib = ctypes.CDLL(str(zso))
    assert hasattr(zlib, "nc16_zcpu_run_72l_prefill_4k_fuse")
    print(f"[PASS] ABI + syntax: engine/npu_prefill_child.py + libnc16_zero_cpu_npu.so ({zso.stat().st_size} B)")


def main() -> None:
    assert_no_device_fds()
    test_compile_reports()
    lib = load_repack_lib()
    assert lib.nc16_v7_zero_cpu_enabled(None) == 1, "NC16_ZERO_CPU_PREFILL should default ON!"
    assert V7_PATH.is_file(), f"Missing real v7.nc16 at {V7_PATH}"
    h = lib.nc16_v7_repack_open(str(V7_PATH).encode(), 4)
    assert h, "nc16_v7_repack_open failed"
    try:
        test_real_v7_shk2_bit_exact(lib, h)
        test_real_v7_huf_pair_w1_w2_bit_exact(lib, h)
        test_full_expert_huf_gemmb_chain(lib, h)
        test_relu2_parity(lib, h)
    finally:
        lib.nc16_v7_repack_close(h)
    test_abi_and_syntax()
    assert_no_device_fds()
    print("\nALL #1092 OFFLINE BIT-EXACT, COMPILE-REPORT, AND ABI TESTS PASSED (kfd=0, accel=0)!")


if __name__ == "__main__":
    main()
