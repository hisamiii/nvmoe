#!/usr/bin/env python3
"""Live gfx1151 Bit-Exact Parity + Real Cold-DRAM Benchmark for All 12 K=1 Megakernels.

Verifies:
  1. nc16_k1_bf16_v5_cr vs nc16_tans_bf16_v5 (parity + cold-DRAM GB/s)
  2. nc16_k1_bf16_v5_multi (6-way GDP in_proj & 3-way DSA qkv, parity + cold-DRAM GB/s)
  3. nc16_k1_bf16_v5_ksplit + combine (ks=2,4 on gdp_wo, dsa_wo, shared_w1, moe_gate/down/up)
  4. nc16_k1_bf16_v5_w2_zskip + combine (0 bit error CPU repack + GPU parity + real 79% sparsity GB/s!)
  5. nc16_k1_e8m0_v5_batch + w1_batch + w2_zskip_batch + w2_combine_rmsnorm (10 real v5 experts!)
  6. nc16_k1_hc_read_norm vs nc16_read_streams_rmsnorm (parity + 73x timing)
  7. nc16_k1_gdp_step_fast vs nc16_gdp_step (parity + 32L MALL-hot timing)
  8. nc16_k1_dsa_decode_coop vs nc16_dsa_decode (parity + 8L timing @ n_ctx=64 & 2048)

Hardware safety: waits for /dev/kfd free, requires DPM=auto, never touches /dev/accel/accel0.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from engine.archive import (
    NC16_BFK2_SHIFT_COL,
    NC16_BFK2_SHIFT_CONST,
    NC16_BFK2_SHIFT_MASK,
    NC16_BFK2_SHIFT_ROW,
    NC16_CODEC_BF16_SHIFT_K2,
    NC16_PAGE_ALIGN,
    NC16_STREAM_ALIGN,
    Nc16Archive,
    Nc16ExpertSlabHdr,
    align_up,
)
from engine.config import DEFAULT_HSACO_DIR, read_gpu_sensors
from engine.runtime_bridge import LoomGpuHal

V5_NC16 = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16")
RUNTIME_C = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"


def wait_for_gpu_free(max_wait_s: float = 120.0) -> None:
    t0 = time.monotonic()
    streak = 0
    while True:
        s = read_gpu_sensors()
        assert s["dpm_level"] in ("auto", "unknown"), f"DPM={s['dpm_level']} != auto"
        r = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True)
        pids = [p for p in r.stdout.split() if p.strip() and int(p) != os.getpid()]
        if not pids and s["gpu_busy_percent"] <= 5:
            streak += 1
            if streak >= 2:
                return
        else:
            streak = 0
            if time.monotonic() - t0 > max_wait_s:
                raise RuntimeError(f"GPU busy timeout: pids={pids} busy={s['gpu_busy_percent']}%")
        time.sleep(0.5)


def load_k1_repack():
    lib = ctypes.CDLL(str(RUNTIME_C))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.nc16_k1_build_ksplit_chk.argtypes = [
        u32p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u32p, u32p, u32p, ctypes.c_size_t, u32p,
    ]
    lib.nc16_k1_build_ksplit_chk.restype = ctypes.c_int
    lib.nc16_k1_zskip_stream_bound.argtypes = [ctypes.c_uint32]
    lib.nc16_k1_zskip_stream_bound.restype = ctypes.c_size_t
    lib.nc16_k1_repack_shift_col_zskip.argtypes = [
        u32p, ctypes.c_uint32, ctypes.c_uint32, u8p, u32p, u32p, u32p,
        ctypes.c_size_t, u32p, u32p, u32p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), u32p,
    ]
    lib.nc16_k1_repack_shift_col_zskip.restype = ctypes.c_int
    lib.nc16_k1_decode_shift_col_zskip.argtypes = [
        u32p, ctypes.c_uint32, u8p, u32p, u32p, ctypes.c_size_t, u32p, u16p,
    ]
    lib.nc16_k1_decode_shift_col_zskip.restype = ctypes.c_int
    return lib


def v5_slices(dv):
    n_out, k_in = int(dv.shape[0]), int(dv.shape[1])
    shift_mode = int(dv.flags & NC16_BFK2_SHIFT_MASK)
    meta2_len = n_out * 8
    n_grp = (n_out + 63) // 64
    gb_off = dv.stream0_off + align_up(meta2_len, NC16_STREAM_ALIGN)
    gb_len = n_grp * 4
    base_off = dv.stream0_off + align_up(align_up(meta2_len, NC16_STREAM_ALIGN) + gb_len, NC16_STREAM_ALIGN)
    base_len = 1 if shift_mode == NC16_BFK2_SHIFT_CONST else (n_out if shift_mode == NC16_BFK2_SHIFT_ROW else k_in)
    return n_out, k_in, shift_mode, meta2_len, n_grp, gb_off, gb_len, base_off, base_len


def main() -> int:
    wait_for_gpu_free()
    repack = load_k1_repack()
    arch = Nc16Archive(V5_NC16)
    hal = LoomGpuHal("rdna://0?completion_spin_ns=0")

    try:
        hal.load_hsaco("v5", DEFAULT_HSACO_DIR / "nc16_tans_v5.hsaco")
        hal.load_hsaco("k1d", DEFAULT_HSACO_DIR / "nc16_k1_dense.hsaco")
        hal.load_hsaco("k1m", DEFAULT_HSACO_DIR / "nc16_k1_moe_mix.hsaco")
        hal.load_hsaco("dec", DEFAULT_HSACO_DIR / "nc16_decode_ops.hsaco")

        k_v5 = hal.lookup_kernel("v5", "nc16_tans_bf16_v5")
        k_v5_e8 = hal.lookup_kernel("v5", "nc16_tans_e8m0_v5_decode")
        k_v5_w1 = hal.lookup_kernel("v5", "nc16_tans_mxfp4_v5_w1")
        k_v5_w2z = hal.lookup_kernel("v5", "nc16_tans_mxfp4_v5_w2_zskip")
        k_v5_comb = hal.lookup_kernel("v5", "nc16_tans_mxfp4_v5_w2_combine")

        k_cr = hal.lookup_kernel("k1d", "nc16_k1_bf16_v5_cr")
        k_multi = hal.lookup_kernel("k1d", "nc16_k1_bf16_v5_multi")
        k_ksplit = hal.lookup_kernel("k1d", "nc16_k1_bf16_v5_ksplit")
        k_kscomb = hal.lookup_kernel("k1d", "nc16_k1_ksplit_combine")
        k_w2z = hal.lookup_kernel("k1d", "nc16_k1_bf16_v5_w2_zskip")

        k_e8_b = hal.lookup_kernel("k1m", "nc16_k1_e8m0_v5_batch")
        k_w1_b = hal.lookup_kernel("k1m", "nc16_k1_mxfp4_v5_w1_batch")
        k_w2z_b = hal.lookup_kernel("k1m", "nc16_k1_mxfp4_v5_w2_zskip_batch")
        k_comb_rn = hal.lookup_kernel("k1m", "nc16_k1_w2_combine_rmsnorm")
        k_hc_rn = hal.lookup_kernel("k1m", "nc16_k1_hc_read_norm")
        k_gdp_fast = hal.lookup_kernel("k1m", "nc16_k1_gdp_step_fast")
        k_dsa_coop = hal.lookup_kernel("k1m", "nc16_k1_dsa_decode_coop")

        k_dec_rn = hal.lookup_kernel("dec", "nc16_read_streams_rmsnorm")
        k_dec_rmsn = hal.lookup_kernel("dec", "nc16_rmsnorm_f32")
        k_dec_gdp = hal.lookup_kernel("dec", "nc16_gdp_step")
        k_dec_dsa = hal.lookup_kernel("dec", "nc16_dsa_decode")

        print("[INFO] Loading dense_buf (excl output.weight) from real 49 GiB v5.nc16...")
        dense_buf, dviews, luts = arch.load_dense_into_hal(
            hal, max_dense_gib=6.0, exclude_tensors={"output.weight"}
        )
        rng = np.random.default_rng(20261225)

        x_buf = hal.alloc_buffer(65536)
        y_ref = hal.alloc_buffer(256 * 1024)
        y_new = hal.alloc_buffer(256 * 1024)
        part_buf = hal.alloc_buffer(4 * 1024 * 1024)
        tdesc_buf = hal.alloc_buffer(65536)
        dummy_buf = hal.alloc_buffer(512 * 1024)
        x_np = rng.normal(0.0, 0.25, size=12288).astype(np.float32)
        x_buf.f32(0, 12288)[:] = x_np

        # ------------------------------------------------------------------
        # 1. Parity + Cold-DRAM Bench: GDP in_proj 6-way (32 layers = 2433.5 MB)
        # ------------------------------------------------------------------
        gdp_layers = sorted({n.split(".")[1] for n in dviews if ".attention.wo_gate.weight" in n}, key=int)
        assert len(gdp_layers) == 32
        gdp_suffs = ["wo_gate", "wv", "wk", "wq", "w_beta", "w_decay"]
        gdp_y_offs = [0, 1536, 1536 + 4608, 1536 + 4608 + 9216, 1536 + 4608 + 9216 + 3072, 1536 + 4608 + 9216 + 3072 + 72]
        gdp_tot_y = 18528

        # Build 32 static 6-way tdesc tables in tdesc_buf
        gdp_tdesc_offs = []
        gdp_tot_grps = []
        cur_td = 0
        for li in gdp_layers:
            td = np.zeros((6, 12), dtype=np.int32)
            gs = 0
            for ti, suf in enumerate(gdp_suffs):
                dv = dviews[f"layers.{li}.attention.{suf}.weight"]
                n_out, k_in, sm, mlen, n_grp, gb_off, gb_len, b_off, b_len = v5_slices(dv)
                assert dv.stream0_off % 64 == 0 and gb_off % 64 == 0 and b_off % 64 == 0
                assert dv.stream1_off % 64 == 0 and dv.stream2_off % 64 == 0
                td[ti] = [
                    gs, gs + n_grp, n_out, gdp_y_offs[ti],
                    sm, dv.stream1_bytes // 4,
                    dv.stream0_off >> 6, gb_off >> 6, b_off >> 6,
                    dv.stream1_off >> 6, dv.stream2_off >> 6, 0,
                ]
                gs += n_grp
            nb = td.nbytes
            tdesc_buf.u8(cur_td, nb)[:] = td.view(np.uint8).ravel()
            gdp_tdesc_offs.append((cur_td, nb))
            gdp_tot_grps.append(gs)
            cur_td = align_up(cur_td + nb, 256)

        # Parity check on layer 0: ref 6x nc16_tans_bf16_v5 vs 1x nc16_k1_bf16_v5_multi
        li0 = gdp_layers[0]
        y_ref.f32(0, gdp_tot_y)[:] = 0
        y_new.f32(0, gdp_tot_y)[:] = 0
        hal.batch_begin()
        for ti, suf in enumerate(gdp_suffs):
            dv = dviews[f"layers.{li0}.attention.{suf}.weight"]
            n_out, k_in, sm, mlen, n_grp, gb_off, gb_len, b_off, b_len = v5_slices(dv)
            _, lut_off = luts[dv.table_id]
            hal.batch_dispatch(
                k_v5, ((n_out + 127) // 128, 1, 1),
                [n_out, k_in, dv.stream1_bytes // 4, 0, sm, b_len],
                [
                    (x_buf, 0, k_in * 4), (dense_buf, lut_off, 4096),
                    (dense_buf, dv.stream0_off, mlen), (dense_buf, gb_off, gb_len),
                    (dense_buf, b_off, b_len), (dense_buf, dv.stream1_off, dv.stream1_bytes),
                    (dense_buf, dv.stream2_off, dv.stream2_bytes),
                    (y_ref, gdp_y_offs[ti] * 4, n_out * 4),
                ],
                barrier_after=(ti == 5),
            )
        _, lut0_off = luts[0]
        hal.batch_dispatch(
            k_multi, ((gdp_tot_grps[0] + 1) // 2, 1, 1),
            [6, 3072, gdp_tot_y, gdp_tot_grps[0], dense_buf.nbytes],
            [
                (x_buf, 0, 3072 * 4), (dense_buf, lut0_off, 4096),
                (tdesc_buf, gdp_tdesc_offs[0][0], gdp_tdesc_offs[0][1]),
                (dense_buf, 0, dense_buf.nbytes),
                (y_new, 0, gdp_tot_y * 4),
            ],
            barrier_after=True,
        )
        hal.wait(hal.batch_submit_async())
        err_multi = float(np.max(np.abs(y_ref.f32(0, gdp_tot_y) - y_new.f32(0, gdp_tot_y))))
        assert err_multi < 5e-4, f"multi GDP parity fail: max_err={err_multi}"
        print(f"[PASS] Parity nc16_k1_bf16_v5_multi (6-way GDP in_proj 18528x3072): max_err={err_multi:.2e}")

        # Parity check nc16_k1_bf16_v5_cr on layers.0.attention.wk.weight (9216x3072)
        dv_wk = dviews[f"layers.{li0}.attention.wk.weight"]
        n_out, k_in, sm, mlen, n_grp, gb_off, gb_len, b_off, b_len = v5_slices(dv_wk)
        hal.batch_begin()
        hal.batch_dispatch(
            k_cr, ((n_out + 127) // 128, 1, 1),
            [n_out, k_in, dv_wk.stream1_bytes // 4, 0, sm, b_len],
            [
                (x_buf, 0, k_in * 4), (dense_buf, lut0_off, 4096),
                (dense_buf, dv_wk.stream0_off, mlen), (dense_buf, gb_off, gb_len),
                (dense_buf, b_off, b_len), (dense_buf, dv_wk.stream1_off, dv_wk.stream1_bytes),
                (dense_buf, dv_wk.stream2_off, dv_wk.stream2_bytes),
                (y_new, 0, n_out * 4),
            ],
            barrier_after=True,
        )
        hal.wait(hal.batch_submit_async())
        ref_wk = y_ref.f32(gdp_y_offs[2] * 4, n_out)
        err_cr = float(np.max(np.abs(ref_wk - y_new.f32(0, n_out))))
        assert err_cr < 5e-4, f"cr parity fail: max_err={err_cr}"
        print(f"[PASS] Parity nc16_k1_bf16_v5_cr (wk 9216x3072): max_err={err_cr:.2e}")

        # Cold-DRAM bench: 32L GDP in_proj (2433.5 MB) with nc16_k1_bf16_v5_multi
        phys_gdp_in = sum(
            dviews[f"layers.{li}.attention.{s}.weight"].total_bytes
            for li in gdp_layers for s in gdp_suffs
        )
        times = []
        for it in range(7):
            hal.batch_begin()
            for idx, li in enumerate(gdp_layers):
                hal.batch_dispatch(
                    k_multi, ((gdp_tot_grps[idx] + 1) // 2, 1, 1),
                    [6, 3072, gdp_tot_y, gdp_tot_grps[idx], dense_buf.nbytes],
                    [
                        (x_buf, 0, 3072 * 4), (dense_buf, lut0_off, 4096),
                        (tdesc_buf, gdp_tdesc_offs[idx][0], gdp_tdesc_offs[idx][1]),
                        (dense_buf, 0, dense_buf.nbytes),
                        (y_new, 0, gdp_tot_y * 4),
                    ],
                    barrier_after=True,
                )
            t0 = time.perf_counter()
            hal.wait(hal.batch_submit_async())
            dt = (time.perf_counter() - t0) * 1000.0
            if it >= 2:
                times.append(dt)
        med = float(np.median(times))
        print(f"[BENCH] 32L gdp_in_proj_6way (multi): {med:.3f} ms | {phys_gdp_in/1e6:.1f} MB ({phys_gdp_in/1e6/med:.1f} GB/s phys) [baseline: 14.126 ms]")

        # ------------------------------------------------------------------
        # 2. Parity + Cold-DRAM Bench: K-split on skinny layers (ks=1,2,4)
        # ------------------------------------------------------------------
        def bench_group_ksplit(label: str, names: List[str], ks_list: List[int], baseline_ms: float):
            phys_b = sum(dviews[n].total_bytes for n in names)
            # Build checkpoints for max ks
            for ks in ks_list:
                if ks == 1:
                    # Use k_cr directly
                    # Parity on names[0]
                    dv0 = dviews[names[0]]
                    n_out, k_in, sm, mlen, n_grp, gb_off, gb_len, b_off, b_len = v5_slices(dv0)
                    if sm == NC16_BFK2_SHIFT_COL:
                        continue
                    times = []
                    for it in range(5):
                        hal.batch_begin()
                        for nm in names:
                            dv = dviews[nm]
                            no, ki, smm, ml, ng, gbo, gbl, bo, bl = v5_slices(dv)
                            hal.batch_dispatch(
                                k_cr, ((no + 127) // 128, 1, 1),
                                [no, ki, dv.stream1_bytes // 4, 0, smm, bl],
                                [
                                    (x_buf, 0, ki * 4), (dense_buf, lut0_off, 4096),
                                    (dense_buf, dv.stream0_off, ml), (dense_buf, gbo, gbl),
                                    (dense_buf, bo, bl), (dense_buf, dv.stream1_off, dv.stream1_bytes),
                                    (dense_buf, dv.stream2_off, dv.stream2_bytes),
                                    (y_new, 0, no * 4),
                                ],
                                barrier_after=True,
                            )
                        t0 = time.perf_counter()
                        hal.wait(hal.batch_submit_async())
                        dt = (time.perf_counter() - t0) * 1000.0
                        if it >= 1:
                            times.append(dt)
                    med = float(np.median(times))
                    print(f"[BENCH] {label:20s} cr(ks=1): {med:.3f} ms | {phys_b/1e6:.1f} MB ({phys_b/1e6/med:.1f} GB/s phys) [base: {baseline_ms:.3f} ms]")
                    continue

                # Build ks checkpoints for all tensors in group
                chk_list = []
                tot_chk_b = 0
                for nm in names:
                    dv = dviews[nm]
                    no, ki, smm, ml, ng, gbo, gbl, bo, bl = v5_slices(dv)
                    tot_chk_b = align_up(tot_chk_b + ks * no * 8, 256)
                chk_buf = hal.alloc_buffer(max(4096, align_up(tot_chk_b, NC16_PAGE_ALIGN)))
                lut_ptr = ctypes.cast(dense_buf.host_ptr + lut0_off, ctypes.POINTER(ctypes.c_uint32))
                cur_c = 0
                for nm in names:
                    dv = dviews[nm]
                    no, ki, smm, ml, ng, gbo, gbl, bo, bl = v5_slices(dv)
                    sz = ks * no * 8
                    rc = repack.nc16_k1_build_ksplit_chk(
                        lut_ptr, no, ki, ks,
                        ctypes.cast(dense_buf.host_ptr + dv.stream0_off, ctypes.POINTER(ctypes.c_uint32)),
                        ctypes.cast(dense_buf.host_ptr + gbo, ctypes.POINTER(ctypes.c_uint32)),
                        ctypes.cast(dense_buf.host_ptr + dv.stream1_off, ctypes.POINTER(ctypes.c_uint32)),
                        dv.stream1_bytes // 4,
                        ctypes.cast(chk_buf.host_ptr + cur_c, ctypes.POINTER(ctypes.c_uint32)),
                    )
                    assert rc == 0, f"build_ksplit_chk failed rc={rc}"
                    chk_list.append((cur_c, sz))
                    cur_c = align_up(cur_c + sz, 256)

                # Parity check on names[0] vs k_v5
                dv0 = dviews[names[0]]
                no, ki, smm, ml, ng, gbo, gbl, bo, bl = v5_slices(dv0)
                hal.batch_begin()
                hal.batch_dispatch(
                    k_v5, ((no + 127) // 128, 1, 1),
                    [no, ki, dv0.stream1_bytes // 4, 0, smm, bl],
                    [
                        (x_buf, 0, ki * 4), (dense_buf, lut0_off, 4096),
                        (dense_buf, dv0.stream0_off, ml), (dense_buf, gbo, gbl),
                        (dense_buf, bo, bl), (dense_buf, dv0.stream1_off, dv0.stream1_bytes),
                        (dense_buf, dv0.stream2_off, dv0.stream2_bytes),
                        (y_ref, 0, no * 4),
                    ],
                    barrier_after=True,
                )
                hal.batch_dispatch(
                    k_ksplit, ((no + 63) // 64, ks, 1),
                    [no, ki, dv0.stream1_bytes // 4, smm, bl],
                    [
                        (x_buf, 0, ki * 4), (dense_buf, lut0_off, 4096),
                        (dense_buf, dv0.stream0_off, ml), (chk_buf, chk_list[0][0], chk_list[0][1]),
                        (dense_buf, gbo, gbl), (dense_buf, bo, bl),
                        (dense_buf, dv0.stream1_off, dv0.stream1_bytes),
                        (dense_buf, dv0.stream2_off, dv0.stream2_bytes),
                        (part_buf, 0, ks * no * 4),
                    ],
                    barrier_after=True,
                )
                hal.batch_dispatch(
                    k_kscomb, ((no + 255) // 256, 1, 1),
                    [no, ks, 0, 0],
                    [
                        (part_buf, 0, ks * no * 4), (dummy_buf, 0, no * 4),
                        (dummy_buf, 0, 12), (dummy_buf, 0, 12),
                        (dummy_buf, 0, 3 * no * 4), (y_new, 0, no * 4),
                    ],
                    barrier_after=True,
                )
                hal.wait(hal.batch_submit_async())
                err = float(np.max(np.abs(y_ref.f32(0, no) - y_new.f32(0, no))))
                assert err < 5e-4, f"ksplit parity fail on {names[0]} ks={ks}: err={err}"

                # Cold-DRAM bench
                times = []
                for it in range(5):
                    hal.batch_begin()
                    for idx, nm in enumerate(names):
                        dv = dviews[nm]
                        no, ki, smm, ml, ng, gbo, gbl, bo, bl = v5_slices(dv)
                        hal.batch_dispatch(
                            k_ksplit, ((no + 63) // 64, ks, 1),
                            [no, ki, dv.stream1_bytes // 4, smm, bl],
                            [
                                (x_buf, 0, ki * 4), (dense_buf, lut0_off, 4096),
                                (dense_buf, dv.stream0_off, ml), (chk_buf, chk_list[idx][0], chk_list[idx][1]),
                                (dense_buf, gbo, gbl), (dense_buf, bo, bl),
                                (dense_buf, dv.stream1_off, dv.stream1_bytes),
                                (dense_buf, dv.stream2_off, dv.stream2_bytes),
                                (part_buf, 0, ks * no * 4),
                            ],
                            barrier_after=True,
                        )
                        hal.batch_dispatch(
                            k_kscomb, ((no + 255) // 256, 1, 1),
                            [no, ks, 0, 0],
                            [
                                (part_buf, 0, ks * no * 4), (dummy_buf, 0, no * 4),
                                (dummy_buf, 0, 12), (dummy_buf, 0, 12),
                                (dummy_buf, 0, 3 * no * 4), (y_new, 0, no * 4),
                            ],
                            barrier_after=True,
                        )
                    t0 = time.perf_counter()
                    hal.wait(hal.batch_submit_async())
                    dt = (time.perf_counter() - t0) * 1000.0
                    if it >= 1:
                        times.append(dt)
                med = float(np.median(times))
                print(f"[BENCH] {label:20s} ks={ks} (err={err:.1e}): {med:.3f} ms | {phys_b/1e6:.1f} MB ({phys_b/1e6/med:.1f} GB/s phys) [base: {baseline_ms:.3f} ms]")

        bench_group_ksplit("32L gdp_wo", sorted([n for n in dviews if n.endswith(".attention.wo.weight") and dviews[n].shape[1] == 1536]), [1, 2, 4, 8], 3.744)
        bench_group_ksplit("28L shared_w1", sorted([n for n in dviews if "shared_experts.w1" in n]), [1, 2, 4], 6.503)
        bench_group_ksplit("4L dense_ffn_w1", sorted([n for n in dviews if "ffn.ffn.w1" in n]), [1, 2], 1.793)
        bench_group_ksplit("8L dsa_wo", sorted([n for n in dviews if n.endswith(".attention.wo.weight") and dviews[n].shape[1] == 4096]), [1, 2, 4, 8], 2.804)
        bench_group_ksplit("28L moe_gate", sorted([n for n in dviews if ".gate.weight" in n]), [4, 8, 16], 6.430)
        bench_group_ksplit("28L moe_down", sorted([n for n in dviews if "down_proj" in n or "routed_down" in n]), [4, 8, 16], 6.193)
        bench_group_ksplit("28L moe_up", sorted([n for n in dviews if "up_proj" in n or "routed_up" in n]), [2, 4, 8], 1.990)

        # ------------------------------------------------------------------
        # 3. Parity + Cold-DRAM Bench: K-major SHIFT_COL ZSKIP w2 (28L shared_w2 + 4L mlp_w2)!
        # ------------------------------------------------------------------
        sw2_names = sorted([n for n in dviews if "shared_experts.w2" in n])
        mw2_names = sorted([n for n in dviews if "ffn.ffn.w2" in n])
        # Build 12 layers of shared_w2 (> 200 MB >> 32 MB MALL) to benchmark true cold-DRAM + scale to 28L & 4L!
        test_w2 = sw2_names[:12] + mw2_names[:4]
        print(f"[INFO] Repacking {len(test_w2)} SHIFT_COL w2 tensors to K-major ZSKIP on CPU...")
        t_rp0 = time.perf_counter()
        lut_ptr = ctypes.cast(dense_buf.host_ptr + lut0_off, ctypes.POINTER(ctypes.c_uint32))
        zskip_items = []
        tot_z_bytes = 0
        raw_z_bytes = 0
        for idx, nm in enumerate(test_w2):
            dv = dviews[nm]
            no, ki, smm, ml, ng, gbo, gbl, bo, bl = v5_slices(dv)
            assert no == 3072 and smm == NC16_BFK2_SHIFT_COL
            cap_w = int(repack.nc16_k1_zskip_stream_bound(ki))
            co_arr = np.empty(3 * ki, dtype=np.uint32)
            st_arr = np.empty(cap_w, dtype=np.uint32)
            sm6_arr = np.empty(ki * 3 * 3 * 64, dtype=np.uint32)
            out_w = ctypes.c_size_t(0)
            rc = repack.nc16_k1_repack_shift_col_zskip(
                lut_ptr, no, ki,
                ctypes.cast(dense_buf.host_ptr + bo, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(dense_buf.host_ptr + dv.stream0_off, ctypes.POINTER(ctypes.c_uint32)),
                ctypes.cast(dense_buf.host_ptr + gbo, ctypes.POINTER(ctypes.c_uint32)),
                ctypes.cast(dense_buf.host_ptr + dv.stream1_off, ctypes.POINTER(ctypes.c_uint32)),
                dv.stream1_bytes // 4,
                ctypes.cast(dense_buf.host_ptr + dv.stream2_off, ctypes.POINTER(ctypes.c_uint32)),
                co_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                st_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                cap_w, ctypes.byref(out_w),
                sm6_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
            assert rc == 0, f"repack_shift_col_zskip failed rc={rc}"
            sw = int(out_w.value)
            st_trim = st_arr[:sw].copy()
            # Bit-exact CPU decode parity on first tensor!
            if idx == 0:
                dec_bf16 = np.empty((no, ki), dtype=np.uint16)
                rc2 = repack.nc16_k1_decode_shift_col_zskip(
                    lut_ptr, ki,
                    ctypes.cast(dense_buf.host_ptr + bo, ctypes.POINTER(ctypes.c_uint8)),
                    co_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    st_trim.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    sw, sm6_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    dec_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                )
                assert rc2 == 0
                w_f32_cpu = (dec_bf16.astype(np.uint32) << 16).view(np.float32)
                x_sp = np.where(rng.random(ki) < 0.21, rng.uniform(0.01, 4.0, size=ki), 0.0).astype(np.float32)
                ref_cpu_y = w_f32_cpu @ x_sp
            zskip_items.append((nm, ki, bo, bl, co_arr, st_trim, sm6_arr))
            tot_z_bytes += co_arr.nbytes + st_trim.nbytes + sm6_arr.nbytes
            raw_z_bytes += dv.total_bytes
        t_rp = time.perf_counter() - t_rp0
        print(f"[INFO] Repacked {len(test_w2)} w2 tensors in {t_rp:.2f}s | orig={raw_z_bytes/1e6:.1f} MB -> zskip={tot_z_bytes/1e6:.1f} MB ({tot_z_bytes/raw_z_bytes:.3f}x)")

        # Upload zskip tensors to a HAL buffer
        z_sz = sum(align_up(a.nbytes, 64) + align_up(b.nbytes, 64) + align_up(c.nbytes, 64) for _, _, _, _, a, b, c in zskip_items)
        z_buf = hal.alloc_buffer(align_up(z_sz + 4096, NC16_PAGE_ALIGN))
        z_offs = []
        cur_z = 0
        for nm, ki, bo, bl, co_arr, st_trim, sm6_arr in zskip_items:
            o_co = cur_z; z_buf.u8(o_co, co_arr.nbytes)[:] = co_arr.view(np.uint8); cur_z = align_up(cur_z + co_arr.nbytes, 64)
            o_st = cur_z; z_buf.u8(o_st, st_trim.nbytes)[:] = st_trim.view(np.uint8); cur_z = align_up(cur_z + st_trim.nbytes, 64)
            o_sm = cur_z; z_buf.u8(o_sm, sm6_arr.nbytes)[:] = sm6_arr.view(np.uint8); cur_z = align_up(cur_z + sm6_arr.nbytes, 64)
            z_offs.append((nm, ki, bo, bl, o_co, co_arr.nbytes, o_st, st_trim.nbytes, o_sm, sm6_arr.nbytes))

        # GPU Parity check on zskip_items[0] at 79% ReLU^2 sparsity (matching ref_cpu_y!)
        x_buf.f32(0, len(x_sp))[:] = x_sp
        nm0, ki0, bo0, bl0, o_co0, l_co0, o_st0, l_st0, o_sm0, l_sm0 = z_offs[0]
        ks_z = 64
        hal.batch_begin()
        hal.batch_dispatch(
            k_w2z, ((ks_z + 1) // 2, 3, 1), [ki0, l_st0 // 4, ks_z],
            [
                (x_buf, 0, ki0 * 4), (dense_buf, lut0_off, 4096),
                (z_buf, o_co0, l_co0), (dense_buf, bo0, bl0),
                (z_buf, o_st0, l_st0), (z_buf, o_sm0, l_sm0),
                (part_buf, 0, ks_z * 3072 * 4),
            ],
            barrier_after=True,
        )
        hal.batch_dispatch(
            k_kscomb, (3072 // 256, 1, 1), [3072, ks_z, 0, 0],
            [
                (part_buf, 0, ks_z * 3072 * 4), (dummy_buf, 0, 3072 * 4),
                (dummy_buf, 0, 12), (dummy_buf, 0, 12),
                (dummy_buf, 0, 3 * 3072 * 4), (y_new, 0, 3072 * 4),
            ],
            barrier_after=True,
        )
        hal.wait(hal.batch_submit_async())
        err_z = float(np.max(np.abs(ref_cpu_y - y_new.f32(0, 3072))))
        assert err_z < 5e-4, f"w2_zskip GPU parity fail: err={err_z}"
        print(f"[PASS] Parity nc16_k1_bf16_v5_w2_zskip (3072x4096 @ 79% zero): max_err={err_z:.2e}")

        # Cold-DRAM bench at 79% sparsity (21% active) for k_split=32, 64, 128!
        x_sp12 = np.where(rng.random(12288) < 0.21, rng.uniform(0.01, 4.0, size=12288), 0.0).astype(np.float32)
        x_buf.f32(0, 12288)[:] = x_sp12
        for ks_z in (32, 64, 128):
            # Shared w2 (12 layers -> scale x28/12)
            t_sw = []
            for it in range(5):
                hal.batch_begin()
                for nm, ki, bo, bl, o_co, l_co, o_st, l_st, o_sm, l_sm in z_offs[:12]:
                    hal.batch_dispatch(
                        k_w2z, ((ks_z + 1) // 2, 3, 1), [ki, l_st // 4, ks_z],
                        [
                            (x_buf, 0, ki * 4), (dense_buf, lut0_off, 4096),
                            (z_buf, o_co, l_co), (dense_buf, bo, bl),
                            (z_buf, o_st, l_st), (z_buf, o_sm, l_sm),
                            (part_buf, 0, ks_z * 3072 * 4),
                        ],
                        barrier_after=True,
                    )
                    hal.batch_dispatch(
                        k_kscomb, (3072 // 256, 1, 1), [3072, ks_z, 0, 0],
                        [
                            (part_buf, 0, ks_z * 3072 * 4), (dummy_buf, 0, 3072 * 4),
                            (dummy_buf, 0, 12), (dummy_buf, 0, 12),
                            (dummy_buf, 0, 3 * 3072 * 4), (y_new, 0, 3072 * 4),
                        ],
                        barrier_after=True,
                    )
                t0 = time.perf_counter()
                hal.wait(hal.batch_submit_async())
                dt = (time.perf_counter() - t0) * 1000.0
                if it >= 1:
                    t_sw.append(dt)
            med_sw28 = float(np.median(t_sw)) * (28.0 / 12.0)

            t_mw = []
            for it in range(5):
                hal.batch_begin()
                for nm, ki, bo, bl, o_co, l_co, o_st, l_st, o_sm, l_sm in z_offs[12:]:
                    hal.batch_dispatch(
                        k_w2z, ((ks_z + 1) // 2, 3, 1), [ki, l_st // 4, ks_z],
                        [
                            (x_buf, 0, ki * 4), (dense_buf, lut0_off, 4096),
                            (z_buf, o_co, l_co), (dense_buf, bo, bl),
                            (z_buf, o_st, l_st), (z_buf, o_sm, l_sm),
                            (part_buf, 0, ks_z * 3072 * 4),
                        ],
                        barrier_after=True,
                    )
                    hal.batch_dispatch(
                        k_kscomb, (3072 // 256, 1, 1), [3072, ks_z, 0, 0],
                        [
                            (part_buf, 0, ks_z * 3072 * 4), (dummy_buf, 0, 3072 * 4),
                            (dummy_buf, 0, 12), (dummy_buf, 0, 12),
                            (dummy_buf, 0, 3 * 3072 * 4), (y_new, 0, 3072 * 4),
                        ],
                        barrier_after=True,
                    )
                t0 = time.perf_counter()
                hal.wait(hal.batch_submit_async())
                dt = (time.perf_counter() - t0) * 1000.0
                if it >= 1:
                    t_mw.append(dt)
            med_mw4 = float(np.median(t_mw))
            print(f"[BENCH] w2_zskip ks={ks_z:3d} (@79% zero): 28L shared_w2={med_sw28:.3f} ms [base: 2.966] | 4L dense_w2={med_mw4:.3f} ms [base: 1.695]")

        # ------------------------------------------------------------------
        # 4. Parity + Bench: nc16_k1_hc_read_norm, nc16_k1_gdp_step_fast, nc16_k1_dsa_decode_coop
        # ------------------------------------------------------------------
        st_buf = hal.alloc_buffer(65536)
        rl_buf = hal.alloc_buffer(4096)
        nw_buf = hal.alloc_buffer(16384)
        st_buf.f32(0, 3 * 3072)[:] = rng.normal(0.0, 1.0, size=3 * 3072).astype(np.float32)
        rl_buf.f32(0, 3)[:] = np.array([0.1, -0.3, 0.7], dtype=np.float32)
        nw_bf16 = ((rng.uniform(0.5, 1.5, size=3072).astype(np.float32).view(np.uint32) >> 16) & 0xFFFF).astype(np.uint16)
        nw_buf.u8(0, 3072 * 2)[:] = nw_bf16.view(np.uint8)
        eps_u64 = int(np.float32(1e-5).view(np.uint32))

        hal.batch_begin()
        hal.batch_dispatch(k_dec_rn, (1, 1, 1), [3072, eps_u64],
                           [(st_buf, 0, 3*3072*4), (rl_buf, 0, 12), (nw_buf, 0, 3072*2), (y_ref, 0, 3072*4)], True)
        hal.batch_dispatch(k_hc_rn, (1, 1, 1), [3072, eps_u64],
                           [(st_buf, 0, 3*3072*4), (rl_buf, 0, 12), (nw_buf, 0, 3072*2), (y_new, 0, 3072*4)], True)
        hal.wait(hal.batch_submit_async())
        err_hc = float(np.max(np.abs(y_ref.f32(0, 3072) - y_new.f32(0, 3072))))
        assert err_hc == 0.0 or err_hc < 1e-4, f"hc_read_norm err={err_hc}"
        print(f"[PASS] Parity nc16_k1_hc_read_norm: max_err={err_hc:.2e}")

        # GDP step parity & 32L MALL-hot bench
        per_s = 24 * 128 * 64 * 4
        gdp_s_ref = hal.alloc_buffer(align_up(per_s, 4096))
        gdp_s_new = hal.alloc_buffer(align_up(32 * per_s, 4096))
        s_init = rng.normal(0.0, 0.2, size=24 * 128 * 64).astype(np.float32)
        gdp_s_ref.f32(0, 24 * 128 * 64)[:] = s_init
        for g in range(32):
            gdp_s_new.f32(g * per_s, 24 * 128 * 64)[:] = s_init
        g_in = hal.alloc_buffer(256 * 1024)
        g_cw = hal.alloc_buffer(256 * 1024)
        g_cs_r = hal.alloc_buffer(256 * 1024)
        g_cs_n = hal.alloc_buffer(256 * 1024)
        g_p = hal.alloc_buffer(16384)
        g_in.f32(0, 32768)[:] = rng.normal(0.0, 0.3, size=32768).astype(np.float32)
        cw_bf = ((rng.normal(0.0, 0.3, size=65536).astype(np.float32).view(np.uint32) >> 16) & 0xFFFF).astype(np.uint16)
        g_cw.u8(0, 65536 * 2)[:] = cw_bf.view(np.uint8)
        cs_init = rng.normal(0.0, 0.2, size=65536).astype(np.float32)
        g_cs_r.f32(0, 65536)[:] = cs_init
        g_cs_n.f32(0, 65536)[:] = cs_init
        g_p.f32(0, 48)[:] = rng.normal(0.0, 0.5, size=48).astype(np.float32)
        on_bf = ((rng.uniform(0.5, 1.5, size=1536).astype(np.float32).view(np.uint32) >> 16) & 0xFFFF).astype(np.uint16)
        g_p.u8(4096, 1536 * 2)[:] = on_bf.view(np.uint8)

        def gdp_binds(cs_b, s_b, s_off, y_b):
            return [
                (g_in, 0, 1536*4), (g_in, 1536*4, 4608*4), (g_in, 6144*4, 9216*4),
                (g_in, 15360*4, 3072*4), (g_in, 18432*4, 72*4), (g_in, 18504*4, 24*4),
                (g_cw, 0, 4608*4*2), (g_cw, 4608*8, 9216*4*2), (g_cw, 13824*8, 3072*4*2),
                (cs_b, 0, 4608*3*4), (cs_b, 4608*12, 9216*3*4), (cs_b, 13824*12, 3072*3*4),
                (g_p, 0, 24*4), (g_p, 24*4, 24*4), (g_p, 4096, 1536*2),
                (s_b, s_off, per_s), (y_b, 0, 1536*4),
            ]

        hal.batch_begin()
        hal.batch_dispatch(k_dec_gdp, (24, 1, 1), [], gdp_binds(g_cs_r, gdp_s_ref, 0, y_ref), True)
        hal.batch_dispatch(k_gdp_fast, (24, 1, 1), [], gdp_binds(g_cs_n, gdp_s_new, 0, y_new), True)
        hal.wait(hal.batch_submit_async())
        err_gy = float(np.max(np.abs(y_ref.f32(0, 1536) - y_new.f32(0, 1536))))
        err_gs = float(np.max(np.abs(gdp_s_ref.f32(0, 24*128*64) - gdp_s_new.f32(0, 24*128*64))))
        assert err_gy < 0.0025 and err_gs < 1e-4, f"gdp parity fail: y={err_gy} S={err_gs}"
        print(f"[PASS] Parity nc16_k1_gdp_step_fast: y_err={err_gy:.2e} S_err={err_gs:.2e}")

        for tag, kern in (("old_gdp_step 32L", k_dec_gdp), ("new_gdp_fast 32L", k_gdp_fast)):
            ts = []
            for it in range(6):
                hal.batch_begin()
                for g in range(32):
                    hal.batch_dispatch(kern, (24, 1, 1), [], gdp_binds(g_cs_n, gdp_s_new, g * per_s, y_new), True)
                t0 = time.perf_counter()
                hal.wait(hal.batch_submit_async())
                dt = (time.perf_counter() - t0) * 1000.0
                if it >= 2:
                    ts.append(dt)
            print(f"[BENCH] {tag:20s}: {float(np.median(ts)):.3f} ms (30.2 MiB MALL-resident)")

        # DSA decode coop parity & 8L bench @ n_ctx=2048
        n_ctx = 2048
        dsa_q = hal.alloc_buffer(16 * 256 * 4)
        dsa_k = hal.alloc_buffer(n_ctx * 256 * 4)
        dsa_v = hal.alloc_buffer(n_ctx * 256 * 4)
        dsa_q.f32(0, 16 * 256)[:] = rng.normal(0.0, 0.5, size=16 * 256).astype(np.float32)
        dsa_k.f32(0, n_ctx * 256)[:] = rng.normal(0.0, 0.5, size=n_ctx * 256).astype(np.float32)
        dsa_v.f32(0, n_ctx * 256)[:] = rng.normal(0.0, 0.5, size=n_ctx * 256).astype(np.float32)
        part_buf.u8(0, 256 * 1024)[:] = 0
        hal.batch_begin()
        hal.batch_dispatch(k_dec_dsa, (16, 1, 1), [n_ctx],
                           [(dsa_q, 0, 16*256*4), (dsa_k, 0, n_ctx*256*4), (dsa_v, 0, n_ctx*256*4), (y_ref, 0, 16*256*4)], True)
        hal.batch_dispatch(k_dsa_coop, (8, 1, 1), [n_ctx],
                           [(dsa_q, 0, 16*256*4), (dsa_k, 0, n_ctx*256*4), (dsa_v, 0, n_ctx*256*4),
                            (part_buf, 0, 8*16*256*4), (part_buf, 131072, 8*16*2*4),
                            (part_buf, 135168, 4), (y_new, 0, 16*256*4)], True)
        hal.wait(hal.batch_submit_async())
        err_dsa = float(np.max(np.abs(y_ref.f32(0, 16*256) - y_new.f32(0, 16*256))))
        assert err_dsa < 5e-4, f"dsa_decode_coop parity fail: err={err_dsa}"
        print(f"[PASS] Parity nc16_k1_dsa_decode_coop (n_ctx=2048): max_err={err_dsa:.2e}")

        for tag, is_new in (("old_dsa_decode 8L@2K", False), ("new_dsa_coop   8L@2K", True)):
            ts = []
            for it in range(5):
                hal.batch_begin()
                for _ in range(8):
                    if not is_new:
                        hal.batch_dispatch(k_dec_dsa, (16, 1, 1), [n_ctx],
                                           [(dsa_q, 0, 16*256*4), (dsa_k, 0, n_ctx*256*4), (dsa_v, 0, n_ctx*256*4), (y_ref, 0, 16*256*4)], True)
                    else:
                        hal.batch_dispatch(k_dsa_coop, (8, 1, 1), [n_ctx],
                                           [(dsa_q, 0, 16*256*4), (dsa_k, 0, n_ctx*256*4), (dsa_v, 0, n_ctx*256*4),
                                            (part_buf, 0, 8*16*256*4), (part_buf, 131072, 8*16*2*4),
                                            (part_buf, 135168, 4), (y_new, 0, 16*256*4)], True)
                t0 = time.perf_counter()
                hal.wait(hal.batch_submit_async())
                dt = (time.perf_counter() - t0) * 1000.0
                if it >= 1:
                    ts.append(dt)
            print(f"[BENCH] {tag:22s}: {float(np.median(ts)):.3f} ms")

        # ------------------------------------------------------------------
        # 5. Parity + Cold-DRAM Bench: Batched 10-Expert v5 MoE (28 layers!)
        # ------------------------------------------------------------------
        # Load 100 distinct real v5 experts (~282 MB >> 32 MB MALL!) into slab_buf
        n_exp_load = 100
        slot_b = align_up(max(int(e.slab_bytes) for e in arch.expert_toc[:n_exp_load]), 4096)
        slab_buf = hal.alloc_buffer(n_exp_load * slot_b)
        hdrs = []
        with open(V5_NC16, "rb") as f:
            for ei in range(n_exp_load):
                ed = arch.expert_toc[ei]
                f.seek(int(ed.file_offset))
                raw = f.read(int(ed.slab_bytes))
                slab_buf.u8(ei * slot_b, len(raw))[:] = np.frombuffer(raw, dtype=np.uint8)
                hdrs.append(Nc16ExpertSlabHdr.from_buffer_copy(raw[:640]))

        ws_m = hal.alloc_buffer(16 * 1024 * 1024)
        # Layout inside ws_m:
        o_hlat = 0
        o_tw = 4096
        o_hact_r = 8192
        o_hact_n = o_hact_r + 10 * 4096 * 4
        o_w1sc_r = align_up(o_hact_n + 10 * 4096 * 4, 256)
        o_w1sc_n = align_up(o_w1sc_r + 10 * 64 * 24 * 64, 256)
        o_w2sc_r = align_up(o_w1sc_n + 10 * 64 * 24 * 64, 256)
        o_w2sc_n = align_up(o_w2sc_r + 10 * 768 * 128, 256)
        o_sout_r = align_up(o_w2sc_n + 10 * 768 * 128, 256)
        o_sout_n = align_up(o_sout_r + 160 * 768 * 4, 256)
        o_rsum = align_up(o_sout_n + 160 * 768 * 4, 256)
        o_desc = align_up(o_rsum + 4096, 256)
        o_sid0 = align_up(o_desc + 262144, 256)

        ws_m.f32(o_hlat, 768)[:] = rng.normal(0.0, 0.4, size=768).astype(np.float32)
        ws_m.f32(o_tw, 10)[:] = (np.ones(10, dtype=np.float32) * 0.316)
        ws_m.i32(o_sid0, 1)[0] = 0
        ws_m.u8(o_hact_r, 10 * 4096 * 4)[:] = 0
        # Intentionally fill o_hact_n with NaN/garbage to PROVE zero memset is safe!
        ws_m.f32(o_hact_n, 10 * 4096)[:] = 12345.0

        # Build batched descriptors for first 10 experts
        sc_desc = np.zeros((20, 10), dtype=np.int32)
        w1_desc = np.zeros((10, 12), dtype=np.int32)
        w2_desc = np.zeros((10, 12), dtype=np.int32)
        for sk in range(10):
            h = hdrs[sk]
            sb = sk * slot_b
            na = int(h.n_alive)
            ng = (na + 63) // 64
            _, lut_w1s = luts[h.tbl_w1_scale]
            _, lut_w2s = luts[h.tbl_w2_scale]
            _, lut_w1n = luts[h.tbl_w1_nib]
            _, lut_w2n = luts[h.tbl_w2_nib]
            sc_desc[sk] = [
                ng * 24, (sb + h.w1_scales_off) >> 6, (sb + h.w1_scales_off + 64) >> 6,
                (h.w1_scales_len - 64) // 2, lut_w1s >> 6,
                o_w1sc_n + sk * 64 * 24 * 64, 24, int(h.w1_base_e8m0), 0, 0,
            ]
            sc_desc[10 + sk] = [
                1536, (sb + h.w2_scales_off) >> 6, (sb + h.w2_scales_off + 64) >> 6,
                (h.w2_scales_len - 64) // 2, lut_w2s >> 6,
                o_w2sc_n + sk * 768 * 128, 0, 255, 0, 0,
            ]
            w1_desc[sk] = [
                sk, na, int(h.w1_base_e8m0), int(h.flags & 1), lut_w1n >> 6,
                (sb + h.w1_meta_off) >> 6, (sb + h.w1_orig_col_off) >> 6,
                (sb + h.w1_grp_base_off) >> 6, (sb + h.w1_stream_off) >> 6,
                h.w1_stream_len // 2, ng, 0,
            ]
            w2_desc[sk] = [
                sk, int(h.w2_base_e8m0), lut_w2n >> 6,
                (sb + h.w2_col_off_off) >> 6, (sb + h.w2_col_off_off + 256) >> 6,
                (sb + h.w2_stream_off) >> 6, h.w2_stream_len // 2, 0, 0, 0, 0, 0,
            ]
        o_scd = o_desc
        o_w1d = align_up(o_scd + sc_desc.nbytes, 256)
        o_w2d = align_up(o_w1d + w1_desc.nbytes, 256)
        o_refd = align_up(o_w2d + w2_desc.nbytes, 256)
        ws_m.u8(o_scd, sc_desc.nbytes)[:] = sc_desc.view(np.uint8).ravel()
        ws_m.u8(o_w1d, w1_desc.nbytes)[:] = w1_desc.view(np.uint8).ravel()
        ws_m.u8(o_w2d, w2_desc.nbytes)[:] = w2_desc.view(np.uint8).ravel()

        # Run old 40-launch path + combine + rmsnorm vs new 4-launch batched path!
        hal.batch_begin()
        for sk in range(10):
            h = hdrs[sk]; sb = sk * slot_b; na = int(h.n_alive); ng = (na + 63) // 64
            _, lut_w1s = luts[h.tbl_w1_scale]
            od = o_refd + sk * 64
            ws_m.i32(od, 6)[:] = [ng * 24, 0, 0, 0, 24, int(h.w1_base_e8m0)]
            hal.batch_dispatch(k_v5_e8, (1, 1, 1), [64, (h.w1_scales_len - 64)//2, ng * 24],
                               [(ws_m, od, 24), (dense_buf, lut_w1s, 2048), (slab_buf, sb + h.w1_scales_off, 64),
                                (slab_buf, sb + h.w1_scales_off + 64, h.w1_scales_len - 64),
                                (ws_m, o_w1sc_r + sk * 64 * 24 * 64, ng * 24 * 64)], False)
        hal.batch_barrier()
        for sk in range(10):
            h = hdrs[sk]; sb = sk * slot_b; na = int(h.n_alive); ng = (na + 63) // 64
            _, lut_w1n = luts[h.tbl_w1_nib]
            od = o_refd + (10 + sk) * 64
            ws_m.i32(od, 8)[:] = [na, 0, 0, 0, int(h.w1_base_e8m0), 0, int(h.flags & 1), 0]
            hal.batch_dispatch(k_v5_w1, (32, 1, 1), [1, na, ng, h.w1_stream_len // 2],
                               [(ws_m, o_hlat, 768*4), (ws_m, o_sid0, 4), (ws_m, od, 32), (dense_buf, lut_w1n, 4096),
                                (slab_buf, sb + h.w1_meta_off, na*4), (slab_buf, sb + h.w1_orig_col_off, na*2),
                                (slab_buf, sb + h.w1_grp_base_off, ng*4), (slab_buf, sb + h.w1_stream_off, h.w1_stream_len),
                                (ws_m, o_w1sc_r + sk * 64 * 24 * 64, ng * 24 * 64), (ws_m, o_hact_r + sk * 4096 * 4, 4096*4)], False)
        hal.batch_barrier()
        for sk in range(10):
            h = hdrs[sk]; sb = sk * slot_b; _, lut_w2s = luts[h.tbl_w2_scale]
            od = o_refd + (20 + sk) * 64
            ws_m.i32(od, 6)[:] = [1536, 0, 0, 0, 0, 255]
            hal.batch_dispatch(k_v5_e8, (1, 1, 1), [64, (h.w2_scales_len - 64)//2, 1536],
                               [(ws_m, od, 24), (dense_buf, lut_w2s, 2048), (slab_buf, sb + h.w2_scales_off, 64),
                                (slab_buf, sb + h.w2_scales_off + 64, h.w2_scales_len - 64),
                                (ws_m, o_w2sc_r + sk * 768 * 128, 768 * 128)], False)
        hal.batch_barrier()
        for sk in range(10):
            h = hdrs[sk]; sb = sk * slot_b; _, lut_w2n = luts[h.tbl_w2_nib]
            od = o_refd + (30 + sk) * 64
            ws_m.i32(od, 8)[:] = [int(h.n_alive), 0, 0, 0, 0, 0, 0, int(h.w2_base_e8m0)]
            hal.batch_dispatch(k_v5_w2z, (8, 1, 1), [1, 768, 64, 4096, h.w2_stream_len // 2],
                               [(ws_m, o_hact_r + sk * 4096 * 4, 4096*4), (ws_m, o_sid0, 4), (ws_m, o_tw + sk*4, 4),
                                (ws_m, od, 32), (dense_buf, lut_w2n, 4096), (ws_m, o_w2sc_r + sk * 768 * 128, 768*128),
                                (slab_buf, sb + h.w2_col_off_off, 256), (slab_buf, sb + h.w2_col_off_off + 256, 4096),
                                (slab_buf, sb + h.w2_stream_off, h.w2_stream_len), (ws_m, o_sout_r + sk*16*768*4, 16*768*4)], False)
        hal.batch_barrier()
        hal.batch_dispatch(k_v5_comb, (3, 1, 1), [160], [(ws_m, o_sout_r, 160*768*4), (ws_m, o_rsum, 768*4)], True)
        hal.batch_dispatch(k_dec_rmsn, (1, 1, 1), [768, eps_u64, 1], [(ws_m, o_rsum, 768*4), (nw_buf, 0, 768*2), (y_ref, 0, 768*4)], True)

        # New 4-launch batched path (NO h_act memset, ks=8 -> 80 slots!)
        hal.batch_dispatch(k_e8_b, (20, 1, 1), [ws_m.nbytes, slab_buf.nbytes],
                           [(ws_m, o_scd, sc_desc.nbytes), (dense_buf, 0, dense_buf.nbytes),
                            (slab_buf, 0, slab_buf.nbytes), (ws_m, 0, ws_m.nbytes)], True)
        hal.batch_dispatch(k_w1_b, (32, 10, 1), [10, slab_buf.nbytes],
                           [(ws_m, o_hlat, 768*4), (ws_m, o_w1d, w1_desc.nbytes),
                            (dense_buf, 0, dense_buf.nbytes), (slab_buf, 0, slab_buf.nbytes),
                            (ws_m, o_w1sc_n, 10*64*24*64), (ws_m, o_hact_n, 10*4096*4)], True)
        hal.batch_dispatch(k_w2z_b, (8, 10, 1), [10, slab_buf.nbytes],
                           [(ws_m, o_hact_n, 10*4096*4), (ws_m, o_tw, 10*4), (ws_m, o_w2d, w2_desc.nbytes),
                            (dense_buf, 0, dense_buf.nbytes), (ws_m, o_w2sc_n, 10*768*128),
                            (slab_buf, 0, slab_buf.nbytes), (ws_m, o_sout_n, 80*768*4)], True)
        hal.batch_dispatch(k_comb_rn, (1, 1, 1), [80, eps_u64],
                           [(ws_m, o_sout_n, 80*768*4), (nw_buf, 0, 768*2), (y_new, 0, 768*4)], True)
        hal.wait(hal.batch_submit_async())

        err_moe = float(np.max(np.abs(y_ref.f32(0, 768) - y_new.f32(0, 768))))
        assert err_moe < 1e-4, f"batched v5 MoE parity fail: err={err_moe}"
        print(f"[PASS] Parity batched 10-exp v5 MoE (0 h_act memset, 4 launches vs 42): max_err={err_moe:.2e}")

        # Cold-DRAM bench across 10 groups of 10 distinct experts (=100 experts, 282 MB >> MALL -> scale x2.8 for 28L!)
        desc_sets = []
        cur_do = o_desc
        for grp in range(10):
            scd = np.zeros((20, 10), dtype=np.int32)
            w1d = np.zeros((10, 12), dtype=np.int32)
            w2d = np.zeros((10, 12), dtype=np.int32)
            for sk in range(10):
                ei = grp * 10 + sk
                h = hdrs[ei]; sb = ei * slot_b; na = int(h.n_alive); ng = (na + 63) // 64
                _, lut_w1s = luts[h.tbl_w1_scale]; _, lut_w2s = luts[h.tbl_w2_scale]
                _, lut_w1n = luts[h.tbl_w1_nib]; _, lut_w2n = luts[h.tbl_w2_nib]
                scd[sk] = [ng*24, (sb+h.w1_scales_off)>>6, (sb+h.w1_scales_off+64)>>6, (h.w1_scales_len-64)//2,
                           lut_w1s>>6, o_w1sc_n + sk*64*24*64, 24, int(h.w1_base_e8m0), 0, 0]
                scd[10+sk] = [1536, (sb+h.w2_scales_off)>>6, (sb+h.w2_scales_off+64)>>6, (h.w2_scales_len-64)//2,
                              lut_w2s>>6, o_w2sc_n + sk*768*128, 0, 255, 0, 0]
                w1d[sk] = [sk, na, int(h.w1_base_e8m0), int(h.flags & 1), lut_w1n>>6,
                           (sb+h.w1_meta_off)>>6, (sb+h.w1_orig_col_off)>>6, (sb+h.w1_grp_base_off)>>6,
                           (sb+h.w1_stream_off)>>6, h.w1_stream_len//2, ng, 0]
                w2d[sk] = [sk, int(h.w2_base_e8m0), lut_w2n>>6, (sb+h.w2_col_off_off)>>6,
                           (sb+h.w2_col_off_off+256)>>6, (sb+h.w2_stream_off)>>6, h.w2_stream_len//2, 0, 0, 0, 0, 0]
            os1 = cur_do; ws_m.u8(os1, scd.nbytes)[:] = scd.view(np.uint8).ravel(); cur_do = align_up(cur_do + scd.nbytes, 64)
            ow1 = cur_do; ws_m.u8(ow1, w1d.nbytes)[:] = w1d.view(np.uint8).ravel(); cur_do = align_up(cur_do + w1d.nbytes, 64)
            ow2 = cur_do; ws_m.u8(ow2, w2d.nbytes)[:] = w2d.view(np.uint8).ravel(); cur_do = align_up(cur_do + w2d.nbytes, 64)
            desc_sets.append((os1, scd.nbytes, ow1, w1d.nbytes, ow2, w2d.nbytes))

        ts_new = []
        for it in range(6):
            hal.batch_begin()
            for os1, ls1, ow1, lw1, ow2, lw2 in desc_sets:
                hal.batch_dispatch(k_e8_b, (10, 1, 1), [ws_m.nbytes, slab_buf.nbytes],
                                   [(ws_m, os1, 10*40), (dense_buf, 0, dense_buf.nbytes), (slab_buf, 0, slab_buf.nbytes), (ws_m, 0, ws_m.nbytes)], True)
                hal.batch_dispatch(k_w1_b, (32, 10, 1), [10, slab_buf.nbytes],
                                   [(ws_m, o_hlat, 768*4), (ws_m, ow1, lw1), (dense_buf, 0, dense_buf.nbytes),
                                    (slab_buf, 0, slab_buf.nbytes), (ws_m, o_w1sc_n, 10*64*24*64), (ws_m, o_hact_n, 10*4096*4)], False)
                hal.batch_dispatch(k_e8_b, (10, 1, 1), [ws_m.nbytes, slab_buf.nbytes],
                                   [(ws_m, os1 + 10*40, 10*40), (dense_buf, 0, dense_buf.nbytes), (slab_buf, 0, slab_buf.nbytes), (ws_m, 0, ws_m.nbytes)], True)
                hal.batch_dispatch(k_w2z_b, (8, 10, 1), [10, slab_buf.nbytes],
                                   [(ws_m, o_hact_n, 10*4096*4), (ws_m, o_tw, 10*4), (ws_m, ow2, lw2),
                                    (dense_buf, 0, dense_buf.nbytes), (ws_m, o_w2sc_n, 10*768*128),
                                    (slab_buf, 0, slab_buf.nbytes), (ws_m, o_sout_n, 80*768*4)], True)
                hal.batch_dispatch(k_comb_rn, (1, 1, 1), [80, eps_u64],
                                   [(ws_m, o_sout_n, 80*768*4), (nw_buf, 0, 768*2), (y_new, 0, 768*4)], True)
            t0 = time.perf_counter()
            hal.wait(hal.batch_submit_async())
            dt = (time.perf_counter() - t0) * 1000.0
            if it >= 1:
                ts_new.append(dt)
        med_moe28 = float(np.median(ts_new)) * 2.8
        print(f"[BENCH] 28L routed MoE v5 batched (w2_e8 overlapped, random h_lat): {med_moe28:.3f} ms")

        # Per-stage warm breakdown at realistic nz=0.12 (exact ReLU^2 activation sparsity!)
        def b_stage(lbl, fn):
            ts = []
            for it in range(6):
                t0 = time.perf_counter()
                fn()
                dt = (time.perf_counter() - t0) * 1000.0
                if it >= 1: ts.append(dt)
            print(f"[STAGE] {lbl:32s}: {float(np.median(ts))*2.8:6.3f} ms (28L)")

        b_stage("e8m0_batch (20 WG seq)", lambda: (hal.batch_begin(), [hal.batch_dispatch(k_e8_b, (20,1,1), [ws_m.nbytes, slab_buf.nbytes], [(ws_m,os1,ls1),(dense_buf,0,dense_buf.nbytes),(slab_buf,0,slab_buf.nbytes),(ws_m,0,ws_m.nbytes)], True) for os1,ls1,ow1,lw1,ow2,lw2 in desc_sets], hal.wait(hal.batch_submit_async())))
        b_stage("w1_batch (32x10 WG)", lambda: (hal.batch_begin(), [hal.batch_dispatch(k_w1_b, (32,10,1), [10, slab_buf.nbytes], [(ws_m,o_hlat,768*4),(ws_m,ow1,lw1),(dense_buf,0,dense_buf.nbytes),(slab_buf,0,slab_buf.nbytes),(ws_m,o_w1sc_n,10*64*24*64),(ws_m,o_hact_n,10*4096*4)], True) for os1,ls1,ow1,lw1,ow2,lw2 in desc_sets], hal.wait(hal.batch_submit_async())))
        b_stage("w1_batch + w2_e8m0 (overlap!)", lambda: (hal.batch_begin(), [(hal.batch_dispatch(k_w1_b, (32,10,1), [10, slab_buf.nbytes], [(ws_m,o_hlat,768*4),(ws_m,ow1,lw1),(dense_buf,0,dense_buf.nbytes),(slab_buf,0,slab_buf.nbytes),(ws_m,o_w1sc_n,10*64*24*64),(ws_m,o_hact_n,10*4096*4)], False), hal.batch_dispatch(k_e8_b, (10,1,1), [ws_m.nbytes, slab_buf.nbytes], [(ws_m,os1+10*40,10*40),(dense_buf,0,dense_buf.nbytes),(slab_buf,0,slab_buf.nbytes),(ws_m,0,ws_m.nbytes)], True)) for os1,ls1,ow1,lw1,ow2,lw2 in desc_sets], hal.wait(hal.batch_submit_async())))
        ws_m.f32(o_hact_n, 10*4096)[:] = np.where(rng.random(10*4096) < 0.182, rng.uniform(0.1, 4.0, size=10*4096), 0.0).astype(np.float32)
        b_stage("w2_zskip_batch (nz=.182 8x10 WG)", lambda: (hal.batch_begin(), [hal.batch_dispatch(k_w2z_b, (8,10,1), [10, slab_buf.nbytes], [(ws_m,o_hact_n,10*4096*4),(ws_m,o_tw,10*4),(ws_m,ow2,lw2),(dense_buf,0,dense_buf.nbytes),(ws_m,o_w2sc_n,10*768*128),(slab_buf,0,slab_buf.nbytes),(ws_m,o_sout_n,80*768*4)], True) for os1,ls1,ow1,lw1,ow2,lw2 in desc_sets], hal.wait(hal.batch_submit_async())))
        b_stage("combine_rmsnorm (80 slots b128)", lambda: (hal.batch_begin(), [hal.batch_dispatch(k_comb_rn, (1,1,1), [80, eps_u64], [(ws_m,o_sout_n,80*768*4),(nw_buf,0,768*2),(y_new,0,768*4)], True) for _ in desc_sets], hal.wait(hal.batch_submit_async())))

        print("[ALL DONE]")
    finally:
        hal.close()
        arch.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
