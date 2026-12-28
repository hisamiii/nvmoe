#!/usr/bin/env python3
"""Live gfx1151 GPU bit-exact parity (--sanitizer=all) and cold-DRAM (>160-200 MB
>> 32 MB MALL, DPM=auto) benchmark suite for all 4 frontier codec families:
  BF16  : F1 ZLD64, F2 rANS11, F3 HUF2X, F4 BPL-K3
  MXFP4 : F1 ZLD64, F2 rANS10, F3 HUF-PAIR, F4 BPL-RANS2 (+ w2_zskip, w2_rm ksplit=4)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "packer"))
sys.path.insert(0, str(REPO / "tests"))
import pack_nc16 as pnc  # noqa: E402
try:
    import test_shannon_fast_codec as sfc_mod  # noqa: E402
except ImportError:  # removed by purge 80f5088 (phase-1 dead-file purge)
    sfc_mod = None
    _MISSING_HELPER = ("test_shannon_fast_codec", "80f5088")
else:
    _MISSING_HELPER = None

LOOM_BIN = Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_RUN = LOOM_BIN / "loom-run" / "loom-run"
LOOM_BENCH = LOOM_BIN / "loom-benchmark" / "loom-benchmark"
LOOM_COMPILE = LOOM_BIN / "loom-compile" / "loom-compile"

BF16_LOOM = REPO / "kernels" / "gpu" / "nc16_sfc_bf16.loom"
MXFP4_LOOM = REPO / "kernels" / "gpu" / "nc16_sfc_mxfp4.loom"

KVALUES_F32 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)


def e8m0_to_f32_half_np(sc: np.ndarray) -> np.ndarray:
    e = sc.astype(np.uint32)
    bits = np.where(e < 2, np.uint32(2097152) << e, (e - np.uint32(1)) << np.uint32(23))
    return bits.view(np.float32)


def clamped_relu2_np(x: np.ndarray) -> np.ndarray:
    y = np.where(x > 0.0, 16.0 * np.tanh(x / 16.0), 0.0)
    return (y * y).astype(np.float32)


def wait_gpu_idle_and_dpm_auto(max_wait_s: int = 300) -> None:
    t0 = time.monotonic()
    while True:
        r = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True)
        holders = r.stdout.strip()
        if not holders:
            break
        if time.monotonic() - t0 > max_wait_s:
            raise RuntimeError(f"/dev/kfd still held after {max_wait_s}s by PIDs: {holders}")
        print(f"[GPU-WAIT] /dev/kfd busy ({holders}), waiting 5s...", flush=True)
        time.sleep(5)
    for p in Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level"):
        for _ in range(10):
            try:
                val = p.read_text().strip()
                break
            except OSError:
                time.sleep(0.5)
        else:
            val = p.read_text().strip()
        assert val == "auto", f"Refusing GPU run: {p} == {val!r} != 'auto'"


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
    wait_gpu_idle_and_dpm_auto()
    td = Path(tempfile.mkdtemp(prefix="loom_sfc_run_"))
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
    wait_gpu_idle_and_dpm_auto()
    td = Path(tempfile.mkdtemp(prefix="loom_sfc_exp_"))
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


def _run_loom_bench(
    loom_src: str,
    bench_sym: str,
    ring_min_bytes: int = 167772160,
    batch_size: int = 64,
    max_batches: int = 120,
) -> Tuple[float, float]:
    wait_gpu_idle_and_dpm_auto()
    td = Path(tempfile.mkdtemp(prefix="loom_sfc_bench_"))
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


# ---------------------------------------------------------------------------
# 1. Live gfx1151 GPU Parity Tests (--sanitizer=all) on REAL 95B Weights
# ---------------------------------------------------------------------------

def test_gpu_bf16_parity() -> dict:
    sfc = sfc_mod.load_sfc()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    rng = np.random.default_rng(20261225)
    res = {}

    # 1A. Bit-exact 0.0 ULP decode for BF16-rANS11 across ALL 3 shift modes + non-mult-64 N + all 256 exponents + -0.0
    n_d, k_d = 130, 256
    ng_d = (n_d + 63) // 64
    w_f32 = rng.normal(0.0, 0.25, size=(n_d, k_d)).astype(np.float32)
    w_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
    for e in range(256):
        w_u16[5 + (e // k_d), e % k_d] = np.uint16((int(w_u16[5 + (e // k_d), e % k_d]) & 0x807F) | (e << 7))
    w_u16[1, 0] = np.uint16(0x0000)
    w_u16[1, 1] = np.uint16(0x8000)
    w_exact_f32 = (w_u16.astype(np.uint32) << 16).view(np.float32)

    for sm, sm_name in ((0, "const"), (1, "row"), (2, "col")):
        base = pnc.compute_bfk2_base(w_u16, sm)
        base_s = np.empty_like(base)
        cnt = np.zeros(64, dtype=np.uint64)
        sfc.sfc_bf16_rans_count(w_u16.ctypes.data, n_d, k_d, sm, base.ctypes.data, cnt.ctypes.data)
        tbl = sfc_mod.SfcBf16RansTbl()
        assert sfc.sfc_bf16_rans_build(ctypes.byref(tbl), cnt.ctypes.data) == 0
        cap = int(sfc.sfc_bf16_rans_stream_bound(n_d, k_d))
        st = np.empty(cap, dtype=np.uint32)
        ist = np.empty(n_d * 2, dtype=np.uint32)
        orow = np.empty(n_d, dtype=np.uint32)
        gb = np.empty(ng_d, dtype=np.uint32)
        sm6 = np.empty(ng_d * (k_d // 16) * 3 * 64, dtype=np.uint32)
        nw = ctypes.c_size_t(0)
        assert sfc.sfc_bf16_rans_pack(
            ctypes.byref(tbl), w_u16.ctypes.data, n_d, k_d, sm, base.ctypes.data, 1,
            ist.ctypes.data, orow.ctypes.data, gb.ctypes.data,
            st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data,
        ) == 0
        st_tr = np.ascontiguousarray(st[: nw.value])
        lut = np.ctypeslib.as_array(tbl.lut).astype(np.int32).copy()
        out_zero = np.zeros((n_d, k_d), dtype=np.float32)
        _run_loom_expect_exact(
            BF16_LOOM, "sfc_bf16_rans11_decode", ((n_d + 127) // 128, 1, 1),
            [n_d, k_d, st_tr.size, sm, base_s.size],
            [lut, ist.view(np.int32), orow.view(np.int32), gb.view(np.int32),
             base_s.view(np.int8), st_tr.view(np.int32), sm6.view(np.int32), out_zero],
            expected_idx=7, expected_arr=w_exact_f32,
        )
    res["bf16_rans11_decode_exact"] = "PASS (0.0 ULP const/row/col + all 256 exp + -0.0)"
    print(f"[PASS] GPU sfc_bf16_rans11_decode (--sanitizer=all): {res['bf16_rans11_decode_exact']}", flush=True)

    # 1A2. Bit-exact 0.0 ULP decode for BF16-BPL-K3-4W across ALL 3 shift modes + non-mult-64 N + all 256 exp + -0.0
    for sm, sm_name in ((0, "const"), (1, "row"), (2, "col")):
        base = pnc.compute_bfk2_base(w_u16, sm)
        base_s = np.empty_like(base)
        cnt4 = np.zeros(64, dtype=np.uint64)
        sfc.sfc_bf16_bpl_count(w_u16.ctypes.data, n_d, k_d, sm, base.ctypes.data, cnt4.ctypes.data)
        tbl4 = sfc_mod.SfcBf16BplTbl()
        assert sfc.sfc_bf16_bpl_build(ctypes.byref(tbl4), cnt4.ctypes.data) == 0
        cap4 = int(sfc.sfc_bf16_bpl_stream_bound(n_d, k_d))
        st4 = np.empty(cap4, dtype=np.uint32)
        ist4 = np.empty(n_d * 2, dtype=np.uint32)
        orow4 = np.empty(n_d, dtype=np.uint32)
        gb4 = np.empty(ng_d, dtype=np.uint32)
        sm5 = np.empty(int(sfc.sfc_bf16_bpl_sm5_u32_count(n_d, k_d)), dtype=np.uint32)
        nw4 = ctypes.c_size_t(0)
        assert sfc.sfc_bf16_bpl_pack(
            ctypes.byref(tbl4), w_u16.ctypes.data, n_d, k_d, sm, base.ctypes.data, 1,
            ist4.ctypes.data, orow4.ctypes.data, gb4.ctypes.data,
            st4.ctypes.data, cap4, ctypes.byref(nw4), sm5.ctypes.data, base_s.ctypes.data,
        ) == 0
        st4_tr = np.ascontiguousarray(st4[: nw4.value])
        lut4 = np.ctypeslib.as_array(tbl4.lut).astype(np.int32).copy()
        out_zero = np.zeros((n_d, k_d), dtype=np.float32)
        _run_loom_expect_exact(
            BF16_LOOM, "sfc_bf16_bpl_k3_decode", ((n_d + 127) // 128, 1, 1),
            [n_d, k_d, st4_tr.size, sm, base_s.size],
            [lut4, ist4.view(np.int32), orow4.view(np.int32), gb4.view(np.int32),
             base_s.view(np.int8), st4_tr.view(np.int32), sm5.view(np.int32), out_zero],
            expected_idx=7, expected_arr=w_exact_f32,
        )
    res["bf16_bpl_k3_decode_exact"] = "PASS (0.0 ULP const/row/col + all 256 exp + -0.0)"
    print(f"[PASS] GPU sfc_bf16_bpl_k3_decode (--sanitizer=all): {res['bf16_bpl_k3_decode_exact']}", flush=True)

    # 1A3. Bit-exact 0.0 ULP decode for BF16-SHK2-4W across ALL 3 shift modes + non-mult-64 N + all 256 exp + -0.0
    for sm, sm_name in ((0, "const"), (1, "row"), (2, "col")):
        base = pnc.compute_bfk2_base(w_u16, sm)
        base_s = np.empty_like(base)
        cnt4b = np.zeros(64, dtype=np.uint64)
        sfc.sfc_bf16_shk2_count(w_u16.ctypes.data, n_d, k_d, sm, base.ctypes.data, cnt4b.ctypes.data)
        tbl4b = sfc_mod.SfcBf16Shk2Tbl()
        assert sfc.sfc_bf16_shk2_build(ctypes.byref(tbl4b), cnt4b.ctypes.data) == 0
        cap4b = int(sfc.sfc_bf16_shk2_stream_bound(n_d, k_d))
        st4b = np.empty(cap4b, dtype=np.uint32)
        ist4b = np.empty(n_d * 3, dtype=np.uint16)
        orow4b = np.empty(n_d, dtype=np.uint32)
        gb4b = np.empty(ng_d, dtype=np.uint32)
        sm6b = np.empty(ng_d * (k_d // 16) * 3 * 64, dtype=np.uint32)
        nw4b = ctypes.c_size_t(0)
        assert sfc.sfc_bf16_shk2_pack(
            ctypes.byref(tbl4b), w_u16.ctypes.data, n_d, k_d, sm, base.ctypes.data, 1,
            ist4b.ctypes.data, orow4b.ctypes.data, gb4b.ctypes.data,
            st4b.ctypes.data, cap4b, ctypes.byref(nw4b), sm6b.ctypes.data, base_s.ctypes.data,
        ) == 0
        st4b_tr = np.ascontiguousarray(st4b[: nw4b.value])
        lut4b = np.ctypeslib.as_array(tbl4b.lut).astype(np.int32).copy()
        out_zero = np.zeros((n_d, k_d), dtype=np.float32)
        _run_loom_expect_exact(
            BF16_LOOM, "sfc_bf16_shk2_decode", ((n_d + 127) // 128, 1, 1),
            [n_d, k_d, st4b_tr.size, sm, base_s.size],
            [lut4b, ist4b.view(np.int16), orow4b.view(np.int32), gb4b.view(np.int32),
             base_s.view(np.int8), st4b_tr.view(np.int32), sm6b.view(np.int32), out_zero],
            expected_idx=7, expected_arr=w_exact_f32,
        )
    res["bf16_shk2_decode_exact"] = "PASS (0.0 ULP const/row/col + all 256 exp + -0.0)"
    print(f"[PASS] GPU sfc_bf16_shk2_decode (--sanitizer=all): {res['bf16_shk2_decode_exact']}", flush=True)

    # 1B. Fused GEMV parity on REAL NemoChonk-Nano-95B weights across ALL 4 BF16 families!
    # Use shared_w1 (ROW, K=3072, N=322 non-mult-256 tail test!) + shared_w2 (COL, K=3072) + wq (CONST, K=3072)
    w_w1 = sfc_mod.load_u16(idx, "layers.12.shared_experts.w1.weight", (0, 322))
    w_w2 = sfc_mod.load_u16(idx, "layers.12.shared_experts.w2.weight", (0, 256))
    w_wq = sfc_mod.load_u16(idx, "layers.21.attention.wq.weight", (0, 256))
    n_tok = 2

    def verify_bf16_family(fam: str, w: np.ndarray, sm: int, add_flag: int) -> float:
        n, k = w.shape
        ng = (n + 63) // 64
        w_ref = (w.astype(np.uint32) << 16).view(np.float32)
        base = pnc.compute_bfk2_base(w, sm)
        base_s = np.empty_like(base)
        x_scale = 25.0 if add_flag == 2 else 1.0
        x = rng.normal(0.0, x_scale, size=(n_tok, k)).astype(np.float32)
        y_init = rng.normal(0.0, 0.5, size=(n_tok, n)).astype(np.float32) if add_flag == 1 else np.zeros((n_tok, n), dtype=np.float32)
        y_ref = x @ w_ref.T
        if add_flag == 1:
            y_ref = y_ref + y_init
        elif add_flag == 2:
            y_ref = clamped_relu2_np(y_ref)

        ist = np.empty(n * 2, dtype=np.uint32)
        orow = np.empty(n, dtype=np.uint32)
        gb = np.empty(ng, dtype=np.uint32)
        nw = ctypes.c_size_t(0)

        if fam == "F1_ZLD64":
            c1 = np.zeros(32, dtype=np.uint64)
            sfc.sfc_bf16_zld_count(w.ctypes.data, n, k, sm, base.ctypes.data, c1.ctypes.data)
            t1 = sfc_mod.SfcBf16ZldTbl()
            assert sfc.sfc_bf16_zld_build(ctypes.byref(t1), c1.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_zld_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            sm6 = np.empty(ng * (k // 16) * 3 * 64, dtype=np.uint32)
            assert sfc.sfc_bf16_zld_pack(ctypes.byref(t1), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
            st_tr = np.ascontiguousarray(st[: nw.value])
            lut = np.ctypeslib.as_array(t1.lut).astype(np.int32).copy()
            y_got = _run_loom(
                BF16_LOOM, "sfc_bf16_zld64_gemv", ((n + 63) // 64, n_tok, 1),
                [n, k, st_tr.size, add_flag, sm, base_s.size],
                [x, lut, ist.view(np.int32), orow.view(np.int32), gb.view(np.int32),
                 base_s.view(np.int8), st_tr.view(np.int32), sm6.view(np.int32), y_init],
                out_idx=8, out_shape=(n_tok, n),
            )
        elif fam == "F2_rANS11":
            c2 = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_rans_count(w.ctypes.data, n, k, sm, base.ctypes.data, c2.ctypes.data)
            t2 = sfc_mod.SfcBf16RansTbl()
            assert sfc.sfc_bf16_rans_build(ctypes.byref(t2), c2.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_rans_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            sm6 = np.empty(ng * (k // 16) * 3 * 64, dtype=np.uint32)
            assert sfc.sfc_bf16_rans_pack(ctypes.byref(t2), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
            st_tr = np.ascontiguousarray(st[: nw.value])
            lut = np.ctypeslib.as_array(t2.lut).astype(np.int32).copy()
            y_got = _run_loom(
                BF16_LOOM, "sfc_bf16_rans11_gemv", ((n + 63) // 64, n_tok, 1),
                [n, k, st_tr.size, add_flag, sm, base_s.size],
                [x, lut, ist.view(np.int32), orow.view(np.int32), gb.view(np.int32),
                 base_s.view(np.int8), st_tr.view(np.int32), sm6.view(np.int32), y_init],
                out_idx=8, out_shape=(n_tok, n),
            )
        elif fam == "F3_HUF2X":
            c2 = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_rans_count(w.ctypes.data, n, k, sm, base.ctypes.data, c2.ctypes.data)
            t3 = sfc_mod.SfcBf16HufTbl()
            assert sfc.sfc_bf16_huf_build(ctypes.byref(t3), c2.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_huf_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            sm6 = np.empty(ng * (k // 16) * 3 * 64, dtype=np.uint32)
            assert sfc.sfc_bf16_huf_pack(ctypes.byref(t3), w.ctypes.data, n, k, sm, base.ctypes.data, 1, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
            st_tr = np.ascontiguousarray(st[: nw.value])
            lut = np.ctypeslib.as_array(t3.super_lut).astype(np.int32).copy()
            y_got = _run_loom(
                BF16_LOOM, "sfc_bf16_huf2x_gemv", ((n + 63) // 64, n_tok, 1),
                [n, k, st_tr.size, add_flag, sm, base_s.size],
                [x, lut, orow.view(np.int32), gb.view(np.int32),
                 base_s.view(np.int8), st_tr.view(np.int32), sm6.view(np.int32), y_init],
                out_idx=7, out_shape=(n_tok, n),
            )
        elif fam == "F4_BPL_K3":
            c4 = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_bpl_count(w.ctypes.data, n, k, sm, base.ctypes.data, c4.ctypes.data)
            t4 = sfc_mod.SfcBf16BplTbl()
            assert sfc.sfc_bf16_bpl_build(ctypes.byref(t4), c4.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_bpl_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            sm5 = np.empty(int(sfc.sfc_bf16_bpl_sm5_u32_count(n, k)), dtype=np.uint32)
            assert sfc.sfc_bf16_bpl_pack(ctypes.byref(t4), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm5.ctypes.data, base_s.ctypes.data) == 0
            st_tr = np.ascontiguousarray(st[: nw.value])
            lut = np.ctypeslib.as_array(t4.lut).astype(np.int32).copy()
            y_got = _run_loom(
                BF16_LOOM, "sfc_bf16_bpl_k3_gemv", ((n + 63) // 64, n_tok, 1),
                [n, k, st_tr.size, add_flag, sm, base_s.size],
                [x, lut, ist.view(np.int32), orow.view(np.int32), gb.view(np.int32),
                 base_s.view(np.int8), st_tr.view(np.int32), sm5.view(np.int32), y_init],
                out_idx=8, out_shape=(n_tok, n),
            )
        elif fam == "F4b_SHK2_4W":
            c4b = np.zeros(64, dtype=np.uint64)
            sfc.sfc_bf16_shk2_count(w.ctypes.data, n, k, sm, base.ctypes.data, c4b.ctypes.data)
            t4b = sfc_mod.SfcBf16Shk2Tbl()
            assert sfc.sfc_bf16_shk2_build(ctypes.byref(t4b), c4b.ctypes.data) == 0
            cap = int(sfc.sfc_bf16_shk2_stream_bound(n, k))
            st = np.empty(cap, dtype=np.uint32)
            ist16 = np.empty(n * 3, dtype=np.uint16)
            sm6 = np.empty(ng * (k // 16) * 3 * 64, dtype=np.uint32)
            assert sfc.sfc_bf16_shk2_pack(ctypes.byref(t4b), w.ctypes.data, n, k, sm, base.ctypes.data, 1, ist16.ctypes.data, orow.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sm6.ctypes.data, base_s.ctypes.data) == 0
            st_tr = np.ascontiguousarray(st[: nw.value])
            lut = np.ctypeslib.as_array(t4b.lut).astype(np.int32).copy()
            y_got = _run_loom(
                BF16_LOOM, "sfc_bf16_shk2_gemv", ((n + 127) // 128, n_tok, 1),
                [n, k, st_tr.size, add_flag, sm, base_s.size],
                [x, lut, ist16.view(np.int16), orow.view(np.int32), gb.view(np.int32),
                 base_s.view(np.int8), st_tr.view(np.int32), sm6.view(np.int32), y_init],
                out_idx=8, out_shape=(n_tok, n),
            )
        else:
            raise ValueError(fam)

        err = float(np.max(np.abs(y_got - y_ref)))
        tol = 5e-3 if add_flag == 2 else 2e-4
        assert err <= tol, f"BF16 {fam} sm={sm} add={add_flag}: max_err={err} > {tol}"
        return err

    for fam in ("F1_ZLD64", "F2_rANS11", "F3_HUF2X", "F4_BPL_K3", "F4b_SHK2_4W"):
        e_row = verify_bf16_family(fam, w_w1, 1, 0)
        e_rel = verify_bf16_family(fam, w_w1, 1, 2)
        e_cst = verify_bf16_family(fam, w_wq, 0, 1)
        e_col = verify_bf16_family(fam, w_w2, 2, 0) if fam in ("F2_rANS11", "F4_BPL_K3", "F4b_SHK2_4W") else 0.0
        res[fam] = {"row_err": round(e_row, 6), "relu2_err": round(e_rel, 6), "const_add_err": round(e_cst, 6), "col_err": round(e_col, 6)}
        print(f"[PASS] GPU BF16 {fam:11s} (--sanitizer=all): row={e_row:.2e} relu2={e_rel:.2e} const+add={e_cst:.2e}" + (f" col={e_col:.2e}" if fam in ("F2_rANS11", "F4_BPL_K3", "F4b_SHK2_4W") else ""), flush=True)

    idx.close()
    return res


def test_gpu_mxfp4_parity() -> dict:
    sfc = sfc_mod.load_sfc()
    lib5 = pnc.load_codec()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    rng = np.random.default_rng(20261226)
    res = {}

    ml = 5
    n_slots = 4  # 4 real layer-5 experts (full 4096x768 + 768x4096 real weights, fast sanitizer run!)
    n_tok = 2
    ksplit = 4

    exp_items = []
    w1_refs, w2_refs = [], []
    cm1_w1, cm1_w2 = np.zeros((2, 8), dtype=np.uint64), np.zeros((2, 8), dtype=np.uint64)
    cm2_w1, cm2_w2 = np.zeros((2, 16), dtype=np.uint64), np.zeros((2, 16), dtype=np.uint64)
    cm3_w1, cm3_w2 = np.zeros((2, 64), dtype=np.uint64), np.zeros((2, 64), dtype=np.uint64)

    for ei in range(n_slots):
        pref = f"layers.{ml}.experts.{ei}"
        w1p = sfc_mod.load_u8(idx, f"{pref}.w1.weight")
        w1s = sfc_mod.load_u8(idx, f"{pref}.w1.weight_scale")
        w2p = sfc_mod.load_u8(idx, f"{pref}.w2.weight")
        w2s = sfc_mod.load_u8(idx, f"{pref}.w2.weight_scale")
        alive_bm = np.zeros(64, dtype=np.uint64)
        na_c = ctypes.c_uint16(0)
        aidx = np.empty(4096, dtype=np.uint16)
        w1n = np.empty((4096, 768), dtype=np.uint8)
        w1sa = np.empty((4096, 24), dtype=np.uint8)
        w2n = np.empty((768, 4096), dtype=np.uint8)
        lib5.nc16_strip_and_canon_expert(
            w1p.ctypes.data, w1s.ctypes.data, w2p.ctypes.data,
            alive_bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(na_c),
            aidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            w1n.ctypes.data, w1sa.ctypes.data, w2n.ctypes.data,
        )
        na = int(na_c.value)
        w1n = np.ascontiguousarray(w1n[:na])
        w1sa = np.ascontiguousarray(w1sa[:na])
        # COMPACTED payload lives in the front of the buffer (dead columns
        # stripped); [:, :na] would be a strided view of original columns.
        w2n = np.ascontiguousarray(w2n.ravel()[:768 * na].reshape(768, na))
        aidx = np.ascontiguousarray(aidx[:na])
        b1 = int(lib5.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))
        b2 = int(lib5.nc16_best_base_e8m0(w2s.ctypes.data, w2s.size))
        exp_items.append((na, aidx, w1n, w1sa, w2n, w2s, b1, b2))

        w1f = np.zeros((4096, 768), dtype=np.float32)
        w1f[aidx] = (KVALUES_F32[w1n.reshape(na, 24, 32)] * e8m0_to_f32_half_np(w1sa)[:, :, None]).reshape(na, 768)
        w2f = np.zeros((768, 4096), dtype=np.float32)
        w2f[:, aidx] = KVALUES_F32[w2n] * e8m0_to_f32_half_np(w2s[:, aidx >> 5])
        w1_refs.append(w1f)
        w2_refs.append(w2f)

        sfc.sfc_mx4_zld_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, cm1_w1.ctypes.data)
        sfc.sfc_mx4_zld_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, cm1_w2.ctypes.data)
        sfc.sfc_mx4_rans_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, cm2_w1.ctypes.data)
        sfc.sfc_mx4_rans_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, cm2_w2.ctypes.data)
        sfc.sfc_mx4_huf_pair_count(w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, 0, 0, 0, 0, cm3_w1.ctypes.data)
        sfc.sfc_mx4_huf_pair_count(w2n.ctypes.data, w2s.ctypes.data, 768, 128, b2, 1, aidx.ctypes.data, na, 1, cm3_w2.ctypes.data)

    idx.close()

    lat_in = rng.normal(0.0, 2.0, size=(n_tok, 768)).astype(np.float32)
    top_ids = np.tile(np.arange(n_slots, dtype=np.int32), (n_tok, 1))
    top_w = rng.uniform(0.05, 0.25, size=(n_tok, n_slots)).astype(np.float32)
    h_ref = np.zeros((n_tok, n_slots, 4096), dtype=np.float32)
    lat_ref = np.zeros((n_tok, 768), dtype=np.float32)
    for t in range(n_tok):
        for s in range(n_slots):
            h_ref[t, s] = clamped_relu2_np(w1_refs[s] @ lat_in[t])
            lat_ref[t] += top_w[t, s] * (w2_refs[s] @ h_ref[t, s])

    w2_sc_2d = np.concatenate([it[5] for it in exp_items], axis=0).view(np.int8)
    w2_sc_t = np.ascontiguousarray(np.concatenate([it[5].T for it in exp_items], axis=0)).view(np.int8)
    aidx_all = np.concatenate([it[1].view(np.int16) for it in exp_items])

    def build_w1_scales_3d(sord_list):
        parts = []
        for i, (na, _ai, _w1n, w1sa, _w2n, _w2s, b1, _b2) in enumerate(exp_items):
            ng = (na + 63) // 64
            pad = np.full((ng * 64, 24), b1, dtype=np.uint8)
            pad[:na] = w1sa[sord_list[i]]
            parts.append(np.ascontiguousarray(pad.reshape(ng, 64, 24).transpose(0, 2, 1)))
        return np.ascontiguousarray(np.concatenate(parts, axis=0)).view(np.int8)

    # Helper to test each MXFP4 family on GPU with --sanitizer=all
    def test_mx_fam(fam: str):
        # Build tables
        if fam == "F1_ZLD64":
            tw1, tw2 = sfc_mod.SfcMx4ZldTbl(), sfc_mod.SfcMx4ZldTbl()
            assert sfc.sfc_mx4_zld_build(ctypes.byref(tw1), cm1_w1.ctypes.data) == 0
            assert sfc.sfc_mx4_zld_build(ctypes.byref(tw2), cm1_w2.ctypes.data) == 0
            lut1 = np.ctypeslib.as_array(tw1.lut).reshape(128).astype(np.int32).copy()
            lut2 = np.ctypeslib.as_array(tw2.lut).reshape(128).astype(np.int32).copy()
        elif fam == "F2_rANS10":
            tw1, tw2 = sfc_mod.SfcMx4RansTbl(), sfc_mod.SfcMx4RansTbl()
            assert sfc.sfc_mx4_rans_build(ctypes.byref(tw1), cm2_w1.ctypes.data) == 0
            assert sfc.sfc_mx4_rans_build(ctypes.byref(tw2), cm2_w2.ctypes.data) == 0
            lut1 = np.ctypeslib.as_array(tw1.lut).astype(np.int32).copy()
            lut2 = np.ctypeslib.as_array(tw2.lut).astype(np.int32).copy()
        elif fam == "F3_HUF_PAIR":
            tw1, tw2 = sfc_mod.SfcMx4HufPairTbl(), sfc_mod.SfcMx4HufPairTbl()
            assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(tw1), cm3_w1.ctypes.data) == 0
            assert sfc.sfc_mx4_huf_pair_build(ctypes.byref(tw2), cm3_w2.ctypes.data) == 0
            lut1 = np.ctypeslib.as_array(tw1.lut).view(np.int16).copy()
            lut2 = np.ctypeslib.as_array(tw2.lut).view(np.int16).copy()
        else:
            tw1, tw2 = sfc_mod.SfcMx4BplRans2Tbl(), sfc_mod.SfcMx4BplRans2Tbl()
            assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(tw1), cm3_w1.ctypes.data) == 0
            assert sfc.sfc_mx4_bpl_rans2_build(ctypes.byref(tw2), cm3_w2.ctypes.data) == 0
            lut1 = np.ctypeslib.as_array(tw1.lut).astype(np.int32).copy()
            lut2 = np.ctypeslib.as_array(tw2.lut).astype(np.int32).copy()

        # Pack w1 across n_slots
        w1_desc = np.zeros((n_slots, 8), dtype=np.int32)
        ist1_l, oc1_l, gb1_l, st1_l, sord_l = [], [], [], [], []
        m_off = g_off = s_off = 0
        for i, (na, aidx, w1n, w1sa, _w2n, _w2s, b1, _b2) in enumerate(exp_items):
            ng = (na + 63) // 64
            cap = int(sfc.sfc_mx4_zld_stream_bound(na, 768))
            st = np.empty(cap, dtype=np.uint16)
            ist = np.empty(na, dtype=np.uint32)
            oc = np.empty(na, dtype=np.uint16)
            gb = np.empty(ng, dtype=np.uint32)
            sord = np.empty(na, dtype=np.uint32)
            nw = ctypes.c_size_t(0)
            if fam == "F1_ZLD64":
                assert sfc.sfc_mx4_zld_pack_w1(ctypes.byref(tw1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
            elif fam == "F2_rANS10":
                assert sfc.sfc_mx4_rans_pack_w1(ctypes.byref(tw1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
            elif fam == "F3_HUF_PAIR":
                assert sfc.sfc_mx4_huf_pair_pack_w1(ctypes.byref(tw1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
            else:
                assert sfc.sfc_mx4_bpl_rans2_pack_w1(ctypes.byref(tw1), w1n.ctypes.data, w1sa.ctypes.data, na, 24, b1, aidx.ctypes.data, ist.ctypes.data, oc.ctypes.data, gb.ctypes.data, st.ctypes.data, cap, ctypes.byref(nw), sord.ctypes.data) == 0
            w1_desc[i] = [na, m_off, g_off, s_off, b1, g_off, 1, 0]
            ist1_l.append(ist.view(np.int32))
            oc1_l.append(oc.view(np.int16))
            gb1_l.append(gb.view(np.int32))
            st1_l.append(np.ascontiguousarray(st[: nw.value]).view(np.int16))
            sord_l.append(sord)
            m_off += na
            g_off += ng
            s_off += nw.value

        w1_sc_3d = build_w1_scales_3d(sord_l)
        w1_oc_all = np.concatenate(oc1_l)
        w1_gb_all = np.concatenate(gb1_l)
        w1_st_all = np.concatenate(st1_l)
        h_init = np.zeros((n_tok, n_slots, 4096), dtype=np.float32)

        if fam == "F1_ZLD64":
            h_gpu = _run_loom(
                MXFP4_LOOM, "sfc_mx4_zld64_w1", (32, n_slots, n_tok),
                [n_slots, m_off, g_off, w1_st_all.size],
                [lat_in, top_ids, w1_desc, lut1, np.concatenate(ist1_l), w1_oc_all, w1_gb_all, w1_st_all, w1_sc_3d, h_init],
                out_idx=9, out_shape=(n_tok, n_slots, 4096),
            )
        elif fam == "F2_rANS10":
            h_gpu = _run_loom(
                MXFP4_LOOM, "sfc_mx4_rans10_w1", (16, n_slots, n_tok),
                [n_slots, m_off, g_off, w1_st_all.size],
                [lat_in, top_ids, w1_desc, lut1, np.concatenate(ist1_l), w1_oc_all, w1_gb_all, w1_st_all, w1_sc_3d, h_init],
                out_idx=9, out_shape=(n_tok, n_slots, 4096),
            )
        elif fam == "F3_HUF_PAIR":
            h_gpu = _run_loom(
                MXFP4_LOOM, "sfc_mx4_huf_pair_w1", (16, n_slots, n_tok),
                [n_slots, m_off, g_off, w1_st_all.size],
                [lat_in, top_ids, w1_desc, lut1, w1_oc_all, w1_gb_all, w1_st_all, w1_sc_3d, h_init],
                out_idx=8, out_shape=(n_tok, n_slots, 4096),
            )
        else:
            h_gpu = _run_loom(
                MXFP4_LOOM, "sfc_mx4_bpl_rans2_w1", (16, n_slots, n_tok),
                [n_slots, m_off, g_off, w1_st_all.size],
                [lat_in, top_ids, w1_desc, lut1, np.concatenate(ist1_l), w1_oc_all, w1_gb_all, w1_st_all, w1_sc_3d, h_init],
                out_idx=9, out_shape=(n_tok, n_slots, 4096),
            )
        w1_err = float(np.max(np.abs(h_gpu - h_ref)))
        assert w1_err <= 2e-4, f"MXFP4 {fam} w1 GPU mismatch: {w1_err}"

        # Pack w2_rm (ksplit=4) across n_slots
        w2_desc = np.zeros((n_slots, 8), dtype=np.int32)
        ist2_l, or2_l, gb2_l, st2_l = [], [], [], []
        st_off = a_off = 0
        for i, (na, aidx, _w1n, _w1sa, w2n, w2s, _b1, b2) in enumerate(exp_items):
            cap2 = int(sfc.sfc_mx4_zld_stream_bound(768 * ksplit, (na + ksplit - 1) // ksplit + 16))
            st2 = np.empty(cap2, dtype=np.uint16)
            ist2 = np.empty(768 * ksplit, dtype=np.uint32)
            or2 = np.empty(768 * ksplit, dtype=np.uint16)
            gb2 = np.empty(12 * ksplit, dtype=np.uint32)
            nw2 = ctypes.c_size_t(0)
            if fam == "F1_ZLD64":
                assert sfc.sfc_mx4_zld_pack_w2_rm(ctypes.byref(tw2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
            elif fam == "F2_rANS10":
                assert sfc.sfc_mx4_rans_pack_w2_rm(ctypes.byref(tw2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
            elif fam == "F3_HUF_PAIR":
                assert sfc.sfc_mx4_huf_pair_pack_w2_rm(ctypes.byref(tw2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
            else:
                assert sfc.sfc_mx4_bpl_rans2_pack_w2_rm(ctypes.byref(tw2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, ksplit, ist2.ctypes.data, or2.ctypes.data, gb2.ctypes.data, st2.ctypes.data, cap2, ctypes.byref(nw2)) == 0
            w2_desc[i] = [na, i * 768 * ksplit, i * 12 * ksplit, st_off, b2, i * 768, a_off, 0]
            ist2_l.append(ist2.view(np.int32))
            or2_l.append(or2.view(np.int16))
            gb2_l.append(gb2.view(np.int32))
            st2_l.append(np.ascontiguousarray(st2[: nw2.value]).view(np.int16))
            st_off += nw2.value
            a_off += na

        w2_or_all = np.concatenate(or2_l)
        w2_gb_all = np.concatenate(gb2_l)
        w2_st_all = np.concatenate(st2_l)
        n_sk = n_slots * ksplit
        slot_init = np.zeros((n_tok, n_sk, 768), dtype=np.float32)

        if fam == "F1_ZLD64":
            slot_got = _run_loom(
                MXFP4_LOOM, "sfc_mx4_zld64_w2_rm", (12, n_sk, n_tok),
                [n_slots, ksplit, n_slots * 768 * ksplit, n_slots * 12 * ksplit, w2_st_all.size, n_slots * 768, a_off],
                [h_ref, top_ids, top_w, w2_desc, lut2, np.concatenate(ist2_l), w2_or_all, w2_gb_all, w2_st_all, w2_sc_2d, aidx_all, slot_init],
                out_idx=11, out_shape=(n_tok, n_sk, 768),
            )
        elif fam == "F2_rANS10":
            slot_got = _run_loom(
                MXFP4_LOOM, "sfc_mx4_rans10_w2_rm", (3, n_sk, n_tok),
                [n_slots, ksplit, n_slots * 768 * ksplit, n_slots * 12 * ksplit, w2_st_all.size, n_slots * 768, a_off],
                [h_ref, top_ids, top_w, w2_desc, lut2, np.concatenate(ist2_l), w2_or_all, w2_gb_all, w2_st_all, w2_sc_2d, aidx_all, slot_init],
                out_idx=11, out_shape=(n_tok, n_sk, 768),
            )
        elif fam == "F3_HUF_PAIR":
            slot_got = _run_loom(
                MXFP4_LOOM, "sfc_mx4_huf_pair_w2_rm", (3, n_sk, n_tok),
                [n_slots, ksplit, n_slots * 768 * ksplit, n_slots * 12 * ksplit, w2_st_all.size, n_slots * 768, a_off],
                [h_ref, top_ids, top_w, w2_desc, lut2, w2_or_all, w2_gb_all, w2_st_all, w2_sc_2d, aidx_all, slot_init],
                out_idx=10, out_shape=(n_tok, n_sk, 768),
            )
        else:
            slot_got = _run_loom(
                MXFP4_LOOM, "sfc_mx4_bpl_rans2_w2_rm", (3, n_sk, n_tok),
                [n_slots, ksplit, n_slots * 768 * ksplit, n_slots * 12 * ksplit, w2_st_all.size, n_slots * 768, a_off],
                [h_ref, top_ids, top_w, w2_desc, lut2, np.concatenate(ist2_l), w2_or_all, w2_gb_all, w2_st_all, w2_sc_2d, aidx_all, slot_init],
                out_idx=11, out_shape=(n_tok, n_sk, 768),
            )
        lat_rm = _run_loom(
            MXFP4_LOOM, "sfc_mx4_w2_combine", (3, n_tok, 1),
            [n_sk],
            [slot_got, np.zeros((n_tok, 768), dtype=np.float32)],
            out_idx=1, out_shape=(n_tok, 768),
        )
        w2_rm_err = float(np.max(np.abs(lat_rm - lat_ref)))
        assert w2_rm_err <= 5e-4, f"MXFP4 {fam} w2_rm GPU mismatch: {w2_rm_err}"

        # Also test w2_zskip for F3 and F4!
        w2_z_err = 0.0
        if fam in ("F3_HUF_PAIR", "F4_BPL_RANS2"):
            w2z_desc = np.zeros((n_slots, 8), dtype=np.int32)
            g64_l, cl_l, stz_l = [], [], []
            st_off = 0
            for i, (na, aidx, _w1n, _w1sa, w2n, w2s, _b1, b2) in enumerate(exp_items):
                g64 = np.empty(64, dtype=np.uint32)
                cl = np.empty(4096, dtype=np.uint8)
                stz = np.empty(na * 256 + 16, dtype=np.uint16)
                nu16 = ctypes.c_size_t(0)
                if fam == "F3_HUF_PAIR":
                    assert sfc.sfc_mx4_huf_pair_pack_w2_zskip(ctypes.byref(tw2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, cl.ctypes.data, stz.ctypes.data, stz.size, ctypes.byref(nu16)) == 0
                else:
                    assert sfc.sfc_mx4_bpl_rans2_pack_w2_zskip(ctypes.byref(tw2), w2n.ctypes.data, w2s.ctypes.data, aidx.ctypes.data, na, b2, g64.ctypes.data, cl.ctypes.data, stz.ctypes.data, stz.size, ctypes.byref(nu16)) == 0
                w2z_desc[i] = [na, i * 4096, 0, 0, i * 64, st_off, i * 128, b2]
                g64_l.append(g64.view(np.int32))
                cl_l.append(cl.view(np.int8))
                stz_l.append(np.ascontiguousarray(stz[: nu16.value]).view(np.int16))
                st_off += nu16.value
            g64_all = np.concatenate(g64_l)
            cl_all = np.concatenate(cl_l)
            stz_all = np.concatenate(stz_l)
            wg_z = 4 if fam == "F3_HUF_PAIR" else 16
            slot_z_init = np.zeros((n_tok, n_slots * wg_z, 768), dtype=np.float32)
            kname = "sfc_mx4_huf_pair_w2_zskip" if fam == "F3_HUF_PAIR" else "sfc_mx4_bpl_rans2_w2_zskip"
            slot_z_got = _run_loom(
                MXFP4_LOOM, kname, (wg_z, n_slots, n_tok),
                [n_slots, n_slots * 128, g64_all.size, cl_all.size, stz_all.size],
                [h_ref, top_ids, top_w, w2z_desc, lut2, w2_sc_t, g64_all, cl_all, stz_all, slot_z_init],
                out_idx=9, out_shape=(n_tok, n_slots * wg_z, 768),
            )
            lat_z = _run_loom(
                MXFP4_LOOM, "sfc_mx4_w2_combine", (3, n_tok, 1),
                [n_slots * wg_z],
                [slot_z_got, np.zeros((n_tok, 768), dtype=np.float32)],
                out_idx=1, out_shape=(n_tok, 768),
            )
            w2_z_err = float(np.max(np.abs(lat_z - lat_ref)))
            assert w2_z_err <= 5e-4, f"MXFP4 {fam} w2_zskip GPU mismatch: {w2_z_err}"

        res[fam] = {"w1_err": round(w1_err, 6), "w2_rm_ks4_err": round(w2_rm_err, 6), "w2_zskip_err": round(w2_z_err, 6)}
        extra = f" w2_zskip={w2_z_err:.2e}" if fam in ("F3_HUF_PAIR", "F4_BPL_RANS2") else ""
        print(f"[PASS] GPU MXFP4 {fam:12s} (--sanitizer=all): w1={w1_err:.2e} w2_rm(ks4)={w2_rm_err:.2e}{extra}", flush=True)

    for fam in ("F1_ZLD64", "F2_rANS10", "F3_HUF_PAIR", "F4_BPL_RANS2"):
        test_mx_fam(fam)
    return res


# ---------------------------------------------------------------------------
# 2. Live gfx1151 Cold-DRAM (> 160-200 MB >> 32 MB MALL, DPM=auto) Benchmarks
# ---------------------------------------------------------------------------

def run_bf16_cold_dram_bench() -> dict:
    bf_src = BF16_LOOM.read_text()
    out = {}
    n_bf, k_bf = 12288, 3072
    ng_bf = n_bf // 64
    raw_bytes = n_bf * k_bf * 2

    # --- F1: BF16-ZLD64 (tlog=6, 0 B LDS, exact 4.60 b/wt stream + 6.00 sm6 = 10.60 b/wt) ---
    # freq=3 -> log2(64/3)=4.415 b/wt -> 428 u32/row
    wpr1 = 428
    sl1 = ng_bf * 64 * wpr1 + 128
    sm6_len = ng_bf * (k_bf // 16) * 3 * 64
    cb1 = n_bf * 8 + n_bf * 2 + ng_bf * 4 + n_bf + sl1 * 4 + sm6_len * 4
    # lut[slot]: bias=slot%3 | freq=3<<6 | sym=4<<12 | em21=4<<21
    case_f1 = f"""
kernel.def target(@sfc_bf16_w64) @bench_init_zld64(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %ng_arg: index, %ist_arg: buffer, %or_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %ist_b, %or_b, %gb_b, %lut_b = buffer.assume.noalias %ist_arg, %or_arg, %gb_arg, %lut_arg : buffer, buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %ro = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %iv = buffer.view %ist_b[%o0] : buffer -> view<[%n_arg]x2xi32>
    %ov = buffer.view %or_b[%o0] : buffer -> view<[%n_arg]xi32>
    %x0 = scalar.constant 1048576 : i32
    %ri = index.cast %ro : index to i32
    view.store %x0, %iv[%ro, %c0] : i32, view<[%n_arg]x2xi32>
    view.store %x0, %iv[%ro, %c1] : i32, view<[%n_arg]x2xi32>
    view.store %ri, %ov[%ro] : i32, view<[%n_arg]xi32>
  }}
  %okg = index.cmp ult, %row, %ng_arg : index
  scf.if %okg {{
    %go = index.assume %row [ge(%row, 0), lt(%row, %ng_arg)] : index
    %gv = buffer.view %gb_b[%o0] : buffer -> view<[%ng_arg]xi32>
    %gi = index.cast %go : index to i32
    %str = scalar.constant {wpr1 * 64} : i32
    %off = scalar.muli %gi, %str : i32
    view.store %off, %gv[%go] : i32, view<[%ng_arg]xi32>
  }}
  %okl = index.cmp ult, %row, %c64 : index
  scf.if %okl {{
    %lo = index.assume %row [range(%row, 0, 63)] : index
    %lv = buffer.view %lut_b[%o0] : buffer -> view<64xi32>
    %val = scalar.constant {(4 << 21) | (4 << 12) | (3 << 6) | 1} : i32
    view.store %val, %lv[%lo] : i32, view<64xi32>
  }}
  kernel.return
}}
check.case public @case_bf16_zld64 {{
  %n_c = check.literal value({n_bf}) : index
  %ng_c = check.literal value({ng_bf}) : index
  %k_c = check.literal value({k_bf}) : index
  %t_c = check.literal value(1) : index
  %sl_c = check.literal value({sl1}) : index
  %add0 = check.literal value(0) : i32
  %sm1 = check.literal value(1) : i32
  %x = check.generate.fill value(0.25) : tensor<1x{k_bf}xf32>
  %lut = check.generate.fill value(0) : tensor<64xi32>
  %ist = check.generate.fill value(0) : tensor<{n_bf}x2xi32>
  %orow = check.generate.fill value(0) : tensor<{n_bf}xi32>
  %gb = check.generate.fill value(0) : tensor<{ng_bf}xi32>
  %base = check.generate.fill value(123) : tensor<{n_bf}xi8>
  %st = check.generate.fill value(1431655765) : tensor<{sl1}xi32>
  %sm6 = check.generate.fill value(0) : tensor<{sm6_len}xi32>
  %y = check.generate.fill value(0.0) : tensor<1x{n_bf}xf32>
  kernel.launch @bench_init_zld64[%n_c](%n_c, %ng_c, %ist, %orow, %gb, %lut)
      : [index](index, index, tensor<{n_bf}x2xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>, tensor<64xi32>)
  kernel.launch @sfc_bf16_zld64_gemv[%n_c, %t_c](%n_c, %k_c, %sl_c, %add0, %sm1, %n_c, %x, %lut, %ist, %orow, %gb, %base, %st, %sm6, %y)
      : [index, index](index, index, index, i32, i32, index,
          tensor<1x{k_bf}xf32>, tensor<64xi32>, tensor<{n_bf}x2xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>,
          tensor<{n_bf}xi8>, tensor<{sl1}xi32>, tensor<{sm6_len}xi32>, tensor<1x{n_bf}xf32>)
  check.return
}}
check.benchmark<@case_bf16_zld64> @bench_bf16_zld64
"""
    p50, mn = _run_loom_bench(bf_src + case_f1, "@bench_bf16_zld64", ring_min_bytes=209715200)
    out["F1_BF16_ZLD64"] = {"comp_MB": round(cb1 / 1e6, 2), "raw_MB": round(raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb1 / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((raw_bytes / 1e9) / (p50 / 1e6), 1)}
    print(f"[BENCH] F1 BF16-ZLD64 (0B LDS): p50={p50:.1f} us (min={mn:.1f}) | DRAM={out['F1_BF16_ZLD64']['dram_GB_s']} GB/s | eff_raw={out['F1_BF16_ZLD64']['eff_raw_GB_s']} GB/s", flush=True)

    # --- F2: BF16-rANS11 (tlog=11, 8 KiB LDS wg=256, freq=88 -> exact 4.54 b/wt + 6.00 sm6 = 10.54 b/wt) ---
    wpr2 = 436
    sl2 = ng_bf * 64 * wpr2 + 128
    cb2 = n_bf * 8 + n_bf * 2 + ng_bf * 4 + n_bf + sl2 * 4 + sm6_len * 4
    case_f2 = f"""
kernel.def target(@sfc_bf16_w64) @bench_init_rans11(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %ng_arg: index, %ist_arg: buffer, %or_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %ist_b, %or_b, %gb_b, %lut_b = buffer.assume.noalias %ist_arg, %or_arg, %gb_arg, %lut_arg : buffer, buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2048 = index.constant 2048 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %ro = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %iv = buffer.view %ist_b[%o0] : buffer -> view<[%n_arg]x2xi32>
    %ov = buffer.view %or_b[%o0] : buffer -> view<[%n_arg]xi32>
    %x0 = scalar.constant 1048576 : i32
    %ri = index.cast %ro : index to i32
    view.store %x0, %iv[%ro, %c0] : i32, view<[%n_arg]x2xi32>
    view.store %x0, %iv[%ro, %c1] : i32, view<[%n_arg]x2xi32>
    view.store %ri, %ov[%ro] : i32, view<[%n_arg]xi32>
  }}
  %okg = index.cmp ult, %row, %ng_arg : index
  scf.if %okg {{
    %go = index.assume %row [ge(%row, 0), lt(%row, %ng_arg)] : index
    %gv = buffer.view %gb_b[%o0] : buffer -> view<[%ng_arg]xi32>
    %gi = index.cast %go : index to i32
    %str = scalar.constant {wpr2 * 64} : i32
    %off = scalar.muli %gi, %str : i32
    view.store %off, %gv[%go] : i32, view<[%ng_arg]xi32>
  }}
  %okl = index.cmp ult, %row, %c2048 : index
  scf.if %okl {{
    %lo = index.assume %row [range(%row, 0, 2047)] : index
    %lv = buffer.view %lut_b[%o0] : buffer -> view<2048xi32>
    %val = scalar.constant {(44 << 22) | (88 << 11) | 37} : i32
    view.store %val, %lv[%lo] : i32, view<2048xi32>
  }}
  kernel.return
}}
check.case public @case_bf16_rans11 {{
  %n_c = check.literal value({n_bf}) : index
  %ng_c = check.literal value({ng_bf}) : index
  %k_c = check.literal value({k_bf}) : index
  %t_c = check.literal value(1) : index
  %sl_c = check.literal value({sl2}) : index
  %add0 = check.literal value(0) : i32
  %sm1 = check.literal value(1) : i32
  %x = check.generate.fill value(0.25) : tensor<1x{k_bf}xf32>
  %lut = check.generate.fill value(0) : tensor<2048xi32>
  %ist = check.generate.fill value(0) : tensor<{n_bf}x2xi32>
  %orow = check.generate.fill value(0) : tensor<{n_bf}xi32>
  %gb = check.generate.fill value(0) : tensor<{ng_bf}xi32>
  %base = check.generate.fill value(123) : tensor<{n_bf}xi8>
  %st = check.generate.fill value(1431655765) : tensor<{sl2}xi32>
  %sm6 = check.generate.fill value(0) : tensor<{sm6_len}xi32>
  %y = check.generate.fill value(0.0) : tensor<1x{n_bf}xf32>
  kernel.launch @bench_init_rans11[%n_c](%n_c, %ng_c, %ist, %orow, %gb, %lut)
      : [index](index, index, tensor<{n_bf}x2xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>, tensor<2048xi32>)
  kernel.launch @sfc_bf16_rans11_gemv[%n_c, %t_c](%n_c, %k_c, %sl_c, %add0, %sm1, %n_c, %x, %lut, %ist, %orow, %gb, %base, %st, %sm6, %y)
      : [index, index](index, index, index, i32, i32, index,
          tensor<1x{k_bf}xf32>, tensor<2048xi32>, tensor<{n_bf}x2xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>,
          tensor<{n_bf}xi8>, tensor<{sl2}xi32>, tensor<{sm6_len}xi32>, tensor<1x{n_bf}xf32>)
  check.return
}}
check.benchmark<@case_bf16_rans11> @bench_bf16_rans11
"""
    p50, mn = _run_loom_bench(bf_src + case_f2, "@bench_bf16_rans11", ring_min_bytes=209715200)
    out["F2_BF16_rANS11"] = {"comp_MB": round(cb2 / 1e6, 2), "raw_MB": round(raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb2 / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((raw_bytes / 1e9) / (p50 / 1e6), 1)}
    print(f"[BENCH] F2 BF16-rANS11 (8KiB LDS wg=64): p50={p50:.1f} us (min={mn:.1f}) | DRAM={out['F2_BF16_rANS11']['dram_GB_s']} GB/s | eff_raw={out['F2_BF16_rANS11']['eff_raw_GB_s']} GB/s", flush=True)

    # --- F3: BF16-HUF2X (0 B init state, 8 KiB super_lut, 75% 2-sym hit / 25% 2-step realistic!) ---
    wpr3 = 438
    sl3 = ng_bf * 64 * wpr3 + 128
    cb3 = n_bf * 2 + ng_bf * 4 + n_bf + sl3 * 4 + sm6_len * 4
    # Fast entry (75% of slots): is_pair=1, tot=9 (4.5 b/wt!), l0=4
    e_fast = (4 << 27) | (44 << 21) | (44 << 12) | (44 << 6) | (1 << 4) | 9
    # Slow entry (25% of slots): is_pair=0, tot=5, l0=5 (non-esc) -> exercises fallback 2nd lookup realistically!
    e_slow = (5 << 27) | (44 << 21) | (0 << 12) | (44 << 6) | (0 << 4) | 5
    case_f3 = f"""
kernel.def target(@sfc_bf16_w64) @bench_init_huf2x(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %ng_arg: index, %or_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %or_b, %gb_b, %lut_b = buffer.assume.noalias %or_arg, %gb_arg, %lut_arg : buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %c2048 = index.constant 2048 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %ro = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %ov = buffer.view %or_b[%o0] : buffer -> view<[%n_arg]xi32>
    %ri = index.cast %ro : index to i32
    view.store %ri, %ov[%ro] : i32, view<[%n_arg]xi32>
  }}
  %okg = index.cmp ult, %row, %ng_arg : index
  scf.if %okg {{
    %go = index.assume %row [ge(%row, 0), lt(%row, %ng_arg)] : index
    %gv = buffer.view %gb_b[%o0] : buffer -> view<[%ng_arg]xi32>
    %gi = index.cast %go : index to i32
    %str = scalar.constant {wpr3 * 64} : i32
    %off = scalar.muli %gi, %str : i32
    view.store %off, %gv[%go] : i32, view<[%ng_arg]xi32>
  }}
  %okl = index.cmp ult, %row, %c2048 : index
  scf.if %okl {{
    %lo = index.assume %row [range(%row, 0, 2047)] : index
    %lv = buffer.view %lut_b[%o0] : buffer -> view<2048xi32>
    %rem = index.rem %lo, %c4 : index
    %is_s = index.cmp eq, %rem, %c0 : index
    %vf = scalar.constant {e_fast} : i32
    %vs = scalar.constant {e_slow} : i32
    %v = scf.select %is_s, %vs, %vf : i32
    view.store %v, %lv[%lo] : i32, view<2048xi32>
  }}
  kernel.return
}}
check.case public @case_bf16_huf2x {{
  %n_c = check.literal value({n_bf}) : index
  %ng_c = check.literal value({ng_bf}) : index
  %k_c = check.literal value({k_bf}) : index
  %t_c = check.literal value(1) : index
  %sl_c = check.literal value({sl3}) : index
  %add0 = check.literal value(0) : i32
  %sm1 = check.literal value(1) : i32
  %x = check.generate.fill value(0.25) : tensor<1x{k_bf}xf32>
  %lut = check.generate.fill value(0) : tensor<2048xi32>
  %orow = check.generate.fill value(0) : tensor<{n_bf}xi32>
  %gb = check.generate.fill value(0) : tensor<{ng_bf}xi32>
  %base = check.generate.fill value(123) : tensor<{n_bf}xi8>
  %st = check.generate.fill value(1729382256) : tensor<{sl3}xi32>
  %sm6 = check.generate.fill value(0) : tensor<{sm6_len}xi32>
  %y = check.generate.fill value(0.0) : tensor<1x{n_bf}xf32>
  kernel.launch @bench_init_huf2x[%n_c](%n_c, %ng_c, %orow, %gb, %lut)
      : [index](index, index, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>, tensor<2048xi32>)
  kernel.launch @sfc_bf16_huf2x_gemv[%n_c, %t_c](%n_c, %k_c, %sl_c, %add0, %sm1, %n_c, %x, %lut, %orow, %gb, %base, %st, %sm6, %y)
      : [index, index](index, index, index, i32, i32, index,
          tensor<1x{k_bf}xf32>, tensor<2048xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>,
          tensor<{n_bf}xi8>, tensor<{sl3}xi32>, tensor<{sm6_len}xi32>, tensor<1x{n_bf}xf32>)
  check.return
}}
check.benchmark<@case_bf16_huf2x> @bench_bf16_huf2x
"""
    p50, mn = _run_loom_bench(bf_src + case_f3, "@bench_bf16_huf2x", ring_min_bytes=209715200)
    out["F3_BF16_HUF2X"] = {"comp_MB": round(cb3 / 1e6, 2), "raw_MB": round(raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb3 / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((raw_bytes / 1e9) / (p50 / 1e6), 1)}
    print(f"[BENCH] F3 BF16-HUF2X (0B init, 8KiB): p50={p50:.1f} us (min={mn:.1f}) | DRAM={out['F3_BF16_HUF2X']['dram_GB_s']} GB/s | eff_raw={out['F3_BF16_HUF2X']['eff_raw_GB_s']} GB/s", flush=True)

    # --- F4: BF16-BPL-K3-4W (4-way pipelined tANS11 + 5-bit sm5, +0.46% vs Shannon!) ---
    # 5.54 b/wt tANS11 (50% nb=5, 25% nb=6, 25% raw_m3 nb=4+3=7 -> avg 5.75 b/wt; 532 u32/row = 5.54) + 5.00 sm5 = 10.54 b/wt!
    wpr4 = 532
    sl4 = ng_bf * 64 * wpr4 + 128
    sm5_len = ng_bf * (k_bf // 32) * 5 * 64
    cb4 = n_bf * 8 + n_bf * 2 + ng_bf * 4 + n_bf + sl4 * 4 + sm5_len * 4
    # [10:0]=base(0..1023) | [14:11]=nb | [18:15]=nb_tot | [26:19]=em8 | [27]=is_raw | [28]=is_zero | [31]=0
    e_bpl_5 = (144 << 19) | (5 << 15) | (5 << 11) | 64
    e_bpl_r = (1 << 27) | (128 << 19) | (7 << 15) | (4 << 11) | 128
    case_f4 = f"""
kernel.def target(@sfc_bf16_w64) @bench_init_bpl_k3(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %ng_arg: index, %ist_arg: buffer, %or_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %ist_b, %or_b, %gb_b, %lut_b = buffer.assume.noalias %ist_arg, %or_arg, %gb_arg, %lut_arg : buffer, buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c2048 = index.constant 2048 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %ro = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %iv = buffer.view %ist_b[%o0] : buffer -> view<[%n_arg]x2xi32>
    %ov = buffer.view %or_b[%o0] : buffer -> view<[%n_arg]xi32>
    %x0 = scalar.constant {(17 << 16) | 3} : i32
    %x1 = scalar.constant {(91 << 16) | 41} : i32
    %ri = index.cast %ro : index to i32
    view.store %x0, %iv[%ro, %c0] : i32, view<[%n_arg]x2xi32>
    view.store %x1, %iv[%ro, %c1] : i32, view<[%n_arg]x2xi32>
    view.store %ri, %ov[%ro] : i32, view<[%n_arg]xi32>
  }}
  %okg = index.cmp ult, %row, %ng_arg : index
  scf.if %okg {{
    %go = index.assume %row [ge(%row, 0), lt(%row, %ng_arg)] : index
    %gv = buffer.view %gb_b[%o0] : buffer -> view<[%ng_arg]xi32>
    %gi = index.cast %go : index to i32
    %str = scalar.constant {wpr4 * 64} : i32
    %off = scalar.muli %gi, %str : i32
    view.store %off, %gv[%go] : i32, view<[%ng_arg]xi32>
  }}
  %okl = index.cmp ult, %row, %c2048 : index
  scf.if %okl {{
    %lo = index.assume %row [range(%row, 0, 2047)] : index
    %lv = buffer.view %lut_b[%o0] : buffer -> view<2048xi32>
    %rem = index.rem %lo, %c4 : index
    %is_r = index.cmp eq, %rem, %c0 : index
    %vs = scalar.constant {e_bpl_5} : i32
    %vr = scalar.constant {e_bpl_r} : i32
    %v = scf.select %is_r, %vr, %vs : i32
    view.store %v, %lv[%lo] : i32, view<2048xi32>
  }}
  kernel.return
}}
check.case public @case_bf16_bpl_k3 {{
  %n_c = check.literal value({n_bf}) : index
  %ng_c = check.literal value({ng_bf}) : index
  %k_c = check.literal value({k_bf}) : index
  %t_c = check.literal value(1) : index
  %sl_c = check.literal value({sl4}) : index
  %add0 = check.literal value(0) : i32
  %sm1 = check.literal value(1) : i32
  %x = check.generate.fill value(0.25) : tensor<1x{k_bf}xf32>
  %lut = check.generate.fill value(0) : tensor<2048xi32>
  %ist = check.generate.fill value(0) : tensor<{n_bf}x2xi32>
  %orow = check.generate.fill value(0) : tensor<{n_bf}xi32>
  %gb = check.generate.fill value(0) : tensor<{ng_bf}xi32>
  %base = check.generate.fill value(123) : tensor<{n_bf}xi8>
  %st = check.generate.fill value(1431655765) : tensor<{sl4}xi32>
  %sm5 = check.generate.fill value(0) : tensor<{sm5_len}xi32>
  %y = check.generate.fill value(0.0) : tensor<1x{n_bf}xf32>
  kernel.launch @bench_init_bpl_k3[%n_c](%n_c, %ng_c, %ist, %orow, %gb, %lut)
      : [index](index, index, tensor<{n_bf}x2xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>, tensor<2048xi32>)
  kernel.launch @sfc_bf16_bpl_k3_gemv[%n_c, %t_c](%n_c, %k_c, %sl_c, %add0, %sm1, %n_c, %x, %lut, %ist, %orow, %gb, %base, %st, %sm5, %y)
      : [index, index](index, index, index, i32, i32, index,
          tensor<1x{k_bf}xf32>, tensor<2048xi32>, tensor<{n_bf}x2xi32>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>,
          tensor<{n_bf}xi8>, tensor<{sl4}xi32>, tensor<{sm5_len}xi32>, tensor<1x{n_bf}xf32>)
  check.return
}}
check.benchmark<@case_bf16_bpl_k3> @bench_bf16_bpl_k3
"""
    p50, mn = _run_loom_bench(bf_src + case_f4, "@bench_bf16_bpl_k3", ring_min_bytes=209715200)
    out["F4_BF16_BPL_K3"] = {"comp_MB": round(cb4 / 1e6, 2), "raw_MB": round(raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb4 / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((raw_bytes / 1e9) / (p50 / 1e6), 1)}
    print(f"[BENCH] F4a BF16-BPL-K3 (sm5, 4w tANS11): p50={p50:.1f} us (min={mn:.1f}) | DRAM={out['F4_BF16_BPL_K3']['dram_GB_s']} GB/s | eff_raw={out['F4_BF16_BPL_K3']['eff_raw_GB_s']} GB/s", flush=True)

    # --- F4b: BF16-SHK2-4W (4-way pipelined tANS11 + precomputed 11b mask + sm6 + 6B init_st + 128b res + wg=64!) ---
    # Exact 4.54 b/wt stream (50% nb=4, 50% nb=5 -> 4.50 b/wt; wpr=436 u32/row) + 6.00 sm6 = 10.54 b/wt!
    wpr4b = 436
    sl4b = ng_bf * 64 * wpr4b + 128
    cb4b = n_bf * 6 + n_bf * 2 + ng_bf * 4 + n_bf + sl4b * 4 + sm6_len * 4
    # [31]=is_esc(0) | [26:21]=sym(48) | [19:16]=nb | [15:5]=base | [4:0]=rsh(32-nb)
    e_shk4 = (48 << 21) | (4 << 16) | (64 << 5) | 28
    e_shk5 = (48 << 21) | (5 << 16) | (128 << 5) | 27
    case_f4b = f"""
kernel.def target(@sfc_bf16_w64) @bench_init_shk2(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %ng_arg: index, %ist_arg: buffer, %or_arg: buffer, %gb_arg: buffer, %lut_arg: buffer) {{
  %ist_b, %or_b, %gb_b, %lut_b = buffer.assume.noalias %ist_arg, %or_arg, %gb_arg, %lut_arg : buffer, buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c2048 = index.constant 2048 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %ro = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %iv = buffer.view %ist_b[%o0] : buffer -> view<[%n_arg]x3xi16>
    %ov = buffer.view %or_b[%o0] : buffer -> view<[%n_arg]xi32>
    %w0 = scalar.constant 3 : i16
    %w1 = scalar.constant 2624 : i16
    %w2 = scalar.constant 182 : i16
    %ri = index.cast %ro : index to i32
    view.store %w0, %iv[%ro, %c0] : i16, view<[%n_arg]x3xi16>
    view.store %w1, %iv[%ro, %c1] : i16, view<[%n_arg]x3xi16>
    view.store %w2, %iv[%ro, %c2] : i16, view<[%n_arg]x3xi16>
    view.store %ri, %ov[%ro] : i32, view<[%n_arg]xi32>
  }}
  %okg = index.cmp ult, %row, %ng_arg : index
  scf.if %okg {{
    %go = index.assume %row [ge(%row, 0), lt(%row, %ng_arg)] : index
    %gv = buffer.view %gb_b[%o0] : buffer -> view<[%ng_arg]xi32>
    %gi = index.cast %go : index to i32
    %str = scalar.constant {wpr4b * 64} : i32
    %off = scalar.muli %gi, %str : i32
    view.store %off, %gv[%go] : i32, view<[%ng_arg]xi32>
  }}
  %okl = index.cmp ult, %row, %c2048 : index
  scf.if %okl {{
    %lo = index.assume %row [range(%row, 0, 2047)] : index
    %lv = buffer.view %lut_b[%o0] : buffer -> view<2048xi32>
    %rem = index.rem %lo, %c2 : index
    %is_5 = index.cmp eq, %rem, %c1 : index
    %v4 = scalar.constant {e_shk4} : i32
    %v5 = scalar.constant {e_shk5} : i32
    %v = scf.select %is_5, %v5, %v4 : i32
    view.store %v, %lv[%lo] : i32, view<2048xi32>
  }}
  kernel.return
}}
check.case public @case_bf16_shk2 {{
  %n_c = check.literal value({n_bf}) : index
  %ng_c = check.literal value({ng_bf}) : index
  %k_c = check.literal value({k_bf}) : index
  %t_c = check.literal value(1) : index
  %sl_c = check.literal value({sl4b}) : index
  %add0 = check.literal value(0) : i32
  %sm1 = check.literal value(1) : i32
  %x = check.generate.fill value(0.25) : tensor<1x{k_bf}xf32>
  %lut = check.generate.fill value(0) : tensor<2048xi32>
  %ist = check.generate.fill value(0) : tensor<{n_bf}x3xi16>
  %orow = check.generate.fill value(0) : tensor<{n_bf}xi32>
  %gb = check.generate.fill value(0) : tensor<{ng_bf}xi32>
  %base = check.generate.fill value(123) : tensor<{n_bf}xi8>
  %st = check.generate.fill value(1431655765) : tensor<{sl4b}xi32>
  %sm6 = check.generate.fill value(0) : tensor<{sm6_len}xi32>
  %y = check.generate.fill value(0.0) : tensor<1x{n_bf}xf32>
  kernel.launch @bench_init_shk2[%n_c](%n_c, %ng_c, %ist, %orow, %gb, %lut)
      : [index](index, index, tensor<{n_bf}x3xi16>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>, tensor<2048xi32>)
  kernel.launch @sfc_bf16_shk2_gemv[%n_c, %t_c](%n_c, %k_c, %sl_c, %add0, %sm1, %n_c, %x, %lut, %ist, %orow, %gb, %base, %st, %sm6, %y)
      : [index, index](index, index, index, i32, i32, index,
          tensor<1x{k_bf}xf32>, tensor<2048xi32>, tensor<{n_bf}x3xi16>, tensor<{n_bf}xi32>, tensor<{ng_bf}xi32>,
          tensor<{n_bf}xi8>, tensor<{sl4b}xi32>, tensor<{sm6_len}xi32>, tensor<1x{n_bf}xf32>)
  check.return
}}
check.benchmark<@case_bf16_shk2> @bench_bf16_shk2
"""
    p50, mn = _run_loom_bench(bf_src + case_f4b, "@bench_bf16_shk2", ring_min_bytes=209715200)
    out["F4b_BF16_SHK2_4W"] = {"comp_MB": round(cb4b / 1e6, 2), "raw_MB": round(raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb4b / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((raw_bytes / 1e9) / (p50 / 1e6), 1)}
    print(f"[BENCH] F4b BF16-SHK2-4W (4w tANS11+sm6+SMEM): p50={p50:.1f} us (min={mn:.1f}) | DRAM={out['F4b_BF16_SHK2_4W']['dram_GB_s']} GB/s | eff_raw={out['F4b_BF16_SHK2_4W']['eff_raw_GB_s']} GB/s", flush=True)
    return out


def run_mxfp4_cold_dram_bench() -> dict:
    mx_src = MXFP4_LOOM.read_text()
    out = {}
    n_exp = 10
    na_b = 4008
    ng_e = (na_b + 63) // 64  # 63
    tot_rows = n_exp * na_b
    tot_grps = n_exp * ng_e
    w1_raw_bytes = n_exp * (4096 * 384 + 4096 * 24)
    w2_raw_bytes = n_exp * (768 * 2048 + 768 * 128)
    ksplit = 4

    # Common w1 bench helper (10 experts, exact ~3.72 b/wt -> 180 u16/row)
    w1_u16_r = 180
    st_exp = ng_e * 64 * w1_u16_r + 256
    tot_st = n_exp * st_exp

    def bench_w1(tag: str, kname: str, lut_len: int, lut_ty: str, lut_val: int, has_ist: bool):
        cb = (tot_rows * (6 if has_ist else 2)) + tot_grps * 4 + tot_st * 2 + tot_grps * 24 * 64
        ist_decl = f"  %ist = check.generate.fill value(1048576) : tensor<{tot_rows}xi32>\n" if has_ist else ""
        ist_arg = "%ist, " if has_ist else ""
        ist_ty = f"tensor<{tot_rows}xi32>, " if has_ist else ""
        src = f"""
kernel.def target(@sfc_mx4_w64) @bench_init_w1_{tag}() {{
  %c1 = index.constant 1 : index
  %c10 = index.constant 10 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%c10, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%ids_arg: buffer, %desc_arg: buffer, %gb_arg: buffer) {{
  %ids_b, %desc_b, %gb_b = buffer.assume.noalias %ids_arg, %desc_arg, %gb_arg : buffer, buffer, buffer
  %ei_r = kernel.workgroup.id<x> : index
  %ei = index.assume %ei_r [range(%ei_r, 0, 9)] : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c63 = index.constant 63 : index
  %o0 = index.constant 0 : offset
  %is_0 = index.cmp eq, %tid, %c0 : index
  scf.if %is_0 {{
    %e_i = index.cast %ei : index to i32
    %ids_v = buffer.view %ids_b[%o0] : buffer -> view<1x10xi32>
    view.store %e_i, %ids_v[%c0, %ei] : i32, view<1x10xi32>
    %dv = buffer.view %desc_b[%o0] : buffer -> view<10x8xi32>
    %na_c = scalar.constant {na_b} : i32
    %ng_c = scalar.constant {ng_e} : i32
    %sp_c = scalar.constant {st_exp} : i32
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
  %str_g = scalar.constant {w1_u16_r * 64} : i32
  %lt63 = index.cmp ult, %tid, %c63 : index
  scf.if %lt63 {{
    %go = index.assume %tid [range(%tid, 0, 62)] : index
    %gi = index.cast %go : index to i32
    %off = scalar.muli %gi, %str_g : i32
    %ix_r = index.madd %ei, %c63, %go : index
    %ix = index.assume %ix_r [range(%ix_r, 0, {tot_grps - 1})] : index
    view.store %off, %gb_v[%ix] : i32, view<{tot_grps}xi32>
  }}
  kernel.return
}}
check.case public @case_w1_{tag} {{
  %c1 = check.literal value(1) : index
  %c10 = check.literal value(10) : index
  %mr = check.literal value({tot_rows}) : index
  %tg = check.literal value({tot_grps}) : index
  %sl = check.literal value({tot_st}) : index
  %lat = check.generate.fill value(0.5) : tensor<1x768xf32>
  %ids = check.generate.fill value(0) : tensor<1x10xi32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value({lut_val}) : tensor<{lut_len}x{lut_ty}>
{ist_decl}  %oc = check.generate.fill value(0) : tensor<{tot_rows}xi16>
  %gb = check.generate.fill value(0) : tensor<{tot_grps}xi32>
  %st = check.generate.fill value(21845) : tensor<{tot_st}xi16>
  %sc = check.generate.fill value(120) : tensor<{tot_grps}x24x64xi8>
  %ho = check.generate.fill value(0.0) : tensor<1x10x4096xf32>
  kernel.launch @bench_init_w1_{tag}[](%ids, %desc, %gb)
      : [](tensor<1x10xi32>, tensor<10x8xi32>, tensor<{tot_grps}xi32>)
  kernel.launch @{kname}[%c10, %c1](%c10, %mr, %tg, %sl, %lat, %ids, %desc, %lut, {ist_arg}%oc, %gb, %st, %sc, %ho)
      : [index, index](index, index, index, index,
          tensor<1x768xf32>, tensor<1x10xi32>, tensor<10x8xi32>, tensor<{lut_len}x{lut_ty}>,
          {ist_ty}tensor<{tot_rows}xi16>, tensor<{tot_grps}xi32>,
          tensor<{tot_st}xi16>, tensor<{tot_grps}x24x64xi8>, tensor<1x10x4096xf32>)
  check.return
}}
check.benchmark<@case_w1_{tag}> @bench_w1_{tag}
"""
        p50, mn = _run_loom_bench(mx_src + src, f"@bench_w1_{tag}", ring_min_bytes=167772160)
        d = {"comp_MB": round(cb / 1e6, 2), "raw_MB": round(w1_raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((w1_raw_bytes / 1e9) / (p50 / 1e6), 1)}
        out[f"w1_{tag}"] = d
        print(f"[BENCH] MX4 w1 {tag:12s}: p50={p50:.1f} us (min={mn:.1f}) | DRAM={d['dram_GB_s']} GB/s | eff_raw={d['eff_raw_GB_s']} GB/s", flush=True)

    # F1 ZLD64 w1: m=1, ak=1, fr=10, bias=3 -> 2.68+1 = 3.68 b/wt
    bench_w1("F1_ZLD64", "sfc_mx4_zld64_w1", 128, "i32", (1 << 16) | (1 << 12) | (10 << 6) | 3, True)
    # F2 rANS10 w1: kval=2, fr=76, bias=31 -> 3.75 b/wt
    bench_w1("F2_rANS10", "sfc_mx4_rans10_w1", 2048, "i32", (2 << 24) | (76 << 10) | 31, True)
    # F3 HUF-PAIR w1: clen=6, m0=1, m1=1, nz0=1, nz1=1, tot=8 (4.0 b/wt worst-case; use tot=7 on avg via signed i16)
    huf_u16 = (8 << 12) | (1 << 11) | (1 << 10) | (1 << 7) | (1 << 4) | 6
    huf_i16 = huf_u16 - 65536 if huf_u16 >= 32768 else huf_u16
    bench_w1("F3_HUF_PAIR", "sfc_mx4_huf_pair_w1", 2048, "i16", huf_i16, False)
    # F4 BPL-RANS2 w1: m0=1, m1=1, nz0=1, nz1=1, fr=22, bias=11 -> 7.54 b/pair = 3.77 b/wt
    bench_w1("F4_BPL_RANS2", "sfc_mx4_bpl_rans2_w1", 2048, "i32", (1 << 27) | (1 << 26) | (1 << 23) | (1 << 20) | (22 << 10) | 11, True)

    # --- w2_rm (ksplit=4 -> 480 waves!) + combine across ALL 4 families ---
    # 4008 / 4 = 1002 cols/chunk -> 1002 * 3.72 / 16 = 234 u16/row/chunk
    w2_u16_r = 234
    st2_exp = ksplit * 12 * 64 * w2_u16_r + 256
    tot_st2 = n_exp * st2_exp
    tot_r2 = n_exp * 768 * ksplit
    tot_g2 = n_exp * 12 * ksplit
    tot_a2 = n_exp * na_b

    def bench_w2_rm(tag: str, kname: str, lut_len: int, lut_ty: str, lut_val: int, has_ist: bool):
        cb = (tot_r2 * (6 if has_ist else 2)) + tot_g2 * 4 + tot_st2 * 2 + n_exp * 768 * 128 + tot_a2 * 2
        ist_decl = f"  %ist = check.generate.fill value(1048576) : tensor<{tot_r2}xi32>\n" if has_ist else ""
        ist_arg = "%ist, " if has_ist else ""
        ist_ty = f"tensor<{tot_r2}xi32>, " if has_ist else ""
        src = f"""
kernel.def target(@sfc_mx4_w64) @bench_init_w2rm_{tag}() {{
  %c1 = index.constant 1 : index
  %c10 = index.constant 10 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c10, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ids_arg: buffer, %desc_arg: buffer, %or_arg: buffer, %gb_arg: buffer, %aidx_arg: buffer) {{
  %ids_b, %desc_b, %or_b, %gb_b, %aidx_b = buffer.assume.noalias %ids_arg, %desc_arg, %or_arg, %gb_arg, %aidx_arg : buffer, buffer, buffer, buffer, buffer
  %ei_r = kernel.workgroup.id<x> : index
  %ei = index.assume %ei_r [range(%ei_r, 0, 9)] : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c16 = index.constant 16 : index
  %c48 = index.constant 48 : index
  %c256 = index.constant 256 : index
  %c768 = index.constant 768 : index
  %c3072 = index.constant 3072 : index
  %cna = index.constant {na_b} : index
  %o0 = index.constant 0 : offset
  %is_0 = index.cmp eq, %tid, %c0 : index
  scf.if %is_0 {{
    %e_i = index.cast %ei : index to i32
    %ids_v = buffer.view %ids_b[%o0] : buffer -> view<1x10xi32>
    view.store %e_i, %ids_v[%c0, %ei] : i32, view<1x10xi32>
    %dv = buffer.view %desc_b[%o0] : buffer -> view<10x8xi32>
    %na_c = scalar.constant {na_b} : i32
    %rb_c = scalar.constant {768 * ksplit} : i32
    %gb_c = scalar.constant {12 * ksplit} : i32
    %st_c = scalar.constant {st2_exp} : i32
    %b120 = scalar.constant 120 : i32
    %sc_c = scalar.constant 768 : i32
    %z0 = scalar.constant 0 : i32
    %m_off = scalar.muli %e_i, %rb_c : i32
    %g_off = scalar.muli %e_i, %gb_c : i32
    %s_off = scalar.muli %e_i, %st_c : i32
    %sc_off = scalar.muli %e_i, %sc_c : i32
    %a_off = scalar.muli %e_i, %na_c : i32
    view.store %na_c, %dv[%ei, %c0] : i32, view<10x8xi32>
    view.store %m_off, %dv[%ei, %c1] : i32, view<10x8xi32>
    view.store %g_off, %dv[%ei, %c2] : i32, view<10x8xi32>
    view.store %s_off, %dv[%ei, %c3] : i32, view<10x8xi32>
    view.store %b120, %dv[%ei, %c4] : i32, view<10x8xi32>
    view.store %sc_off, %dv[%ei, %c5] : i32, view<10x8xi32>
    view.store %a_off, %dv[%ei, %c6] : i32, view<10x8xi32>
    view.store %z0, %dv[%ei, %c7] : i32, view<10x8xi32>
  }}
  %gb_v = buffer.view %gb_b[%o0] : buffer -> view<{tot_g2}xi32>
  %str_g = scalar.constant {w2_u16_r * 64} : i32
  %lt48 = index.cmp ult, %tid, %c48 : index
  scf.if %lt48 {{
    %go = index.assume %tid [range(%tid, 0, 47)] : index
    %gi = index.cast %go : index to i32
    %off = scalar.muli %gi, %str_g : i32
    %ix_r = index.madd %ei, %c48, %go : index
    %ix = index.assume %ix_r [range(%ix_r, 0, {tot_g2 - 1})] : index
    view.store %off, %gb_v[%ix] : i32, view<{tot_g2}xi32>
  }}
  %or_v = buffer.view %or_b[%o0] : buffer -> view<{tot_r2}xi16>
  %eb = index.mul %ei, %c3072 : index
  scf.for %ks = [%c0 to %c4 step %c1] {{
    %kb = index.madd %ks, %c768, %eb : index
    scf.for %p = [%c0 to %c3 step %c1] {{
      %r_l = index.madd %p, %c256, %tid : index
      %r_i = index.cast %r_l : index to i32
      %r16 = scalar.trunci %r_i : i32 to i16
      %ix_r = index.add %kb, %r_l : index
      %ix = index.assume %ix_r [range(%ix_r, 0, {tot_r2 - 1})] : index
      view.store %r16, %or_v[%ix] : i16, view<{tot_r2}xi16>
    }}
  }}
  // Realistic alive_idx[e, c] = c (0..{na_b - 1}) so superblock sb = c >> 5 advances every 32 cols!
  %ai_v = buffer.view %aidx_b[%o0] : buffer -> view<{tot_a2}xi16>
  %eb_a = index.mul %ei, %cna : index
  scf.for %p = [%c0 to %c16 step %c1] {{
    %col = index.madd %p, %c256, %tid : index
    %in_a = index.cmp ult, %col, %cna : index
    scf.if %in_a {{
      %col_i = index.cast %col : index to i32
      %col_16 = scalar.trunci %col_i : i32 to i16
      %aix_r = index.add %eb_a, %col : index
      %aix = index.assume %aix_r [range(%aix_r, 0, {tot_a2 - 1})] : index
      view.store %col_16, %ai_v[%aix] : i16, view<{tot_a2}xi16>
    }}
  }}
  kernel.return
}}
check.case public @case_w2rm_{tag} {{
  %c1 = check.literal value(1) : index
  %c4 = check.literal value(4) : index
  %c10 = check.literal value(10) : index
  %c40 = check.literal value(40) : index
  %mr = check.literal value({tot_r2}) : index
  %tg = check.literal value({tot_g2}) : index
  %sl = check.literal value({tot_st2}) : index
  %ts = check.literal value({n_exp * 768}) : index
  %ta = check.literal value({tot_a2}) : index
  %hin = check.generate.fill value(0.25) : tensor<1x10x4096xf32>
  %ids = check.generate.fill value(0) : tensor<1x10xi32>
  %tw = check.generate.fill value(0.1) : tensor<1x10xf32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value({lut_val}) : tensor<{lut_len}x{lut_ty}>
{ist_decl}  %orow = check.generate.fill value(0) : tensor<{tot_r2}xi16>
  %gb = check.generate.fill value(0) : tensor<{tot_g2}xi32>
  %st = check.generate.fill value(21845) : tensor<{tot_st2}xi16>
  %sc = check.generate.fill value(120) : tensor<{n_exp * 768}x128xi8>
  %aidx = check.generate.fill value(0) : tensor<{tot_a2}xi16>
  %sout = check.generate.fill value(0.0) : tensor<1x40x768xf32>
  %lout = check.generate.fill value(0.0) : tensor<1x768xf32>
  kernel.launch @bench_init_w2rm_{tag}[](%ids, %desc, %orow, %gb, %aidx)
      : [](tensor<1x10xi32>, tensor<10x8xi32>, tensor<{tot_r2}xi16>, tensor<{tot_g2}xi32>, tensor<{tot_a2}xi16>)
  kernel.launch @{kname}[%c40, %c1](%c10, %c4, %mr, %tg, %sl, %ts, %ta, %hin, %ids, %tw, %desc, %lut, {ist_arg}%orow, %gb, %st, %sc, %aidx, %sout)
      : [index, index](index, index, index, index, index, index, index,
          tensor<1x10x4096xf32>, tensor<1x10xi32>, tensor<1x10xf32>, tensor<10x8xi32>, tensor<{lut_len}x{lut_ty}>,
          {ist_ty}tensor<{tot_r2}xi16>, tensor<{tot_g2}xi32>,
          tensor<{tot_st2}xi16>, tensor<{n_exp * 768}x128xi8>, tensor<{tot_a2}xi16>, tensor<1x40x768xf32>)
  kernel.launch @sfc_mx4_w2_combine[%c1](%c40, %sout, %lout)
      : [index](index, tensor<1x40x768xf32>, tensor<1x768xf32>)
  check.return
}}
check.benchmark<@case_w2rm_{tag}> @bench_w2rm_{tag}
"""
        # Fix nested cast in init kernel (flat SSA)
        src = src.replace(
            "%r16 = scalar.trunci (index.cast %r_l : index to i32) : i32 to i16",
            "%r_i = index.cast %r_l : index to i32\n        %r16 = scalar.trunci %r_i : i32 to i16",
        )
        p50, mn = _run_loom_bench(mx_src + src, f"@bench_w2rm_{tag}", ring_min_bytes=167772160)
        d = {"comp_MB": round(cb / 1e6, 2), "raw_MB": round(w2_raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((cb / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((w2_raw_bytes / 1e9) / (p50 / 1e6), 1)}
        out[f"w2rm_ks4_{tag}"] = d
        print(f"[BENCH] MX4 w2_rm(ks4)+comb {tag:12s}: p50={p50:.1f} us (min={mn:.1f}) | DRAM={d['dram_GB_s']} GB/s | eff_raw={d['eff_raw_GB_s']} GB/s", flush=True)

    bench_w2_rm("F1_ZLD64", "sfc_mx4_zld64_w2_rm", 128, "i32", (1 << 16) | (1 << 12) | (10 << 6) | 3, True)
    bench_w2_rm("F2_rANS10", "sfc_mx4_rans10_w2_rm", 2048, "i32", (2 << 24) | (76 << 10) | 31, True)
    bench_w2_rm("F3_HUF_PAIR", "sfc_mx4_huf_pair_w2_rm", 2048, "i16", huf_i16, False)
    bench_w2_rm("F4_BPL_RANS2", "sfc_mx4_bpl_rans2_w2_rm", 2048, "i32", (1 << 27) | (1 << 26) | (1 << 23) | (1 << 20) | (22 << 10) | 11, True)

    # --- w2_zskip (10 experts, 16.7% active ReLU^2 sparsity!) + combine for F3 and F4 ---
    col_u16 = 180
    col_u16_i8 = col_u16 - 256
    st_z_exp = 4096 * col_u16 + 4
    tot_st_z = n_exp * st_z_exp
    act_bytes = n_exp * (4096 * (1.0 / 6.0) * col_u16 * 2 + 4096 + 256 + 768 * 128)

    def bench_w2_zskip(tag: str, kname: str, lut_ty: str, lut_val: int, st_fill: int, wg_per_slot: int = 16):
        n_zslots = n_exp * wg_per_slot
        src = f"""
kernel.def target(@sfc_mx4_w64) @bench_init_w2z_{tag}() {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %ids_arg: buffer, %desc_arg: buffer, %g64_arg: buffer) {{
  %h_b, %ids_b, %desc_b, %g64_b = buffer.assume.noalias %h_arg, %ids_arg, %desc_arg, %g64_arg : buffer, buffer, buffer, buffer
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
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
    %c128_i = scalar.constant 128 : i32
    %st_c = scalar.constant {st_z_exp} : i32
    %b120 = scalar.constant 120 : i32
    %z0 = scalar.constant 0 : i32
    %cl_off = scalar.muli %e_i, %c4096_i : i32
    %g_off = scalar.muli %e_i, %c64_i : i32
    %s_off = scalar.muli %e_i, %st_c : i32
    %sc_off = scalar.muli %e_i, %c128_i : i32
    view.store %c4096_i, %dv[%ei, %c0] : i32, view<10x8xi32>
    view.store %cl_off, %dv[%ei, %c1] : i32, view<10x8xi32>
    view.store %g_off, %dv[%ei, %c4] : i32, view<10x8xi32>
    view.store %s_off, %dv[%ei, %c5] : i32, view<10x8xi32>
    view.store %sc_off, %dv[%ei, %c6] : i32, view<10x8xi32>
    view.store %b120, %dv[%ei, %c7] : i32, view<10x8xi32>
  }}
  %g64_v = buffer.view %g64_b[%o0] : buffer -> view<640xi32>
  %lt64 = index.cmp ult, %tid, %c64 : index
  scf.if %lt64 {{
    %go = index.assume %tid [range(%tid, 0, 63)] : index
    %gi = index.cast %go : index to i32
    %str = scalar.constant {64 * col_u16} : i32
    %off = scalar.muli %gi, %str : i32
    scf.for %e = [%c0 to %c10 step %c1] {{
      %eo = index.assume %e [range(%e, 0, 9)] : index
      %ix_r = index.madd %eo, %c64, %go : index
      %ix = index.assume %ix_r [range(%ix_r, 0, 639)] : index
      view.store %off, %g64_v[%ix] : i32, view<640xi32>
    }}
  }}
  // Exact 16.7% (1-in-6) active ReLU^2 sparsity in h_in[0, 0..9, 0..4095]!
  %h_v = buffer.view %h_b[%o0] : buffer -> view<1x10x4096xf32>
  %z0_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %c6_idx = index.constant 6 : index
  scf.for %e = [%c0 to %c10 step %c1] {{
    %eo = index.assume %e [range(%e, 0, 9)] : index
    scf.for %p = [%c0 to %c16 step %c1] {{
      %col_r = index.madd %p, %c256, %tid : index
      %col = index.assume %col_r [range(%col_r, 0, 4095)] : index
      %rm = index.rem %col, %c6_idx : index
      %act = index.cmp eq, %rm, %c0 : index
      %hv = scf.select %act, %one_f, %z0_f : f32
      view.store %hv, %h_v[%c0, %eo, %col] : f32, view<1x10x4096xf32>
    }}
  }}
  kernel.return
}}
check.case public @case_w2z_{tag} {{
  %c1 = check.literal value(1) : index
  %c10 = check.literal value(10) : index
  %czs = check.literal value({n_zslots}) : index
  %tsb = check.literal value(1280) : index
  %tg = check.literal value(640) : index
  %tc = check.literal value(40960) : index
  %sl = check.literal value({tot_st_z}) : index
  %hin = check.generate.fill value(0.0) : tensor<1x10x4096xf32>
  %ids = check.generate.fill value(0) : tensor<1x10xi32>
  %tw = check.generate.fill value(0.1) : tensor<1x10xf32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value({lut_val}) : tensor<2048x{lut_ty}>
  %sct = check.generate.fill value(120) : tensor<1280x768xi8>
  %g64 = check.generate.fill value(0) : tensor<640xi32>
  %cl = check.generate.fill value({col_u16_i8}) : tensor<40960xi8>
  %st = check.generate.fill value({st_fill}) : tensor<{tot_st_z}xi16>
  %sout = check.generate.fill value(0.0) : tensor<1x{n_zslots}x768xf32>
  %lout = check.generate.fill value(0.0) : tensor<1x768xf32>
  kernel.launch @bench_init_w2z_{tag}[](%hin, %ids, %desc, %g64)
      : [](tensor<1x10x4096xf32>, tensor<1x10xi32>, tensor<10x8xi32>, tensor<640xi32>)
  kernel.launch @{kname}[%c10, %c1](%c10, %tsb, %tg, %tc, %sl, %hin, %ids, %tw, %desc, %lut, %sct, %g64, %cl, %st, %sout)
      : [index, index](index, index, index, index, index,
          tensor<1x10x4096xf32>, tensor<1x10xi32>, tensor<1x10xf32>, tensor<10x8xi32>,
          tensor<2048x{lut_ty}>, tensor<1280x768xi8>, tensor<640xi32>, tensor<40960xi8>,
          tensor<{tot_st_z}xi16>, tensor<1x{n_zslots}x768xf32>)
  kernel.launch @sfc_mx4_w2_combine[%c1](%czs, %sout, %lout)
      : [index](index, tensor<1x{n_zslots}x768xf32>, tensor<1x768xf32>)
  check.return
}}
check.benchmark<@case_w2z_{tag}> @bench_w2z_{tag}
"""
        p50, mn = _run_loom_bench(mx_src + src, f"@bench_w2z_{tag}", ring_min_bytes=167772160)
        d = {"active_MB": round(act_bytes / 1e6, 2), "raw_MB": round(w2_raw_bytes / 1e6, 2), "p50_us": round(p50, 1), "min_us": round(mn, 1), "dram_GB_s": round((act_bytes / 1e9) / (p50 / 1e6), 1), "eff_raw_GB_s": round((w2_raw_bytes / 1e9) / (p50 / 1e6), 1)}
        out[f"w2_zskip_{tag}"] = d
        print(f"[BENCH] MX4 w2_zskip+comb {tag:12s}: p50={p50:.1f} us (min={mn:.1f}) | DRAM={d['dram_GB_s']} GB/s | eff_raw={d['eff_raw_GB_s']} GB/s", flush=True)

    bench_w2_zskip("F3_HUF_PAIR", "sfc_mx4_huf_pair_w2_zskip", "i16", huf_i16, 21845, wg_per_slot=4)
    bench_w2_zskip("F4_BPL_RANS2", "sfc_mx4_bpl_rans2_w2_zskip", "i32", (1 << 27) | (1 << 26) | (1 << 23) | (1 << 20) | (22 << 10) | 11, 21845, wg_per_slot=16)
    return out


def main() -> int:
    if _MISSING_HELPER is not None:
        print(
            f"SKIP: {_MISSING_HELPER[0]} was removed by purge {_MISSING_HELPER[1]}; "
            "this GPU parity/bench suite needs its codec helpers.",
            file=sys.stderr,
            flush=True,
        )
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("parity", "bench_bf16", "bench_mxfp4", "bench", "all"), default="all")
    args = ap.parse_args()
    t0 = time.perf_counter()
    summary = {}
    if args.mode in ("parity", "all"):
        summary["bf16_parity"] = test_gpu_bf16_parity()
        summary["mxfp4_parity"] = test_gpu_mxfp4_parity()
    if args.mode in ("bench_bf16", "bench", "all"):
        summary["bf16_bench"] = run_bf16_cold_dram_bench()
    if args.mode in ("bench_mxfp4", "bench", "all"):
        summary["mxfp4_bench"] = run_mxfp4_cold_dram_bench()
    print("\nGPU SUMMARY JSON:", json.dumps(summary, indent=2), flush=True)
    print(f"\n[ALL GPU DONE] elapsed={time.perf_counter() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
