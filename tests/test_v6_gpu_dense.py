#!/usr/bin/env python3
"""Live GPU verification of the v6 in-file dense decode codecs.

Drives the production C++ `DispatchDenseLinearEx` v6 branches through the
`nc16_decode_v6_dense_probe` test hook on the real
`models/nemochonk-nano-95b-mxfp4-v6.nc16`:

  1. NC16_CODEC_BF16_SHK2_4W (codec 5)  dense BF16 linear -> sfc_bf16_shk2_gemv
  2. NC16_CODEC_BF16_DWZ48   (codec 10) dense BF16 w2     -> nc16_dwz48_w2_zskip
                                                             + nc16_k1_ksplit_combine

Ground truth is the ORIGINAL checkpoint tensor (packer SafetensorsIndex), so the
check covers in-file layout + LUT staging + kernel decode + GEMV accumulation in
one shot. The GPU accumulates with reassoc/contract FMA, so the criterion is
max abs error <= 2e-4 (same bar as tests/test_shannon_fast_gpu.py) plus a
relative-error report; it is a float tolerance, not an integer memcmp.

usage: python3 tests/test_v6_gpu_dense.py [--n-shk2 N] [--n-dwz N]
requires: runtime/build/libnc16_decode.so + runtime/build/kernels/*.hsaco
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "packer"))

from engine import runtime_bridge as rb  # noqa: E402
from engine.archive import Nc16Archive  # noqa: E402
import pack_v6 as v6  # noqa: E402

MODEL = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16")
SRC = Path("/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL")
HSACO = REPO / "runtime" / "build" / "kernels"

CODEC_SHK2 = 5
CODEC_DWZ48 = 10
TOL = 2e-4

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def al64(x: int) -> int:
    return (x + 63) & ~63


def view_np(buf, off: int, count: int, dtype) -> np.ndarray:
    return buf.u8(int(off), count * np.dtype(dtype).itemsize).view(dtype).copy()


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    return (f32.view(np.uint32) >> 16).astype(np.uint16)


def desc_from_view(view) -> "rb.Nc16DenseLinDesc":
    return rb.Nc16DenseLinDesc(
        n_out=int(view.shape[0]),
        k_in=int(view.shape[1]),
        codec=int(view.codec),
        table_id=int(view.table_id),
        flags=int(view.flags),
        reserved0=int(view.reserved0),
        pad0=0,
        s0_off=int(view.stream0_off),
        s0_len=int(view.stream0_bytes),
        s1_off=int(view.stream1_off),
        s1_len=int(view.stream1_bytes),
        s2_off=int(view.stream2_off),
        s2_len=int(view.stream2_bytes),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shk2", type=int, default=3)
    ap.add_argument("--n-dwz", type=int, default=2)
    ap.add_argument("--model", default=str(MODEL))
    args = ap.parse_args()

    if not Path(args.model).is_file():
        print(f"model not found: {args.model}")
        return 2
    for f in ("nc16_sfc_bf16.hsaco", "nc16_dense_w2_zskip.hsaco", "nc16_k1_dense.hsaco"):
        if not (HSACO / f).is_file():
            print(f"missing hsaco {HSACO / f}: run loom-compile first")
            return 2

    t0 = time.time()
    arc = Nc16Archive(args.model)
    print(f"opened {args.model} v{arc.version} in {time.time() - t0:.1f}s", flush=True)

    hal = rb.LoomGpuHal()
    # output.weight is the external Penumbra lm_head (file_offset 0, no streams)
    dense_buf, views, lut_views = arc.load_dense_into_hal(
        hal, max_dense_gib=6.0, exclude_tensors={"output.weight"})
    print(f"dense pool {dense_buf.nbytes / (1024 ** 3):.3f} GiB, "
          f"{len(views)} tensors, {len(lut_views)} LUTs", flush=True)

    lut_off_arr = (ctypes.c_uint64 * 192)()
    for tid, (_b, off) in lut_views.items():
        lut_off_arr[int(tid)] = int(off)

    kern = rb.Nc16DecodeKernels()
    for tag, fname, pairs in (
        ("sfc_bf16", "nc16_sfc_bf16.hsaco",
         [("sfc_bf16_shk2_gemv", "sfc_bf16_shk2_gemv")]),
        ("dwz", "nc16_dense_w2_zskip.hsaco",
         [("nc16_dwz48_w2_zskip", "nc16_dwz48_w2_zskip")]),
        ("k1d", "nc16_k1_dense.hsaco",
         [("nc16_k1_ksplit_combine", "k1_ksplit_combine")]),
    ):
        hal.load_hsaco(tag, HSACO / fname)
        for sym, field in pairs:
            ptr = hal.lookup_kernel(tag, sym)
            check(f"kernel {sym} resolved", bool(ptr))
            setattr(kern, field, ctypes.c_void_p(int(ptr)))

    probe = rb.load_decode_lib()
    pctx = probe.nc16_decode_v6_probe_ctx(
        ctypes.c_void_p(hal._handle),
        ctypes.c_void_p(dense_buf.handle),
        lut_off_arr,
        192,
        ctypes.byref(kern),
    )
    check("probe ctx created", bool(pctx))
    if not pctx:
        print("probe ctx failed:", probe.nc16_decode_last_error().decode())
        return 1

    src = v6.SafetensorsIndex(str(SRC))
    rng = np.random.default_rng(20261226)

    # ------------------------------------------------------------------
    # 1. SHK2_4W dense linear
    # ------------------------------------------------------------------
    print("\n=== 1. BF16_SHK2_4W dense linear (codec 5) ===", flush=True)
    shk2 = [n for n, v in views.items() if int(v.codec) == CODEC_SHK2]
    check("SHK2_4W tensor count == 396", len(shk2) == 396, f"got {len(shk2)}")
    by_size = sorted(shk2, key=lambda n: int(views[n].shape[0]) * int(views[n].shape[1]))
    picks, seen = [], set()
    for idx in (0, len(by_size) // 2, len(by_size) - 1):
        if idx < len(by_size) and by_size[idx] not in seen:
            seen.add(by_size[idx])
            picks.append(by_size[idx])
    for name in picks[: args.n_shk2]:
        v = views[name]
        n, k = int(v.shape[0]), int(v.shape[1])
        x = rng.standard_normal(k, dtype=np.float32)
        y = np.zeros(n, dtype=np.float32)
        d = desc_from_view(v)
        t = time.time()
        rc = probe.nc16_decode_v6_dense_probe(
            pctx, ctypes.byref(d),
            x.ctypes.data_as(ctypes.c_void_p), 1,
            y.ctypes.data_as(ctypes.c_void_p), n,
            0,  # combine_mode: 0 = raw sum written to y (GEMV parity)
        )
        dt = time.time() - t
        if rc != 0:
            check(f"SHK2 GEMV rc==0 {name}", False,
                  probe.nc16_decode_last_error().decode()[:120])
            continue
        raw = src.read_bytes(name)
        check(f"SHK2 source bytes {name}", len(raw) == n * k * 2,
              f"got {len(raw)} want {n * k * 2}")
        w = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(n, k)
        y_ref = w @ x
        err = float(np.max(np.abs(y - y_ref)))
        scale = float(np.max(np.abs(y_ref))) or 1.0
        check(f"SHK2 GEMV {name} [{n}x{k}] max|err|<=2e-4", err <= TOL,
              f"err={err:.3e} rel={err / scale:.3e} {dt * 1e3:.1f}ms")

    # ------------------------------------------------------------------
    # 2. DWZ-48 dense w2
    # ------------------------------------------------------------------
    print("\n=== 2. BF16_DWZ48 dense w2 (codec 10) ===", flush=True)
    dwz = [n for n, v in views.items() if int(v.codec) == CODEC_DWZ48]
    check("DWZ-48 tensor count == 32", len(dwz) == 32, f"got {len(dwz)}")
    for name in sorted(dwz)[: args.n_dwz]:
        v = views[name]
        n, k = int(v.shape[0]), int(v.shape[1])
        x = rng.standard_normal(k, dtype=np.float32)
        y = np.zeros(n, dtype=np.float32)
        d = desc_from_view(v)
        t = time.time()
        rc = probe.nc16_decode_v6_dense_probe(
            pctx, ctypes.byref(d),
            x.ctypes.data_as(ctypes.c_void_p), 1,
            y.ctypes.data_as(ctypes.c_void_p), n,
            0,  # combine_mode: 0 = raw sum written to y (GEMV parity)
        )
        dt = time.time() - t
        if rc != 0:
            check(f"DWZ-48 GEMV rc==0 {name}", False,
                  probe.nc16_decode_last_error().decode()[:140])
            continue
        raw = src.read_bytes(name)
        check(f"DWZ-48 source bytes {name}", len(raw) == n * k * 2,
              f"got {len(raw)} want {n * k * 2}")
        w = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(n, k)
        y_ref = w @ x
        err = float(np.max(np.abs(y - y_ref)))
        scale = float(np.max(np.abs(y_ref))) or 1.0
        check(f"DWZ-48 GEMV {name} [{n}x{k}] max|err|<=2e-4", err <= TOL,
              f"err={err:.3e} rel={err / scale:.3e} {dt * 1e3:.1f}ms")

    probe.nc16_decode_v6_probe_ctx_destroy(pctx)
    src.close()
    hal.close()
    arc.close()

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
