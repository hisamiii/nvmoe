#!/usr/bin/env python3
"""Live XDNA2 parity and continuation tests for 4-row hardware cascade dense GEMM."""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels" / "npu"))
import gen_4k_cascade_dense as gcd

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""


def _load_hal():
    hal = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"))
    hal.nc16_xdna_open.restype = ctypes.c_void_p
    hal.nc16_xdna_open.argtypes = [ctypes.c_char_p]
    hal.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    hal.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
    hal.nc16_xdna_alloc_buffer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)
    ]
    hal.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hal.nc16_xdna_load_elf.restype = ctypes.c_void_p
    hal.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    hal.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hal.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
    hal.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    hal.nc16_xdna_dispatch_sync.restype = ctypes.c_int
    hal.nc16_xdna_dispatch_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ]
    hal.nc16_xdna_dispatch_async.restype = ctypes.c_int
    hal.nc16_xdna_dispatch_async.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ]
    hal.nc16_xdna_wait_signal.restype = ctypes.c_int
    hal.nc16_xdna_wait_signal.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    return hal


def test_cascade_dense_parity_and_continuation():
    hal = _load_hal()
    ctx = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert ctx, "failed to open xdna://0?columns=8"
    try:
        cols, nb, mp, np_col, ks, passes = 8, 64, 4, 8, (34, 34, 34, 26), 3
        name = "nc16_4k_cascade_dense_m4096_n1024_k3072"
        xp = ROOT / "runtime" / "build" / "npu_kernels" / f"{name}.xdna"
        assert xp.exists(), f"missing {xp}"
        ab, wb, cb = gcd.stream_bytes(cols, nb, mp, np_col, ks, passes)
        pa, pw, pc = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        ba = hal.nc16_xdna_alloc_buffer(ctx, ab, 4096, ctypes.byref(pa))
        bw = hal.nc16_xdna_alloc_buffer(ctx, wb, 4096, ctypes.byref(pw))
        bc = hal.nc16_xdna_alloc_buffer(ctx, cb, 4096, ctypes.byref(pc))
        exh = hal.nc16_xdna_load_elf(ctx, str(xp).encode())
        kh = hal.nc16_xdna_lookup_kernel(ctx, exh, name.encode())
        bufs = (ctypes.c_void_p * 3)(ba, bw, bc)
        offs = (ctypes.c_uint64 * 3)(0, 0, 0)
        lens = (ctypes.c_uint64 * 3)(ab, wb, cb)
        flgs = (ctypes.c_uint32 * 3)(1, 1, 2)
        ns = ctypes.c_uint64()
        M, N, K = 16 * mp * nb, 16 * np_col * cols, 8 * sum(ks) * passes
        # Dispatch 0 = setup+call, dispatches 1 & 2 = hardware continuation invocation 1
        for call_i in range(3):
            rng = np.random.default_rng(1000 + call_i)
            A = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
            W = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
            a_bin = gcd.pack_cascade_dense_a(A, mp, ks, passes)
            w_bin = gcd.pack_cascade_dense_w(W, cols, np_col, ks, passes)
            ctypes.memmove(pa.value, a_bin.ctypes.data, ab)
            ctypes.memmove(pw.value, w_bin.ctypes.data, wb)
            rc = hal.nc16_xdna_dispatch_sync(ctx, kh, bufs, offs, lens, flgs, 3, 1, ctypes.byref(ns))
            assert rc == 0, f"dispatch {call_i} failed"
            c_u16 = np.empty(cb // 2, dtype=np.uint16)
            ctypes.memmove(c_u16.ctypes.data, pc.value, cb)
            C_hw = gcd.unpack_cascade_dense_c(c_u16, cols, nb, mp, np_col, flipped=True)
            C_ref = A.astype(np.float64) @ W.astype(np.float64).T
            cos = float(np.dot(C_hw.ravel(), C_ref.ravel()) / (np.linalg.norm(C_hw) * np.linalg.norm(C_ref)))
            assert cos >= 0.9999, f"call {call_i} cos={cos:.7f} < 0.9999"
            print(f"[PASS] cascade_dense_parity call={call_i}: cos={cos:.7f} ({ns.value/1e6:.3f} ms)")
        hal.nc16_xdna_unload_elf(ctx, exh)
        hal.nc16_xdna_free_buffer(ctx, ba)
        hal.nc16_xdna_free_buffer(ctx, bw)
        hal.nc16_xdna_free_buffer(ctx, bc)

        # Async pipelined continuation throughput check on M=16384
        nb = 256
        name = "nc16_4k_cascade_dense_m16384_n1024_k3072"
        xp = ROOT / "runtime" / "build" / "npu_kernels" / f"{name}.xdna"
        ab, wb, cb = gcd.stream_bytes(cols, nb, mp, np_col, ks, passes)
        ba = hal.nc16_xdna_alloc_buffer(ctx, ab, 4096, ctypes.byref(pa))
        bw = hal.nc16_xdna_alloc_buffer(ctx, wb, 4096, ctypes.byref(pw))
        bc = hal.nc16_xdna_alloc_buffer(ctx, cb, 4096, ctypes.byref(pc))
        exh = hal.nc16_xdna_load_elf(ctx, str(xp).encode())
        kh = hal.nc16_xdna_lookup_kernel(ctx, exh, name.encode())
        bufs = (ctypes.c_void_p * 3)(ba, bw, bc)
        lens = (ctypes.c_uint64 * 3)(ab, wb, cb)
        sig = ctypes.c_uint64()
        for _ in range(8):
            assert hal.nc16_xdna_dispatch_async(ctx, kh, bufs, offs, lens, flgs, 3, 0, ctypes.byref(sig)) == 0
        assert hal.nc16_xdna_wait_signal(ctx, sig.value) == 0
        t0 = time.perf_counter()
        for _ in range(24):
            assert hal.nc16_xdna_dispatch_async(ctx, kh, bufs, offs, lens, flgs, 3, 0, ctypes.byref(sig)) == 0
        assert hal.nc16_xdna_wait_signal(ctx, sig.value) == 0
        dt_ms = (time.perf_counter() - t0) * 1e3 / 24.0
        tf = (2.0 * (16 * mp * nb) * N * K) / (dt_ms * 1e-3) / 1e12
        assert tf >= 36.0, f"cascade dense throughput too low: {tf:.2f} TF"
        print(f"[PASS] cascade_dense_async_m16384: {dt_ms:.3f} ms/call -> {tf:.2f} TF")
        hal.nc16_xdna_unload_elf(ctx, exh)
        hal.nc16_xdna_free_buffer(ctx, ba)
        hal.nc16_xdna_free_buffer(ctx, bw)
        hal.nc16_xdna_free_buffer(ctx, bc)
    finally:
        hal.nc16_xdna_close(ctx)


if __name__ == "__main__":
    test_cascade_dense_parity_and_continuation()
    print("ALL 2/2 CASCADE DENSE TESTS PASSED")
