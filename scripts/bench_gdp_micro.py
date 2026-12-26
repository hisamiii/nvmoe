#!/usr/bin/env python3
"""Focused live GDP kernel microbenchmark on /dev/accel/accel0.

Times a single nc16_gdp_fused_24core dispatch at L=2048 and L=512 directly,
plus the full 32L x n_chunks dispatch pattern used by the 72L runner.
Used for rapid iterate-and-verify during GDP kernel optimization.

usage: uv run --with numpy python scripts/bench_gdp_micro.py [--elf NAME] [--iters N]
"""
from __future__ import annotations

import argparse
import ctypes
import os
import pathlib
import sys
import time

import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
sys.path.insert(0, str(ROOT / "kernels" / "npu"))
sys.path.insert(0, str(ROOT / "scripts"))

import gen_gdp_fast24 as ggdp4


def load_hal():
    lib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"))
    lib.nc16_xdna_open.restype = ctypes.c_void_p
    lib.nc16_xdna_open.argtypes = [ctypes.c_char_p]
    lib.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    lib.nc16_xdna_load_elf.restype = ctypes.c_void_p
    lib.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
    lib.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
    lib.nc16_xdna_alloc_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    lib.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_dispatch_sync.restype = ctypes.c_int
    lib.nc16_xdna_dispatch_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ]
    return lib


def count_kfd_fds() -> int:
    cnt = 0
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            if "/dev/kfd" in os.readlink(p):
                cnt += 1
        except OSError:
            pass
    return cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", default="nc16_4k_gdp_2048.xdna")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--layers", type=int, default=32, help="simulate N-layer dispatch loop")
    args = ap.parse_args()

    assert count_kfd_fds() == 0, "kfd open!"
    hal = load_hal()
    ctx = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert ctx, "open failed"

    L = args.seq_len
    rng = np.random.default_rng(4096)
    raw_g = ggdp4.pack_gdp_fused_inputs(
        (rng.standard_normal((L, 24, 192)) * 0.25).astype(np.float32),
        (rng.standard_normal((L, 24, 384)) * 0.25).astype(np.float32),
        (rng.standard_normal((L, 24, 128)) * 0.25).astype(np.float32),
        (rng.standard_normal((L, 24, 64)) * 0.25).astype(np.float32),
        (rng.standard_normal((L, 24, 3)) * 0.5).astype(np.float32),
        (rng.standard_normal((L, 24)) * 0.5).astype(np.float32),
        (rng.standard_normal((24, 192, 4)) * 0.25).astype(np.float32),
        (rng.standard_normal((24, 384, 4)) * 0.25).astype(np.float32),
        (rng.standard_normal((24, 128, 4)) * 0.25).astype(np.float32),
        rng.uniform(-1.5, 0.5, (24,)).astype(np.float32),
        rng.uniform(-0.5, 0.5, (24,)).astype(np.float32),
        rng.uniform(0.8, 1.2, (24, 64)).astype(np.float32),
    )
    og_len = 8 * 3 * (L // 16 + 8) * 2048

    def ac(arr):
        arr = np.ascontiguousarray(arr)
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, arr.nbytes, 64, ctypes.byref(p))
        assert b
        ctypes.memmove(p.value, arr.ctypes.data, arr.nbytes)
        return b, p, arr.nbytes

    def ao(nb):
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, nb, 64, ctypes.byref(p))
        assert b
        return b, p, nb

    bg_i, _, lg_i = ac(raw_g)
    bg_o, pg_o, lo = ao(og_len)

    ex = hal.nc16_xdna_load_elf(ctx, str(KDIR / args.elf).encode())
    assert ex, f"load_elf failed: {args.elf}"
    kn = hal.nc16_xdna_lookup_kernel(ctx, ex, b"nc16_gdp_fused_24core")
    assert kn, "lookup failed"

    ns = ctypes.c_uint64(0)
    bufs = (ctypes.c_void_p * 2)(bg_i, bg_o)
    offs = (ctypes.c_uint64 * 2)(0, 0)
    lens = (ctypes.c_uint64 * 2)(lg_i, lo)
    flags = (ctypes.c_uint32 * 2)(1, 2)

    # warmup
    for _ in range(3):
        rc = hal.nc16_xdna_dispatch_sync(ctx, kn, bufs, offs, lens, flags, 2, 1, ctypes.byref(ns))
        assert rc == 0, f"dispatch failed rc={rc}"

    # timed: single dispatch
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter_ns()
        rc = hal.nc16_xdna_dispatch_sync(ctx, kn, bufs, offs, lens, flags, 2, 1, ctypes.byref(ns))
        t1 = time.perf_counter_ns()
        assert rc == 0
        times.append((t1 - t0) / 1000.0)  # us

    times.sort()
    med_us = times[len(times) // 2]
    min_us = times[0]
    us_per_tok = med_us / L

    # timed: N-layer dispatch loop (like the 72L runner phase D)
    t0 = time.perf_counter_ns()
    for _ in range(args.layers):
        rc = hal.nc16_xdna_dispatch_sync(ctx, kn, bufs, offs, lens, flags, 2, 1, ctypes.byref(ns))
        assert rc == 0
    t1 = time.perf_counter_ns()
    layer_loop_us = (t1 - t0) / 1000.0
    layer_us_per_tok = layer_loop_us / args.layers / L

    print(f"elf={args.elf} L={L}")
    print(f"  single dispatch: median={med_us:.1f} us  min={min_us:.1f} us  -> {us_per_tok:.2f} us/tok")
    print(f"  {args.layers}-layer loop: total={layer_loop_us:.1f} us  -> {layer_us_per_tok:.2f} us/tok/layer")
    print(f"  32L gdp total (1 chunk): {32 * us_per_tok:.1f} us/tok")
    print(f"  kfd_fds={count_kfd_fds()}")

    hal.nc16_xdna_unload_elf(ctx, ex)
    hal.nc16_xdna_free_buffer(ctx, bg_i)
    hal.nc16_xdna_free_buffer(ctx, bg_o)
    hal.nc16_xdna_close(ctx)


if __name__ == "__main__":
    main()
