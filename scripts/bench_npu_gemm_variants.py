#!/usr/bin/env python3
"""Live AIE2P GEMM geometry-variant micro-benchmark on /dev/accel/accel0.

Generates a variant .loom via kernels/npu/gen_4k_dense_sparse.py, compiles it
with loom-compile (0 spills / 0 hazards enforced), then times QD-pipelined
dispatches mirroring runtime/npu_zero_cpu_ring.cc Phase A1/C exactly (same
buffer lengths, access flags, buffer-reuse pattern). Buffer content is
irrelevant for timing (fixed loop structure); bit-exact parity is verified
separately by tests/test_npu_4k_fuse.py.

Used on perf/npu-sparse-clean to falsify, with live numbers on idle
7.4.0 silicon (gpu_busy_percent=0), the following hypotheses for pushing
sparse w2 past 62 TF and dense past 41 TF:
  - c_core_cap=2 (C double-buffering) via smaller m_blk/k_blk
  - larger M per dispatch (startup amortization)
  - deeper host queue depth (QD)

usage:
  python3 scripts/bench_npu_gemm_variants.py --mode sparse --M 30720 --N 768 \
      --K 4096 --m-blk 3 --k-blk 512 --name my_variant --ndisp 12
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels" / "npu"))

import gen_4k_dense_sparse as gds  # noqa: E402

LOOM_COMPILE = pathlib.Path(
    "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
)
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"
HAL_PATH = ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"
WORK = pathlib.Path("/tmp/gemm_variants")


def load_hal():
    lib = ctypes.CDLL(str(HAL_PATH))
    lib.nc16_xdna_open.restype = ctypes.c_void_p
    lib.nc16_xdna_open.argtypes = [ctypes.c_char_p]
    lib.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    lib.nc16_xdna_load_elf.restype = ctypes.c_void_p
    lib.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
    lib.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
    lib.nc16_xdna_alloc_buffer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)
    ]
    lib.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_dispatch_async.restype = ctypes.c_int
    lib.nc16_xdna_dispatch_async.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_xdna_wait_signal.restype = ctypes.c_int
    lib.nc16_xdna_wait_signal.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nc16_xdna_last_error.restype = ctypes.c_char_p
    return lib


def compile_loom(loom_src: pathlib.Path, elf_out: pathlib.Path) -> None:
    rep_out = elf_out.with_suffix(".report.json")
    cmd = [
        str(LOOM_COMPILE), str(loom_src), f"--target={AIE2P_TARGET}",
        f"--output={elf_out}", "--compile-report=summary",
        f"--compile-report-output={rep_out}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"loom-compile failed:\n{r.stderr[-2000:]}")
    rep = json.loads(rep_out.read_text())
    if rep["status"]["name"] != "OK":
        raise RuntimeError(f"non-OK status: {rep['status']}")
    rows = rep["entries"]["rows"]
    spills = sum(x["allocation_spill_count"] for x in rows)
    hazards = sum(x["schedule_hazard_gap_count"] for x in rows)
    if spills or hazards:
        raise RuntimeError(f"spills={spills} hazards={hazards}")
    print("  compile OK: spills=0 hazards=0", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dense", "sparse"], required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--m-blk", type=int, required=True)
    ap.add_argument("--k-blk", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ndisp", type=int, default=16)
    ap.add_argument("--qd", type=int, default=8)
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    if args.mode == "dense":
        src = gds.generate_4k_dense_vshare(args.M, args.N, args.K, args.m_blk, args.k_blk, args.name)
        a_len = args.M * args.K * 9 // 8
        b_len = args.N * args.K * 9 // 16
    else:
        src = gds.generate_4k_sparse_w2_vshare(args.M, args.N, args.K, args.m_blk, args.k_blk, args.name)
        a_len = args.M * args.K * 11 // 16
        b_len = args.N * args.K * 17 // 32
    c_len = args.M * args.N * 2
    loom_p = WORK / f"{args.name}.loom"
    elf_p = WORK / f"{args.name}.xdna"
    loom_p.write_text(src)
    print(f"generated {loom_p} ({len(src)} B); a_len={a_len} b_len={b_len} c_len={c_len}", flush=True)
    t0 = time.time()
    compile_loom(loom_p, elf_p)
    print(f"  compile took {time.time()-t0:.1f}s", flush=True)

    hal = load_hal()
    ctx = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert ctx, "open failed"
    ex = hal.nc16_xdna_load_elf(ctx, str(elf_p).encode())
    assert ex, f"load_elf failed: {hal.nc16_xdna_last_error()}"
    kn = hal.nc16_xdna_lookup_kernel(ctx, ex, args.name.encode())
    assert kn, f"lookup failed: {hal.nc16_xdna_last_error()}"

    def alloc(nb):
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, nb, 64, ctypes.byref(p))
        assert b, f"alloc {nb} failed: {hal.nc16_xdna_last_error()}"
        n8 = min(nb, 1 << 20)
        pat = bytes((i * 7 + 13) & 0xFF for i in range(256)) * (n8 // 256 + 1)
        ctypes.memmove(p.value, pat[:n8], n8)
        return b, p

    ba, pa = alloc(a_len)
    b0, p0 = alloc(b_len)
    b1, p1 = alloc(b_len)
    bc, pc = alloc(c_len)
    bufs = (ctypes.c_void_p * 4)(ba, b0, b1, bc)
    offs = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
    lens = (ctypes.c_uint64 * 4)(a_len, b_len, b_len, c_len)
    flags = (ctypes.c_uint32 * 4)(1, 1, 1, 2)

    def submit():
        s = ctypes.c_uint64(0)
        rc = hal.nc16_xdna_dispatch_async(ctx, kn, bufs, offs, lens, flags, 4, 0, ctypes.byref(s))
        assert rc == 0, f"dispatch_async failed: {hal.nc16_xdna_last_error()}"
        return s.value

    for _ in range(2):
        s = submit()
        assert hal.nc16_xdna_wait_signal(ctx, s) == 0

    inflight = []
    t0 = time.time()
    for i in range(args.ndisp):
        if len(inflight) >= args.qd:
            old = inflight.pop(0)
            assert hal.nc16_xdna_wait_signal(ctx, old) == 0
        inflight.append(submit())
    last = inflight[-1]
    assert hal.nc16_xdna_wait_signal(ctx, last) == 0
    dt = time.time() - t0

    flops = 2.0 * args.M * args.N * args.K
    tf = args.ndisp * flops / (dt * 1e12)
    print(f"RESULT {args.name}: {args.ndisp} disp in {dt*1e3:.1f} ms -> "
          f"{dt*1e3/args.ndisp:.3f} ms/disp, {tf:.2f} TF", flush=True)

    for b in (ba, b0, b1, bc):
        hal.nc16_xdna_free_buffer(ctx, b)
    hal.nc16_xdna_unload_elf(ctx, ex)
    hal.nc16_xdna_close(ctx)


if __name__ == "__main__":
    main()
