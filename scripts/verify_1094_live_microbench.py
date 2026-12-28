#!/usr/bin/env python3
"""Live /dev/accel/accel0 silicon microbench for #1094 32-core AIE2P decoders.

Fixed-work timing (kernel instruction count is data-independent for W1/W2 and
for SHK2 once n_k64 is set in the row header). Strictly xdna://, zero /dev/kfd.
"""
from __future__ import annotations
import os, pathlib, statistics, sys, time
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kernels" / "npu"))
import numpy as np
from engine.npu_prefill import XdnaNpuHal, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE
import gen_v7_huf_pair_w1_fast as gw1
import gen_v7_huf_pair_w2_fast as gw2
import gen_v7_shk2_dense_fast as gshk

KDIR = ROOT / "runtime" / "build" / "npu_kernels"


def main() -> int:
    hal = XdnaNpuHal(device_uri="xdna://0?columns=8", require_gpu_idle=True)
    try:
        def time_kernel(kh, bufs, acc, lens, iters=20):
            hal.dispatch_sync(kh, bufs, access_flags=acc, lengths=lens)
            wts, ns = [], []
            for _ in range(iters):
                t0 = time.perf_counter()
                en = hal.dispatch_sync(kh, bufs, access_flags=acc, lengths=lens)
                wts.append((time.perf_counter() - t0) * 1e3)
                ns.append(en / 1e6)
            return statistics.median(wts), min(wts), statistics.median(ns), min(ns)

        kh_w1 = hal.load_kernel(KDIR / "nc16_v7_huf_pair_w1_fast.xdna", "nc16_v7_huf_pair_w1_fast")
        lut = np.zeros((2, 4096), dtype=np.uint32)
        lut[:] = np.uint32((0xF8 << 24) | (8 << 16) | (1 << 8) | 1)
        b_lut = hal.get_scratch_buffer("w1_lut", gw1.W1_LUT_BYTES)
        b_lut.write_bytes(lut.view(np.uint8))
        p_bytes = 8 * 2 * gw1.W1_STRIPS_PER_CORE * gw1.W1_STRIP_IN_BYTES
        b_p0 = hal.get_scratch_buffer("w1_p0", p_bytes)
        b_p1 = hal.get_scratch_buffer("w1_p1", p_bytes)
        b_out = hal.get_scratch_buffer("w1_out", gw1.W1_GEMM_B_BYTES)
        wk, wmin, dk, dmin = time_kernel(
            kh_w1, [b_lut, b_p0, b_p1, b_out],
            [XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
            [gw1.W1_LUT_BYTES, p_bytes, p_bytes, gw1.W1_GEMM_B_BYTES])
        print(f"[LIVE] nc16_v7_huf_pair_w1_fast: dev med={dk:.3f} min={dmin:.3f} ms/expert "
              f"wall med={wk:.3f} min={wmin:.3f} ms/expert (vs 2.147 ms #1092 CPU single-thread ref)")

        kh_w2 = hal.load_kernel(KDIR / "nc16_v7_huf_pair_w2_fast.xdna", "nc16_v7_huf_pair_w2_fast")
        w2_p_bytes = 8 * 2 * gw2.W2_STEP8_PER_CORE * gw2.W2_STEP8_IN_BYTES
        b_w2_p0 = hal.get_scratch_buffer("w2_p0", w2_p_bytes)
        b_w2_p1 = hal.get_scratch_buffer("w2_p1", w2_p_bytes)
        b_w2_out = hal.get_scratch_buffer("w2_out", gw2.W2_GEMM_B_ACTIVE_BYTES)
        wk, wmin, dk, dmin = time_kernel(
            kh_w2, [b_lut, b_w2_p0, b_w2_p1, b_w2_out],
            [XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
            [gw2.W2_LUT_BYTES, w2_p_bytes, w2_p_bytes, gw2.W2_GEMM_B_ACTIVE_BYTES])
        print(f"[LIVE] nc16_v7_huf_pair_w2_fast: dev med={dk:.3f} min={dmin:.3f} ms/expert "
              f"wall med={wk:.3f} min={wmin:.3f} ms/expert")

        kh_shk = hal.load_kernel(KDIR / "nc16_v7_shk2_dense_fast.xdna", "nc16_v7_shk2_dense_fast")
        n_waves = gshk.SHK2_WAVES_PER_DISPATCH
        shk_p_bytes = 8 * 2 * n_waves * gshk.SHK2_ROW_IN_BYTES
        shk_o_bytes = 32 * n_waves * gshk.SHK2_ROW_OUT_BYTES
        b_slut = hal.get_scratch_buffer("shk_lut", gshk.SHK2_LUT_BYTES)
        sl = np.zeros(2048, dtype=np.uint32)
        sl[:] = np.uint32((6 << 16) | 0x7FF)
        b_slut.write_bytes(sl.view(np.uint8))
        b_sp0 = hal.get_scratch_buffer("shk_p0", shk_p_bytes)
        b_sp1 = hal.get_scratch_buffer("shk_p1", shk_p_bytes)
        b_sout = hal.get_scratch_buffer("shk_out", shk_o_bytes)
        for buf in (b_sp0, b_sp1):
            raw = buf.u8()
            for i in range(8 * 2 * n_waves):
                off = i * gshk.SHK2_ROW_IN_BYTES
                hdr = np.zeros(16, dtype=np.uint32)
                hdr[4] = 0x80
                hdr[5] = 48
                raw[off:off + 64] = hdr.view(np.uint8)
        acc = [XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE]
        lens = [gshk.SHK2_LUT_BYTES, shk_p_bytes, shk_p_bytes, shk_o_bytes]
        wk1, w1min, dk1, dmin1 = time_kernel(kh_shk, [b_slut, b_sp0, b_sp1, b_sout], acc, lens)
        print(f"[LIVE] nc16_v7_shk2_dense_fast 512x3072 (16 waves, 1 disp): dev med={dk1:.3f} min={dmin1:.3f} ms "
              f"wall med={wk1:.3f} min={w1min:.3f} ms")
        for N in (1024, 4096):
            nd = N // 512
            wts, ns = [], []
            for _ in range(10):
                t0 = time.perf_counter()
                tot_ns = 0
                for _d in range(nd):
                    tot_ns += hal.dispatch_sync(kh_shk, [b_slut, b_sp0, b_sp1, b_sout],
                                                access_flags=acc, lengths=lens)
                wts.append((time.perf_counter() - t0) * 1e3)
                ns.append(tot_ns / 1e6)
            print(f"[LIVE] nc16_v7_shk2_dense_fast {N}x3072 ({nd} dispatches): dev med={statistics.median(ns):.3f} ms "
                  f"wall med={statistics.median(wts):.3f} ms")
    finally:
        hal.close()
    fds = {}
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            t = os.readlink(p)
        except OSError:
            continue
        if "/dev/kfd" in t or "/dev/accel" in t:
            fds[str(p)] = t
    if fds:
        print(f"ERROR: leaked device FDs after close: {fds}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
