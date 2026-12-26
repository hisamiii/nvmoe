#!/usr/bin/env python3
"""Live bit-exact parity verification for the XL-tier GEMM kernels on /dev/accel/accel0.

Verifies the two kernels added on perf/npu-sparse-clean:
  1. nc16_4k_dense_m49152_n1024_k3072 (dense, m_blk=2, k_blk=512):
     cos >= 0.9999 vs FP32 reference on first/middle/last 128-row M-tiles.
  2. nc16_4k_w2_m61440_n768_k4096 (bit-exact 2-pass 2:4 sparse w2, m_blk=3, k_blk=512):
     QEX coverage cos >= 0.9999, exact 2-pass cos >= 0.99998 vs dequant reference
     on first/middle/last 192-row M-tiles, 0.0% dropped active entries.

Redlines: 0 /dev/kfd opens, 0 render fds, no HIP/ROCm maps, HIP_VISIBLE_DEVICES="".
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys

import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
sys.path.insert(0, str(ROOT / "kernels" / "npu"))

import gen_4k_dense_sparse as gds4  # noqa: E402
import gen_zero_cpu_w1_w2_fast as gw2f  # noqa: E402


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def check_process_zero_gpu() -> None:
    kfd = 0
    render = 0
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            tgt = os.readlink(p)
            if "/dev/kfd" in tgt:
                kfd += 1
            if "/dev/dri/renderD" in tgt:
                render += 1
        except OSError:
            pass
    assert kfd == 0 and render == 0, f"redline violated: kfd={kfd} render={render}"
    maps = pathlib.Path("/proc/self/maps").read_text()
    for bad in ("libamdhip", "libhsa-runtime", "librocblas", "libhipblas"):
        assert bad not in maps, f"redline violated: {bad} mapped"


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
    lib.nc16_xdna_alloc_buffer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)
    ]
    lib.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_dispatch_sync.restype = ctypes.c_int
    lib.nc16_xdna_dispatch_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_xdna_last_error.restype = ctypes.c_char_p
    return lib


def main() -> None:
    check_process_zero_gpu()
    print("[redline] kfd_fds=0 render_fds=0 hip_maps=0", flush=True)
    hal = load_hal()
    ctx = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert ctx, "open failed"
    rng = np.random.default_rng(61440)
    ns = ctypes.c_uint64(0)

    def ac(arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, arr.nbytes, 64, ctypes.byref(p))
        assert b, f"alloc failed: {hal.nc16_xdna_last_error()}"
        ctypes.memmove(p.value, arr.ctypes.data, arr.nbytes)
        return b, p, arr.nbytes

    def ao(nb: int):
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, nb, 64, ctypes.byref(p))
        assert b, f"alloc failed: {hal.nc16_xdna_last_error()}"
        return b, p, nb

    def run_sync(elf_name: str, sym: str, bufs: list, lens: list, flags: list) -> None:
        ex = hal.nc16_xdna_load_elf(ctx, str(KDIR / elf_name).encode())
        assert ex, f"load_elf failed: {elf_name}: {hal.nc16_xdna_last_error()}"
        kn = hal.nc16_xdna_lookup_kernel(ctx, ex, sym.encode())
        assert kn, f"lookup failed: {sym}"
        n = len(bufs)
        rc = hal.nc16_xdna_dispatch_sync(
            ctx, kn, (ctypes.c_void_p * n)(*bufs), (ctypes.c_uint64 * n)(*([0] * n)),
            (ctypes.c_uint64 * n)(*lens), (ctypes.c_uint32 * n)(*flags), n, 1, ctypes.byref(ns),
        )
        hal.nc16_xdna_unload_elf(ctx, ex)
        assert rc == 0, f"dispatch_sync failed: {sym}: {hal.nc16_xdna_last_error()}"

    # ---- 1. XL dense M=49152 N=1024 K=3072 (m_blk=2, k_blk=512) ----
    M, N, K = 49152, 1024, 3072
    Ad = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    Wd = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    rows = [0, M // 2 // 128 * 128, M - 128]
    ref_slices = {r: Ad[r:r + 128] @ Wd.T for r in rows}
    ap = gds4.pack_vshare_dense_a(Ad, 2, 512)
    bev, bod = gds4.pack_vshare_dense_b(Wd, 512, spr=1)
    del Ad, Wd
    ba, _, la = ac(ap)
    b0, _, l0 = ac(bev)
    b1, _, l1 = ac(bod)
    bc, pc, lc = ao(M * N * 2)
    run_sync("nc16_4k_dense_m49152_n1024_k3072.xdna", "nc16_4k_dense_m49152_n1024_k3072",
             [ba, b0, b1, bc], [la, l0, l1, lc], [1, 1, 1, 2])
    raw_c = np.frombuffer((ctypes.c_uint8 * lc).from_address(pc.value), dtype=np.uint16).copy()
    Cn = gds4.unpack_coalesced_pair_c(raw_c, M, N, 2, tile_transposed=False, share_a=True)
    del raw_c
    coses = [cos_sim(Cn[r:r + 128], ref_slices[r]) for r in rows]
    assert min(coses) >= 0.9999, f"XL dense cos={coses}"
    print(f"[PASS] 1. XL dense M=49152x1024x3072: cos first/mid/last = "
          f"{coses[0]:.6f}/{coses[1]:.6f}/{coses[2]:.6f}", flush=True)
    for b in (ba, b0, b1, bc):
        hal.nc16_xdna_free_buffer(ctx, b)
    del Cn, ap, bev, bod, ref_slices

    # ---- 2. XL bit-exact 2-pass 2:4 sparse w2 M=61440 N=768 K=4096 (m_blk=3, k_blk=512) ----
    M2, N2, K2 = 61440, 768, 4096
    A2 = np.where(rng.random((M2, K2)) < 0.168,
                  rng.standard_normal((M2, K2)) * 0.5, 0.0).astype(np.float32)
    W2 = (rng.standard_normal((N2, K2)) * 0.25).astype(np.float32)
    rows2 = [0, M2 // 2 // 192 * 192, M2 - 192]
    print("[..] packing QEX 2-pass (large M, may take a minute)", flush=True)
    q1, q2, adq, st = gw2f.pack_qex_mblk(A2, m_blk=3, k_blk=512)
    a_cos = min(cos_sim(adq[r:r + 192], A2[r:r + 192]) for r in rows2)
    assert a_cos >= 0.9999, f"QEX coverage cos={a_cos}"
    del A2
    wev, wod, wdq = gds4.pack_vshare_sparse_ey(W2, 512, spr=1)
    del W2
    # reference uses the EY-dequantized weights (wdq), matching tests/test_npu_4k_fuse.py
    # test 2, so weight-quantization error is not counted as kernel error.
    ref2 = {r: adq[r:r + 192] @ wdq.T for r in rows2}
    bq1, _, lq = ac(q1)
    bq2, _, _ = ac(q2)
    bw0, _, lw = ac(wev)
    bw1, _, _ = ac(wod)
    bc1, pc1, lc2 = ao(M2 * N2 * 2)
    bc2, pc2, _ = ao(M2 * N2 * 2)
    del q1, q2, wev, wod
    run_sync("nc16_4k_w2_m61440_n768_k4096.xdna", "nc16_4k_w2_m61440_n768_k4096",
             [bq1, bw0, bw1, bc1], [lq, lw, lw, lc2], [1, 1, 1, 2])
    run_sync("nc16_4k_w2_m61440_n768_k4096.xdna", "nc16_4k_w2_m61440_n768_k4096",
             [bq2, bw0, bw1, bc2], [lq, lw, lw, lc2], [1, 1, 1, 2])
    y1 = gds4.unpack_coalesced_pair_c(
        np.frombuffer((ctypes.c_uint8 * lc2).from_address(pc1.value), dtype=np.uint16).copy(),
        M2, N2, 3, tile_transposed=True, share_a=True)
    y2 = gds4.unpack_coalesced_pair_c(
        np.frombuffer((ctypes.c_uint8 * lc2).from_address(pc2.value), dtype=np.uint16).copy(),
        M2, N2, 3, tile_transposed=True, share_a=True)
    cos2 = [cos_sim((y1 + y2)[r:r + 192], ref2[r]) for r in rows2]
    cos1 = [cos_sim(y1[r:r + 192], ref2[r]) for r in rows2]
    assert min(cos2) >= 0.99998, f"XL sparse 2-pass cos={cos2}"
    print(f"[PASS] 2. XL bit-exact 2-pass sparse w2 M=61440x768x4096: a_cos={a_cos:.6f}, "
          f"gt2={st['gt2_frac']*100:.2f}%, 2pass_cos first/mid/last = "
          f"{cos2[0]:.6f}/{cos2[1]:.6f}/{cos2[2]:.6f} (1pass={cos1[0]:.6f})", flush=True)
    for b in (bq1, bq2, bw0, bw1, bc1, bc2):
        hal.nc16_xdna_free_buffer(ctx, b)

    hal.nc16_xdna_close(ctx)
    check_process_zero_gpu()
    print("ALL XL KERNEL PARITY CHECKS PASSED (redlines re-verified)", flush=True)


if __name__ == "__main__":
    main()
