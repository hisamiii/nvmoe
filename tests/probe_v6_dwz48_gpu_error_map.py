#!/usr/bin/env python3
"""Scratch: localize the DWZ-48 GPU error structure for one tensor.

Same setup as tests/test_v6_gpu_dense.py section 2, but instead of a single
max-err it reports WHERE the wrong outputs are:
  - count of wrong outputs (|err| > 2e-4)
  - their index ranges, collapsed into the 12x4x64 quad/lane structure the
    kernel stores partials in (n = 12 quads * 4 cols * 64 lanes)
  - per-k-split isolation: rerun with x zeroed outside one 1/128 k-slice
"""
from __future__ import annotations

import ctypes
import sys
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
TOL = 2e-4
CODEC_DWZ48 = v6.NC16_CODEC_BF16_DWZ48


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def desc_from_view(v):
    import engine.runtime_bridge as rbm
    d = rbm.Nc16DenseLinDesc()
    return d


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "layers.14.shared_experts.w2.weight"
    arc = Nc16Archive(MODEL, use_o_direct=False)
    hal = rb.LoomGpuHal()
    dense_buf, views, lut_views = arc.load_dense_into_hal(
        hal, max_dense_gib=6.0, exclude_tensors={"output.weight"})

    lut_off_arr = (ctypes.c_uint64 * 192)()
    for tid, (_b, off) in lut_views.items():
        lut_off_arr[int(tid)] = int(off)

    kern = rb.Nc16DecodeKernels()
    for tag, fname, pairs in (
        ("dwz", "nc16_dense_w2_zskip.hsaco", [("nc16_dwz48_w2_zskip", "nc16_dwz48_w2_zskip")]),
        ("k1d", "nc16_k1_dense.hsaco", [("nc16_k1_ksplit_combine", "k1_ksplit_combine")]),
    ):
        hal.load_hsaco(tag, HSACO / fname)
        for sym, field in pairs:
            setattr(kern, field, ctypes.c_void_p(int(hal.lookup_kernel(tag, sym))))

    probe = rb.load_decode_lib()
    pctx = probe.nc16_decode_v6_probe_ctx(
        ctypes.c_void_p(hal._handle), ctypes.c_void_p(dense_buf.handle),
        lut_off_arr, 192, ctypes.byref(kern))

    v = views[name]
    n, k = int(v.shape[0]), int(v.shape[1])
    print(f"{name} [{n}x{k}] codec={int(v.codec)}")
    src = v6.SafetensorsIndex(str(SRC))
    raw = src.read_bytes(name)
    w = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(n, k)

    # ---- reference descriptor construction, copied from the test helper ----
    sys.path.insert(0, str(REPO / "tests"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("tvd", REPO / "tests" / "test_v6_gpu_dense.py")
    tvd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tvd)

    def run(x):
        y = np.zeros(n, dtype=np.float32)
        d = tvd.desc_from_view(v)
        rc = probe.nc16_decode_v6_dense_probe(
            pctx, ctypes.byref(d), x.ctypes.data_as(ctypes.c_void_p), 1,
            y.ctypes.data_as(ctypes.c_void_p), n, 0)
        if rc != 0:
            print("probe rc", rc, probe.nc16_decode_last_error().decode()[:200])
            return None
        return y

    rng = np.random.default_rng(20261226)
    x = rng.standard_normal(k, dtype=np.float32)
    y = run(x)
    y_ref = w @ x
    err = np.abs(y - y_ref)
    bad = err > TOL
    print(f"all-columns: max|err|={err.max():.3e} bad_outputs={int(bad.sum())}/{n}")
    if bad.any():
        idx = np.nonzero(bad)[0]
        q = idx // 256
        print(f"  bad output quad histogram (idx//256): {np.bincount(q, minlength=12).tolist()}")
        print(f"  first 12 bad idx: {idx[:12].tolist()}")
        print(f"  bad sub-position (idx%256) max: {int((idx % 256).max())}")

    # ---- k-split isolation: activate one 1/128 slice of k at a time ----
    ks = 128
    k_per = (k + ks - 1) // ks
    worst = []
    for s in range(ks):
        xs = np.zeros(k, dtype=np.float32)
        lo = s * k_per
        hi = min(lo + k_per, k)
        if lo >= k:
            break
        xs[lo:hi] = x[lo:hi]
        ys = run(xs)
        if ys is None:
            break
        ref = w[:, lo:hi] @ x[lo:hi]
        e = float(np.max(np.abs(ys - ref)))
        if e > TOL:
            worst.append((s, lo, hi, e))
    print(f"k-split scan: bad_splits={len(worst)}")
    for s, lo, hi, e in worst[:20]:
        print(f"  split {s:3d} k[{lo}:{hi}] max|err|={e:.3e}")
    src.close()
    hal.close()
    arc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
