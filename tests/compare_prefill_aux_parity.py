#!/usr/bin/env python3
"""A/B parity check for the CPU auxiliary ops in libnc16_v7_npu_repack.

Why this exists
---------------
The prefill host-side aux kernels (head-conv read/write, RMSNorm, bf16->hc
add-write, clamped_relu2, router top-10) were vectorised with AVX-512 in
commit 032c776.  Those are on the hot path of every v7 prefill, so the change
is only acceptable if it is *bit-exact* against the previous implementation --
not merely "close".

This script loads two builds of the shared library and compares their outputs
as raw uint32 patterns, so a 1-ULP drift is reported as a failure instead of
hiding inside an `allclose` tolerance.

Usage
-----
    # 1. build the current tree (produces the "new" library)
    cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release -G Ninja
    ninja -C runtime/build nc16_v7_npu_repack

    # 2. produce a baseline library from the commit you want to compare against
    git worktree add --detach /tmp/nc16_base <ref-before-the-change>
    cmake -S /tmp/nc16_base/runtime -B /tmp/nc16_base/runtime/build \
          -DCMAKE_BUILD_TYPE=Release -G Ninja
    ninja -C /tmp/nc16_base/runtime/build nc16_v7_npu_repack

    # 3. compare
    python3 tests/compare_prefill_aux_parity.py \
        --baseline /tmp/nc16_base/runtime/build/libnc16_v7_npu_repack.so \
        --candidate runtime/build/libnc16_v7_npu_repack.so

Exit code is 0 only if every op is bit-exact (router top-10 ids exact, and its
fp32 weights within 1e-6 relative, because tie-breaking reorders the sum).

The libraries are only opened for CPU-side calls; this never touches
/dev/kfd or /dev/accel/accel0, so it is safe to run while another process owns
the GPU/NPU.
"""

from __future__ import annotations

import argparse
import ctypes
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "nemochonk-nano-95b-mxfp4-v7.nc16"
DEFAULT_CANDIDATE = REPO_ROOT / "runtime" / "build" / "libnc16_v7_npu_repack.so"

# Tolerance for the router's fp32 top-k weights. Reordering equal-scoring
# experts changes fp32 addition order, so exact equality is not required there;
# the selected expert ids must still match exactly.
ROUTER_W_REL_TOL = 1e-6

f32 = np.float32


class Lib:
    """Thin wrapper binding just the entry points this script exercises."""

    def __init__(self, path: pathlib.Path, model: str | pathlib.Path,
                 threads: int = 8) -> None:
        self.path = pathlib.Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"library not found: {self.path}")
        self.lib = ctypes.CDLL(str(self.path))
        p = ctypes.POINTER(ctypes.c_float)
        self.p = p

        self.lib.nc16_v7_repack_open.restype = ctypes.c_void_p
        self.lib.nc16_v7_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.nc16_v7_repack_close.argtypes = [ctypes.c_void_p]

        self.lib.nc16_v7_hc_read_rmsnorm_f32.argtypes = [
            ctypes.c_void_p, p, p, p, ctypes.c_uint32, ctypes.c_float, p,
        ]
        self.lib.nc16_v7_hc_read_rmsnorm_f32.restype = ctypes.c_int

        self.lib.nc16_v7_hc_write_f32.argtypes = [
            ctypes.c_void_p, p, p, p, p, ctypes.c_uint32, ctypes.c_float,
        ]
        self.lib.nc16_v7_hc_write_f32.restype = ctypes.c_int

        self.lib.nc16_v7_hc_write_read_rmsnorm_f32.argtypes = [
            ctypes.c_void_p, p, p, p, p, p, p,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_float, p,
        ]
        self.lib.nc16_v7_hc_write_read_rmsnorm_f32.restype = ctypes.c_int

        self.lib.nc16_v7_clamped_relu2_f32.argtypes = [
            ctypes.c_void_p, p, ctypes.c_size_t, ctypes.c_float,
        ]
        self.lib.nc16_v7_clamped_relu2_f32.restype = ctypes.c_int

        self.lib.nc16_v7_rmsnorm_bf16_f32.argtypes = [
            ctypes.c_void_p, p, p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, p,
        ]
        self.lib.nc16_v7_rmsnorm_bf16_f32.restype = ctypes.c_int

        self.lib.nc16_v7_bf16_add_hc_write_f32.argtypes = [
            ctypes.c_void_p, p, p, p, p, p, ctypes.c_uint32, ctypes.c_float,
        ]
        self.lib.nc16_v7_bf16_add_hc_write_f32.restype = ctypes.c_int

        self.lib.nc16_v7_router_top10_f32.argtypes = [
            ctypes.c_void_p, p, p, ctypes.c_uint32, ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32), p,
        ]
        self.lib.nc16_v7_router_top10_f32.restype = ctypes.c_int

        self.ctx = self.lib.nc16_v7_repack_open(str(model).encode("utf-8"), threads)
        if not self.ctx:
            raise RuntimeError(f"nc16_v7_repack_open failed for {model!r}")

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.nc16_v7_repack_close(self.ctx)
            self.ctx = None


def _fp(arr: np.ndarray, lib: Lib):
    return arr.ctypes.data_as(lib.p)


def bit_exact(a: np.ndarray, b: np.ndarray) -> bool:
    """True only if a and b are byte-identical as fp32 bit patterns."""
    return bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=pathlib.Path, required=True,
                    help="pre-change libnc16_v7_npu_repack.so")
    ap.add_argument("--candidate", type=pathlib.Path, default=DEFAULT_CANDIDATE,
                    help="post-change libnc16_v7_npu_repack.so (default: runtime/build)")
    ap.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL,
                    help="v7 .nc16 archive (opened read-only)")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)

    if not args.model.is_file():
        print(f"error: model archive not found: {args.model}", file=sys.stderr)
        return 2

    model = str(args.model)
    old = Lib(args.baseline, model)
    new = Lib(args.candidate, model)

    rng = np.random.default_rng(args.seed)
    failures: list[str] = []

    def report(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name:34} {detail}")
        if not ok:
            failures.append(name)

    try:
        n_layers, hidden = 37, 3072
        streams = rng.standard_normal((n_layers, 3, hidden)).astype(f32)
        read_l = (rng.standard_normal(3).astype(f32) * 2)
        norm_w = (1 + 0.1 * rng.standard_normal(hidden)).astype(f32)
        rms_eps = f32(1e-5)
        upd = rng.standard_normal((n_layers, hidden)).astype(f32)
        wl = rng.standard_normal(3).astype(f32) * 2
        rtl = rng.standard_normal(3).astype(f32) * 2

        # --- head-conv read + rmsnorm -------------------------------------
        def call_hc_read(lb: Lib) -> np.ndarray:
            out = np.empty((n_layers, hidden), dtype=f32)
            rc = lb.lib.nc16_v7_hc_read_rmsnorm_f32(
                lb.ctx, _fp(streams, lb), _fp(read_l, lb), _fp(norm_w, lb),
                n_layers, rms_eps, _fp(out, lb))
            assert rc == 0, f"hc_read rc={rc}"
            return out

        a, b = call_hc_read(old), call_hc_read(new)
        report("hc_read_rmsnorm", bit_exact(a, b),
               f"maxdiff={float(np.max(np.abs(a - b))):.3e}")

        # --- head-conv write ----------------------------------------------
        def call_hc_write(lb: Lib) -> np.ndarray:
            st = streams.copy()
            rc = lb.lib.nc16_v7_hc_write_f32(
                lb.ctx, _fp(st, lb), _fp(upd, lb), _fp(wl, lb), _fp(rtl, lb),
                n_layers, f32(0.1))
            assert rc == 0, f"hc_write rc={rc}"
            return st

        a, b = call_hc_write(old), call_hc_write(new)
        report("hc_write", bit_exact(a, b),
               f"maxdiff={float(np.max(np.abs(a - b))):.3e}")

        # --- fused write + read --------------------------------------------
        def call_hc_wr(lb: Lib):
            st = streams.copy()
            out = np.empty((n_layers, hidden), dtype=f32)
            rc = lb.lib.nc16_v7_hc_write_read_rmsnorm_f32(
                lb.ctx, _fp(st, lb), _fp(upd, lb), _fp(wl, lb), _fp(rtl, lb),
                _fp(read_l, lb), _fp(norm_w, lb), n_layers, f32(0.1), rms_eps,
                _fp(out, lb))
            assert rc == 0, f"hc_wr rc={rc}"
            return st, out

        (so, oo), (sn, on) = call_hc_wr(old), call_hc_wr(new)
        report("hc_write_read streams", bit_exact(so, sn),
               f"maxdiff={float(np.max(np.abs(so - sn))):.3e}")
        report("hc_write_read norm", bit_exact(oo, on),
               f"maxdiff={float(np.max(np.abs(oo - on))):.3e}")

        # --- clamped_relu2 --------------------------------------------------
        x = (rng.standard_normal(100_003).astype(f32) * 5)

        def call_cr(lb: Lib) -> np.ndarray:
            buf = x.copy()
            rc = lb.lib.nc16_v7_clamped_relu2_f32(lb.ctx, _fp(buf, lb), buf.size, f32(16.0))
            assert rc == 0, f"clamped_relu2 rc={rc}"
            return buf

        a, b = call_cr(old), call_cr(new)
        report("clamped_relu2", bit_exact(a, b),
               f"maxdiff={float(np.max(np.abs(a - b))):.3e}")

        # --- rmsnorm_bf16 ---------------------------------------------------
        x2 = rng.standard_normal((n_layers, hidden)).astype(f32)

        def call_rmsnorm(lb: Lib) -> np.ndarray:
            out = np.empty_like(x2)
            rc = lb.lib.nc16_v7_rmsnorm_bf16_f32(
                lb.ctx, _fp(x2, lb), _fp(norm_w, lb), n_layers, hidden,
                rms_eps, _fp(out, lb))
            assert rc == 0, f"rmsnorm_bf16 rc={rc}"
            return out

        a, b = call_rmsnorm(old), call_rmsnorm(new)
        report("rmsnorm_bf16", bit_exact(a, b),
               f"maxdiff={float(np.max(np.abs(a - b))):.3e}")

        # --- bf16 add + hc write --------------------------------------------
        up_a = rng.standard_normal((n_layers, hidden)).astype(f32)
        up_b = rng.standard_normal((n_layers, hidden)).astype(f32)

        def call_add(lb: Lib) -> np.ndarray:
            st = streams.copy()
            rc = lb.lib.nc16_v7_bf16_add_hc_write_f32(
                lb.ctx, _fp(st, lb), _fp(up_a, lb), _fp(up_b, lb),
                _fp(wl, lb), _fp(rtl, lb), n_layers, f32(0.1))
            assert rc == 0, f"bf16_add_hc_write rc={rc}"
            return st

        a, b = call_add(old), call_add(new)
        report("bf16_add_hc_write", bit_exact(a, b),
               f"maxdiff={float(np.max(np.abs(a - b))):.3e}")

        # --- router top-10 ---------------------------------------------------
        n_rows, n_experts = 64, 512
        logits = (rng.standard_normal((n_rows, n_experts)).astype(f32) * 2)
        biases = (rng.standard_normal(n_experts).astype(f32) * 0.1)

        def call_router(lb: Lib, lg: np.ndarray, bi: np.ndarray):
            ids = np.empty((lg.shape[0], 10), dtype=np.int32)
            wts = np.empty((lg.shape[0], 10), dtype=f32)
            rc = lb.lib.nc16_v7_router_top10_f32(
                lb.ctx, _fp(lg, lb), _fp(bi, lb), lg.shape[0], f32(3.16),
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), _fp(wts, lb))
            assert rc == 0, f"router rc={rc}"
            return ids, wts

        io_, wo_ = call_router(old, logits, biases)
        in_, wn_ = call_router(new, logits, biases)
        rel = float(np.max(np.abs(wo_ - wn_) / (np.abs(wo_) + 1e-9)))
        report("router_top10 ids", bool(np.array_equal(io_, in_)), "exact")
        report("router_top10 weights", rel <= ROUTER_W_REL_TOL,
               f"maxabs={float(np.max(np.abs(wo_ - wn_))):.3e} rel={rel:.3e}")

        # --- router tie-breaking (all-zero logits => all experts tie) --------
        zeros = np.zeros((2, n_experts), dtype=f32)
        zb = np.zeros(n_experts, dtype=f32)
        io_, wo_ = call_router(old, zeros, zb)
        in_, wn_ = call_router(new, zeros, zb)
        report("router_top10 ties", bool(np.array_equal(io_, in_)),
               f"exact, w maxabs={float(np.max(np.abs(wo_ - wn_))):.3e}")

    finally:
        old.close()
        new.close()

    print()
    if failures:
        print(f"FAILED: {len(failures)} op(s) not bit-exact: {', '.join(failures)}")
        return 1
    print("OK: all auxiliary ops bit-exact against baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
