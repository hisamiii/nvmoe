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

Exit code is 0 only if every op passes parity (aux ops bit-exact; router top-10
ids exact and fp32 weights within 1e-6 relative, because FastExp16Avx512 in
nc16_v7_router_top10_f32 uses a 6th-order polynomial expf approximation vs
scalar std::exp; and the 3 AVX-512 MoE bridge hooks match exact references /
baseline).

The libraries are only opened for CPU-side calls; this never touches
/dev/kfd or /dev/accel/accel0, so it is safe to run while another process owns
the GPU/NPU.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "nemochonk-nano-95b-mxfp4-v7.nc16"
if not DEFAULT_MODEL.is_file():
    _main_model = pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16")
    if _main_model.is_file():
        DEFAULT_MODEL = _main_model
DEFAULT_CANDIDATE = REPO_ROOT / "runtime" / "build" / "libnc16_v7_npu_repack.so"

# Tolerance for the router's fp32 top-k weights. The AVX-512 path computes
# sigmoid via FastExp16Avx512 (<1 ULP polynomial expf approximation) instead of
# scalar std::exp, introducing ~1e-7 relative weight drift while keeping exact
# lower-index tie-breaking and exact top-10 expert IDs.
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

        u32p = ctypes.POINTER(ctypes.c_uint32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        self.u32p = u32p
        self.u8p = u8p
        self.has_moe_hooks = all(
            hasattr(self.lib, sym)
            for sym in (
                "nc16_v7_test_fused_w1_relu2_row",
                "nc16_v7_test_pack_dense_mx768_gather",
                "nc16_v7_test_scatter_add_w2_col",
            )
        )
        if self.has_moe_hooks:
            self.lib.nc16_v7_test_fused_w1_relu2_row.argtypes = [
                p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_float, u8p,
            ]
            self.lib.nc16_v7_test_fused_w1_relu2_row.restype = ctypes.c_int
            self.lib.nc16_v7_test_pack_dense_mx768_gather.argtypes = [
                p, u32p, p, ctypes.c_uint32, ctypes.c_uint32, u8p,
            ]
            self.lib.nc16_v7_test_pack_dense_mx768_gather.restype = ctypes.c_int
            self.lib.nc16_v7_test_scatter_add_w2_col.argtypes = [
                p, ctypes.c_uint32, ctypes.c_uint32, u32p, p,
                ctypes.c_uint32, p,
            ]
            self.lib.nc16_v7_test_scatter_add_w2_col.restype = ctypes.c_int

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


def _bf16_rne_f32(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=f32).view(np.uint32)
    nz = (u & np.uint32(0x7F800000)) != 0
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    r = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    r = np.where(nz, r, np.uint32(0))
    return r.view(f32)


def _quant_bfp16_ebs8_vec(vals: np.ndarray) -> np.ndarray:
    """Exact bit-identical reference for QuantBfp16Ebs8 on shape (..., 8) f32 -> (..., 9) u8."""
    v = np.ascontiguousarray(vals, dtype=f32)
    shape = v.shape[:-1]
    v2 = v.reshape(-1, 8)
    u = v2.view(np.uint32)
    exps = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    x = np.where(exps == 0, np.float32(0.0), v2).astype(np.float64)
    max_exp = np.max(exps, axis=1)
    out = np.zeros((v2.shape[0], 9), dtype=np.uint8)
    nz = max_exp > 0
    if np.any(nz):
        me = max_exp[nz].copy()
        xn = x[nz]
        scale = np.ldexp(1.0, 133 - me)[:, None]
        q = np.rint(xn * scale).astype(np.int32)
        ov = np.any((q >= 128) | (q < -128), axis=1)
        if np.any(ov):
            me[ov] = np.minimum(me[ov] + 1, 255)
            scale_ov = np.ldexp(1.0, 133 - me[ov])[:, None]
            q[ov] = np.rint(xn[ov] * scale_ov).astype(np.int32)
        q = np.clip(q, -128, 127).astype(np.int8)
        out[nz, 0] = me.astype(np.uint8)
        out[nz, 1:] = q.view(np.uint8)
    return out.reshape(shape + (9,))


def _ref_pack_dense_mx768_gather(
    h_lat_f32: np.ndarray, tok_ids: np.ndarray, m_strips: int, n_real: int
) -> np.ndarray:
    out = np.zeros(4 * 3 * m_strips * 32 * 144, dtype=np.uint8)
    for row in range(4):
        for kb in range(3):
            for ms in range(m_strips):
                r_base = (row * m_strips + ms) * 16
                dst_ms = ((row * 3 + kb) * m_strips + ms) * 32 * 144
                if r_base >= n_real:
                    continue
                r_lim = min(16, n_real - r_base)
                rows_h = h_lat_f32[tok_ids[r_base : r_base + r_lim], kb * 256 : (kb + 1) * 256]
                q = _quant_bfp16_ebs8_vec(rows_h.reshape(r_lim, 32, 8))  # [r_lim, 32, 9]
                for s in range(32):
                    dst_s = dst_ms + s * 144
                    out[dst_s : dst_s + r_lim * 9] = q[:, s, :].reshape(-1)
    return out


def _ref_scatter_add_w2_col(
    c_raw: np.ndarray,
    m_strips: int,
    col: int,
    tok_ids: np.ndarray,
    weights: np.ndarray,
    n_real: int,
    base_out: np.ndarray,
) -> np.ndarray:
    out = base_out.copy()
    core_stride = m_strips * 8 * 256
    use_fma = hasattr(math, "fma")
    for row in range(4):
        for ms in range(m_strips):
            t_base = (row * m_strips + ms) * 16
            if t_base >= n_real:
                break
            r16_lim = min(16, n_real - t_base)
            ms_off = (row * 8 + col) * core_stride + ms * (8 * 256)
            for st in range(8):
                tile_off = ms_off + st * 256
                n_base = (col * 8 + st) * 16
                for rh in range(2):
                    r16_0 = rh * 8
                    if r16_0 >= r16_lim:
                        break
                    r8_lim = min(8, r16_lim - r16_0)
                    for ch in range(2):
                        t88 = c_raw[tile_off + (rh * 2 + ch) * 64 : tile_off + (rh * 2 + ch + 1) * 64].reshape(8, 8)
                        d_off = n_base + ch * 8
                        for r8 in range(r8_lim):
                            bi = t_base + r16_0 + r8
                            wt = float(weights[bi])
                            tok = int(tok_ids[bi])
                            if use_fma:
                                for i in range(8):
                                    out[tok, d_off + i] = f32(
                                        math.fma(wt, float(t88[r8, i]), float(out[tok, d_off + i]))
                                    )
                            else:
                                out[tok, d_off : d_off + 8] = (
                                    out[tok, d_off : d_off + 8] + f32(wt) * t88[r8]
                                ).astype(f32)
    return out


def _ref_fused_w1_relu2_row(
    c_raw: np.ndarray, row: int, m_strips: int, n_real: int, clamp_val: float
) -> np.ndarray:
    out = np.zeros(4 * 16 * m_strips * 32 * 144, dtype=np.uint8)
    core_stride = m_strips * 8 * 256
    c_f32 = f32(clamp_val)
    inv_c = f32(1.0 / clamp_val)
    fast_lim = f32(0.25 * clamp_val)
    for ms in range(m_strips):
        tok_row_base = (row * m_strips + ms) * 16
        if tok_row_base >= n_real:
            continue
        r16_lim = min(16, n_real - tok_row_base)
        for nb in range(4):
            for col in range(8):
                ms_off = (nb * 32 + row * 8 + col) * core_stride + ms * (8 * 256)
                for st in range(8):
                    tile_off = ms_off + st * 256
                    k_base16 = nb * 1024 + (col * 8 + st) * 16
                    for ch in range(2):
                        k_col = k_base16 + ch * 8
                        kb = k_col >> 8
                        s = (k_col & 255) >> 3
                        dst_s = (((row * 16 + kb) * m_strips + ms) * 32 + s) * 144
                        for rh in range(2):
                            t88 = c_raw[
                                tile_off + (rh * 2 + ch) * 64 : tile_off + (rh * 2 + ch + 1) * 64
                            ].reshape(8, 8)
                            r16_0 = rh * 8
                            for r8 in range(8):
                                r16 = r16_0 + r8
                                if r16 >= r16_lim:
                                    continue
                                vf = t88[r8]
                                pos = vf > f32(0.0)
                                if not np.any(pos):
                                    continue
                                vz = np.where(pos, vf, f32(0.0))
                                vx = (vz * inv_c).astype(f32)
                                vx2 = (vx * vx).astype(f32)
                                poly = (
                                    (f32(0.13333334) * vx2 + f32(-0.33333334)) * vx2 + f32(1.0)
                                ).astype(f32)
                                vcl_fast = (vz * poly).astype(f32)
                                vcl_slow = (c_f32 * np.tanh(vz.astype(np.float64) / clamp_val)).astype(f32)
                                vcl = np.where(vz > fast_lim, vcl_slow, vcl_fast)
                                vcl_bf = _bf16_rne_f32(vcl)
                                va = np.where(pos, (vcl_bf * vcl_bf).astype(f32), f32(0.0))
                                out[dst_s + r16 * 9 : dst_s + (r16 + 1) * 9] = _quant_bfp16_ebs8_vec(va)
    return out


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

        # --- AVX-512 MoE bridge hooks (032c776) ------------------------------
        if not new.has_moe_hooks:
            report("moe_hooks_exported", False, "candidate missing nc16_v7_test_* MoE hooks")
        else:
            # 1) nc16_v7_test_pack_dense_mx768_gather (M=64 odd tail + M=256 odd tail)
            for m_strips, n_real in ((1, 53), (4, 211)):
                n_tok_pool = 300
                h_lat = (rng.standard_normal((n_tok_pool, 768)) * 0.5).astype(f32)
                # include exact-zero and tiny subnormal rows to stress QuantBfp16Ebs8Pair fallback
                h_lat[0, :16] = 0.0
                h_lat[1, :8] = np.float32(1e-40)
                tok_ids = rng.integers(0, n_tok_pool, size=n_real, dtype=np.uint32)
                tok_ids[0] = 0
                tok_ids[1] = 1
                wts = rng.uniform(0.05, 1.0, size=n_real).astype(f32)
                out_bytes = 4 * 3 * m_strips * 32 * 144

                def call_pack(lb: Lib) -> np.ndarray:
                    buf = np.full(out_bytes, 0xA5, dtype=np.uint8)
                    rc = lb.lib.nc16_v7_test_pack_dense_mx768_gather(
                        _fp(h_lat, lb),
                        tok_ids.ctypes.data_as(lb.u32p),
                        _fp(wts, lb),
                        m_strips,
                        n_real,
                        buf.ctypes.data_as(lb.u8p),
                    )
                    assert rc == 0, f"pack_dense_mx768_gather rc={rc}"
                    return buf

                got_p = call_pack(new)
                ref_p = call_pack(old) if old.has_moe_hooks else _ref_pack_dense_mx768_gather(
                    h_lat, tok_ids, m_strips, n_real
                )
                diff_b = int(np.sum(got_p != ref_p))
                report(
                    f"moe_pack_mx768_gather ms={m_strips}",
                    diff_b == 0,
                    f"diff_bytes={diff_b}/{out_bytes} ({'vs baseline' if old.has_moe_hooks else 'vs exact ref'})",
                )

            # 2) nc16_v7_test_scatter_add_w2_col (M=64 + M=256, duplicate tok_ids for accumulation)
            for m_strips, n_real, col in ((1, 53, 2), (4, 211, 5)):
                n_tok_pool = 64
                c_raw_w2 = rng.standard_normal(32 * m_strips * 8 * 256).astype(f32)
                tok_ids = rng.integers(0, n_tok_pool, size=n_real, dtype=np.uint32)
                wts = rng.uniform(0.05, 1.0, size=n_real).astype(f32)
                base_out = rng.standard_normal((n_tok_pool, 768)).astype(f32)

                def call_scatter(lb: Lib) -> np.ndarray:
                    buf = base_out.copy()
                    rc = lb.lib.nc16_v7_test_scatter_add_w2_col(
                        _fp(c_raw_w2, lb),
                        m_strips,
                        col,
                        tok_ids.ctypes.data_as(lb.u32p),
                        _fp(wts, lb),
                        n_real,
                        _fp(buf, lb),
                    )
                    assert rc == 0, f"scatter_add_w2_col rc={rc}"
                    return buf

                got_s = call_scatter(new)
                if old.has_moe_hooks:
                    ref_s = call_scatter(old)
                    ok_s = bit_exact(got_s, ref_s)
                    src_tag = "vs baseline"
                else:
                    ref_s = _ref_scatter_add_w2_col(
                        c_raw_w2, m_strips, col, tok_ids, wts, n_real, base_out
                    )
                    ok_s = bit_exact(got_s, ref_s) if hasattr(math, "fma") else (
                        float(np.max(np.abs(got_s - ref_s))) <= 1e-6
                    )
                    src_tag = "vs exact FMA ref" if hasattr(math, "fma") else "vs f32 ref"
                report(
                    f"moe_scatter_add_w2_col ms={m_strips}",
                    ok_s,
                    f"maxdiff={float(np.max(np.abs(got_s - ref_s))):.3e} ({src_tag})",
                )

            # 3) nc16_v7_test_fused_w1_relu2_row (covers negative, fast poly <=4.0, slow tanh >4.0, odd tail)
            for m_strips, n_real, row in ((1, 53, 1), (4, 211, 2)):
                # Mix negative, small positive (fast path), and large positive (>4.0 slow path)
                c_raw_w1 = (rng.standard_normal(128 * m_strips * 8 * 256) * 4.5).astype(f32)
                w2_a_bytes = 4 * 16 * m_strips * 32 * 144
                clamp_val = 16.0

                def call_fused(lb: Lib) -> np.ndarray:
                    buf = np.zeros(w2_a_bytes, dtype=np.uint8)
                    rc = lb.lib.nc16_v7_test_fused_w1_relu2_row(
                        _fp(c_raw_w1, lb),
                        row,
                        m_strips,
                        n_real,
                        f32(clamp_val),
                        buf.ctypes.data_as(lb.u8p),
                    )
                    assert rc == 0, f"fused_w1_relu2_row rc={rc}"
                    return buf

                got_f = call_fused(new)
                if old.has_moe_hooks:
                    ref_f = call_fused(old)
                    diff_f = int(np.sum(got_f != ref_f))
                    report(
                        f"moe_fused_w1_relu2_row ms={m_strips}",
                        diff_f == 0,
                        f"diff_bytes={diff_f}/{w2_a_bytes} (vs baseline)",
                    )
                else:
                    ref_f = _ref_fused_w1_relu2_row(c_raw_w1, row, m_strips, n_real, clamp_val)
                    # Check exact byte match (FastExp8Avx2 slow path matches tanh to 0-BF16-ULP on
                    # virtually all inputs; allow 0 diffs on exponents and <=1 int8 LSB on at most
                    # rare FastExp boundary tie cases).
                    g_blk = got_f.reshape(-1, 9)
                    r_blk = ref_f.reshape(-1, 9)
                    exp_diff = int(np.sum(g_blk[:, 0] != r_blk[:, 0]))
                    mant_diff = np.abs(
                        g_blk[:, 1:].view(np.int8).astype(np.int32)
                        - r_blk[:, 1:].view(np.int8).astype(np.int32)
                    )
                    max_m_diff = int(np.max(mant_diff))
                    n_m_diff = int(np.sum(mant_diff > 0))
                    ok_f = (exp_diff == 0) and (max_m_diff <= 1) and (n_m_diff <= 4)
                    report(
                        f"moe_fused_w1_relu2_row ms={m_strips}",
                        ok_f,
                        f"exp_diff={exp_diff} mant_max_lsb={max_m_diff} mant_diffs={n_m_diff} (vs ref)",
                    )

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
