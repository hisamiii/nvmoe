#!/usr/bin/env python3
"""Standalone AVX-512 VNNI loader parity/latency sanity check for a `CB1018V1` bin (#1018).

Strictly CPU-only: hides all GPUs, 1 BLAS thread, audits `/proc/self/fd` for zero
`/dev/kfd` + `/dev/accel` opens. Verifies:
  1. checksum-verified reload of the exported `crystalball_r256_int8.bin`,
  2. exact VNNI-vs-NumPy parity (`forward_logits`, `score_cold_union` at 0% and 85% residency),
  3. 1-thread CPU latency median <= `--latency-ms` (default 0.50 ms) at B=16 (0%/85% resident)
     and B=1,
  4. graceful no-op behavior for an absent bin path.

Used as the final gate of `scripts/run_1018_crystalball.sh` after the ROCm BF16 train
export, and standalone: `python3 scripts/crystalball_bin_sanity.py --bin models/crystalball_r256_int8.bin`.
"""

from __future__ import annotations

import os

# Enforce strict CPU-only, 1-thread BLAS before importing numpy (standalone script: safe
# to set at module level; unlike capture_1m_npu_trace.py nothing imports this module).
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.crystalball_head import (  # noqa: E402
    N_EXPERTS,
    N_MOE_LAYERS,
    CrystalBallHead,
    make_resident_bitmap,
)


def assert_zero_device_fds(tag: str) -> None:
    bad = {}
    for fd in os.listdir("/proc/self/fd"):
        if not fd.isdigit():
            continue
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if "/dev/kfd" in target or "/dev/accel" in target:
            bad[fd] = target
    assert not bad, f"[{tag}] HARD REDLINE VIOLATION: open GPU/NPU FDs detected: {bad}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", type=Path, required=True, help="path to crystalball_r256_int8.bin")
    ap.add_argument("--latency-ms", type=float, default=0.50,
                    help="1-thread median latency cap per score_cold_union call (default 0.50 ms)")
    ap.add_argument("--iters", type=int, default=60, help="latency bench iterations (default 60)")
    ap.add_argument("--json", type=Path, default=None, help="optional metrics JSON output path")
    args = ap.parse_args(argv)

    assert_zero_device_fds("startup")

    # 1. Absent file -> graceful no-op (lossless golden untouched)
    noop = CrystalBallHead.load_optional(args.bin.parent / "definitely_absent_cb.bin")
    assert not noop.enabled and noop.weight_ram_bytes == 0
    assert noop.plan_prefetch(np.zeros((4, 3072), dtype=np.float32)) == []

    # 2. Checksum-verified reload with the VNNI backend
    head = CrystalBallHead.load(args.bin, verify_checksum=True, use_vnni=True)
    assert head.enabled, "head failed to enable"
    assert head.weight_ram_bytes <= 5.5 * 1024 * 1024, f"RAM {head.weight_ram_bytes} > 5.5 MiB"
    assert (head.n_moe_layers, head.n_experts) == (N_MOE_LAYERS, N_EXPERTS), (
        f"bin geometry {head.n_moe_layers}x{head.n_experts} != expected {N_MOE_LAYERS}x{N_EXPERTS}"
    )

    # 3. Exact VNNI vs pure-NumPy parity
    rng = np.random.default_rng(42)
    h16 = rng.standard_normal((16, 3072)).astype(np.float32) * 1.2
    w16 = np.exp(-0.08 * np.arange(16, dtype=np.float32)).astype(np.float32)

    lg_vnni = head.forward_logits(h16, force_numpy=False)
    lg_np = head.forward_logits(h16, force_numpy=True)
    lg_max_err = float(np.max(np.abs(lg_vnni - lg_np)))
    assert lg_max_err < 1e-3, f"VNNI vs NumPy logit diff too high: {lg_max_err}"

    res_pairs = [(l, e) for l in range(N_MOE_LAYERS) for e in range(int(N_EXPERTS * 0.85))]
    bm85 = make_resident_bitmap(res_pairs)
    pn_err_max = 0.0
    for label, bm in (("res0", None), ("res85", bm85)):
        l_v, e_v, p_v, pn_v = head.score_cold_union(
            h16, w16, bm, theta_w1=0.35, return_p_need=True, force_numpy=False)
        l_n, e_n, p_n, pn_n = head.score_cold_union(
            h16, w16, bm, theta_w1=0.35, return_p_need=True, force_numpy=True)
        pn_err = float(np.max(np.abs(pn_v - pn_n)))
        pn_err_max = max(pn_err_max, pn_err)
        assert pn_err < 1e-4, f"{label} P_need VNNI vs NumPy diff: {pn_err}"
        assert np.array_equal(l_v, l_n) and np.array_equal(e_v, e_n), f"{label} candidate set mismatch"
        if bm is not None:
            res_set = set(res_pairs)
            for li, ei in zip(l_v.tolist(), e_v.tolist()):
                assert (li, ei) not in res_set, f"resident expert {(li, ei)} leaked"

    # 4. 1-thread CPU latency benchmark
    def bench(h_in, w_in, bm):
        for _ in range(10):
            head.score_cold_union(h_in, w_in, bm, theta_w1=0.35, return_p_need=False)
        ts = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            head.score_cold_union(h_in, w_in, bm, theta_w1=0.35, return_p_need=False)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return ts[0], ts[len(ts) // 2], ts[int(len(ts) * 0.95)]

    b16_r0_min, b16_r0_med, b16_r0_p95 = bench(h16, w16, None)
    b16_r85_min, b16_r85_med, b16_r85_p95 = bench(h16, w16, bm85)
    b1_r0_min, b1_r0_med, b1_r0_p95 = bench(h16[:1], w16[:1], None)

    cap = float(args.latency_ms)
    assert b16_r0_med <= cap, f"B=16 (0% res) median {b16_r0_med:.3f} ms > {cap} ms"
    assert b16_r85_med <= cap, f"B=16 (85% res) median {b16_r85_med:.3f} ms > {cap} ms"
    assert b1_r0_med <= cap, f"B=1 median {b1_r0_med:.3f} ms > {cap} ms"

    assert_zero_device_fds("final")
    metrics = {
        "bin": str(args.bin),
        "backend": head.backend_name,
        "weight_ram_mib": head.weight_ram_bytes / (1024.0 * 1024.0),
        "lg_max_err": lg_max_err,
        "pn_err_max": pn_err_max,
        "b16_res0_med_ms": b16_r0_med,
        "b16_res0_p95_ms": b16_r0_p95,
        "b16_res85_med_ms": b16_r85_med,
        "b16_res85_p95_ms": b16_r85_p95,
        "b1_res0_med_ms": b1_r0_med,
        "latency_cap_ms": cap,
        "zero_device_fds": True,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[crystalball_bin_sanity] PASS backend={metrics['backend']} "
        f"ram={metrics['weight_ram_mib']:.3f} MiB lg_err={lg_max_err:.2e} pn_err={pn_err_max:.2e} "
        f"B16_res0={b16_r0_med:.3f}ms B16_res85={b16_r85_med:.3f}ms B1={b1_r0_med:.3f}ms "
        f"(cap {cap} ms) zero_device_fds=ok"
    )
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
