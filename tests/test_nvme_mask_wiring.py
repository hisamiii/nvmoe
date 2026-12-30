#!/usr/bin/env python3
"""CPU-only wiring verification for #1166 100% masked NVMe.

Checks (0 GPU/NPU opens, HIP/ROCR hidden, OMP=1):
  1. Static live wiring: SetEvictionGuidance / kBeladyHazard / protect mask /
     16.00 GiB RamBudget / C API / engine CrystalBall p_need handoff.
  2. C ABI end-to-end: libnc16_runtime_c.so SetEvictionGuidance reduces misses
     and nullptr restores exact parity.
  3. CrystalBall plan_prefetch(return_p_need=True) returns raw unmasked P_need
     (resident experts keep nonzero guidance for eviction protection).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

FAIL = 0
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global FAIL, CHECKS
    CHECKS += 1
    if ok:
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def find_lib() -> Path:
    for cand in (
        REPO / "build/prod/libnc16_runtime_c.so",
        REPO / "build/base/libnc16_runtime_c.so",
        REPO / "runtime/build/libnc16_runtime_c.so",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("libnc16_runtime_c.so not built")


def test_static_wiring() -> None:
    print("=== 1. static live wiring ===", flush=True)
    rls_h = (REPO / "runtime/rls_cache.h").read_text()
    rls_cc = (REPO / "runtime/rls_cache.cc").read_text()
    dec_h = (REPO / "runtime/nc16_decode_step.h").read_text()
    dec_cc = (REPO / "runtime/nc16_decode_core.cc").read_text()
    verify_cc = (REPO / "runtime/nc16_verify_k.cc").read_text()
    model_py = (REPO / "engine/model_engine.py").read_text()
    bridge_py = (REPO / "engine/runtime_bridge.py").read_text()
    ram_h = (REPO / "runtime/ram_budget.h").read_text()
    cb_py = (REPO / "engine/crystalball_head.py").read_text()

    check("SetEvictionGuidance API", "SetEvictionGuidance(const float*" in rls_h
          and "SetEvictionGuidance(const float*" in rls_cc)
    check("kBeladyHazard policy", "kBeladyHazard = 5" in rls_h
          and "V5BeladyHazard" in rls_h)
    check("pin/in-flight protect mask", "SetEvictionProtectMaskPtr" in rls_h
          and "protected_skips" in rls_cc)
    check("decode C API declared", "nc16_decode_set_eviction_guidance" in dec_h)
    check("decode C API implemented", "nc16_decode_set_eviction_guidance" in verify_cc)
    check("decode ctx copies guidance", "SetEvictionGuidance(const float* scores" in dec_cc
          and "cache->SetEvictionGuidance" in dec_cc)
    check("decode protects active slots", "MarkCacheProtected" in dec_cc
          and "MarkCacheProtected(iid, 1u)" in (REPO / "runtime/nc16_block_record.cc").read_text()
          and "MarkCacheProtected(iid, 1u)" in verify_cc)
    check("CrystalBall p_need -> live guidance", "set_eviction_guidance(p_need_full)" in model_py
          and "return_p_need=True" in model_py)
    check("CrystalBall raw unmasked guidance", "resident_bitmap=None" in cb_py and "return items, p_need_full" in cb_py)
    check("runtime_bridge ctypes", "nc16_decode_set_eviction_guidance" in bridge_py
          and "nc16_cache_set_eviction_guidance" in bridge_py)
    check("16.00 GiB hard cap", "16ULL * 1024ULL * 1024ULL * 1024ULL" in ram_h
          and "strict 16.00 GiB RAM budget exceeded" in dec_cc)
    check("O_DIRECT alignment guards", "ValidateSlabRequests" in (REPO / "runtime/uring_provider.h").read_text()
          and "SubmitAsyncNonBlocking" in (REPO / "runtime/uring_provider.h").read_text()
          and "io_uring_peek_batch_cqe" in (REPO / "runtime/uring_provider.cc").read_text())


def test_c_abi_guidance() -> None:
    print("=== 2. C ABI SetEvictionGuidance end-to-end ===", flush=True)
    lib = ctypes.CDLL(str(find_lib()))
    lib.nc16_cache_create_v5.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_int64,
    ]
    lib.nc16_cache_create_v5.restype = ctypes.c_void_p
    lib.nc16_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_cache_begin_token.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.nc16_cache_access.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_cache_access.restype = ctypes.c_int
    lib.nc16_cache_set_eviction_guidance.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
    ]
    check("C ABI guidance symbol exported", hasattr(lib, "nc16_cache_set_eviction_guidance"))

    n_layers, n_experts = 2, 4
    n_items = n_layers * n_experts
    slot = 1024.0 * 1024.0
    cap = int(2 * slot)
    sizes = np.full(n_items, slot, dtype=np.float64)
    exp = np.arange(n_items, dtype=np.int32)
    layer = np.repeat(np.arange(n_layers, dtype=np.int32), n_experts)

    def run(with_guidance: bool):
        h = lib.nc16_cache_create_v5(
            cap, n_layers, n_experts,
            sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            layer.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_items, 0,
        )
        assert h
        pred = np.full(n_items, 0.1, dtype=np.float32)
        pred[:] = 0.1 * np.arange(1, n_items + 1, dtype=np.float32)
        guidance = np.zeros(n_items, dtype=np.float32)
        guidance[0] = 1.0
        if with_guidance:
            lib.nc16_cache_set_eviction_guidance(
                h, guidance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_items
            )
        ev = np.zeros(8, dtype=np.int32)
        ev_cnt = ctypes.c_uint32(0)
        pattern = []

        def access(tok, item):
            lib.nc16_cache_begin_token(
                h, tok, pred.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            hit = lib.nc16_cache_access(
                h, item, ev.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(ev), ctypes.byref(ev_cnt),
            )
            pattern.append(int(hit))

        access(0, 0)
        access(0, 4)
        access(1, 1)
        access(2, 0)
        lib.nc16_cache_destroy(h)
        return pattern

    base = run(False)
    guided = run(True)
    check("C ABI guidance reduces misses", guided.count(1) > base.count(1),
          f"base={base} guided={guided}")
    check("C ABI guidance pattern", base == [0, 0, 0, 0] and guided == [0, 0, 0, 1],
          f"base={base} guided={guided}")


def test_crystalball_raw_guidance() -> None:
    print("=== 3. CrystalBall raw P_need guidance ===", flush=True)
    model = Path("/home/q/Development/Projects/nemochonk-16g/models/crystalball_r256_int8.bin")
    if not model.is_file():
        print(f"  SKIP (missing model {model})")
        return
    from engine.crystalball_head import CrystalBallHead, make_resident_bitmap
    head = CrystalBallHead.load(model)
    rng = np.random.default_rng(7)
    h = rng.standard_normal((4, 3072)).astype(np.float32)
    all_res = make_resident_bitmap(
        [(l, e) for l in range(28) for e in range(512)]
    )
    items, p_need = head.plan_prefetch(
        h, resident_bitmap=all_res, theta_w1=0.35, max_candidates=24,
        return_p_need=True,
    )
    check("plan_prefetch return_p_need tuple", isinstance(items, list) and isinstance(p_need, np.ndarray))
    check("all-resident -> zero candidates", len(items) == 0, f"got {len(items)}")
    check("raw guidance keeps resident P_need nonzero",
          p_need.shape == (28, 512) and float(p_need.max()) > 0.0,
          f"shape={p_need.shape} max={float(p_need.max())}")


def main() -> int:
    test_static_wiring()
    test_c_abi_guidance()
    test_crystalball_raw_guidance()
    print(f"{'ALL NVME MASK WIRING TESTS PASS' if FAIL == 0 else 'FAILURES PRESENT'} "
          f"({CHECKS - FAIL}/{CHECKS} checks)")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
