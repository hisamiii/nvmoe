#!/usr/bin/env python3
"""Offline CPU-only unit tests for #1121 review fixes & #1117 Step 1 dense prefetch.

Covers (strictly zero /dev/kfd and zero /dev/accel/accel0 touch):
  1. GDP chunk selection (8213168 fix):
     - Cold candidates are (2048, 512), warm candidates are (4096, 2048, 512).
     - When rem >= 512 (not checkpoint-split) and matching .xdna ELF is missing,
       HARD-FAILS with RuntimeError (NEVER silently falls back to CPU GDP).
     - Only rem < 512 or <512 checkpoint-split prefix returns (0, None).
  2. Header & shared-library symbol export audit for all nc16_v7_dense_prefetch_*
     and nc16_v7_run_dense_linear_npu_4k_prepacked extern "C" APIs.
  3. Offline CPU-only double-buffered dense-prefetch lifecycle on real v7.nc16:
     start -> activate -> group_count -> group_info -> copy_b -> overlapped
     second-slot start -> activate -> reset + error paths + zero device FDs.
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import parse_layer_schedule
from engine.npu_prefill_bridge import scan_device_fds
from engine.npu_prefill_child import (
    V7_REPACK_SO,
    V7NpuRepackLib,
    _block_dense_groups,
    _dense4k_tile_params,
    _select_gdp_npu_chunk,
    run_v7_pure_npu_prefill,
)

V7_MODEL_CANDIDATES = [
    REPO_ROOT / "models" / "nemochonk-nano-95b-mxfp4-v7.nc16",
    Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16"),
]


def _find_v7_model() -> Path | None:
    for p in V7_MODEL_CANDIDATES:
        if p.is_file():
            return p
    return None


class TestGdpChunkSelectionNoSilentFallback(unittest.TestCase):
    def test_missing_elfs_hard_fail_for_rem_ge_512(self):
        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            for is_warm in (False, True):
                for rem in (512, 1024, 2048, 4096):
                    with self.subTest(is_warm=is_warm, rem=rem):
                        with self.assertRaises(RuntimeError) as ctx:
                            _select_gdp_npu_chunk(
                                rem=rem,
                                pos=0,
                                is_warm=is_warm,
                                want_ckpt=False,
                                ckpt_rel=0,
                                kdir=kdir,
                            )
                        self.assertIn("missing required 4k GDP NPU kernel", str(ctx.exception))

    def test_cold_vs_warm_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            # Create cold 2048/512 and warm 4096/2048/512 (deliberately also create
            # a bogus cold 4096 to verify cold NEVER considers 4096!)
            for name in (
                "nc16_4k_gdp_4096.xdna",
                "nc16_4k_gdp_2048.xdna",
                "nc16_4k_gdp_512.xdna",
                "nc16_4k_gdp_4096_warm.xdna",
                "nc16_4k_gdp_2048_warm.xdna",
                "nc16_4k_gdp_512_warm.xdna",
            ):
                (kdir / name).write_bytes(b"ELF")

            # Cold rem=4096 must pick 2048, NOT 4096
            chunk, elf = _select_gdp_npu_chunk(4096, 0, False, False, 0, kdir=kdir)
            self.assertEqual(chunk, 2048)
            self.assertEqual(elf.name, "nc16_4k_gdp_2048.xdna")

            # Warm rem=4096 must pick 4096_warm
            chunk, elf = _select_gdp_npu_chunk(4096, 2048, True, False, 0, kdir=kdir)
            self.assertEqual(chunk, 4096)
            self.assertEqual(elf.name, "nc16_4k_gdp_4096_warm.xdna")

            # Cold rem=1024 picks 512
            chunk, elf = _select_gdp_npu_chunk(1024, 0, False, False, 0, kdir=kdir)
            self.assertEqual(chunk, 512)
            self.assertEqual(elf.name, "nc16_4k_gdp_512.xdna")

    def test_rem_lt_512_and_ckpt_split_tail_allow_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            # Even with empty kdir, rem < 512 legitimately returns (0, None)
            self.assertEqual(
                _select_gdp_npu_chunk(511, 0, False, False, 0, kdir=kdir),
                (0, None),
            )
            self.assertEqual(
                _select_gdp_npu_chunk(128, 2048, True, False, 0, kdir=kdir),
                (0, None),
            )
            # Checkpoint at pos + 256 blocks 512-token chunk -> (0, None)
            self.assertEqual(
                _select_gdp_npu_chunk(640, 0, False, True, 256, kdir=kdir),
                (0, None),
            )
            # Checkpoint at pos + 512 does NOT block 512 -> missing ELF must hard-fail!
            with self.assertRaises(RuntimeError):
                _select_gdp_npu_chunk(640, 0, False, True, 512, kdir=kdir)

    def test_run_v7_pure_npu_prefill_raises_instead_of_cpu_gdp_fallback(self):
        """End-to-end mocked check proving missing GDP ELFs raise RuntimeError and never call CPU GDP."""
        cpu_gdp_called = False

        class _FakeRepack:
            def __init__(self, *a, **kw):
                pass

            def read_embeddings_f32(self, ids):
                return np.zeros((ids.size, 3072), dtype=np.float32)

            def bf16_round_f32(self, x, inplace=False):
                return x

            def prefetch_dense(self, names):
                pass

            def dense_prefetch_start(self, groups):
                pass

            def dense_prefetch_activate(self):
                pass

            def dense_prefetch_reset(self):
                pass

            def moe_prefetch_cancel(self):
                pass

            def release_xdna(self):
                pass

            def close(self):
                pass

            def dense_f32(self, name):
                if "logit" in name:
                    return np.zeros(3, dtype=np.float32)
                if "norm" in name and "o_norm" not in name:
                    return np.ones(3072, dtype=np.float32)
                if "v_conv1d" in name:
                    return np.zeros(24 * 3 * 64 * 4, dtype=np.float32)
                if "k_conv1d" in name:
                    return np.zeros(24 * 3 * 128 * 4, dtype=np.float32)
                if "q_conv1d" in name:
                    return np.zeros(24 * 128 * 4, dtype=np.float32)
                if "A_log" in name or "dt_bias" in name:
                    return np.zeros(24, dtype=np.float32)
                if "o_norm" in name:
                    return np.ones(24 * 64, dtype=np.float32)
                return np.zeros(3072, dtype=np.float32)

            def hc_read_rmsnorm(self, streams, rl, nw, eps):
                return np.zeros((streams.shape[0], 3072), dtype=np.float32)

            def run_dense_linear_npu(self, drv, xdna_ctx, x, names, out_slot=None):
                if any("wo_gate" in n for n in names):
                    return np.zeros((x.shape[0], 18528), dtype=np.float32)
                return np.zeros((x.shape[0], 3072), dtype=np.float32)

            def gdp_recurrence_proj_f32(self, *a, **kw):
                nonlocal cpu_gdp_called
                cpu_gdp_called = True
                raise AssertionError("CPU GDP fallback must NEVER be invoked for rem >= 512")

        class _FakeHal:
            _handle = 1234

            class _Lib:
                class _Fn:
                    argtypes = None
                    restype = None

                nc16_xdna_dispatch_async = _Fn()
                nc16_xdna_wait_signal = _Fn()
                nc16_xdna_invalidate_buffer = _Fn()

            _lib = _Lib()

            def stats(self):
                return {"npu_dispatches": 0}

            def load_kernel(self, elf, sym):
                return 1

        class _FakeKernelCache:
            def get_large_m_gemm_elf(self, **kw):
                return (Path("/fake.xdna"), "fake_sym")

        class _FakeDrv:
            def __init__(self, *a, **kw):
                self.kernel_cache = _FakeKernelCache()
                self._packed_w_cache = {}
                self._hal = _FakeHal()

            def _ensure_hal(self):
                return self._hal

            def close(self):
                pass

        # Use a single linear_attention block schedule + empty tmp REPO_ROOT (no GDP .xdna)
        gdp_spec = next(sp for sp in parse_layer_schedule() if sp.ltype == "linear_attention")
        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch("engine.npu_prefill_child.V7NpuRepackLib", _FakeRepack),
                mock.patch("engine.npu_prefill_child.XdnaNpuPrefillDriver", _FakeDrv),
                mock.patch("engine.npu_prefill_child.parse_layer_schedule", return_value=[gdp_spec]),
                mock.patch("engine.npu_prefill_child.REPO_ROOT", Path(td)),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    run_v7_pure_npu_prefill(
                        nc16_path="/fake/v7.nc16",
                        prompt_ids=np.arange(512, dtype=np.int32),
                        start_pos=0,
                    )
                self.assertIn("missing required 4k GDP NPU kernel", str(ctx.exception))
        self.assertFalse(cpu_gdp_called, "CPU GDP fallback was wrongly invoked")


class TestDensePrefetchHeaderAndLifecycle(unittest.TestCase):
    EXPECTED_SYMS = (
        "nc16_v7_dense_prefetch_start",
        "nc16_v7_dense_prefetch_activate",
        "nc16_v7_dense_prefetch_reset",
        "nc16_v7_dense_prefetch_group_count",
        "nc16_v7_dense_prefetch_group_info",
        "nc16_v7_dense_prefetch_copy_b",
        "nc16_v7_run_dense_linear_npu_4k_prepacked",
    )

    def test_header_declares_and_so_exports_all_dense_prefetch_symbols(self):
        hdr = (REPO_ROOT / "runtime" / "nc16_v7_npu_repack.h").read_text(encoding="utf-8")
        for sym in self.EXPECTED_SYMS:
            self.assertIn(sym, hdr, f"{sym} missing from runtime/nc16_v7_npu_repack.h")
        if V7_REPACK_SO.is_file():
            lib = ctypes.CDLL(str(V7_REPACK_SO))
            for sym in self.EXPECTED_SYMS:
                self.assertTrue(hasattr(lib, sym), f"{sym} not exported by {V7_REPACK_SO}")

    def test_dense_prefetch_lifecycle_on_v7_nc16_cpu_only(self):
        model = _find_v7_model()
        if model is None or not V7_REPACK_SO.is_file():
            self.skipTest(f"requires built {V7_REPACK_SO} and v7.nc16 archive")

        fds_before = scan_device_fds()
        self.assertEqual(len(fds_before["kfd"]), 0)
        self.assertEqual(len(fds_before["accel"]), 0)

        schedule = parse_layer_schedule()
        # Pick one block of each distinct ltype to verify all block group layouts
        sample_specs = []
        seen_types = set()
        for sp in schedule:
            if sp.ltype not in seen_types:
                seen_types.add(sp.ltype)
                sample_specs.append(sp)
            if len(seen_types) == 4:
                break
        self.assertEqual(len(sample_specs), 4)

        repack = V7NpuRepackLib(model, n_threads=8, require_v7=True)
        try:
            self.assertEqual(repack.dense_prefetch_group_count(), 0)
            # Activating with no pending prefetch must hard-fail
            with self.assertRaises(RuntimeError):
                repack.dense_prefetch_activate()

            # Start block 0
            g0 = _block_dense_groups(sample_specs[0])
            repack.dense_prefetch_start(g0)
            # Starting a second prefetch before activating must hard-fail
            with self.assertRaises(RuntimeError):
                repack.dense_prefetch_start(g0)

            repack.dense_prefetch_activate()
            self.assertEqual(repack.dense_prefetch_group_count(), len(g0))

            # Verify group_info + copy_b on block 0 while block 1 packs concurrently
            g1 = _block_dense_groups(sample_specs[1])
            repack.dense_prefetch_start(g1)

            for gi, grp in enumerate(g0):
                info = repack.dense_prefetch_group_info(gi)
                exp_n = sum(repack.dense_shape(w)[0] for w in grp)
                exp_k = repack.dense_shape(grp[0])[1]
                exp_ntile, exp_kchunk, exp_kblk = _dense4k_tile_params(exp_n, exp_k)
                self.assertEqual(info["N_tot"], exp_n)
                self.assertEqual(info["K"], exp_k)
                self.assertEqual(info["n_tile"], exp_ntile)
                self.assertEqual(info["k_chunk"], exp_kchunk)
                self.assertEqual(info["k_blk"], exp_kblk)
                self.assertEqual(info["n_nt"], (exp_n + exp_ntile - 1) // exp_ntile)
                self.assertEqual(info["n_kt"], ((exp_k + exp_kchunk - 1) // exp_kchunk))
                b_ev, b_od = repack.dense_prefetch_copy_b(gi, 0, 0)
                exp_half = (exp_ntile // 2) * (exp_kchunk // 8) * 9
                self.assertEqual(b_ev.size, exp_half)
                self.assertEqual(b_od.size, exp_half)
                self.assertGreater(int(np.count_nonzero(b_ev)), 0)
                self.assertGreater(int(np.count_nonzero(b_od)), 0)

            # Activate block 1 (slot swap!) and cycle through blocks 2 & 3
            repack.dense_prefetch_activate()
            self.assertEqual(repack.dense_prefetch_group_count(), len(g1))

            for sp in sample_specs[2:]:
                gn = _block_dense_groups(sp)
                repack.dense_prefetch_start(gn)
                repack.dense_prefetch_activate()
                self.assertEqual(repack.dense_prefetch_group_count(), len(gn))
                # Verify N=1280 gate+down group in shortcut_moe_* uses n_tile=512
                if sp.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn"):
                    info0 = repack.dense_prefetch_group_info(0)
                    self.assertEqual(info0["N_tot"], 1280)
                    self.assertEqual(info0["K"], 3072)
                    self.assertEqual(info0["n_tile"], 512)
                    self.assertEqual(info0["n_nt"], 3)

            # Missing tensor must hard-fail cleanly
            with self.assertRaises(RuntimeError):
                repack.dense_prefetch_start([("nonexistent.weight",)])

            # Reset clears active slot and allows clean restart
            repack.dense_prefetch_reset()
            self.assertEqual(repack.dense_prefetch_group_count(), 0)
            repack.dense_prefetch_start(g0)
            repack.dense_prefetch_activate()
            self.assertEqual(repack.dense_prefetch_group_count(), len(g0))
            repack.dense_prefetch_reset()
            self.assertEqual(repack.dense_prefetch_group_count(), 0)
        finally:
            repack.dense_prefetch_reset()
            repack.close()

        fds_after = scan_device_fds()
        self.assertEqual(len(fds_after["kfd"]), 0)
        self.assertEqual(len(fds_after["accel"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
