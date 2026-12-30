#!/usr/bin/env python3
"""Offline static checks for the v8 GPU K=1 AR optimizations.

CPU-only, no GPU device opens. Verifies generator/loom sync plus the three
0.0 ULP scheduling changes:
  1. e8m0 scale decode uses buffer-view stream loads (preserves noalias,
     removes store/load ordering drains from the hot decode loop).
  2. SHK2 fused K=1 issues next-block sm6 b128 burst at k64 block top
     (full-block latency overlap) and keeps the s1 prefetch mid-block.
  3. HUF_PAIR W2 g16 async-prefetches stream records and buffers the six
     bg outputs so global stores leave the decode loop.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GEN = REPO / "kernels" / "gpu" / "gen_v7_wide_loom.py"
V7_LOOM = REPO / "kernels" / "gpu" / "nc16_v7_wide_bitstream.loom"
MOE_LOOM = REPO / "kernels" / "gpu" / "nc16_k1_moe_mix.loom"


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_v7_wide_loom", GEN)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestV8GpuArOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v7 = V7_LOOM.read_text()
        cls.moe = MOE_LOOM.read_text()
        cls.gen = _load_generator()

    def test_generator_matches_checked_in_loom(self) -> None:
        self.assertEqual(self.gen.generate_loom(), self.v7)

    def test_no_scf_while(self) -> None:
        for name, text in (("v7", self.v7), ("moe", self.moe)):
            self.assertNotIn("scf.while", text, name)

    def test_e8m0_view_offset_loader(self) -> None:
        self.assertIn("func.def inline @mx32_ld_u16_pair_view_off", self.moe)
        start = self.moe.index('export("nc16_k1_e8m0_v5_batch")')
        end = self.moe.index('// 2. nc16_k1_mxfp4_v5_w1_batch', start)
        body = self.moe[start:end]
        self.assertEqual(body.count("@mx32_ld_u16_pair_view_off("), 8)
        self.assertNotIn("@mx32_ld_u16_pair_sgpr(%str_base", body)
        self.assertIn("index.scale %so_idx, %o64", body)
        self.assertIn("%str_off = index.scale", body)

    def test_shk2_fused_early_sm6_burst(self) -> None:
        gen = GEN.read_text()
        start = gen.index("func.def inline @v7_u5_run_k64_range")
        end = gen.index("// Peeled final block", start)
        body = gen[start:end]
        self.assertIn("%nsm0, %nsm1, %nsm2 = low.invoke @v7_ld_sm6_k64_b128_raw(%vv_nx, %sm6_wbase)", body)
        self.assertLess(body.index("%voff_nx = scalar.addi %voff, %c1536_i"),
                        body.index("%s0_0 = vector.extract"))
        self.assertIn("%np_b = low.invoke @v7_ld_b128_sgpr_raw(%vs1_b, %s1_wbase)", body)
        self.assertNotIn("@v7_ld_s1_plus_sm6_b128_raw(", body)

    def test_w2_g16_prefetch_and_buffered_store(self) -> None:
        start = self.v7.index('export("nc16_v7_huf_pair_w2_zskip_g16_b128")')
        end = self.v7.index('// KERNEL VERIFY-K: nc16_v7_shk2_verify_k4_b128', start)
        body = self.v7[start:end]
        self.assertIn("@v7_w2z_pop1_64_pf(", body)
        self.assertEqual(body.count("@v7_w2z_pop1_64_pf("), 2)
        self.assertIn("%obg0, %obg1, %obg2, %obg3, %obg4, %obg5", body)
        self.assertIn("%or5 = index.assume %or5_r [range(%or5_r, 640, 767)]", body)
        # the bg loop must not contain the per-iteration global store anymore
        bg_start = body.index("scf.for %bg =")
        bg_end = body.index("scf.if %is_red_w {\n        %w4", bg_start)
        bg_body = body[bg_start:bg_end]
        self.assertNotIn("view.store %tot, %out_v", bg_body)


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
