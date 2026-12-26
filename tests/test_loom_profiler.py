#!/usr/bin/env python3
"""Unit tests for scripts/loom_kernel_card.py and scripts/loom_ab_judge.py.

Stdlib unittest (no pytest dependency). All tests are CPU-only and use
synthetic fixtures grounded in real loom 0.3 output schemas; no GPU/NPU
device file is ever opened. Run:

    python3 -m unittest tests.test_loom_profiler -v
    # or: python3 tests/test_loom_profiler.py

Optional live integration (compiles real v6 kernels on CPU, env-scrubbed):
    NEMOCHONK_LOOM_INTEGRATION=1 python3 -m unittest tests.test_loom_profiler
"""

import argparse
import json
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import loom_kernel_card as lk  # noqa: E402
import loom_ab_judge as lj  # noqa: E402


# ---------------------------------------------------------------------------
# occupancy cliff math (validated against the compiler's own cliff data)
# ---------------------------------------------------------------------------

class TestOccupancyMath(unittest.TestCase):
    def test_rounded_units(self):
        self.assertEqual(lk.rounded_units(62, 24), 72)
        self.assertEqual(lk.rounded_units(48, 24), 48)
        self.assertEqual(lk.rounded_units(0, 24), 0)
        self.assertEqual(lk.rounded_units(119, 24), 120)
        self.assertEqual(lk.rounded_units(16896, 1024), 17408)

    def _row(self, name, units, pool, gran, kind="pooled_resource",
             rounded=None, tier=None):
        return {"name": name, "kind": kind, "units": units,
                "pool_units": pool, "allocation_granularity": gran,
                "rounded_units": rounded, "independent_tier": tier}

    def test_vgpr_tier_matches_report(self):
        # nc16_dwz48_w2_zskip: 119 vgpr, pool 1536, gran 24 -> tier 12
        row = self._row("amdgpu.vgpr", 119, 1536, 24, rounded=120, tier=12)
        self.assertEqual(lk.resource_tier(row, 128, 32, 16), 12)
        # capped cases from nc16_k1_dense (all report tier 16)
        for units, rounded in ((62, 72), (45, 48), (15, 24)):
            row = self._row("amdgpu.vgpr", units, 1536, 24,
                            rounded=rounded, tier=16)
            self.assertEqual(lk.resource_tier(row, 128, 32, 16), 16)

    def test_wave64_pool_normalization(self):
        # wave64 entries carry pool 768 / gran 12 (subgroup-normalized)
        row = self._row("amdgpu.vgpr", 48, 768, 12, rounded=48, tier=16)
        self.assertEqual(lk.resource_tier(row, 256, 64, 16), 16)
        row = self._row("amdgpu.vgpr", 32, 768, 12, rounded=36, tier=16)
        self.assertEqual(lk.resource_tier(row, 128, 64, 16), 16)

    def test_sgpr_tier(self):
        row = self._row("amdgpu.sgpr", 36, 2048, 128, rounded=128, tier=16)
        self.assertEqual(lk.resource_tier(row, 128, 32, 16), 16)

    def test_lds_tier_matches_report(self):
        # sfc_mx4_huf_pair_w2_zskip: wg=256 sub=32 lds=29696 -> tier 8
        row = self._row("amdgpu.lds", 29696, 131072, 1024,
                        rounded=29696, tier=8)
        self.assertEqual(lk.resource_tier(row, 256, 32, 16), 8)
        # sfc_mx4_bpl_rans2_w2_zskip: wg=256 sub=64 lds=9216 -> tier 14
        row = self._row("amdgpu.lds", 9216, 131072, 1024, rounded=9216,
                        tier=14)
        self.assertEqual(lk.resource_tier(row, 256, 64, 16), 14)
        # nc16_v6_transpose_w2_scales: wg=256 sub=32 lds=16896 -> 14
        row = self._row("amdgpu.lds", 16896, 131072, 1024, rounded=17408,
                        tier=14)
        self.assertEqual(lk.resource_tier(row, 256, 32, 16), 14)
        # zero lds -> capped at max_sub
        row = self._row("amdgpu.lds", 0, 131072, 1024, rounded=0, tier=16)
        self.assertEqual(lk.resource_tier(row, 256, 32, 16), 16)

    def test_fixed_limit(self):
        row = {"name": "amdgpu.workgroup_slots", "kind": "fixed_limit",
               "independent_tier": 16}
        self.assertEqual(lk.resource_tier(row, 128, 32, 16), 16)

    def test_cliff_vgpr_dwz48_exact(self):
        # compiler says: reduction_units_to_next_better_tier=23 (-> tier 16),
        # next_worse {tier: 10, cliff_units: 121, additional_units: 2}
        row = self._row("amdgpu.vgpr", 119, 1536, 24, rounded=120)
        m = lk.cliff_margins(row, 128, 32, 16)
        self.assertEqual(m["tier"], 12)
        self.assertEqual(m["cut"], {"units": 23, "new_tier": 16})
        self.assertEqual(m["add"], {"units": 2, "cliff_units": 121,
                                    "new_tier": 10})

    def test_cliff_lds_huf_pair_exact(self):
        # compiler says: reduction 4096 -> tier 10; next_worse tier 6 at
        # cliff_units 32769 (additional 3073)
        row = self._row("amdgpu.lds", 29696, 131072, 1024, rounded=29696)
        m = lk.cliff_margins(row, 256, 32, 16)
        self.assertEqual(m["tier"], 8)
        self.assertEqual(m["cut"], {"units": 4096, "new_tier": 10})
        self.assertEqual(m["add"], {"units": 3073, "cliff_units": 32769,
                                    "new_tier": 6})

    def test_cliff_lds_bpl_exact(self):
        # compiler says: reduction 1024 -> tier 16; next_worse tier 12 at
        # cliff_units 9217 (additional 1)
        row = self._row("amdgpu.lds", 9216, 131072, 1024, rounded=9216)
        m = lk.cliff_margins(row, 256, 64, 16)
        self.assertEqual(m["tier"], 14)
        self.assertEqual(m["cut"], {"units": 1024, "new_tier": 16})
        self.assertEqual(m["add"], {"units": 1, "cliff_units": 9217,
                                    "new_tier": 12})

    def test_cliff_lds_transpose_exact(self):
        # compiler says: reduction 512 -> tier 16; next_worse tier 12 at
        # cliff_units 18433 (additional 1537)
        row = self._row("amdgpu.lds", 16896, 131072, 1024, rounded=17408)
        m = lk.cliff_margins(row, 256, 32, 16)
        self.assertEqual(m["tier"], 14)
        self.assertEqual(m["cut"], {"units": 512, "new_tier": 16})
        self.assertEqual(m["add"], {"units": 1537, "cliff_units": 18433,
                                    "new_tier": 12})

    def test_cliff_capped_at_max_waves(self):
        # 62 vgpr -> base tier 21 > max 16: cuts gain nothing
        row = self._row("amdgpu.vgpr", 62, 1536, 24, rounded=72)
        m = lk.cliff_margins(row, 128, 32, 16)
        self.assertEqual(m["tier"], 16)
        self.assertTrue(m["capped"])
        self.assertIsNone(m["cut"])
        self.assertEqual(m["cut_note"], "capped_at_max_waves")
        # but adding registers still has an exact drop cliff:
        # floor(1536/r') < 16  <=>  r' > 96  ->  r'=120, raw 97
        self.assertEqual(m["add"], {"units": 35, "cliff_units": 97,
                                    "new_tier": 12})

    def test_cliff_zero_usage(self):
        row = self._row("amdgpu.lds", 0, 131072, 1024, rounded=0)
        m = lk.cliff_margins(row, 256, 32, 16)
        self.assertEqual(m["tier"], 16)
        self.assertIsNone(m["add"])


# ---------------------------------------------------------------------------
# readelf notes parser
# ---------------------------------------------------------------------------

NOTES_SAMPLE = """Displaying notes found in: .note
  Owner                Data size 	Description
  AMDGPU               0x00001bb0	NT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
        ---
amdhsa.kernels:
  - .args:
      - .align:          4
        .name:           n_dim
        .offset:         0
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 4096
    .kernarg_segment_align: 8
    .kernarg_segment_size: 64
    .name:           kernel_a
    .private_segment_fixed_size: 0
    .sgpr_count:     36
    .symbol:         kernel_a.kd
    .vgpr_count:     62
    .wavefront_size: 32
  - .args:
      - .align:          4
        .name:           x
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 72
    .name:           kernel_b
    .private_segment_fixed_size: 0
    .sgpr_count:     24
    .symbol:         kernel_b.kd
    .vgpr_count:     15
    .wavefront_size: 32
"""


class TestNotesParser(unittest.TestCase):
    def test_fields_before_name_attributed_correctly(self):
        k = lk.parse_notes(NOTES_SAMPLE)
        self.assertEqual(set(k), {"kernel_a", "kernel_b"})
        # group_segment_fixed_size precedes .name in the yaml block
        self.assertEqual(k["kernel_a"]["group_segment_fixed_size"], 4096)
        self.assertEqual(k["kernel_b"]["group_segment_fixed_size"], 0)
        self.assertEqual(k["kernel_a"]["vgpr_count"], 62)
        self.assertEqual(k["kernel_a"]["sgpr_count"], 36)
        self.assertEqual(k["kernel_a"]["wavefront_size"], 32)
        self.assertEqual(k["kernel_b"]["vgpr_count"], 15)
        self.assertEqual(k["kernel_b"]["kernarg_segment_size"], 72)
        # 8-space arg entries must not leak into kernel fields
        self.assertNotIn("offset", k["kernel_a"])

    def test_arg_names_do_not_create_kernels(self):
        k = lk.parse_notes(NOTES_SAMPLE)
        self.assertNotIn("n_dim", k)
        self.assertNotIn("x", k)


# ---------------------------------------------------------------------------
# objdump ISA parser
# ---------------------------------------------------------------------------

OBJDUMP_SAMPLE = """
/tmp/x.hsaco:	file format elf64-amdgpu

Disassembly of section .text:

0000000000001000 <kernel_a>:
	s_load_b256 s[8:15], s[0:1], 0x18                          // 000000001000: F40C0200 F8000018
	v_cndmask_b32_e64 v1, 0, v1, s18                           // 000000001008: D5010001 004A0280
	s_waitcnt vmcnt(1)                                         // 00000001000C: BF8907F7
	s_waitcnt lgkmcnt(0)                                       // 000000001010: BF89FC07
	s_delay_alu instid0(VALU_DEP_1)                            // 000000001014: BF870001
	global_load_b128 v[4:7], v1, s[10:11]                      // 000000001018: DC5E0000 040A0001
	global_load_b32 v3, v3, s[14:15]                           // 000000001020: DC520000 030E0003
	global_load_u8 v5, v5, s[14:15]                            // 000000001028: DC510000 050E0003
	ds_store_b128 v1, v[4:7]                                   // 000000001030: DB7C0000 00000401
	ds_load_b64 v[8:9], v1                                     // 000000001038: DB7A0000 00000801
	s_barrier                                                  // 000000001040: BFBD0000
	s_cbranch_scc0 2011                                        // 000000001044: BFA107DB <kernel_a+0x2004>
	v_fma_f32 v0, v0, v1, v2                                   // 00000000104C: D5380000 04020200
	v_wmma_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23]          // 000000001054: D75C0000 04100200
"""


class TestObjdumpParser(unittest.TestCase):
    def test_isa_counts(self):
        k = lk.parse_objdump(OBJDUMP_SAMPLE)
        self.assertIn("kernel_a", k)
        e = k["kernel_a"]
        self.assertEqual(e["instruction_count"], 14)
        self.assertEqual(e["v_cndmask"], 1)
        self.assertEqual(e["s_waitcnt"], 2)
        self.assertEqual(e["wait_vmcnt"], 1)
        self.assertEqual(e["wait_lgkmcnt"], 1)
        self.assertEqual(e["s_delay_alu"], 1)
        self.assertEqual(e["s_barrier"], 1)
        self.assertEqual(e["s_cbranch"], 1)  # branch with <...> annotation
        self.assertEqual(e["vmem_load"], 3)
        self.assertEqual(e["vmem_load_bytes"], 16 + 4 + 1)
        self.assertEqual(e["load_w128"], 1)
        self.assertEqual(e["load_w32"], 1)
        self.assertEqual(e["lds_write"], 1)
        self.assertEqual(e["lds_read"], 1)
        self.assertEqual(e["smem"], 1)
        self.assertEqual(e["v_fma"], 1)
        self.assertEqual(e["v_wmma"], 1)
        # code bytes: 23 hex words total across the 14 instructions * 4
        self.assertEqual(e["code_bytes"], 4 * 23)

    def test_uppercase_hex_addresses(self):
        sample = ("0000000000001000 <k>:\n"
                  "\tglobal_load_b32 v3, v3, s[14:15]   "
                  "// 00000000105C: DC520000 030E0003\n")
        k = lk.parse_objdump(sample)
        self.assertEqual(k["k"]["vmem_load"], 1)
        self.assertEqual(k["k"]["code_bytes"], 8)

    def test_valu_per_vmem(self):
        k = lk.parse_objdump(OBJDUMP_SAMPLE)
        e = k["kernel_a"]
        # valu counts every v_* instruction: cndmask, 3 loads are global_*
        # (not v_*), fma, wmma -> v_cndmask + v_fma + v_wmma = 3... plus
        # none others; vmem = 3 loads
        self.assertEqual(e["valu"], 3)
        self.assertAlmostEqual(e["valu_per_vmem"], 1.0)


# ---------------------------------------------------------------------------
# streaming report loader
# ---------------------------------------------------------------------------

class TestReportLoader(unittest.TestCase):
    def test_iter_top_spans_nested_and_escaped(self):
        text = ('{"a": 1, "b": {"x": [1, {"y": "braces } ] \\" in string"}]},'
                ' "c": [true, null, 2.5], "d": "tail"}')
        json.loads(text)  # fixture must be valid json
        spans = dict((k, (a, b)) for k, a, b in lk.iter_top_spans(text))
        self.assertEqual(set(spans), {"a", "b", "c", "d"})
        self.assertEqual(json.loads(text[spans["b"][0]:spans["b"][1]]),
                         {"x": [1, {"y": 'braces } ] " in string'}]})
        self.assertEqual(json.loads(text[spans["c"][0]:spans["c"][1]]),
                         [True, None, 2.5])
        self.assertEqual(json.loads(text[spans["d"][0]:spans["d"][1]]),
                         "tail")

    def test_load_report_skips_big_spans(self):
        big = "x" * (17 * 1000 * 1000)
        doc = {"small": {"v": 1}, "schedule_band_rows": {"rows": big},
               "status": {"name": "OK"}}
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(doc, f)
            path = f.name
        try:
            report, skipped = lk.load_report(path)
            self.assertEqual(report["small"], {"v": 1})
            self.assertEqual(report["status"], {"name": "OK"})
            self.assertNotIn("schedule_band_rows", report)
            self.assertEqual(skipped[0][0], "schedule_band_rows")
            # force-include pulls it back
            report2, skipped2 = lk.load_report(
                path, include_keys={"small", "status", "schedule_band_rows"})
            self.assertIn("schedule_band_rows", report2)
            self.assertEqual(skipped2, [])
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# HAL profile parser + roofline math
# ---------------------------------------------------------------------------

HAL_SAMPLE = """
=== NC16_HAL_PROFILE (freq=99810000 Hz, 5 steady 1-CB subs, dropped=0, 747 dispatches/tok) ===
  Span (last_end - first_start): 58.165 ms/tok | Sum(dispatches): 57.759 ms/tok | Gaps/barriers: 0.406 ms/tok
  nc16_k1_bf16_v5_multi [291x1]                            n= 25.6   10.670 ms/tok  avg=  416.8 us  max= 1548.8 us
  nc16_k1_bf16_v5_ksplit [64x4]                            n= 22.4    2.378 ms/tok  avg=  106.2 us  max=  451.1 us
  nc16_k1_bf16_v5_ksplit [48x4]                            n= 28.8    1.170 ms/tok  avg=   40.6 us  max=  120.5 us
  nc16_k1_ksplit_combine [12x1]                            n= 80.0    0.830 ms/tok  avg=   10.4 us  max=   43.4 us
"""


class TestRoofline(unittest.TestCase):
    def test_parse_hal_profile(self):
        p = lk.parse_hal_profile(HAL_SAMPLE)
        self.assertEqual(p["header"]["freq_hz"], 99810000)
        self.assertAlmostEqual(p["span"]["span_ms_tok"], 58.165)
        self.assertAlmostEqual(p["span"]["gaps_ms_tok"], 0.406)
        self.assertEqual(len(p["rows"]), 4)
        # aggregation across grid shapes of the same kernel
        per = {k["kernel"]: k for k in p["per_kernel"]}
        self.assertAlmostEqual(per["nc16_k1_bf16_v5_ksplit"]["ms_tok"],
                               2.378 + 1.170)
        self.assertEqual(per["nc16_k1_bf16_v5_ksplit"]["rows"], 2)

    def test_roofline_math_exact(self):
        p = lk.parse_hal_profile(HAL_SAMPLE)
        # kernel: 10.670 ms/tok, 2.667e9 bytes/tok
        # achieved = 2.667e9 / 10.670 / 1e6 = 250.0 GB/s (approx)
        bytes_map = {"nc16_k1_bf16_v5_multi": 2.667e9,
                     "nc16_k1_bf16_v5_ksplit": 1.0e9}
        rows = lk.roofline_join(p, bytes_map, 250.0, 240.0)
        by = {r["kernel"]: r for r in rows}
        multi = by["nc16_k1_bf16_v5_multi"]
        self.assertAlmostEqual(multi["achieved_gbps"],
                               round(2.667e9 / 10.670 / 1e6, 2))
        self.assertAlmostEqual(multi["pct_ceiling"],
                               round(100 * multi["achieved_gbps"] / 250.0, 1))
        # recoverable = ms - bytes/(240e6)
        expect_rec = max(0.0, 10.670 - 2.667e9 / 240e6)
        self.assertAlmostEqual(multi["recoverable_ms_tok"],
                               round(expect_rec, 4))
        # ksplit: 3.548 ms/tok aggregated, 1e9 bytes -> 281.9 GB/s > ceiling
        ks = by["nc16_k1_bf16_v5_ksplit"]
        self.assertAlmostEqual(ks["ms_tok"], 3.548)
        self.assertGreater(ks["achieved_gbps"], 250.0)
        self.assertEqual(ks["recoverable_ms_tok"], 0.0)
        # no-bytes kernel sorts last with None recoverable
        self.assertIsNone(by["nc16_k1_ksplit_combine"]["recoverable_ms_tok"])
        self.assertEqual(rows[-1]["kernel"], "nc16_k1_ksplit_combine")
        # sorted by recoverable desc among measured kernels
        recs = [r["recoverable_ms_tok"] for r in rows
                if r["recoverable_ms_tok"] is not None]
        self.assertEqual(recs, sorted(recs, reverse=True))

    def test_load_bytes_json_shapes(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump({"kernels": {"a": 100, "b": {"bytes_per_tok": 200}}},
                      f)
            p1 = f.name
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump([{"kernel": "a", "bytes_per_tok": 100}], f)
            p2 = f.name
        try:
            self.assertEqual(lk.load_bytes_json(p1), {"a": 100.0, "b": 200.0})
            self.assertEqual(lk.load_bytes_json(p2), {"a": 100.0})
        finally:
            os.unlink(p1)
            os.unlink(p2)


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

def _mini_card(vgpr, waves, spills=0, code=1000, valu=100):
    return {"entries": [{
        "occupancy": {
            "function": "k", "vgpr_final": vgpr, "sgpr_final": 30,
            "lds_bytes": 4096, "private_bytes": 0,
            "resident_subgroups_per_simd": waves, "occupancy_percent": 100,
            "limiting_resource": "amdgpu.vgpr" if waves < 16 else "max_waves",
            "resources": [{"name": "amdgpu.vgpr", "kind": "pooled_resource",
                           "units": vgpr, "tier_calc": waves, "cut": None,
                           "add": None, "capped": False}],
        },
        "economics": {
            "function": "k", "allocation_spill_count": spills,
            "materialized_spill_bytes": 0, "schedule_hazard_gap_count": 0,
            "instruction_count": 10, "code_byte_count": code,
            "global_load_count": 5, "global_store_count": 1,
            "vector_alu_count": valu, "matrix_count": 0,
            "module_source_byte_count": 512,
            "module_issued_read_byte_count": 256,
            "module_issued_write_byte_count": 64,
            "module_dynamic_issued_read_byte_count": 32,
            "module_dynamic_issued_write_byte_count": 32,
        },
        "isa": None, "notes": None,
    }]}


class TestDiff(unittest.TestCase):
    def test_diff_deltas(self):
        base = _mini_card(119, 12, code=23552, valu=2627)
        cand = _mini_card(78, 16, code=23308, valu=2560)
        d = lk.diff_cards(base, cand)
        e = d["entries"][0]
        self.assertEqual(e["vgpr"], {"base": 119, "cand": 78, "delta": -41})
        self.assertEqual(e["waves_per_simd"],
                         {"base": 12, "cand": 16, "delta": 4})
        self.assertEqual(e["code_bytes"],
                         {"base": 23552, "cand": 23308, "delta": -244})
        self.assertEqual(e["limiting_resource"],
                         {"base": "amdgpu.vgpr", "cand": "max_waves"})
        self.assertEqual(e["cliff"]["base"]["resources"][0]["units"], 119)
        self.assertEqual(e["cliff"]["cand"]["resources"][0]["units"], 78)

    def test_diff_unchanged_and_added(self):
        base = _mini_card(62, 16)
        d = lk.diff_cards(base, _mini_card(62, 16))
        e = d["entries"][0]
        self.assertNotIn("vgpr", e)
        self.assertEqual(e["cliff"]["base"], e["cliff"]["cand"])
        d2 = lk.diff_cards(base, {"entries": []})
        self.assertEqual(d2["entries"][0]["status"], "removed")

    def test_render_diff_text_runs(self):
        d = lk.diff_cards(_mini_card(119, 12), _mini_card(78, 16))
        text = lk.render_diff_text(d, "base.loom", "cand.loom")
        self.assertIn("vgpr 119->78 (-41)", text)
        self.assertIn("cliff base", text)


# ---------------------------------------------------------------------------
# judge: lock, gates, timing, verdict
# ---------------------------------------------------------------------------

class TestJudgeLock(unittest.TestCase):
    def test_acquire_release_and_contention(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "judge.lock")
            with lj.JudgeLock(path, timeout_s=5) as l1:
                self.assertTrue(l1.acquired)
                # second holder in the same process: flock is per-fd, so a
                # second open + flock blocks; use a tiny timeout
                with self.assertRaises(SystemExit):
                    with lj.JudgeLock(path, timeout_s=0.3):
                        pass
            # after release the lock is free again
            with lj.JudgeLock(path, timeout_s=5) as l2:
                self.assertTrue(l2.acquired)

    def test_holder_info_written(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "judge.lock")
            with lj.JudgeLock(path, timeout_s=5):
                with open(path) as f:
                    content = f.read()
                self.assertIn("pid=%d" % os.getpid(), content)
            with open(path) as f:
                self.assertEqual(f.read(), "")


class TestStaticGate(unittest.TestCase):
    def _report(self, hazards=0, spills=0, spill_bytes=0, status="OK"):
        return {"status": {"name": status}, "entries": {"rows": [{
            "schedule_hazard_gap_count": hazards,
            "allocation_spill_count": spills,
            "allocation_materialized_spill_storage_bytes": spill_bytes,
            "allocation_materialized_reload_bytes": 0,
            "private_memory_bytes": 0,
        }]}}

    def test_clean_pass(self):
        ok, d = lj.static_gate(self._report(), "func.def @x() {}")
        self.assertTrue(ok)
        self.assertEqual(d["hazards"], 0)
        self.assertEqual(d["scf_while_source"], 0)

    def test_hazards_fail(self):
        ok, d = lj.static_gate(self._report(hazards=2), "")
        self.assertFalse(ok)

    def test_spills_fail(self):
        ok, _ = lj.static_gate(self._report(spills=1), "")
        self.assertFalse(ok)
        ok, _ = lj.static_gate(self._report(spill_bytes=64), "")
        self.assertFalse(ok)

    def test_scf_while_source_and_ir(self):
        src = "scf.while (%i = %c0) : (i32) -> () { }"
        ok, d = lj.static_gate(self._report(), src)
        self.assertFalse(ok)
        self.assertEqual(d["scf_while_source"], 1)
        ok, d = lj.static_gate(self._report(), "", ir_text="scf.while x")
        self.assertFalse(ok)
        self.assertEqual(d["scf_while_ir"], 1)

    def test_status_not_ok(self):
        ok, _ = lj.static_gate(self._report(status="ERROR"), "")
        self.assertFalse(ok)


class TestTimingStats(unittest.TestCase):
    def test_mock_windows_shape_and_determinism(self):
        w1 = lj.mock_windows(1.10, 5000, 3, 42)
        w2 = lj.mock_windows(1.10, 5000, 3, 42)
        self.assertEqual(w1, w2)  # seeded determinism
        self.assertEqual(len(w1), 7)  # ABABA with repetitions=3 -> 2R+1
        self.assertEqual([w["side"] for w in w1],
                         ["A", "B", "A", "B", "A", "B", "A"])

    def test_stats_exact(self):
        windows = ([{"side": "A", "ms": 100.0}, {"side": "A", "ms": 102.0},
                    {"side": "A", "ms": 98.0}, {"side": "A", "ms": 101.0}] +
                   [{"side": "B", "ms": 90.0}, {"side": "B", "ms": 88.0},
                    {"side": "B", "ms": 92.0}])
        s = lj.timing_stats(windows)
        self.assertAlmostEqual(s["base_p50_ms"], 100.5)
        self.assertAlmostEqual(s["cand_p50_ms"], 90.0)
        self.assertAlmostEqual(s["speedup_p50"], 100.5 / 90.0)
        # spread: A (102-98)/100.5, B (92-88)/90 -> max is B
        self.assertAlmostEqual(s["spread_ppm"], round(4 / 90 * 1e6, 1))
        self.assertEqual(s["pair_win_rate"], 1.0)  # every B < every A
        self.assertEqual(s["pair_count"], 12)

    def test_stats_win_rate_partial(self):
        windows = ([{"side": "A", "ms": 100.0}, {"side": "A", "ms": 80.0}] +
                   [{"side": "B", "ms": 90.0}, {"side": "B", "ms": 70.0}])
        s = lj.timing_stats(windows)
        # pairs: (100,90) win, (100,70) win, (80,90) loss, (80,70) win
        self.assertAlmostEqual(s["pair_win_rate"], 0.75)


class TestDecide(unittest.TestCase):
    def _stats(self, speedup, spread_ppm, win_rate=1.0):
        return {"speedup_p50": speedup, "spread_ppm": spread_ppm,
                "pair_win_rate": win_rate, "base_p50_ms": 100.0,
                "cand_p50_ms": 100.0 / speedup}

    def test_accept_beyond_floor(self):
        v, reasons, floor = lj.decide(True, [], self._stats(1.10, 4000), 0.015)
        self.assertEqual(v, "ACCEPT")
        self.assertAlmostEqual(floor, 0.015)

    def test_reject_inside_noise_floor_under_1_5pct(self):
        # the task's hard requirement: <1.5% inside spread is NOT accepted
        v, reasons, floor = lj.decide(True, [], self._stats(1.012, 4000),
                                      0.015)
        self.assertEqual(v, "REJECT")
        self.assertIn("inside noise floor", reasons[-1])

    def test_reject_regression(self):
        v, reasons, _ = lj.decide(True, [], self._stats(0.95, 4000), 0.015)
        self.assertEqual(v, "REJECT")
        self.assertIn("regression", reasons[-1])

    def test_spread_raises_floor(self):
        # 3% gain but 5% spread -> floor 0.05 -> reject inside floor
        v, reasons, floor = lj.decide(True, [], self._stats(1.03, 50000),
                                      0.015)
        self.assertEqual(v, "REJECT")
        self.assertAlmostEqual(floor, 0.05)

    def test_phantom_gain_blocked_by_win_rate(self):
        # p50 says +20% but the candidate only wins 60% of pairs
        v, reasons, _ = lj.decide(True, [],
                                  self._stats(1.20, 4000, win_rate=0.60),
                                  0.015)
        self.assertEqual(v, "REJECT")
        self.assertIn("phantom", reasons[-1])

    def test_gate_failure_rejects(self):
        v, reasons, _ = lj.decide(False, ["hazards=2"],
                                  self._stats(1.5, 0), 0.015)
        self.assertEqual(v, "REJECT")
        self.assertIn("hazards=2", reasons)

    def test_no_windows_rejects(self):
        v, _, _ = lj.decide(True, [], None, 0.015)
        self.assertEqual(v, "REJECT")


class TestBenchOutputParsing(unittest.TestCase):
    def test_custom_windows_shape(self):
        doc = {"windows": [{"side": "A", "ms": 100.0},
                           {"side": "B", "ms": 90.0},
                           {"side": "base", "ms": 101.0},
                           {"side": "cand", "ms": 91.0}]}
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(doc, f)
            path = f.name
        try:
            w = lj.parse_bench_output(path)
            self.assertEqual([x["side"] for x in w], ["A", "B", "A", "B"])
            self.assertEqual([x["ms"] for x in w], [100.0, 90.0, 101.0, 91.0])
        finally:
            os.unlink(path)

    def test_repetitions_shape_with_ns(self):
        doc = {"repetitions": [
            {"candidate": "baseline", "timing_ns": {"p50": 100000000}},
            {"candidate": "variant", "timing_ns": {"p50": 90000000}}]}
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(doc, f)
            path = f.name
        try:
            w = lj.parse_bench_output(path)
            self.assertEqual(len(w), 2)
            self.assertAlmostEqual(w[0]["ms"], 100.0)  # ns -> ms
            self.assertEqual(w[1]["side"], "B")
        finally:
            os.unlink(path)


class TestHookSafety(unittest.TestCase):
    def test_pmc_tokens_refused(self):
        for cmd in ("loom-benchmark --profile-data=counter-ranges x",
                    "rocprofv3 --pmc x",
                    "tool --profile-data=counter-ranges"):
            with self.assertRaises(SystemExit):
                lj.check_hook_cmd(cmd, "bench_cmd")

    def test_clean_commands_pass(self):
        lj.check_hook_cmd("loom-benchmark --compare=@a,@b --interleave=ABABA",
                          "bench_cmd")
        lj.check_hook_cmd("./run_verify.sh {artifact}", "asan_cmd")

    def test_scrub_env(self):
        env = lk.scrub_env()
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "")
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")


class TestScfWhileCounter(unittest.TestCase):
    def test_count(self):
        self.assertEqual(lj.count_scf_while("a scf.while b scf.while c"), 2)
        self.assertEqual(lj.count_scf_while("scf.for x"), 0)
        self.assertEqual(lj.count_scf_while(""), 0)


# ---------------------------------------------------------------------------
# optional live integration on real v6 kernels (CPU compile only)
# ---------------------------------------------------------------------------

@unittest.skipUnless(os.environ.get("NEMOCHONK_LOOM_INTEGRATION") == "1",
                     "set NEMOCHONK_LOOM_INTEGRATION=1 to run live compiles")
class TestLiveIntegration(unittest.TestCase):
    def test_card_on_real_kernel(self):
        kernel = os.path.join(REPO, "kernels", "gpu",
                              "nc16_dense_w2_zskip.loom")
        if not os.path.exists(kernel):
            self.skipTest("kernel not present")
        with tempfile.TemporaryDirectory() as td:
            comp = lk.compile_loom(kernel, lk.GPU_TARGET_DEFAULT, td,
                                   lk.LOOM_BIN_DEFAULT)
            self.assertEqual(comp["rc"], 0, comp["stderr"][-500:])
            report, skipped = lk.load_report(comp["report"])
            self.assertEqual(report["status"]["name"], "OK")
            entries = report["entries"]["rows"]
            self.assertTrue(entries)
            for e in entries:
                self.assertEqual(e["schedule_hazard_gap_count"], 0)
                self.assertEqual(e["allocation_spill_count"], 0)
            # cliff xcheck agrees with the compiler on the limiting entry
            constraints = report["residency_constraints"]["rows"]
            for e in entries:
                occ = lk.entry_occupancy(e, constraints)
                self.assertEqual(occ["tier_mismatches"], [])
                cx = occ.get("cliff_xcheck")
                if cx and "cut_agrees" in cx:
                    self.assertTrue(cx["cut_agrees"])
                if cx and "add_agrees" in cx:
                    self.assertTrue(cx["add_agrees"])

    def test_judge_mock_pipeline_on_real_kernels(self):
        base = os.path.join(REPO, "kernels", "gpu",
                            "nc16_dense_w2_zskip.loom")
        if not os.path.exists(base):
            self.skipTest("kernel not present")
        with tempfile.TemporaryDirectory() as td:
            lock = os.path.join(td, "judge.lock")
            out = os.path.join(td, "verdict.json")
            rc = lj.main(["--base", base, "--cand", base, "--dry-run",
                          "--mock-speedup", "1.10", "--lock", lock,
                          "--workdir", os.path.join(td, "w"),
                          "--json", out])
            self.assertEqual(rc, 0)
            with open(out) as f:
                v = json.load(f)
            self.assertEqual(v["verdict"], "ACCEPT")
            self.assertFalse(v["pmc_used"])
            self.assertTrue(v["gates"]["static_base"]["gate_ok"])
            self.assertTrue(v["gates"]["sanitizer_cand"]["gate_ok"])
            self.assertEqual(v["gates"]["asan_1wg"]["status"], "skipped")


# ---------------------------------------------------------------------------
# gap attribution + anti-bs verdict (follow-up upgrade)
# ---------------------------------------------------------------------------

def _ns(**kw):
    return argparse.Namespace(**kw)


def _gap_card():
    """Mini card with the new gap-attribution fields populated."""
    card = _mini_card(119, 12, spills=0)
    ce = card["entries"][0]
    ce["occupancy"].update({
        "workgroup_size": {"x": 128, "y": 1, "z": 1, "flat": 128},
        "subgroup_size": 32,
        "max_subgroups_per_simd": 16,
        "vgpr_scheduled_pressure": 119,
        "sgpr_scheduled_pressure": 30,
        "tier_mismatches": [],
        "resources": [{
            "name": "amdgpu.vgpr", "kind": "pooled_resource", "units": 119,
            "rounded_units": 120, "pool_units": 1536,
            "allocation_granularity": 24, "independent_tier_report": 12,
            "limiting_report": True, "tier_calc": 12, "capped": False,
            "cut": {"units": 23, "new_tier": 16}, "cut_note": None,
            "add": {"units": 2, "cliff_units": 121, "new_tier": 10}}]})
    ce["economics"].update({
        "global_load_byte_count": 640, "global_store_byte_count": 64,
        "scalar_alu_count": 10, "wmma_count": 0, "swmmac_count": 0,
        "allocation_spill_plan_count": 0, "materialized_reload_bytes": 0,
        "wait_plan": None})
    ce["waste"] = {
        "waits_per_vmem_load": 2.5, "delay_alu_per_100_valu": 40.0,
        "predication_branch_share": 0.1, "narrow_load_ratio": 0.8,
        "wide_loads_b128_plus": 2, "total_vector_loads": 10,
        "flags": ["UNVECTORIZED LOADS (80% of vector loads are <b128, 8/10)",
                  "WAIT-STATE HEAVY (2.50 s_waitcnt per vmem load)"]}
    ce["hotspot"] = {
        "function": "k", "peak_live_units": 62, "peak_live_values": 50,
        "peak_point": 202, "peak_block": "<anonymous>",
        "peak_operation": "<block-boundary>",
        "top_origins": [{"origin_operation": "low.op",
                         "semantic_tag": "memory.load.u128",
                         "sample_value": "x0", "live_units": 16}],
        "band": {"block": "<anonymous>", "block_index": 0,
                 "first_packet_index": 200, "band_count": 3}}
    card["byte_amp"] = {
        "low_dynamic_issued_bytes": 560, "source_unique_bytes": 322,
        "source_unique_basis": "sum(roots.interval_envelope.unique_byte_count)",
        "ratio": 1.7391, "packet_count": 224, "exact_dynamic_packet_count": 44,
        "unknown_dynamic_packet_count": 180, "dynamic_coverage": 0.1964,
        "caveat": "lower bound: only 44/224 packets have exact dynamic counts (180 unknown)"}
    card["source"] = "mini.loom"
    card["status"] = {"name": "OK", "code": 0}
    card["target_family"] = "amdgpu"
    card["target_key"] = "gfx1151"
    return card


class TestSiliconCeilings(unittest.TestCase):
    def test_gfx_defaults(self):
        c = lk.silicon_ceilings(_ns(target="amdgpu:gfx1151"))
        self.assertEqual(c["family"], "gfx1151")
        self.assertEqual(c["cus"], 40)
        self.assertEqual(c["simds_total"], 160)
        self.assertEqual(c["dram_floor_gbps"], 250.0)
        self.assertEqual(c["dram_nominal_gbps"], 256.0)
        self.assertIn("flowz13", c["provenance"])

    def test_npu_defaults(self):
        c = lk.silicon_ceilings(_ns(
            target="amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"))
        self.assertEqual(c["family"], "xdna2")
        self.assertEqual(c["tiles"], 32)
        self.assertEqual(c["dense_tflops"], 58.98)
        self.assertEqual(c["dense_nominal_tflops"], 60.0)
        self.assertEqual(c["sparse_tflops"], 117.96)
        self.assertEqual(c["sparse_nominal_tflops"], 120.0)
        self.assertEqual(c["dram_mode"], "rw")
        self.assertEqual(c["dram_floor_gbps"], 80.0)
        self.assertEqual(c["dram_read_gbps"], 60.0)
        self.assertEqual(c["dram_rw_gbps"], 80.0)

    def test_npu_read_mode(self):
        c = lk.silicon_ceilings(_ns(
            target="amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11",
            npu_rw_mode="read"))
        self.assertEqual(c["dram_mode"], "read")
        self.assertEqual(c["dram_floor_gbps"], 60.0)

    def test_overrides(self):
        c = lk.silicon_ceilings(_ns(target="amdgpu:gfx1151", cus=20,
                                    simds_per_cu=2, dram_floor_gbps=200.0,
                                    compute_tflops=90.0))
        self.assertEqual(c["simds_total"], 40)
        self.assertEqual(c["dram_floor_gbps"], 200.0)
        self.assertEqual(c["compute_tflops"], 90.0)


class TestGridAnalysis(unittest.TestCase):
    def test_starved(self):
        g = lk.grid_analysis(20, 2, 40, 4, 16)
        self.assertTrue(g["grid_starved"])
        self.assertEqual(g["grid_starved_text"], "GRID-STARVED (20/40 CUs)")
        self.assertEqual(g["capacity_wgs"], 1280)   # 40 * (64 // 2)
        self.assertEqual(g["passes"], 1)
        self.assertIsNone(g["tail_waste_pct"])
        self.assertAlmostEqual(g["grid_utilization"], 20 / 1280.0, places=4)

    def test_tail_wave_multi_pass(self):
        g = lk.grid_analysis(3000, 2, 40, 4, 16)
        self.assertEqual(g["passes"], 3)
        self.assertFalse(g["grid_starved"])
        self.assertAlmostEqual(g["tail_waste_pct"], 21.9, places=1)
        self.assertIn("TAIL-WAVE WASTE", g["tail_waste_text"])

    def test_exact_multiple_no_tail(self):
        g = lk.grid_analysis(2560, 2, 40, 4, 16)
        self.assertEqual(g["passes"], 2)
        self.assertEqual(g["tail_waste_pct"], 0.0)
        self.assertIsNone(g["tail_waste_text"])

    def test_single_pass_under_capacity(self):
        g = lk.grid_analysis(100, 2, 40, 4, 16)
        self.assertEqual(g["passes"], 1)
        self.assertIsNone(g["tail_waste_pct"])
        self.assertFalse(g["grid_starved"])

    def test_huge_workgroup(self):
        g = lk.grid_analysis(50, 128, 40, 4, 16)
        self.assertEqual(g["resident_wgs_per_cu"], 1)
        self.assertEqual(g["capacity_wgs"], 40)

    def test_bad_inputs(self):
        self.assertIsNone(lk.grid_analysis(0, 2, 40, 4))
        self.assertIsNone(lk.grid_analysis(10, 0, 40, 4))
        self.assertIsNone(lk.grid_analysis(10, 2, 0, 4))


class TestByteAmplification(unittest.TestCase):
    def _report(self, **kw):
        mem = {"dynamic_issued_read_byte_count": 304,
               "dynamic_issued_write_byte_count": 256,
               "packet_count": 224, "exact_dynamic_packet_count": 44,
               "unknown_dynamic_packet_count": 180,
               "roots": [{"interval_envelope": {"unique_byte_count": 200}},
                         {"interval_envelope": {"unique_byte_count": 122}}]}
        mem.update(kw)
        return {"source_low": {"memory": mem}}

    def test_ratio_and_caveat(self):
        ba = lk.byte_amplification(self._report())
        self.assertEqual(ba["low_dynamic_issued_bytes"], 560)
        self.assertEqual(ba["source_unique_bytes"], 322)
        self.assertAlmostEqual(ba["ratio"], 560 / 322.0, places=3)
        self.assertIn("lower bound", ba["caveat"])
        self.assertAlmostEqual(ba["dynamic_coverage"], 44 / 224.0, places=3)

    def test_full_coverage_no_caveat(self):
        ba = lk.byte_amplification(self._report(
            packet_count=44, exact_dynamic_packet_count=44,
            unknown_dynamic_packet_count=0))
        self.assertIsNone(ba["caveat"])

    def test_fallback_source_byte_count(self):
        r = self._report(roots=[])
        r["source_low"]["memory"]["source_byte_count"] = 1523
        ba = lk.byte_amplification(r)
        self.assertEqual(ba["source_unique_bytes"], 1523)
        self.assertIn("NOT unique", ba["source_unique_basis"])

    def test_economics_fallback(self):
        r = {"economics": {"memory": {"source_low": {
            "dynamic_issued_read_byte_count": 10,
            "dynamic_issued_write_byte_count": 5,
            "roots": [{"interval_envelope": {"unique_byte_count": 10}}]}}}}
        ba = lk.byte_amplification(r)
        self.assertEqual(ba["low_dynamic_issued_bytes"], 15)
        self.assertAlmostEqual(ba["ratio"], 1.5, places=3)

    def test_empty(self):
        self.assertIsNone(lk.byte_amplification({})["ratio"])


class TestIsaWaste(unittest.TestCase):
    def test_unvectorized_flag(self):
        isa = {"vmem_load": 10, "s_waitcnt": 3, "valu": 100, "s_delay_alu": 5,
               "instruction_count": 200, "v_cndmask": 4, "s_cbranch": 6,
               "load_w32": 8, "load_w128": 2}
        w = lk.isa_waste_metrics(isa)
        self.assertAlmostEqual(w["narrow_load_ratio"], 0.8, places=3)
        self.assertTrue(any("UNVECTORIZED LOADS" in f for f in w["flags"]))

    def test_wait_and_delay_flags(self):
        isa = {"vmem_load": 4, "s_waitcnt": 10, "valu": 100, "s_delay_alu": 40,
               "instruction_count": 100, "v_cndmask": 0, "s_cbranch": 0,
               "load_w128": 4}
        w = lk.isa_waste_metrics(isa)
        self.assertEqual(w["waits_per_vmem_load"], 2.5)
        self.assertEqual(w["delay_alu_per_100_valu"], 40.0)
        self.assertTrue(any("WAIT-STATE HEAVY" in f for f in w["flags"]))
        self.assertTrue(any("VALU DEPENDENCY STALLS" in f for f in w["flags"]))
        self.assertFalse(any("UNVECTORIZED" in f for f in w["flags"]))

    def test_clean(self):
        isa = {"vmem_load": 10, "s_waitcnt": 5, "valu": 1000, "s_delay_alu": 10,
               "instruction_count": 500, "v_cndmask": 1, "s_cbranch": 1,
               "load_w128": 10}
        w = lk.isa_waste_metrics(isa)
        self.assertEqual(w["flags"], [])
        self.assertEqual(w["narrow_load_ratio"], 0.0)

    def test_thresholds_overridable(self):
        isa = {"vmem_load": 10, "s_waitcnt": 3, "valu": 100, "s_delay_alu": 5,
               "instruction_count": 200, "v_cndmask": 0, "s_cbranch": 0,
               "load_w32": 8, "load_w128": 2}
        w = lk.isa_waste_metrics(isa, narrow_flag=0.9)
        self.assertEqual(w["flags"], [])

    def test_none(self):
        self.assertIsNone(lk.isa_waste_metrics(None))


class TestVgprHotspot(unittest.TestCase):
    def _report(self):
        return {
            "pressure_rows": {"rows": [
                {"function": "k", "register_class": "amdgpu.vgpr",
                 "peak_live_units": 62, "peak_live_values": 50,
                 "peak_point": 202, "peak_block": "<anonymous>",
                 "peak_operation": "<block-boundary>"},
                {"function": "k", "register_class": "amdgpu.sgpr",
                 "peak_live_units": 99, "peak_point": 100, "peak_block": "b",
                 "peak_operation": "op"},
                {"function": "other", "register_class": "amdgpu.vgpr",
                 "peak_live_units": 10, "peak_point": 5, "peak_block": "b",
                 "peak_operation": "op"}]},
            "pressure_origin_rows": {"rows": [
                {"function": "k", "register_class": "amdgpu.vgpr",
                 "peak_point": 202, "origin_operation": "low.op",
                 "semantic_tag": "memory.load.u128", "sample_value": "x0",
                 "live_units": 16},
                {"function": "k", "register_class": "amdgpu.vgpr",
                 "peak_point": 202, "origin_operation": "<block-argument>",
                 "semantic_tag": None, "sample_value": "j", "live_units": 17},
                {"function": "k", "register_class": "amdgpu.vgpr",
                 "peak_point": 999, "origin_operation": "low.op",
                 "semantic_tag": None, "sample_value": "zz", "live_units": 99}]},
            "schedule_band_summary_rows": {"rows": [
                {"function": "k", "block": "b0", "block_index": 0,
                 "first_packet_index": 0, "band_count": 2,
                 "origin_operation": "low.live_in", "semantic_tag": None,
                 "sample_value": "kernarg"},
                {"function": "k", "block": "b1", "block_index": 1,
                 "first_packet_index": 200, "band_count": 3,
                 "origin_operation": "low.op",
                 "semantic_tag": "memory.load.u128", "sample_value": "x0"},
                {"function": "k", "block": "b2", "block_index": 2,
                 "first_packet_index": 300, "band_count": 1,
                 "origin_operation": "low.op", "semantic_tag": None,
                 "sample_value": "y"}]},
        }

    def test_hotspot_localization(self):
        hs = lk.vgpr_hotspot(self._report(), "k")
        self.assertEqual(hs["peak_live_units"], 62)
        self.assertEqual(hs["peak_point"], 202)
        # origins at the same peak point only, sorted by live_units desc
        self.assertEqual([o["live_units"] for o in hs["top_origins"]], [17, 16])
        self.assertEqual(hs["top_origins"][0]["sample_value"], "j")
        # containing band: first_packet_index 200 <= 202 < 300
        self.assertEqual(hs["band"]["block"], "b1")
        self.assertEqual(hs["band"]["first_packet_index"], 200)

    def test_no_vgpr_rows(self):
        r = self._report()
        r["pressure_rows"]["rows"] = [
            p for p in r["pressure_rows"]["rows"]
            if p["register_class"] != "amdgpu.vgpr"]
        self.assertIsNone(lk.vgpr_hotspot(r, "k"))
        self.assertIsNone(lk.vgpr_hotspot(self._report(), "missing"))


class TestEvaluateCeiling(unittest.TestCase):
    def _m(self, **kw):
        m = {"bound": "dram", "achieved_gbps": 240.0,
             "dram_floor_gbps": 250.0, "byte_amp": 1.05,
             "grid_utilization": 0.95, "spills": 0, "hazards": 0}
        m.update(kw)
        return m

    def test_all_pass_ceiling_proven(self):
        v = lk.evaluate_ceiling(self._m())
        self.assertEqual(v["verdict"], "CEILING_PROVEN")
        self.assertEqual(v["failed"], [])
        self.assertEqual(v["unknown"], [])

    def test_gate_a_fail(self):
        v = lk.evaluate_ceiling(self._m(achieved_gbps=230.0))  # < 235.0
        self.assertEqual(v["verdict"], "PROVEN_HEADROOM")
        self.assertEqual(v["failed"], ["a"])

    def test_gate_a_boundary(self):
        req = 94.0 / 100.0 * 250.0     # 235.0 GB/s
        v = lk.evaluate_ceiling(self._m(achieved_gbps=req))
        self.assertEqual(v["verdict"], "CEILING_PROVEN")

    def test_gate_b_fail(self):
        v = lk.evaluate_ceiling(self._m(byte_amp=1.2))
        self.assertEqual(v["failed"], ["b"])

    def test_gate_c_fail(self):
        v = lk.evaluate_ceiling(self._m(grid_utilization=0.5))
        self.assertEqual(v["failed"], ["c"])

    def test_gate_d_fail(self):
        self.assertEqual(lk.evaluate_ceiling(self._m(spills=3))["failed"], ["d"])
        self.assertEqual(lk.evaluate_ceiling(self._m(hazards=1))["failed"], ["d"])

    def test_unknown_data_not_a_proof(self):
        v = lk.evaluate_ceiling(self._m(achieved_gbps=None, byte_amp=None,
                                        grid_utilization=None, spills=None,
                                        hazards=None))
        self.assertEqual(v["verdict"], "UNPROVEN_INSUFFICIENT_DATA")
        self.assertEqual(v["unknown"], ["a", "b", "c", "d"])

    def test_false_beats_unknown(self):
        v = lk.evaluate_ceiling(self._m(achieved_gbps=None, byte_amp=5.0))
        self.assertEqual(v["verdict"], "PROVEN_HEADROOM")
        self.assertEqual(v["failed"], ["b"])
        self.assertIn("a", v["unknown"])

    def test_achieved_above_floor_invalidates(self):
        v = lk.evaluate_ceiling(self._m(achieved_gbps=300.0))
        self.assertEqual(v["verdict"], "UNPROVEN_INSUFFICIENT_DATA")
        self.assertIsNone(v["gates"]["a"]["pass"])
        self.assertIn("EXCEEDS", v["gates"]["a"]["detail"])

    def test_compute_bound_gate(self):
        m = self._m(bound="compute", achieved_gbps=None, achieved_tflops=55.0,
                    compute_tflops=58.98)
        v = lk.evaluate_ceiling(m)
        self.assertEqual(v["gates"]["a"]["kind"], "compute")
        self.assertEqual(v["verdict"], "CEILING_PROVEN")  # 55 >= 0.85*58.98
        m["achieved_tflops"] = 40.0
        self.assertEqual(lk.evaluate_ceiling(m)["failed"], ["a"])

    def test_compute_tflops_derived_from_flops_and_ms(self):
        m = self._m(bound="compute", achieved_gbps=None, achieved_tflops=None,
                    compute_tflops=58.98, flops_per_tok=1e12, ms_tok=18.18)
        v = lk.evaluate_ceiling(m)
        self.assertEqual(v["gates"]["a"]["kind"], "compute")
        self.assertTrue(v["gates"]["a"]["pass"])   # ~55 TF >= 50.13 TF


class TestDetermineBound(unittest.TestCase):
    def test_intensity_vs_balance(self):
        # balance = 100e12 / 250.0e9 = 400 flop/B
        self.assertEqual(lk.determine_bound(1000.0, 10.0, 100.0, 250.0), "dram")
        self.assertEqual(lk.determine_bound(10000.0, 10.0, 100.0, 250.0),
                         "compute")

    def test_partial_data(self):
        self.assertEqual(lk.determine_bound(None, 100.0, None, 250.0), "dram")
        self.assertEqual(lk.determine_bound(100.0, None, 50.0, 250.0), "compute")
        self.assertEqual(lk.determine_bound(None, None, None, None), "unknown")


class TestFalsificationRecipe(unittest.TestCase):
    def test_dram(self):
        m = {"bound": "dram", "bytes_per_tok": 1e9, "dram_floor_gbps": 250.0}
        r = lk.falsification_recipe(m, {"dram_floor_gbps": 250.0})
        self.assertIn("NOT dram-bound", r)
        self.assertIn("4.000", r)          # 1e9 B / 250.0 GB/s = 4.000 ms
        self.assertIn("stub the decode ALU", r)

    def test_compute(self):
        m = {"bound": "compute", "flops_per_tok": 1e12, "compute_tflops": 58.98}
        r = lk.falsification_recipe(m, {"dense_tflops": 58.98})
        self.assertIn("NOT compute-bound", r)
        self.assertIn("16.95", r)          # 1e12 / 58.98e12 = 16.96 ms

    def test_no_data(self):
        r = lk.falsification_recipe({"bound": "unknown"}, {})
        self.assertIn("CEILING_PROVEN is refused", r)


class TestAttackVectors(unittest.TestCase):
    def _ctx(self):
        return {
            "ceilings": {"dram_floor_gbps": 250.0, "cus": 40},
            "thresholds": {"byte_amp_max": 1.10, "grid_util_min": 0.90},
            "rows": [{"kernel": "k", "achieved_gbps": 100.0,
                      "pct_ceiling": 41.6, "recoverable_ms_tok": 0.5}],
            "byte_amp": {"ratio": 1.74, "low_dynamic_issued_bytes": 560,
                         "source_unique_bytes": 322, "caveat": "lower bound: x"},
            "grids": {"k": {"total_wg": 20, "grid_starved": True,
                            "grid_starved_text": "GRID-STARVED (20/40 CUs)",
                            "grid_utilization": 0.0156, "capacity_wgs": 1280,
                            "passes": 1, "tail_waste_text": None}},
        }

    def test_ranking_and_limit(self):
        atks = lk.attack_vectors(_gap_card(), self._ctx(), limit=3)
        self.assertEqual(len(atks), 3)
        self.assertEqual([a["rank"] for a in atks], [1, 2, 3])
        self.assertIn("recovers 0.500 ms/tok", atks[0]["text"])   # class 0
        self.assertIn("byte amplification 1.74x", atks[1]["text"])  # class 1
        self.assertIn("GRID-STARVED", atks[2]["text"])

    def test_advisory_leaks_when_no_gate_failures(self):
        ctx = self._ctx()
        ctx["rows"] = []
        ctx["byte_amp"] = {"ratio": 1.0}
        ctx["grids"] = {}
        atks = lk.attack_vectors(_gap_card(), ctx, limit=3)
        texts = " ".join(a["text"] for a in atks)
        self.assertIn("cut 23 vgpr", texts)
        self.assertIn("UNVECTORIZED LOADS", texts)

    def test_empty(self):
        self.assertEqual(lk.attack_vectors({"entries": []}, {"rows": []}), [])


class TestAnalyzeGaps(unittest.TestCase):
    def test_static_only(self):
        card = _gap_card()
        ctx = lk.analyze_gaps(card, _ns(target="amdgpu:gfx1151",
                                        grid=["k=100x1"]))
        self.assertTrue(ctx.get("static_only"))
        self.assertEqual(len(ctx["rows"]), 1)
        self.assertEqual(ctx["rows"][0]["kernel"], "(module)")
        g = ctx["grids"]["k"]
        self.assertEqual(g["total_wg"], 100)
        self.assertEqual(g["waves_per_wg"], 4)     # 128 // 32
        self.assertEqual(g["source"], "--grid")
        # byte-amp flag written back to the card
        self.assertTrue(card["byte_amp"]["flag"])
        self.assertIn("RE-FETCH", card["byte_amp"]["flag_text"])
        # gate b (1.74 > 1.10) and gate c (0.156 < 0.90) fail
        self.assertEqual(ctx["overall_verdict"], "PROVEN_HEADROOM")
        self.assertIn("b", ctx["failed_gates"])
        self.assertIn("c", ctx["failed_gates"])
        self.assertEqual(len(ctx["attacks"]), 3)
        self.assertIn("falsification", ctx)
        self.assertEqual(ctx["thresholds"]["dram_pct"], 94.0)   # gpu gate (a)

    def test_profile_rows_join(self):
        card = _gap_card()
        prof = {"rows": [{"kernel": "k", "grid_x": 291, "grid_y": 1}]}
        roof = [{"kernel": "k", "ms_tok": 10.0, "bytes_per_tok": 1e9,
                 "achieved_gbps": 100.0, "pct_ceiling": 41.6,
                 "recoverable_ms_tok": 5.85}]
        ctx = lk.analyze_gaps(card, _ns(target="amdgpu:gfx1151"),
                              profile=prof, roof_rows=roof)
        self.assertFalse(ctx.get("static_only", False))
        row = ctx["rows"][0]
        self.assertEqual(row["kernel"], "k")
        self.assertEqual(row["bound"], "dram")
        self.assertEqual(row["verdict"]["verdict"], "PROVEN_HEADROOM")
        self.assertIn("a", row["verdict"]["failed"])
        g = ctx["grids"]["k"]
        self.assertEqual(g["total_wg"], 291)
        self.assertEqual(g["source"], "profile-log")
        self.assertIn("4.000", ctx["falsification"])   # 1e9 B / 250.0 GB/s

    def test_grid_spec_overrides_profile(self):
        card = _gap_card()
        prof = {"rows": [{"kernel": "k", "grid_x": 291, "grid_y": 1}]}
        roof = [{"kernel": "k", "ms_tok": 1.0, "bytes_per_tok": 1e9,
                 "achieved_gbps": 1000.0, "pct_ceiling": 415.8,
                 "recoverable_ms_tok": 0.0}]
        ctx = lk.analyze_gaps(card, _ns(target="amdgpu:gfx1151",
                                        grid=["k=50x2"]),
                              profile=prof, roof_rows=roof)
        self.assertEqual(ctx["grids"]["k"]["total_wg"], 100)
        self.assertEqual(ctx["grids"]["k"]["source"], "--grid")

    def test_ceiling_proven_overall(self):
        card = _gap_card()
        card["byte_amp"]["ratio"] = 1.0
        roof = [{"kernel": "k", "ms_tok": 4.17, "bytes_per_tok": 1e9,
                 "achieved_gbps": 240.0, "pct_ceiling": 96.0,
                 "recoverable_ms_tok": 0.0}]
        ctx = lk.analyze_gaps(card, _ns(target="amdgpu:gfx1151",
                                        grid=["k=2000x1"]), roof_rows=roof)
        self.assertEqual(ctx["overall_verdict"], "CEILING_PROVEN")
        self.assertEqual(ctx["failed_gates"], [])
        self.assertEqual(ctx["unknown_gates"], [])


    def test_npu_zero_spills_gate_d_passes(self):
        card = {"is_npu": True, "source": "n.loom", "status": {},
                "target_family": "amd.xdna.aie2p", "target_key": "t",
                "npu": {"entries": [{"allocation_spill_count": 0,
                                     "schedule_hazard_gap_count": 0}]},
                "byte_amp": None}
        ctx = lk.analyze_gaps(card, _ns(target="amd.xdna.aie2p:x"))
        row = ctx["rows"][0]
        self.assertEqual(row["spills"], 0)
        self.assertTrue(row["verdict"]["gates"]["d"]["pass"])
        self.assertEqual(ctx["overall_verdict"], "UNPROVEN_INSUFFICIENT_DATA")
        self.assertEqual(ctx["thresholds"]["dram_pct"], 90.0)   # npu gate (a)
        self.assertEqual(ctx["ceilings"]["dram_floor_gbps"], 80.0)  # rw mode


class TestGridSpecAndFlopsMap(unittest.TestCase):
    def test_parse_grid_spec(self):
        self.assertEqual(lk.parse_grid_spec("k=291x1"), ("k", 291))
        self.assertEqual(lk.parse_grid_spec("4x8"), (None, 32))
        self.assertEqual(lk.parse_grid_spec("k=100"), ("k", 100))
        self.assertEqual(lk.parse_grid_spec("2x2x4"), (None, 16))

    def test_flops_map(self):
        self.assertEqual(lk.load_flops_map(None), {})
        self.assertEqual(lk.load_flops_map("123.5"), {"*": 123.5})
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "f.json")
            with open(p, "w") as f:
                json.dump({"k": 1000.0, "j": {"flops_per_tok": 5.0}}, f)
            self.assertEqual(lk.load_flops_map(p), {"k": 1000.0, "j": 5.0})


class TestAgentBlock(unittest.TestCase):
    def _ctx(self):
        card = _gap_card()
        ctx = lk.analyze_gaps(card, _ns(target="amdgpu:gfx1151",
                                        grid=["k=100x1"]))
        return card, ctx

    def test_agent_block_shape(self):
        card, ctx = self._ctx()
        block = lk.render_agent_block(card, ctx)
        lines = block.splitlines()
        self.assertGreaterEqual(len(lines), 10)
        self.assertLessEqual(len(lines), 45)
        self.assertIn("verdict: PROVEN_HEADROOM", block)
        self.assertIn("top-3 attack vectors:", block)
        self.assertIn("falsification:", block)
        self.assertIn("CEILING_PROVEN", block)     # the rule line
        self.assertIn("byte-amp: 1.74x", block)

    def test_verdict_text(self):
        card, ctx = self._ctx()
        text = lk.render_verdict_text(card, ctx)
        self.assertIn("overall verdict: PROVEN_HEADROOM", text)
        self.assertIn("gates per row", text)
        self.assertIn("LEAK FLAG", text)
        self.assertIn("rule: never claim", text)


class TestRenderTextGapFields(unittest.TestCase):
    def test_waste_hotspot_byteamp_lines(self):
        text = lk.render_text(_gap_card(), _ns())
        self.assertIn("waste: waits/vmem-load=2.5", text)
        self.assertIn("LEAK FLAG: UNVECTORIZED LOADS", text)
        self.assertIn("vgpr hotspot: peak 62 units", text)
        self.assertIn("byte amplification: 1.74x unique", text)
        self.assertIn("RE-FETCH / COALESCING LEAK", text)


class TestDiffGapFields(unittest.TestCase):
    def test_leak_flags_and_byte_amp_delta(self):
        base = _gap_card()
        cand = _gap_card()
        cand["entries"][0]["waste"]["flags"] = []   # candidate fixed the leaks
        cand["byte_amp"] = dict(cand["byte_amp"], ratio=1.02)
        d = lk.diff_cards(base, cand)
        e = d["entries"][0]
        self.assertIn("leak_flags", e)
        self.assertEqual(len(e["leak_flags"]["removed"]), 2)
        self.assertEqual(e["leak_flags"]["added"], [])
        self.assertIn("byte_amp_ratio", d["module"])
        self.assertAlmostEqual(d["module"]["byte_amp_ratio"]["delta"],
                               1.02 - 1.7391, places=3)
        text = lk.render_diff_text(d, "b.loom", "c.loom")
        self.assertIn("leak flags: added=-", text)


class TestLedger(unittest.TestCase):
    def test_append_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "led.jsonl")
            self.assertEqual(lj.load_ledger(p), [])
            lj.append_ledger(p, {"id": "a", "verdict": "ACCEPT"})
            lj.append_ledger(p, {"id": "b", "verdict": "REJECT"})
            self.assertEqual([e["id"] for e in lj.load_ledger(p)], ["a", "b"])
            with open(p, "a") as f:
                f.write("not json\n")
            self.assertEqual(len(lj.load_ledger(p)), 2)   # bad lines skipped

    def test_candidate_id_content_hash(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "c.loom")
            with open(p, "w") as f:
                f.write("kernel A")
            id1 = lj.candidate_id(p)
            self.assertEqual(len(id1), 12)
            with open(p, "w") as f:
                f.write("kernel B")
            self.assertNotEqual(lj.candidate_id(p), id1)
            missing = os.path.join(td, "missing")
            self.assertEqual(lj.candidate_id(missing), lj.candidate_id(missing))

    def test_already_tried_summary(self):
        self.assertIsNone(lj.format_already_tried([]))
        entries = [{"id": "abc", "verdict": "REJECT", "speedup_p50": 1.01,
                    "spread_ppm": 9000, "vgpr_delta": -5, "insn_delta": 3,
                    "hypothesis": "cut vgprs"}]
        s = lj.format_already_tried(entries)
        self.assertIn("do not repeat", s)
        self.assertIn("verdict=REJECT", s)
        self.assertIn("WARNING: hypothesis already tried",
                      lj.format_already_tried(entries, "cut vgprs"))
        self.assertNotIn("WARNING",
                         lj.format_already_tried(entries, "new idea"))

    def test_ledger_deltas(self):
        diff = {"entries": [{"function": "k",
                             "vgpr": {"base": 119, "cand": 78, "delta": -41},
                             "instrs": {"base": 10, "cand": 17, "delta": 7}}]}
        self.assertEqual(lj.ledger_deltas(diff), (-41, 7))
        self.assertEqual(lj.ledger_deltas({"error": "x"}), (None, None))
        self.assertEqual(lj.ledger_deltas(None), (None, None))
        diff2 = {"entries": [
            {"function": "a", "vgpr": {"base": 1, "cand": 2, "delta": 1}},
            {"function": "b", "vgpr": {"base": 1, "cand": 9, "delta": 8}}]}
        self.assertEqual(lj.ledger_deltas(diff2), (8, None))


@unittest.skipUnless(os.environ.get("NEMOCHONK_LOOM_INTEGRATION") == "1",
                     "set NEMOCHONK_LOOM_INTEGRATION=1 to run live compiles")
class TestLiveIntegrationGap(unittest.TestCase):
    def test_card_gap_fields_on_real_kernel(self):
        kernel = os.path.join(REPO, "kernels", "gpu",
                              "nc16_dense_w2_zskip.loom")
        if not os.path.exists(kernel):
            self.skipTest("kernel not present")
        with tempfile.TemporaryDirectory() as td:
            comp = lk.compile_loom(kernel, lk.GPU_TARGET_DEFAULT, td,
                                   lk.LOOM_BIN_DEFAULT)
            self.assertEqual(comp["rc"], 0, comp["stderr"][-500:])
            report, skipped = lk.load_report(comp["report"])
            side = {"path": kernel, "report": report, "notes": None,
                    "isa": None, "skipped": skipped, "compile": comp}
            card = lk.build_card(side, _ns(target=lk.GPU_TARGET_DEFAULT))
            self.assertIn("byte_amp", card)
            self.assertTrue(card["entries"])
            for ce in card["entries"]:
                self.assertIn("waste", ce)
                self.assertIn("hotspot", ce)
            ctx = lk.analyze_gaps(card, _ns(target=lk.GPU_TARGET_DEFAULT,
                                            grid=["64x1"]))
            self.assertTrue(ctx["grids"])
            self.assertIn(ctx["overall_verdict"],
                          ("PROVEN_HEADROOM", "UNPROVEN_INSUFFICIENT_DATA",
                           "CEILING_PROVEN"))
            block = lk.render_agent_block(card, ctx)
            self.assertIn("verdict:", block)
            self.assertIn("falsification:", block)
            text = lk.render_verdict_text(card, ctx)
            self.assertIn("overall verdict:", text)
            # byte amplification on a real report is a real number or None
            ba = card["byte_amp"]
            self.assertTrue(ba["ratio"] is None or ba["ratio"] > 0)

    def test_judge_ledger_end_to_end(self):
        base = os.path.join(REPO, "kernels", "gpu",
                            "nc16_dense_w2_zskip.loom")
        if not os.path.exists(base):
            self.skipTest("kernel not present")
        with tempfile.TemporaryDirectory() as td:
            lock = os.path.join(td, "judge.lock")
            ledger = os.path.join(td, "ledger.jsonl")
            out = os.path.join(td, "verdict.json")
            argv = ["--base", base, "--cand", base, "--dry-run",
                    "--mock-speedup", "1.10", "--lock", lock,
                    "--workdir", os.path.join(td, "w"),
                    "--ledger", ledger, "--hypothesis", "identity cand",
                    "--json", out]
            rc = lj.main(argv)
            self.assertEqual(rc, 0)
            entries = lj.load_ledger(ledger)
            self.assertEqual(len(entries), 1)
            e = entries[0]
            self.assertEqual(e["verdict"], "ACCEPT")
            self.assertEqual(e["hypothesis"], "identity cand")
            self.assertIsNotNone(e["speedup_p50"])
            self.assertEqual(len(e["id"]), 12)
            with open(out) as f:
                v = json.load(f)
            self.assertEqual(v["ledger"]["prior_attempts"], 0)
            self.assertFalse(v["ledger"]["duplicate_hypothesis"])
            # second run: prior attempt recorded, duplicate hypothesis flagged
            rc = lj.main(argv)
            self.assertEqual(rc, 0)
            self.assertEqual(len(lj.load_ledger(ledger)), 2)
            with open(out) as f:
                v = json.load(f)
            self.assertEqual(v["ledger"]["prior_attempts"], 1)
            self.assertTrue(v["ledger"]["duplicate_hypothesis"])


if __name__ == "__main__":
    unittest.main()
