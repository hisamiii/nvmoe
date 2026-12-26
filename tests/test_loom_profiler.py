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
        rows = lk.roofline_join(p, bytes_map, 240.5, 220.0)
        by = {r["kernel"]: r for r in rows}
        multi = by["nc16_k1_bf16_v5_multi"]
        self.assertAlmostEqual(multi["achieved_gbps"],
                               round(2.667e9 / 10.670 / 1e6, 2))
        self.assertAlmostEqual(multi["pct_ceiling"],
                               round(100 * multi["achieved_gbps"] / 240.5, 1))
        # recoverable = ms - bytes/(220e6)
        expect_rec = max(0.0, 10.670 - 2.667e9 / 220e6)
        self.assertAlmostEqual(multi["recoverable_ms_tok"],
                               round(expect_rec, 4))
        # ksplit: 3.548 ms/tok aggregated, 1e9 bytes -> 281.9 GB/s > ceiling
        ks = by["nc16_k1_bf16_v5_ksplit"]
        self.assertAlmostEqual(ks["ms_tok"], 3.548)
        self.assertGreater(ks["achieved_gbps"], 240.5)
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


if __name__ == "__main__":
    unittest.main()
