#!/usr/bin/env python3
"""Offline unit tests for tools/loom_prof.py, tools/loom_probe.py,
tools/loom_npu_prof.py, and runtime/loom_gpu_hal.cc pure-CPU analyzers.

100% CPU-only: scrubs HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES /
CUDA_VISIBLE_DEVICES and NEVER opens /dev/kfd or /dev/accel/accel0.

Run:
    python3 -m unittest tests.test_loom_prof -v
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import tempfile
import unittest

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import loom_probe as lp  # noqa: E402
import loom_npu_prof as lnp  # noqa: E402
import loom_prof as prof  # noqa: E402


# ---------------------------------------------------------------------------
# 1. AQL dispatch timeline & intra/inter-CB bubble attribution
# ---------------------------------------------------------------------------

class TestAqlBubbleAttribution(unittest.TestCase):
    def test_single_cb_bubbles_and_async_overlap(self):
        # 100 MHz clock => 100,000 ticks = 1.0 ms; 100 ticks = 1.0 us
        # sub 1:
        #   d0: [1000, 3000]  (20 us)
        #   d1: [2500, 4000]  (15 us, overlaps d0 by 5 us!)
        #   gap: [4000, 5000] (10 us intra-CB bubble)
        #   d2: [5000, 9000]  (40 us)
        # sub 1 span = 8000 ticks (80 us), union_busy = 7000 ticks (70 us),
        # sum = 7500 ticks (75 us), overlap = 500 ticks (5 us), intra_bubble = 1000 ticks (10 us)
        dispatches = [
            {"submission_id": 1, "kernel": "k_a", "grid": [40, 1, 1], "start_tick": 1000, "end_tick": 3000},
            {"submission_id": 1, "kernel": "k_b", "grid": [20, 1, 1], "start_tick": 2500, "end_tick": 4000},
            {"submission_id": 1, "kernel": "k_c", "grid": [80, 1, 1], "start_tick": 5000, "end_tick": 9000},
        ]
        res = prof.analyze_dispatch_records(dispatches, ts_freq_hz=100_000_000)
        tl = res["timeline"]
        self.assertEqual(tl["total_submissions"], 1)
        self.assertEqual(tl["total_dispatches"], 3)
        self.assertAlmostEqual(tl["gpu_span_ms"], 0.080, places=6)
        self.assertAlmostEqual(tl["gpu_busy_ms"], 0.070, places=6)
        self.assertAlmostEqual(tl["sum_dispatches_ms"], 0.075, places=6)
        self.assertAlmostEqual(tl["overlap_ms"], 0.005, places=6)
        self.assertAlmostEqual(tl["intra_cb_bubble_ms"], 0.010, places=6)
        self.assertAlmostEqual(tl["inter_cb_bubble_ms"], 0.000, places=6)
        self.assertEqual(len(tl["top_gaps"]), 1)
        self.assertEqual(tl["top_gaps"][0]["kind"], "intra_cb")
        self.assertAlmostEqual(tl["top_gaps"][0]["gap_us"], 10.0, places=3)
        self.assertEqual(tl["top_gaps"][0]["prev_kernel"], "k_b")
        self.assertEqual(tl["top_gaps"][0]["next_kernel"], "k_c")

    def test_multi_cb_inter_submission_bubble(self):
        # sub 1: [0, 100_000] (1.0 ms)
        # inter-CB gap: [100_000, 150_000] (0.5 ms = 500 us)
        # sub 2: [150_000, 350_000] (2.0 ms, with 0.2 ms intra gap inside)
        dispatches = [
            {"submission_id": 10, "kernel": "dense_w1", "grid": [64, 1, 1], "start_tick": 0, "end_tick": 100_000},
            {"submission_id": 11, "kernel": "moe_mix", "grid": [32, 1, 1], "start_tick": 150_000, "end_tick": 230_000},
            {"submission_id": 11, "kernel": "rmsnorm", "grid": [1, 1, 1], "start_tick": 250_000, "end_tick": 350_000},
        ]
        res = prof.analyze_dispatch_records(dispatches, ts_freq_hz=100_000_000)
        tl = res["timeline"]
        self.assertEqual(tl["total_submissions"], 2)
        self.assertAlmostEqual(tl["gpu_span_ms"], 3.5, places=5)
        self.assertAlmostEqual(tl["gpu_busy_ms"], 2.8, places=5)
        self.assertAlmostEqual(tl["intra_cb_bubble_ms"], 0.2, places=5)
        self.assertAlmostEqual(tl["inter_cb_bubble_ms"], 0.5, places=5)
        self.assertAlmostEqual(tl["total_bubble_ms"], 0.7, places=5)
        self.assertAlmostEqual(tl["bubble_pct"], 20.0, places=2)
        self.assertEqual(tl["top_gaps"][0]["kind"], "inter_cb")
        self.assertAlmostEqual(tl["top_gaps"][0]["gap_us"], 500.0, places=2)
        self.assertEqual(tl["top_gaps"][0]["prev_kernel"], "dense_w1")
        self.assertEqual(tl["top_gaps"][0]["next_kernel"], "moe_mix")

    def test_parse_hal_v1_json_and_legacy_text(self):
        v1 = {
            "schema": "nc16.hal.profile.v1",
            "ts_freq_hz": 100000000,
            "dropped_events": 0,
            "summary": {
                "total_submissions": 2,
                "total_dispatches": 10,
                "gpu_span_ms": 10.0,
                "gpu_busy_ms": 8.5,
                "sum_dispatches_ms": 8.7,
                "intra_cb_bubble_ms": 0.5,
                "inter_cb_bubble_ms": 1.0,
                "overlap_ms": 0.2,
                "host_submit_ms": 0.12,
                "host_wait_ms": 9.8,
            },
            "kernels": [
                {"kernel": "k1", "grid": [80, 1, 1], "dispatches": 10, "total_ms": 8.7,
                 "pct_dispatches": 100.0, "avg_us": 870.0, "max_us": 900.0}
            ],
            "top_gaps": [],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(v1, f)
            p_json = f.name
        legacy_txt = (
            "=== NC16_HAL_PROFILE (freq=100000000 Hz, 4 steady 1-CB subs, dropped=0, 100 dispatches/tok) ===\n"
            "  Span (last_end - first_start): 12.500 ms/tok | Sum(dispatches): 12.000 ms/tok | Gaps/barriers: 0.500 ms/tok\n"
            "  nc16_k1_dense [128x1]   n= 20.0   12.000 ms/tok  avg=  600.0 us  max=  700.0 us\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(legacy_txt)
            p_txt = f.name
        try:
            r1 = prof.parse_hal_trace(p_json)
            self.assertEqual(r1["format"], "nc16.hal.profile.v1")
            self.assertAlmostEqual(r1["timeline"]["total_bubble_ms"], 1.5, places=4)
            self.assertAlmostEqual(r1["timeline"]["bubble_pct"], 15.0, places=2)

            r2 = prof.parse_hal_trace(p_txt)
            self.assertEqual(r2["format"], "nc16.hal.profile.text")
            self.assertAlmostEqual(r2["timeline"]["intra_cb_bubble_ms"], 0.5, places=4)
            self.assertEqual(r2["kernels"][0]["kernel"], "nc16_k1_dense")
        finally:
            os.unlink(p_json)
            os.unlink(p_txt)


# ---------------------------------------------------------------------------
# 2. C++ libnc16_loom_hal.so pure-CPU analyzer parity (ctypes, zero /dev/kfd)
# ---------------------------------------------------------------------------

class _CDispatchRec(ctypes.Structure):
    _fields_ = [
        ("submission_id", ctypes.c_uint64),
        ("executable_id", ctypes.c_uint64),
        ("function_ordinal", ctypes.c_uint32),
        ("command_index", ctypes.c_uint32),
        ("workgroup_count", ctypes.c_uint32 * 3),
        ("pad", ctypes.c_uint32),
        ("start_tick", ctypes.c_uint64),
        ("end_tick", ctypes.c_uint64),
    ]


class _CProfileSummary(ctypes.Structure):
    _fields_ = [
        ("ts_freq_hz", ctypes.c_uint64),
        ("total_submissions", ctypes.c_uint64),
        ("total_dispatches", ctypes.c_uint64),
        ("dropped_events", ctypes.c_uint64),
        ("gpu_span_ms", ctypes.c_double),
        ("gpu_busy_ms", ctypes.c_double),
        ("sum_dispatches_ms", ctypes.c_double),
        ("intra_cb_bubble_ms", ctypes.c_double),
        ("inter_cb_bubble_ms", ctypes.c_double),
        ("overlap_ms", ctypes.c_double),
        ("host_submit_ms", ctypes.c_double),
        ("host_wait_ms", ctypes.c_double),
        ("host_submits", ctypes.c_uint64),
        ("host_waits", ctypes.c_uint64),
    ]


class _CProbeHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint64),
        ("clock_mode", ctypes.c_uint64),
        ("clock_freq_hz", ctypes.c_uint64),
        ("num_regions", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class _CProbeSlot(ctypes.Structure):
    _fields_ = [
        ("total_ticks", ctypes.c_uint64),
        ("sample_count", ctypes.c_uint64),
        ("aux_ticks", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


def _find_hal_so() -> str | None:
    cands = [
        os.environ.get("NC16_LOOM_HAL_SO", ""),
        os.path.join(REPO_ROOT, "runtime", "build", "libnc16_loom_hal.so"),
        "/tmp/nc16_prof_build/libnc16_loom_hal.so",
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return None


class TestCppHalOfflineAnalyzers(unittest.TestCase):
    def test_cpp_analyze_dispatches_and_probe_parse(self):
        so_path = _find_hal_so()
        if not so_path:
            self.skipTest("libnc16_loom_hal.so not built; set NC16_LOOM_HAL_SO")
        lib = ctypes.CDLL(so_path)

        # 1. Dispatch timeline analyzer (pure CPU, never touches /dev/kfd)
        recs = (_CDispatchRec * 3)()
        recs[0].submission_id, recs[0].start_tick, recs[0].end_tick = 1, 0, 100_000
        recs[1].submission_id, recs[1].start_tick, recs[1].end_tick = 2, 150_000, 230_000
        recs[2].submission_id, recs[2].start_tick, recs[2].end_tick = 2, 250_000, 350_000
        summ = _CProfileSummary()
        rc = lib.nc16_hal_analyze_dispatches(recs, 3, ctypes.c_uint64(100_000_000), ctypes.byref(summ))
        self.assertEqual(rc, 0)
        self.assertEqual(summ.total_submissions, 2)
        self.assertEqual(summ.total_dispatches, 3)
        self.assertAlmostEqual(summ.gpu_span_ms, 3.5, places=5)
        self.assertAlmostEqual(summ.gpu_busy_ms, 2.8, places=5)
        self.assertAlmostEqual(summ.intra_cb_bubble_ms, 0.2, places=5)
        self.assertAlmostEqual(summ.inter_cb_bubble_ms, 0.5, places=5)

        # 2. Binary LOOMPROF buffer parser parity between Python packer and C++ parser
        raw = lp.pack_probe_buffer(
            [(12000, 10, 48000, 0), (3000, 10, 9000, 0)],
            clock_mode="both",
            clock_freq_hz=100_000_000,
        )
        hdr = _CProbeHeader()
        slots = (_CProbeSlot * 4)()
        n = lib.nc16_hal_probe_parse_buffer(raw, ctypes.c_uint64(len(raw)), ctypes.byref(hdr), slots, 4)
        self.assertEqual(n, 2)
        self.assertEqual(hdr.magic, lp.PROBE_MAGIC)
        self.assertEqual(hdr.clock_mode, 2)
        self.assertEqual(slots[0].total_ticks, 12000)
        self.assertEqual(slots[0].sample_count, 10)
        self.assertEqual(slots[0].aux_ticks, 48000)
        self.assertEqual(slots[1].total_ticks, 3000)


# ---------------------------------------------------------------------------
# 3. .loom source-region clock-probe injection, stripping & binary dump parsing
# ---------------------------------------------------------------------------

SYNTH_LOOM = """amdgpu.target<gfx1151> @t_w64 {subgroup_size = 64}

kernel.def target(@t_w64) export("demo_k") @demo_k(%n: index) {
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%n, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%dim: index, %in_arg: buffer, %out_arg: buffer) {
  %in_b, %out_b = buffer.assume.noalias %in_arg, %out_arg : buffer, buffer
  %tid = kernel.workitem.id<x> : index
  %c0 = index.constant 0 : index
  %c64 = index.constant 64 : index
  %o0 = index.constant 0 : offset
  %z = scalar.constant 0.0 : f32
  %iv = buffer.view %in_b[%o0] : buffer -> view<[%dim]xf32>
  %ov = buffer.view %out_b[%o0] : buffer -> view<[%dim]xf32>
  // @loom_prof:region hot_dot
  %acc = scf.for %i = [%tid to %dim step %c64](%a = %z : f32) -> (f32) {
    %x = view.load %iv[%i] : view<[%dim]xf32> -> f32
    %na = scalar.addf %a, %x : f32
    scf.yield %na : f32
  }
  // @loom_prof:end
  view.store %acc, %ov[%tid] : f32, view<[%dim]xf32>
  kernel.return
}
"""


class TestLoomProbeInjector(unittest.TestCase):
    def test_explicit_region_inject_and_exact_strip_roundtrip(self):
        probed, pmap = lp.inject_probes(SYNTH_LOOM, source_file="demo.loom", clock_mode="realtime")
        self.assertEqual(pmap["num_regions"], 1)
        r0 = pmap["regions"][0]
        self.assertEqual(r0["kernel"], "demo_k")
        self.assertEqual(r0["name"], "hot_dot")
        self.assertEqual(r0["kind"], "explicit")
        self.assertEqual(r0["slot_u64_offset"], 8)
        self.assertIn("s_sendmsg_rtn_b32 {message = 131}", probed)
        self.assertIn("view.atomic.reduce<addi>", probed)
        self.assertIn("%__loom_prof_buf: buffer", probed)

        stripped = lp.strip_probes(probed)
        self.assertEqual(stripped, SYNTH_LOOM)

    def test_auto_loop_discovery_and_cycles_mode(self):
        no_markers = "\n".join(
            ln for ln in SYNTH_LOOM.splitlines() if "@loom_prof" not in ln
        ) + "\n"
        probed, pmap = lp.inject_probes(no_markers, source_file="auto.loom", clock_mode="cycles", auto_loops=True)
        self.assertEqual(pmap["num_regions"], 1)
        self.assertEqual(pmap["regions"][0]["kind"], "scf.for")
        self.assertIn("s_getreg_b32 {hwreg = 38941}", probed)
        self.assertIn("1048575", probed)  # 20-bit wrap mask
        self.assertEqual(lp.strip_probes(probed), no_markers)

    def test_pack_and_parse_probe_dump_with_map(self):
        _, pmap = lp.inject_probes(SYNTH_LOOM, source_file="demo.loom", clock_mode="both")
        raw = lp.pack_probe_buffer([(50000, 100, 1_350_000, 0)], clock_mode="both", clock_freq_hz=100_000_000)
        parsed = lp.parse_probe_buffer(raw, pmap)
        self.assertEqual(parsed["clock_mode"], "both")
        self.assertEqual(parsed["num_regions"], 1)
        reg = parsed["regions"][0]
        self.assertEqual(reg["name"], "hot_dot")
        self.assertAlmostEqual(reg["pct_cycles"], 100.0)
        self.assertAlmostEqual(reg["avg_us"], 5.0, places=3)  # 500 ticks @ 100 MHz = 5 us
        self.assertAlmostEqual(reg["avg_cycles"], 13500.0, places=1)

    def test_real_kernel_loom_compile_isa_verification(self):
        kernel_path = os.path.join(REPO_ROOT, "kernels", "gpu", "nc16_abliterate.loom")
        loom_compile = os.path.join(lp.LOOM_BIN_DEFAULT, "loom-compile")
        if not (os.path.isfile(kernel_path) and os.path.isfile(loom_compile)):
            self.skipTest("loom-compile or nc16_abliterate.loom unavailable")
        for mode in ("realtime", "cycles", "both"):
            ver = lp.verify_probe_isa(kernel_path, clock_mode=mode, auto_loops=True)
            self.assertTrue(ver["ok"], f"mode={mode} failed: {json.dumps(ver, indent=2)}")
            self.assertEqual(ver["base_rc"], 0)
            self.assertEqual(ver["probed_rc"], 0)
            self.assertTrue(ver["roundtrip_strip_exact"])
            self.assertGreaterEqual(ver["num_regions"], 3)
            self.assertLessEqual(ver["isa_checks"]["max_vgpr_delta"], 2)
            self.assertTrue(ver["isa_checks"]["occupancy_unchanged"])
            self.assertTrue(ver["isa_checks"]["zero_spills"])
            self.assertEqual(ver["isa_checks"]["prod_san_syms"], 0)


# ---------------------------------------------------------------------------
# 4. XDNA2 psamp, pmap, Core_Status decoding, and roofline math
# ---------------------------------------------------------------------------

PSAMP_TEXT = """# h_clock_mhz=1800
col=0 row=2 pc=0x0140 count=520 state=LOCK_STALL
col=1 row=2 pc=0x0140 count=80  state=LOCK_STALL
col=0 row=2 pc=0x0180 count=300 state=ACTIVE
col=0 row=3 pc=0x0210 count=100 state=DMA_WAIT
"""

PMAP_TEXT = """# pc symbol file:line [gen] [vliw]
0x0140: mma_2x2_core+0x40  kernels/npu/nc16_npu_dense_bfp16.loom:52  gen:gen_fast_npu_gemms.py:142  [acq.lock | vlda.fill.512]
0x0180-0x0190: mma_2x2_core+0x80  kernels/npu/nc16_npu_dense_bfp16.loom:68-74  gen:gen_fast_npu_gemms.py:180  [mma.bfp16ebs8.m8n8k8 | vlda.pop | vldb.pop]
0x0210: dma_epilogue  kernels/npu/nc16_npu_dense_bfp16.loom:310  [vst.acc | dma.wait]
"""


class TestXdna2Profiler(unittest.TestCase):
    def test_core_status_bitmask_decoding(self):
        self.assertEqual(lnp.classify_core_status(1 << 0), "active_compute")
        self.assertEqual(lnp.classify_core_status((1 << 0) | (1 << 6)), "lock_stall")
        self.assertEqual(lnp.classify_core_status((1 << 0) | (1 << 10)), "stream_stall")
        self.assertEqual(lnp.classify_core_status((1 << 0) | (1 << 2)), "mem_stall")
        self.assertEqual(lnp.classify_core_status((1 << 0) | (1 << 12)), "cascade_stall")
        self.assertEqual(lnp.classify_core_status(1 << 20), "idle_done")

    def test_psamp_text_csv_json_and_pmap_correlation(self):
        ps = lnp.parse_psamp(PSAMP_TEXT)
        self.assertEqual(ps["h_clock_mhz"], 1800.0)
        self.assertEqual(ps["total_samples"], 1000)
        self.assertAlmostEqual(ps["stall_pct"]["lock_stall"], 60.0)
        self.assertAlmostEqual(ps["stall_pct"]["active_compute"], 30.0)
        self.assertAlmostEqual(ps["stall_pct"]["dma_wait"], 10.0)

        pm = lnp.parse_pmap(PMAP_TEXT)
        self.assertEqual(len(pm), 3)
        hs = lnp.correlate_psamp_pmap(ps, pm, total_exec_ms=2.0)
        self.assertEqual(hs[0]["pc_hex"], "0x0140")
        self.assertEqual(hs[0]["start_line"], 52)
        self.assertEqual(hs[0]["gen_file"], "gen_fast_npu_gemms.py")
        self.assertEqual(hs[0]["gen_line"], 142)
        self.assertEqual(hs[0]["stall_class"], "lock_stall")
        self.assertAlmostEqual(hs[0]["avg_us"], 1200.0, places=2)  # 60% of 2.0 ms

        # CSV parser check
        csv_text = "pc,count,state,col,row\n0x0184,250,0x1,0,2\n0x0140,750,0x41,0,2\n"
        ps_csv = lnp.parse_psamp(csv_text)
        self.assertEqual(ps_csv["total_samples"], 1000)
        self.assertAlmostEqual(ps_csv["stall_pct"]["lock_stall"], 75.0)
        self.assertAlmostEqual(ps_csv["stall_pct"]["active_compute"], 25.0)
        # 0x0184 lands inside 0x0180-0x0190 range!
        hs_csv = lnp.correlate_psamp_pmap(ps_csv, pm)
        by_pc = {h["pc_hex"]: h for h in hs_csv}
        self.assertEqual(by_pc["0x0184"]["start_line"], 68)
        self.assertEqual(by_pc["0x0184"]["end_line"], 74)

    def test_xdna2_roofline_dense_sparse_and_clock_scaling(self):
        # 58.98 GFLOPs in 1.0 ms @ 1800 MHz => 58.98 TF (100% dense peak)
        r_dense = lnp.compute_xdna2_roofline(1.0, flops=58.98e9, bytes_transferred=40e6, sparse_2_4=False, h_clock_mhz=1800.0)
        self.assertAlmostEqual(r_dense["achieved_tflops"], 58.98, places=2)
        self.assertAlmostEqual(r_dense["pct_compute_peak"], 100.0, places=1)
        self.assertAlmostEqual(r_dense["achieved_gbps"], 40.0, places=2)
        self.assertAlmostEqual(r_dense["pct_dram_floor"], 50.0, places=1)

        # 2:4 sparse at 900 MHz (half clock) => peak 58.98 TF instead of 117.96 TF
        r_sp = lnp.compute_xdna2_roofline(1.0, flops=58.98e9, sparse_2_4=True, h_clock_mhz=900.0)
        self.assertAlmostEqual(r_sp["peak_tflops"], 58.98, places=2)
        self.assertAlmostEqual(r_sp["pct_compute_peak"], 100.0, places=1)

    def test_analyze_real_npu_loom_source(self):
        p = os.path.join(REPO_ROOT, "kernels", "npu", "nc16_npu_dense_bfp16.loom")
        if not os.path.isfile(p):
            self.skipTest("nc16_npu_dense_bfp16.loom not present")
        info = lnp.analyze_npu_loom_source(p)
        self.assertGreater(info["line_count"], 1000)
        fns = {f["function"]: f for f in info["functions"]}
        self.assertIn("mma_2x2_core", fns)
        self.assertGreater(fns["mma_2x2_core"]["mma_ops"], 50)
        self.assertGreater(fns["mma_2x2_core"]["vload_ops"], 50)


# ---------------------------------------------------------------------------
# 5. Roofline math, --diff regression detection & CLI end-to-end
# ---------------------------------------------------------------------------

class TestUnifiedCardAndDiff(unittest.TestCase):
    def _gpu_card_fixture(self, span_ms, bubble_ms, k_ms, vgpr, waves, reg_ticks):
        return {
            "schema": "loom.prof.v1",
            "target": "gfx1151",
            "source": "demo.loom",
            "ceilings": {"cus": 40, "simds": 160, "dram_floor_gbps": 250.0, "dram_nominal_gbps": 256.0},
            "timeline": {
                "total_submissions": 1,
                "total_dispatches": 10,
                "gpu_span_ms": span_ms,
                "gpu_busy_ms": span_ms - bubble_ms,
                "sum_dispatches_ms": k_ms,
                "intra_cb_bubble_ms": bubble_ms,
                "inter_cb_bubble_ms": 0.0,
                "total_bubble_ms": bubble_ms,
                "bubble_pct": round(100.0 * bubble_ms / span_ms, 2),
                "top_gaps": [],
            },
            "kernels": [{
                "kernel": "nc16_k1_dense",
                "grid": [80, 1, 1],
                "dispatches": 10,
                "total_ms": k_ms,
                "pct_total": 100.0,
                "achieved_gbps": round(2.0e9 / (k_ms * 1e-3) / 1e9, 2),
                "pct_dram_floor": round(100.0 * (2.0 / (k_ms * 1e-3)) / 250.0, 1),
                "vgpr": vgpr,
                "waves_per_simd": waves,
                "spills": 0,
                "hazards": 0,
            }],
            "hotspots": [{
                "id": "region:nc16_k1_dense:inner_k",
                "kernel": "nc16_k1_dense",
                "name": "inner_k",
                "file": "nc16_k1_dense.loom",
                "start_line": 123,
                "end_line": 160,
                "pct_cycles": 80.0,
                "total_ticks": reg_ticks,
                "avg_us": reg_ticks / 1000.0,
                "stall_class": "vmem_wait",
            }],
            "stall_breakdown": {},
        }

    def test_diff_detects_regression_and_explains_why(self):
        base = self._gpu_card_fixture(span_ms=10.0, bubble_ms=0.2, k_ms=9.8, vgpr=96, waves=16, reg_ticks=80000)
        # Candidate regressed VGPR 96 -> 104 (dropped occupancy 16 -> 12!) and slowed down +15%
        cand = self._gpu_card_fixture(span_ms=11.5, bubble_ms=0.2, k_ms=11.3, vgpr=104, waves=12, reg_ticks=96000)
        d = prof.diff_profiles(base, cand)
        self.assertEqual(d["verdict"], "REGRESSED")
        self.assertAlmostEqual(d["primary_delta_pct"], 15.0, places=1)
        txt = prof.render_diff_text(d, "base.json", "cand.json")
        self.assertIn("REGRESSED", txt)
        self.assertIn("vgpr 96->104 (+8)", txt)
        self.assertIn("occ 16w->12w (-4)", txt)
        self.assertIn("L123", txt)

    def test_diff_detects_improvement_and_noise(self):
        base = self._gpu_card_fixture(span_ms=10.0, bubble_ms=1.0, k_ms=9.0, vgpr=118, waves=12, reg_ticks=80000)
        win = self._gpu_card_fixture(span_ms=8.2, bubble_ms=0.2, k_ms=8.0, vgpr=92, waves=16, reg_ticks=64000)
        d_win = prof.diff_profiles(base, win)
        self.assertEqual(d_win["verdict"], "IMPROVED")
        self.assertLess(d_win["primary_delta_pct"], -15.0)

        noise = self._gpu_card_fixture(span_ms=10.05, bubble_ms=1.0, k_ms=9.05, vgpr=118, waves=12, reg_ticks=80400)
        d_noise = prof.diff_profiles(base, noise)
        self.assertEqual(d_noise["verdict"], "NOISE")

    def test_cli_end_to_end_gpu_npu_and_diff(self):
        with tempfile.TemporaryDirectory() as td:
            # GPU card from HAL JSON + probe dump + bytes json
            hal_json = os.path.join(td, "hal.json")
            bytes_json = os.path.join(td, "bytes.json")
            probe_bin = os.path.join(td, "probe.bin")
            probe_map = os.path.join(td, "probe.map.json")
            card_a = os.path.join(td, "card_a.json")
            card_b = os.path.join(td, "card_b.json")
            diff_out = os.path.join(td, "diff.json")

            _, pmap = lp.inject_probes(SYNTH_LOOM, source_file="demo.loom", clock_mode="realtime")
            with open(probe_map, "w") as f:
                json.dump(pmap, f)
            with open(probe_bin, "wb") as f:
                f.write(lp.pack_probe_buffer([(40000, 10, 0, 0)], clock_mode="realtime", clock_freq_hz=100_000_000))
            with open(bytes_json, "w") as f:
                json.dump({"demo_k": 2.0e9}, f)
            with open(hal_json, "w") as f:
                json.dump({
                    "ts_freq_hz": 100_000_000,
                    "dispatches": [
                        {"submission_id": 1, "kernel": "demo_k", "grid": [40, 1, 1], "start_tick": 0, "end_tick": 1_000_000}
                    ],
                }, f)

            rc = prof.main([
                "gpu", "--hal-trace", hal_json, "--probe-dump", probe_bin,
                "--probe-map", probe_map, "--bytes-json", bytes_json, "--json", card_a,
            ])
            self.assertEqual(rc, 0)
            with open(card_a, encoding="utf-8") as f:
                c1 = json.load(f)
            self.assertEqual(c1["target"], "gfx1151")
            self.assertAlmostEqual(c1["kernels"][0]["achieved_gbps"], 200.0, places=1)
            self.assertAlmostEqual(c1["kernels"][0]["pct_dram_floor"], 80.0, places=1)
            self.assertEqual(c1["hotspots"][0]["name"], "hot_dot")

            # NPU card from psamp + pmap
            ps_path = os.path.join(td, "psamp.txt")
            pm_path = os.path.join(td, "pmap.txt")
            with open(ps_path, "w") as f:
                f.write(PSAMP_TEXT)
            with open(pm_path, "w") as f:
                f.write(PMAP_TEXT)
            rc = prof.main([
                "npu", "--psamp", ps_path, "--pmap", pm_path,
                "--exec-ms", "2.0", "--flops", "80e9", "--bytes", "100e6",
                "--json", card_b,
            ])
            self.assertEqual(rc, 0)
            with open(card_b, encoding="utf-8") as f:
                c2 = json.load(f)
            self.assertEqual(c2["target"], "xdna2")
            self.assertAlmostEqual(c2["roofline"]["achieved_tflops"], 40.0, places=2)
            self.assertEqual(c2["hotspots"][0]["stall_class"], "lock_stall")
            self.assertEqual(c2["hotspots"][0]["start_line"], 52)

            # --diff shorthand CLI test
            rc = prof.main(["--diff", card_a, card_a, "--json", diff_out])
            self.assertEqual(rc, 0)
            with open(diff_out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["verdict"], "NOISE")

            # sqtt-status CLI test
            self.assertEqual(prof.main(["sqtt-status", "--json-stdout"]), 0)


if __name__ == "__main__":
    unittest.main()
