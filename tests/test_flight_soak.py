#!/usr/bin/env python3
"""End-to-end and unit tests for scripts/flight_soak.py on flowz13.

Verifies:
  - Live read-only sysfs telemetry on flowz13 (BAT0, amdgpu hwmon, DPM == auto,
    graceful RAPL handling, /proc/<pid>/status, dmesg delta).
  - Hard PASS/FAIL gate logic (RSS <= 16.0 GiB, swap == 0, DPM == auto,
    dmesg faults == 0, stray procs == 0, NPU prefill GPU busy == 0%).
  - OpenAI /v1/chat/completions SSE streaming client & tool-call JSON validation.
  - Full CLI end-to-end run of flight_soak.py --mock-server (PASS + forced RSS FAIL)
    with JSON + Markdown scorecard generation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import flight_soak as fs  # noqa: E402


class TestFlowz13SysfsTelemetry(unittest.TestCase):
    def test_real_bat0_read_only(self) -> None:
        bat = fs.read_bat0()
        self.assertTrue(bat.available, "Expected BAT0 to be present on flowz13")
        self.assertIsNotNone(bat.capacity_pct)
        assert bat.capacity_pct is not None
        self.assertGreaterEqual(bat.capacity_pct, 0)
        self.assertLessEqual(bat.capacity_pct, 100)
        self.assertIsNotNone(bat.voltage_v)
        assert bat.voltage_v is not None
        self.assertGreater(bat.voltage_v, 5.0)
        self.assertIn(bat.power_method, ("power_now", "current_x_voltage"))

    def test_bat0_current_x_voltage_fallback_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bat_dir = Path(td) / "BAT0"
            bat_dir.mkdir()
            (bat_dir / "status").write_text("Discharging\n", encoding="utf-8")
            (bat_dir / "capacity").write_text("80\n", encoding="utf-8")
            (bat_dir / "current_now").write_text("1500000\n", encoding="utf-8")  # 1.5 A
            (bat_dir / "voltage_now").write_text("16000000\n", encoding="utf-8")  # 16.0 V -> 24 W
            bat = fs.read_bat0(bat_path=str(bat_dir), battery_wh=70.0)
            self.assertTrue(bat.available)
            self.assertEqual(bat.power_method, "current_x_voltage")
            assert bat.power_w is not None and bat.est_hours_70wh is not None
            self.assertAlmostEqual(bat.power_w, 24.0, places=3)
            self.assertAlmostEqual(bat.est_hours_70wh, 70.0 / 24.0, places=3)

            missing = fs.read_bat0(bat_path=str(Path(td) / "NO_BAT"))
            self.assertFalse(missing.available)

    def test_real_amdgpu_dpm_auto_and_hwmon(self) -> None:
        gpu = fs.read_amdgpu()
        self.assertTrue(gpu.available, "Expected amdgpu device on flowz13")
        self.assertEqual(gpu.dpm_level, "auto", "DPM must remain auto")
        self.assertTrue(gpu.dpm_is_auto)
        self.assertIsNotNone(gpu.gpu_busy_percent)
        assert gpu.gpu_busy_percent is not None
        self.assertGreaterEqual(gpu.gpu_busy_percent, 0)
        self.assertLessEqual(gpu.gpu_busy_percent, 100)
        self.assertIsNotNone(gpu.power_w)
        assert gpu.power_w is not None
        self.assertGreater(gpu.power_w, 0.0)

        with tempfile.TemporaryDirectory() as td:
            missing = fs.read_amdgpu(drm_root=td)
            self.assertFalse(missing.available)

    def test_rapl_graceful_and_synthetic_delta(self) -> None:
        real_rapl = fs.RaplReader()
        # Must never crash whether readable or permission_denied
        _ = real_rapl.sample_watts()
        self.assertIn(
            real_rapl.reason,
            ("ok", "permission_denied", "not_found", "unreadable"),
        )

        with tempfile.TemporaryDirectory() as td:
            zone = Path(td) / "intel-rapl:0"
            zone.mkdir()
            (zone / "name").write_text("package-0\n", encoding="utf-8")
            (zone / "max_energy_range_uj").write_text("1000000000\n", encoding="utf-8")
            (zone / "energy_uj").write_text("10000000\n", encoding="utf-8")
            reader = fs.RaplReader(powercap_root=td)
            self.assertTrue(reader.available)
            self.assertEqual(reader.sample_watts(now=100.0), {})
            (zone / "energy_uj").write_text("35000000\n", encoding="utf-8")
            watts = reader.sample_watts(now=101.0)
            self.assertAlmostEqual(watts["intel-rapl:0:package-0"], 25.0, places=3)

    def test_proc_mem_and_dmesg_delta(self) -> None:
        pm = fs.read_proc_mem(os.getpid())
        self.assertIsNotNone(pm)
        assert pm is not None
        self.assertGreater(pm.vm_rss_kib, 0)
        self.assertGreaterEqual(pm.vm_hwm_kib, pm.vm_rss_kib)
        self.assertEqual(pm.vm_swap_kib, 0)

        before = ["[1.0] amdgpu: old benign line"]
        after = before + [
            "[2.0] amdxdna 0000:c5:00.1: MC28 mailbox timeout error",
            "[2.5] amdgpu 0000:c5:00.0: ring gfx_0.0.0 timeout",
        ]
        delta = fs.diff_dmesg_faults(before, after)
        self.assertEqual(len(delta), 2)
        for line in delta:
            self.assertIsNotNone(fs.DMESG_FAULT_RE.search(line))


class TestGateLogic(unittest.TestCase):
    def _base_inputs(self) -> dict:
        telemetry = {
            "peak_rss_gib": 14.5,
            "rss_limit_gib": 16.0,
            "peak_swap_kib": 0,
            "dpm_violations": [],
            "amdgpu": {"available": True, "dpm_level": "auto"},
            "prefill_gpu_busy_max_pct": 0,
        }
        test1 = {"ok": True, "tool_call_json_valid": True}
        test2 = {"ok": True, "turn2_faster_than_turn1": True}
        test3 = {"ok": True, "aggregate_tok_s": 55.2}
        test4 = {"ok": True, "errors": 0, "turns": 4}
        return {
            "telemetry": telemetry,
            "test1": test1,
            "test2": test2,
            "test3": test3,
            "test4": test4,
            "dmesg_fault_delta": 0,
            "stray_procs": 0,
            "rss_limit_gib": 16.0,
            "max_prefill_gpu_busy_pct": 0,
        }

    def test_all_gates_pass(self) -> None:
        v = fs.evaluate_gates(**self._base_inputs())
        self.assertTrue(v["passed"])
        self.assertEqual(v["overall"], "PASS")

    def test_rss_and_swap_gates_fail(self) -> None:
        inp = self._base_inputs()
        inp["telemetry"]["peak_rss_gib"] = 16.01
        v = fs.evaluate_gates(**inp)
        self.assertFalse(v["passed"])
        self.assertFalse(v["gates"]["rss_le_limit"])

        inp2 = self._base_inputs()
        inp2["telemetry"]["peak_swap_kib"] = 4
        v2 = fs.evaluate_gates(**inp2)
        self.assertFalse(v2["passed"])
        self.assertFalse(v2["gates"]["swap_eq_zero"])

    def test_dpm_dmesg_stray_and_gpu_prefill_gates_fail(self) -> None:
        inp = self._base_inputs()
        inp["telemetry"]["dpm_violations"] = [{"dpm": "high"}]
        self.assertFalse(fs.evaluate_gates(**inp)["gates"]["dpm_auto"])

        inp = self._base_inputs()
        inp["telemetry"]["prefill_gpu_busy_max_pct"] = 25
        self.assertFalse(fs.evaluate_gates(**inp)["gates"]["test2_prefill_gpu_zero"])

        inp = self._base_inputs()
        inp["dmesg_fault_delta"] = 1
        self.assertFalse(fs.evaluate_gates(**inp)["gates"]["dmesg_faults_zero"])

        inp = self._base_inputs()
        inp["stray_procs"] = 1
        self.assertFalse(fs.evaluate_gates(**inp)["gates"]["stray_procs_zero"])


class TestEndToEndMockSoak(unittest.TestCase):
    def test_sse_client_and_prefix_restore(self) -> None:
        srv, th, url = fs.start_mock_server()
        try:
            r1 = fs.stream_chat_completion(
                base_url=url,
                messages=[{"role": "user", "content": "patch module"}],
                tools=fs.EDIT_FILE_TOOL,
            )
            self.assertTrue(r1.ok)
            self.assertTrue(r1.tool_call_json_valid)
            self.assertGreater(r1.decode_tok_s, 0.0)
            self.assertGreater(r1.ttft_ms, 0.0)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    def test_cli_mock_server_pass_and_forced_rss_fail(self) -> None:
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""

        with tempfile.TemporaryDirectory() as td:
            json_out = Path(td) / "scorecard.json"
            md_out = Path(td) / "scorecard.md"
            cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "flight_soak.py"),
                "--mock-server",
                "--prefill-tokens",
                "8192",
                "--duration-mins",
                "0.03",
                "--sample-interval-s",
                "0.25",
                "--json-out",
                str(json_out),
                "--md-out",
                str(md_out),
            ]
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected PASS exit 0, got {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
            )
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())

            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(data["verdict"]["overall"], "PASS")
            self.assertTrue(data["verdict"]["passed"])
            self.assertTrue(data["test1_short_coding"]["tool_call_json_valid"])
            self.assertGreater(data["test2_long_context_prefill"]["turn1_prefill_tok_s"], 0.0)
            self.assertTrue(data["test2_long_context_prefill"]["turn2_faster_than_turn1"])
            self.assertGreater(data["test3_parallel_streams"]["aggregate_tok_s"], 0.0)
            self.assertGreaterEqual(data["test4_sustained_soak"]["turns"], 1)
            self.assertEqual(data["test4_sustained_soak"]["errors"], 0)
            self.assertLessEqual(data["telemetry"]["peak_rss_gib"], 16.0)
            self.assertEqual(data["telemetry"]["peak_swap_kib"], 0)
            self.assertEqual(data["telemetry"]["amdgpu"]["dpm_level"], "auto")
            self.assertEqual(data["telemetry"]["dpm_violations"], [])
            self.assertTrue(data["telemetry"]["bat0"]["available"])
            self.assertEqual(data["hygiene"]["dmesg_fault_delta"], 0)
            self.assertEqual(data["hygiene"]["stray_procs"], 0)

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("Flight-Readiness Scorecard (PASS)", md_text)
            self.assertIn("Projected Battery", md_text)

            # Verify hard RSS FAIL threshold returns exit code 1
            fail_json = Path(td) / "fail_scorecard.json"
            fail_md = Path(td) / "fail_scorecard.md"
            cmd_fail = [
                sys.executable,
                str(SCRIPTS_DIR / "flight_soak.py"),
                "--mock-server",
                "--prefill-tokens",
                "2048",
                "--duration-mins",
                "0.01",
                "--sample-interval-s",
                "0.25",
                "--rss-limit-gib",
                "0.0001",
                "--json-out",
                str(fail_json),
                "--md-out",
                str(fail_md),
            ]
            proc_fail = subprocess.run(
                cmd_fail,
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            self.assertEqual(proc_fail.returncode, 1)
            fail_data = json.loads(fail_json.read_text(encoding="utf-8"))
            self.assertEqual(fail_data["verdict"]["overall"], "FAIL")
            self.assertFalse(fail_data["verdict"]["gates"]["rss_le_limit"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
