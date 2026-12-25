#!/usr/bin/env python3
"""Offline flight-readiness soak, power/battery telemetry, and coding-agent
end-to-end benchmark harness for nemochonk-16g.

Hard safety invariants:
  - CPU + Python stdlib only; never touches gfx1151 GPU or /dev/accel/accel0 NPU.
  - Strictly read-only on sysfs; NEVER writes clock caps or forces DPM states.
  - Reads and asserts amdgpu power_dpm_force_performance_level == "auto".
  - Hard FAIL if peak process RSS > 16.0 GiB or swap > 0 KiB.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any


# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------

DEFAULT_RSS_LIMIT_GIB = 16.0
DEFAULT_BATTERY_WH = 70.0
DEFAULT_PREFILL_TOKENS = 8192

DMESG_FAULT_RE = re.compile(
    r"(?:"
    r"\bMC28\b"
    r"|\bamdxdna\b.*(?:error|err|fail|fault|timeout|hang|reset|abort|invalid|panic)"
    r"|\bamdgpu\b.*(?:fault|error|hang|reset|timeout|page fault|ring .* timeout|gpu recovery|evict)"
    r")",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Sysfs / Proc / Hygiene Read-Only Collectors
# ---------------------------------------------------------------------------


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except (OSError, PermissionError):
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt.split()[0])
    except (ValueError, IndexError):
        return None


@dataclass
class ProcMemSample:
    pid: int
    vm_rss_kib: int
    vm_hwm_kib: int
    vm_swap_kib: int

    @property
    def vm_rss_gib(self) -> float:
        return self.vm_rss_kib / (1024.0 * 1024.0)

    @property
    def vm_hwm_gib(self) -> float:
        return self.vm_hwm_kib / (1024.0 * 1024.0)


def read_proc_mem(pid: int, proc_root: str = "/proc") -> ProcMemSample | None:
    """Read VmRSS, VmHWM, and VmSwap (in KiB) from /proc/<pid>/status."""
    status_path = Path(proc_root) / str(pid) / "status"
    txt = _read_text(status_path)
    if txt is None:
        return None
    vals = {"VmRSS": 0, "VmHWM": 0, "VmSwap": 0}
    for line in txt.splitlines():
        for key in vals:
            if line.startswith(f"{key}:"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        vals[key] = int(parts[1])
                    except ValueError:
                        pass
    return ProcMemSample(
        pid=pid,
        vm_rss_kib=vals["VmRSS"],
        vm_hwm_kib=vals["VmHWM"],
        vm_swap_kib=vals["VmSwap"],
    )


@dataclass
class BatterySample:
    available: bool
    status: str | None = None
    capacity_pct: int | None = None
    power_w: float | None = None
    voltage_v: float | None = None
    energy_now_wh: float | None = None
    energy_full_wh: float | None = None
    est_hours_70wh: float | None = None
    est_hours_current: float | None = None
    power_method: str = "unavailable"


def read_bat0(
    bat_path: str = "/sys/class/power_supply/BAT0",
    battery_wh: float = DEFAULT_BATTERY_WH,
) -> BatterySample:
    """Read BAT0 power/capacity telemetry strictly read-only."""
    root = Path(bat_path)
    if not root.exists():
        return BatterySample(available=False)

    status = _read_text(root / "status")
    capacity = _read_int(root / "capacity")
    voltage_uv = _read_int(root / "voltage_now")
    energy_now_uwh = _read_int(root / "energy_now")
    energy_full_uwh = _read_int(root / "energy_full")

    power_w: float | None = None
    power_method = "unavailable"
    power_uw = _read_int(root / "power_now")
    if power_uw is not None:
        power_w = abs(power_uw) / 1e6
        power_method = "power_now"
    else:
        current_ua = _read_int(root / "current_now")
        if current_ua is not None and voltage_uv is not None:
            power_w = (abs(current_ua) * abs(voltage_uv)) / 1e12
            power_method = "current_x_voltage"

    voltage_v = (voltage_uv / 1e6) if voltage_uv is not None else None
    energy_now_wh = (energy_now_uwh / 1e6) if energy_now_uwh is not None else None
    energy_full_wh = (energy_full_uwh / 1e6) if energy_full_uwh is not None else None

    est_hours_70wh: float | None = None
    est_hours_current: float | None = None
    if power_w is not None and power_w > 0.05:
        est_hours_70wh = battery_wh / power_w
        if energy_now_wh is not None:
            est_hours_current = energy_now_wh / power_w
        elif capacity is not None:
            est_hours_current = (battery_wh * (capacity / 100.0)) / power_w

    return BatterySample(
        available=True,
        status=status,
        capacity_pct=capacity,
        power_w=power_w,
        voltage_v=voltage_v,
        energy_now_wh=energy_now_wh,
        energy_full_wh=energy_full_wh,
        est_hours_70wh=est_hours_70wh,
        est_hours_current=est_hours_current,
        power_method=power_method,
    )


@dataclass
class AmdgpuSample:
    available: bool
    card_path: str | None = None
    dpm_level: str | None = None
    dpm_is_auto: bool | None = None
    gpu_busy_percent: int | None = None
    power_w: float | None = None
    power_source: str | None = None


def read_amdgpu(drm_root: str = "/sys/class/drm") -> AmdgpuSample:
    """Read amdgpu DPM state, gpu_busy_percent, and hwmon power (read-only)."""
    root = Path(drm_root)
    if not root.exists():
        return AmdgpuSample(available=False)

    candidates = sorted(root.glob("card*/device"))
    for dev in candidates:
        dpm_file = dev / "power_dpm_force_performance_level"
        if not dpm_file.exists():
            continue
        dpm_level = _read_text(dpm_file)
        gpu_busy = _read_int(dev / "gpu_busy_percent")

        power_w: float | None = None
        power_source: str | None = None
        hwmon_dir = dev / "hwmon"
        if hwmon_dir.exists():
            for hw in sorted(hwmon_dir.glob("hwmon*")):
                for fname in ("power1_average", "power1_input"):
                    p_uw = _read_int(hw / fname)
                    if p_uw is not None:
                        power_w = p_uw / 1e6
                        power_source = f"{hw.name}/{fname}"
                        break
                if power_w is not None:
                    break

        return AmdgpuSample(
            available=True,
            card_path=str(dev),
            dpm_level=dpm_level,
            dpm_is_auto=(dpm_level == "auto") if dpm_level is not None else None,
            gpu_busy_percent=gpu_busy,
            power_w=power_w,
            power_source=power_source,
        )

    return AmdgpuSample(available=False)


class RaplReader:
    """Read-only RAPL energy_uj delta sampler that gracefully handles EACCES."""

    def __init__(self, powercap_root: str = "/sys/class/powercap") -> None:
        self.powercap_root = Path(powercap_root)
        self._prev_energy: dict[str, tuple[int, float, int | None]] = {}
        self.available: bool = False
        self.reason: str = "uninitialized"
        self._zones: list[Path] = self._discover_zones()

    def _discover_zones(self) -> list[Path]:
        if not self.powercap_root.exists():
            self.reason = "not_found"
            return []
        seen: set[str] = set()
        zones: list[Path] = []
        any_found = False
        any_perm_denied = False
        for candidate in sorted(self.powercap_root.glob("intel-rapl*")):
            energy_file = candidate / "energy_uj"
            if not energy_file.exists():
                continue
            any_found = True
            real = str(energy_file.resolve())
            if real in seen:
                continue
            seen.add(real)
            try:
                energy_file.read_text(encoding="utf-8")
                zones.append(candidate)
            except PermissionError:
                any_perm_denied = True
            except OSError:
                continue
        if zones:
            self.available = True
            self.reason = "ok"
        elif any_perm_denied:
            self.available = False
            self.reason = "permission_denied"
        elif any_found:
            self.available = False
            self.reason = "unreadable"
        else:
            self.reason = "not_found"
        return zones

    def sample_watts(self, now: float | None = None) -> dict[str, float]:
        if not self.available or not self._zones:
            return {}
        t = time.monotonic() if now is None else now
        out: dict[str, float] = {}
        for z in self._zones:
            val = _read_int(z / "energy_uj")
            if val is None:
                continue
            max_range = _read_int(z / "max_energy_range_uj")
            name = _read_text(z / "name") or z.name
            key = f"{z.name}:{name}"
            prev = self._prev_energy.get(key)
            self._prev_energy[key] = (val, t, max_range)
            if prev is not None:
                prev_val, prev_t, prev_max = prev
                dt = t - prev_t
                if dt > 0.0:
                    delta = val - prev_val
                    if delta < 0 and prev_max:
                        delta += prev_max
                    if delta >= 0:
                        out[key] = (delta / 1e6) / dt
        return out


def read_dmesg_fault_lines() -> tuple[bool, list[str]]:
    """Return (accessible, matching_fault_lines) from dmesg."""
    try:
        proc = subprocess.run(
            ["dmesg"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, []
    if proc.returncode != 0:
        return False, []
    matches = [
        line.strip()
        for line in proc.stdout.splitlines()
        if DMESG_FAULT_RE.search(line)
    ]
    return True, matches


def diff_dmesg_faults(before: list[str], after: list[str]) -> list[str]:
    """Return fault lines present in `after` beyond the prefix/multiset of `before`."""
    if not before:
        return list(after)
    counts: dict[str, int] = {}
    for line in before:
        counts[line] = counts.get(line, 0) + 1
    delta: list[str] = []
    for line in after:
        if counts.get(line, 0) > 0:
            counts[line] -= 1
        else:
            delta.append(line)
    return delta


def count_stray_child_procs(
    parent_pid: int | None = None,
    proc_root: str = "/proc",
) -> tuple[int, list[dict[str, Any]]]:
    """Count lingering child processes of parent_pid (default: current process)."""
    ppid_target = os.getpid() if parent_pid is None else parent_pid
    strays: list[dict[str, Any]] = []
    root = Path(proc_root)
    if not root.exists():
        return 0, []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == ppid_target:
            continue
        status_txt = _read_text(entry / "status")
        if not status_txt:
            continue
        ppid: int | None = None
        name = ""
        state = ""
        for line in status_txt.splitlines():
            if line.startswith("PPid:"):
                try:
                    ppid = int(line.split()[1])
                except (ValueError, IndexError):
                    pass
            elif line.startswith("Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("State:"):
                state = line.split(":", 1)[1].strip()
        if ppid == ppid_target:
            strays.append({"pid": pid, "name": name, "state": state})
    return len(strays), strays


# ---------------------------------------------------------------------------
# 1 Hz Background Hardware & Hygiene Sampler
# ---------------------------------------------------------------------------


@dataclass
class TelemetryTick:
    timestamp: float
    phase: str
    rss_gib: float
    hwm_gib: float
    swap_kib: int
    bat_power_w: float | None
    bat_capacity_pct: int | None
    bat_status: str | None
    amdgpu_power_w: float | None
    amdgpu_busy_pct: int | None
    amdgpu_dpm: str | None
    rapl_power_w: float | None


class HardwareTelemetrySampler:
    """1 Hz background sampler for RSS/swap, BAT0, amdgpu, and RAPL."""

    def __init__(
        self,
        pids: list[int] | None = None,
        interval_s: float = 1.0,
        rss_limit_gib: float = DEFAULT_RSS_LIMIT_GIB,
        battery_wh: float = DEFAULT_BATTERY_WH,
        bat_path: str = "/sys/class/power_supply/BAT0",
        drm_root: str = "/sys/class/drm",
        powercap_root: str = "/sys/class/powercap",
        proc_root: str = "/proc",
    ) -> None:
        self.pids = pids if pids else [os.getpid()]
        self.interval_s = max(0.05, interval_s)
        self.rss_limit_gib = rss_limit_gib
        self.battery_wh = battery_wh
        self.bat_path = bat_path
        self.drm_root = drm_root
        self.proc_root = proc_root
        self.rapl = RaplReader(powercap_root=powercap_root)

        self._lock = threading.Lock()
        self._phase = "init"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.ticks: list[TelemetryTick] = []
        self.dpm_violations: list[dict[str, Any]] = []
        self.last_bat: BatterySample | None = None
        self.last_amdgpu: AmdgpuSample | None = None

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def sample_once(self) -> TelemetryTick:
        with self._lock:
            phase = self._phase

        total_rss_kib = 0
        total_hwm_kib = 0
        total_swap_kib = 0
        for pid in self.pids:
            pm = read_proc_mem(pid, proc_root=self.proc_root)
            if pm is not None:
                total_rss_kib += pm.vm_rss_kib
                total_hwm_kib += pm.vm_hwm_kib
                total_swap_kib += pm.vm_swap_kib

        bat = read_bat0(bat_path=self.bat_path, battery_wh=self.battery_wh)
        gpu = read_amdgpu(drm_root=self.drm_root)
        rapl_map = self.rapl.sample_watts()
        rapl_total_w = sum(rapl_map.values()) if rapl_map else None

        tick = TelemetryTick(
            timestamp=time.time(),
            phase=phase,
            rss_gib=total_rss_kib / (1024.0 * 1024.0),
            hwm_gib=total_hwm_kib / (1024.0 * 1024.0),
            swap_kib=total_swap_kib,
            bat_power_w=bat.power_w if bat.available else None,
            bat_capacity_pct=bat.capacity_pct if bat.available else None,
            bat_status=bat.status if bat.available else None,
            amdgpu_power_w=gpu.power_w if gpu.available else None,
            amdgpu_busy_pct=gpu.gpu_busy_percent if gpu.available else None,
            amdgpu_dpm=gpu.dpm_level if gpu.available else None,
            rapl_power_w=rapl_total_w,
        )

        with self._lock:
            self.ticks.append(tick)
            self.last_bat = bat
            self.last_amdgpu = gpu
            if gpu.available and gpu.dpm_level != "auto":
                self.dpm_violations.append(
                    {"timestamp": tick.timestamp, "phase": phase, "dpm": gpu.dpm_level}
                )
        return tick

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self.sample_once()
        self._thread = threading.Thread(
            target=self._run, name="flight-soak-telemetry", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 2.0))
            self._thread = None
        self.sample_once()

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            ticks = list(self.ticks)
            dpm_violations = list(self.dpm_violations)
            last_bat = self.last_bat
            last_gpu = self.last_amdgpu

        peak_rss_gib = max((max(t.rss_gib, t.hwm_gib) for t in ticks), default=0.0)
        peak_swap_kib = max((t.swap_kib for t in ticks), default=0)

        bat_powers = [
            t.bat_power_w for t in ticks if t.bat_power_w is not None and t.bat_power_w > 0.05
        ]
        gpu_powers = [
            t.amdgpu_power_w
            for t in ticks
            if t.amdgpu_power_w is not None and t.amdgpu_power_w > 0.05
        ]
        rapl_powers = [
            t.rapl_power_w for t in ticks if t.rapl_power_w is not None and t.rapl_power_w > 0.05
        ]

        if bat_powers:
            power_source = "BAT0"
            active_powers = bat_powers
        elif gpu_powers:
            power_source = "amdgpu_hwmon_fallback"
            active_powers = gpu_powers
        elif rapl_powers:
            power_source = "rapl_fallback"
            active_powers = rapl_powers
        else:
            power_source = "unavailable"
            active_powers = []

        avg_w = statistics.fmean(active_powers) if active_powers else None
        peak_w = max(active_powers) if active_powers else None
        projected_battery_hours = (
            (self.battery_wh / avg_w) if (avg_w is not None and avg_w > 0.05) else None
        )

        prefill_gpu_busy = [
            t.amdgpu_busy_pct
            for t in ticks
            if t.phase == "test2_npu_prefill" and t.amdgpu_busy_pct is not None
        ]
        prefill_gpu_busy_max = max(prefill_gpu_busy) if prefill_gpu_busy else None

        return {
            "sample_count": len(ticks),
            "peak_rss_gib": round(peak_rss_gib, 4),
            "rss_limit_gib": self.rss_limit_gib,
            "peak_swap_kib": peak_swap_kib,
            "power_source": power_source,
            "avg_power_w": round(avg_w, 2) if avg_w is not None else None,
            "peak_power_w": round(peak_w, 2) if peak_w is not None else None,
            "battery_wh": self.battery_wh,
            "projected_battery_hours_70wh": (
                round(projected_battery_hours, 2)
                if projected_battery_hours is not None
                else None
            ),
            "bat0": asdict(last_bat) if last_bat else {"available": False},
            "amdgpu": asdict(last_gpu) if last_gpu else {"available": False},
            "rapl": {
                "available": self.rapl.available,
                "reason": self.rapl.reason,
                "avg_w": round(statistics.fmean(rapl_powers), 2) if rapl_powers else None,
            },
            "dpm_violations": dpm_violations,
            "prefill_gpu_busy_max_pct": prefill_gpu_busy_max,
        }


# ---------------------------------------------------------------------------
# OpenAI /v1/chat/completions SSE Client
# ---------------------------------------------------------------------------


@dataclass
class StreamResult:
    ok: bool
    error: str | None = None
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_json_valid: bool | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_ms: float = 0.0
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    itl_mean_ms: float = 0.0
    itl_p95_ms: float = 0.0
    itl_jitter_ms: float = 0.0
    prefix_cache_hit: bool | None = None


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def stream_chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    model: str = "nemochonk-16g",
    max_tokens: int = 128,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    timeout_s: float = 120.0,
) -> StreamResult:
    """Stream an OpenAI /v1/chat/completions SSE request and collect timing metrics."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    est_prompt_tokens = sum(
        estimate_tokens(str(m.get("content", ""))) for m in messages
    )

    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    token_timestamps: list[float] = []
    usage_prompt_tokens: int | None = None
    usage_output_tokens: int | None = None
    prefix_cache_hit: bool | None = None

    t_start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if "usage" in chunk and isinstance(chunk["usage"], dict):
                    u = chunk["usage"]
                    if isinstance(u.get("prompt_tokens"), int):
                        usage_prompt_tokens = u["prompt_tokens"]
                    if isinstance(u.get("completion_tokens"), int):
                        usage_output_tokens = u["completion_tokens"]
                if "prefix_cache_hit" in chunk:
                    prefix_cache_hit = bool(chunk["prefix_cache_hit"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                has_token = False

                c = delta.get("content")
                if c:
                    content_parts.append(c)
                    has_token = True

                tcs = delta.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_acc.setdefault(
                            idx,
                            {
                                "id": tc.get("id", f"call_{idx}"),
                                "type": tc.get("type", "function"),
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                            has_token = True
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
                            has_token = True

                if has_token:
                    token_timestamps.append(time.perf_counter())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return StreamResult(ok=False, error=str(exc))

    t_end = time.perf_counter()
    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = (
        (token_timestamps[0] - t_start) * 1000.0 if token_timestamps else total_ms
    )
    decode_ms = (
        (token_timestamps[-1] - token_timestamps[0]) * 1000.0
        if len(token_timestamps) >= 2
        else max(0.001, total_ms - ttft_ms)
    )

    itls_ms = [
        (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0
        for i in range(1, len(token_timestamps))
    ]
    itl_mean = statistics.fmean(itls_ms) if itls_ms else 0.0
    itl_p95 = _percentile(itls_ms, 95.0)
    itl_jitter = statistics.pstdev(itls_ms) if len(itls_ms) >= 2 else 0.0

    prompt_tokens = usage_prompt_tokens or est_prompt_tokens
    output_tokens = usage_output_tokens or max(len(token_timestamps), 1)
    decode_tok_s = (
        output_tokens / (decode_ms / 1000.0) if decode_ms > 0.0 else 0.0
    )
    prefill_tok_s = (
        prompt_tokens / (ttft_ms / 1000.0) if ttft_ms > 0.0 else 0.0
    )

    tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    tool_json_valid: bool | None = None
    if tools:
        if not tool_calls:
            tool_json_valid = False
        else:
            tool_json_valid = True
            for tc in tool_calls:
                raw_args = tc.get("function", {}).get("arguments", "")
                try:
                    parsed = json.loads(raw_args)
                    if not isinstance(parsed, dict):
                        tool_json_valid = False
                except json.JSONDecodeError:
                    tool_json_valid = False

    return StreamResult(
        ok=True,
        content="".join(content_parts),
        tool_calls=tool_calls,
        tool_call_json_valid=tool_json_valid,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        ttft_ms=round(ttft_ms, 3),
        total_ms=round(total_ms, 3),
        decode_ms=round(decode_ms, 3),
        decode_tok_s=round(decode_tok_s, 2),
        prefill_tok_s=round(prefill_tok_s, 2),
        itl_mean_ms=round(itl_mean, 3),
        itl_p95_ms=round(itl_p95, 3),
        itl_jitter_ms=round(itl_jitter, 3),
        prefix_cache_hit=prefix_cache_hit,
    )


# ---------------------------------------------------------------------------
# Synthetic Repo Context Generator (Deterministic)
# ---------------------------------------------------------------------------


def build_synthetic_repo_context(target_tokens: int = DEFAULT_PREFILL_TOKENS) -> str:
    """Build a deterministic synthetic multi-file repo context of ~target_tokens."""
    target_chars = max(512, target_tokens * 4)
    chunks: list[str] = [
        "# Synthetic Repository Snapshot (nemochonk-16g flight soak)\n"
    ]
    file_idx = 0
    cur_len = len(chunks[0])
    while cur_len < target_chars:
        mod = (
            f"\n## File: src/module_{file_idx:03d}.py\n"
            f"```python\n"
            f"from dataclasses import dataclass\n\n"
            f"@dataclass\n"
            f"class BlockCache_{file_idx:03d}:\n"
            f"    capacity_blocks: int = {64 + (file_idx % 32)}\n"
            f"    active_slots: int = 0\n\n"
            f"    def score_eviction(self, hazard: float, age: int) -> float:\n"
            f"        decay = 0.999 ** max(age, 1)\n"
            f"        return (hazard * decay) / max(self.capacity_blocks, 1)\n\n"
            f"    def admit(self, block_id: int, size_bytes: int) -> bool:\n"
            f"        if size_bytes <= 0 or block_id < 0:\n"
            f"            return False\n"
            f"        self.active_slots = min(self.capacity_blocks, self.active_slots + 1)\n"
            f"        return True\n"
            f"```\n"
        )
        chunks.append(mod)
        cur_len += len(mod)
        file_idx += 1
    text = "".join(chunks)
    return text[:target_chars]


# ---------------------------------------------------------------------------
# Built-in Mock OpenAI SSE Server (--mock-server)
# ---------------------------------------------------------------------------


class _MockState:
    def __init__(
        self,
        prefill_tok_s: float = 120000.0,
        decode_delay_s: float = 0.002,
        restore_ttft_s: float = 0.003,
    ) -> None:
        self.prefill_tok_s = prefill_tok_s
        self.decode_delay_s = decode_delay_s
        self.restore_ttft_s = restore_ttft_s
        self._lock = threading.Lock()
        self._prefix_cache: set[str] = set()

    def check_and_record_prefix(self, messages: list[dict[str, Any]]) -> tuple[bool, int]:
        full_text = "\n".join(str(m.get("content", "")) for m in messages)
        prompt_tokens = estimate_tokens(full_text)
        # Prefix key based on first message (repo snapshot) when long enough
        first_msg = str(messages[0].get("content", "")) if messages else ""
        if len(first_msg) < 1024:
            return False, prompt_tokens
        digest = hashlib.sha256(first_msg[:8192].encode("utf-8")).hexdigest()
        with self._lock:
            hit = digest in self._prefix_cache
            self._prefix_cache.add(digest)
        return hit, prompt_tokens


def start_mock_server(
    host: str = "127.0.0.1",
    port: int = 0,
    decode_delay_s: float = 0.002,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start a lightweight stdlib OpenAI-compatible SSE mock server."""
    state = _MockState(decode_delay_s=decode_delay_s)

    class MockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok","mock":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            messages = req.get("messages") or []
            tools = req.get("tools") or []
            max_tokens = min(int(req.get("max_tokens", 32)), 64)
            model = str(req.get("model", "nemochonk-16g-mock"))

            cache_hit, prompt_tokens = state.check_and_record_prefix(messages)
            if prompt_tokens >= 1000:
                if cache_hit:
                    time.sleep(state.restore_ttft_s)
                else:
                    # Simulate realistic cold prefill latency (capped so tests stay fast)
                    cold_s = min(0.18, max(0.04, prompt_tokens / state.prefill_tok_s))
                    time.sleep(cold_s)
            else:
                time.sleep(0.005)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _send_chunk(obj: dict[str, Any]) -> None:
                data = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            tokens_emitted = 0
            if tools:
                args_parts = [
                    '{"path": "src/module_000.py", ',
                    '"target": "return True", ',
                    '"replacement": "return self.active_slots > 0"}',
                ]
                for i, part in enumerate(args_parts):
                    tc_delta: dict[str, Any] = {
                        "index": 0,
                        "function": {"arguments": part},
                    }
                    if i == 0:
                        tc_delta["id"] = "call_mock_0"
                        tc_delta["type"] = "function"
                        tc_delta["function"]["name"] = "edit_file"
                    _send_chunk(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": model,
                            "prefix_cache_hit": cache_hit,
                            "choices": [{"index": 0, "delta": {"tool_calls": [tc_delta]}}],
                        }
                    )
                    tokens_emitted += 1
                    time.sleep(state.decode_delay_s)

            words = [
                "Patched", "BlockCache", "eviction", "guard", "and",
                "verified", "bounds", "for", "offline", "coding",
                "agent", "soak", "turn.",
            ]
            n_words = max(4, min(max_tokens - tokens_emitted, len(words)))
            for i in range(n_words):
                tok = ("" if i == 0 else " ") + words[i % len(words)]
                _send_chunk(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "prefix_cache_hit": cache_hit,
                        "choices": [{"index": 0, "delta": {"content": tok}}],
                    }
                )
                tokens_emitted += 1
                time.sleep(state.decode_delay_s)

            _send_chunk(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "prefix_cache_hit": cache_hit,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": tokens_emitted,
                        "total_tokens": prompt_tokens + tokens_emitted,
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer((host, port), MockHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        name="flight-soak-mock-server",
        daemon=True,
    )
    thread.start()
    return server, thread, f"http://{host}:{actual_port}"


# ---------------------------------------------------------------------------
# Coding-Agent Workload Suite (Tests 1 - 4)
# ---------------------------------------------------------------------------

EDIT_FILE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted replacement to a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    }
]


def run_test1_short_coding(
    base_url: str,
    model: str,
    sampler: HardwareTelemetrySampler,
) -> dict[str, Any]:
    sampler.set_phase("test1_short_coding")
    messages = [
        {
            "role": "system",
            "content": "You are an offline coding agent. Use edit_file with valid JSON.",
        },
        {
            "role": "user",
            "content": (
                "In src/module_000.py, update BlockCache_000.admit to return "
                "self.active_slots > 0 and explain the change briefly."
            ),
        },
    ]
    res = stream_chat_completion(
        base_url=base_url,
        messages=messages,
        model=model,
        max_tokens=48,
        tools=EDIT_FILE_TOOL,
    )
    return {
        "ok": res.ok,
        "error": res.error,
        "ttft_ms": res.ttft_ms,
        "decode_tok_s": res.decode_tok_s,
        "output_tokens": res.output_tokens,
        "itl_mean_ms": res.itl_mean_ms,
        "itl_p95_ms": res.itl_p95_ms,
        "itl_jitter_ms": res.itl_jitter_ms,
        "tool_call_count": len(res.tool_calls),
        "tool_call_json_valid": bool(res.tool_call_json_valid),
    }


def run_test2_long_context_prefill(
    base_url: str,
    model: str,
    prefill_tokens: int,
    sampler: HardwareTelemetrySampler,
) -> tuple[dict[str, Any], str]:
    repo_context = build_synthetic_repo_context(target_tokens=prefill_tokens)
    turn1_messages = [
        {"role": "system", "content": repo_context},
        {
            "role": "user",
            "content": "Audit BlockCache_000.score_eviction for division or decay edge cases.",
        },
    ]

    sampler.set_phase("test2_npu_prefill")
    sampler.sample_once()
    t1 = stream_chat_completion(
        base_url=base_url,
        messages=turn1_messages,
        model=model,
        max_tokens=32,
    )
    sampler.sample_once()

    sampler.set_phase("test2_gdp_restore")
    turn2_messages = turn1_messages + [
        {"role": "assistant", "content": t1.content or "Audit complete."},
        {
            "role": "user",
            "content": "Now propose a minimal patch for BlockCache_001.admit.",
        },
    ]
    t2 = stream_chat_completion(
        base_url=base_url,
        messages=turn2_messages,
        model=model,
        max_tokens=32,
    )

    speedup = (t1.ttft_ms / t2.ttft_ms) if (t2.ttft_ms > 0.0 and t1.ttft_ms > 0.0) else 0.0
    result = {
        "ok": t1.ok and t2.ok,
        "error": t1.error or t2.error,
        "target_prefill_tokens": prefill_tokens,
        "turn1_prompt_tokens": t1.prompt_tokens,
        "turn1_ttft_ms": t1.ttft_ms,
        "turn1_prefill_tok_s": t1.prefill_tok_s,
        "turn1_decode_tok_s": t1.decode_tok_s,
        "turn2_ttft_ms": t2.ttft_ms,
        "turn2_prefix_cache_hit": t2.prefix_cache_hit,
        "prefix_restore_speedup": round(speedup, 2),
        "turn2_faster_than_turn1": t2.ok and t1.ok and (t2.ttft_ms < t1.ttft_ms),
    }
    return result, repo_context


def run_test3_parallel_streams(
    base_url: str,
    model: str,
    repo_context: str,
    sampler: HardwareTelemetrySampler,
    n_streams: int = 2,
) -> dict[str, Any]:
    sampler.set_phase("test3_parallel_streams")
    prompts = [
        f"Stream {i}: check BlockCache_{i:03d} invariants and summarize in one line."
        for i in range(n_streams)
    ]

    def _worker(user_prompt: str) -> StreamResult:
        return stream_chat_completion(
            base_url=base_url,
            messages=[
                {"role": "system", "content": repo_context},
                {"role": "user", "content": user_prompt},
            ],
            model=model,
            max_tokens=32,
        )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_streams) as pool:
        results = list(pool.map(_worker, prompts))
    wall_s = max(1e-6, time.perf_counter() - t0)

    total_out = sum(r.output_tokens for r in results if r.ok)
    errors = [r.error for r in results if not r.ok]
    agg_tok_s = total_out / wall_s
    return {
        "ok": len(errors) == 0,
        "n_streams": n_streams,
        "errors": errors,
        "wall_s": round(wall_s, 3),
        "total_output_tokens": total_out,
        "aggregate_tok_s": round(agg_tok_s, 2),
        "per_stream": [
            {
                "ok": r.ok,
                "ttft_ms": r.ttft_ms,
                "decode_tok_s": r.decode_tok_s,
                "output_tokens": r.output_tokens,
            }
            for r in results
        ],
    }


def run_test4_sustained_soak(
    base_url: str,
    model: str,
    repo_context: str,
    duration_mins: float,
    sampler: HardwareTelemetrySampler,
) -> dict[str, Any]:
    sampler.set_phase("test4_sustained_soak")
    duration_s = max(0.5, duration_mins * 60.0)
    t_start = time.monotonic()
    deadline = t_start + duration_s

    soak_prompts = [
        "Review BlockCache_000 for off-by-one bugs.",
        "Draft a unit test for score_eviction decay.",
        "Check thread safety of admit() under concurrent calls.",
        "Suggest a zero-allocation optimization for BlockCache_002.",
    ]

    turns = 0
    errors = 0
    total_prompt_tokens = 0
    total_output_tokens = 0
    decode_rates: list[float] = []
    ttfts: list[float] = []
    history: list[dict[str, Any]] = [{"role": "system", "content": repo_context[:4096]}]

    while True:
        prompt = soak_prompts[turns % len(soak_prompts)]
        if len(history) > 9:
            history = history[:1]
        history.append({"role": "user", "content": prompt})
        res = stream_chat_completion(
            base_url=base_url,
            messages=history,
            model=model,
            max_tokens=24,
        )
        turns += 1
        if res.ok:
            history.append({"role": "assistant", "content": res.content or "Done."})
            total_prompt_tokens += res.prompt_tokens
            total_output_tokens += res.output_tokens
            decode_rates.append(res.decode_tok_s)
            ttfts.append(res.ttft_ms)
        else:
            errors += 1
            history.pop()
        if time.monotonic() >= deadline:
            break

    elapsed_s = time.monotonic() - t_start
    return {
        "ok": errors == 0 and turns >= 1,
        "duration_target_s": round(duration_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "turns": turns,
        "errors": errors,
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "decode_tok_s_mean": round(statistics.fmean(decode_rates), 2) if decode_rates else 0.0,
        "decode_tok_s_min": round(min(decode_rates), 2) if decode_rates else 0.0,
        "ttft_ms_mean": round(statistics.fmean(ttfts), 2) if ttfts else 0.0,
        "ttft_ms_p95": round(_percentile(ttfts, 95.0), 2) if ttfts else 0.0,
    }


# ---------------------------------------------------------------------------
# Gate Evaluation & Scorecard Rendering
# ---------------------------------------------------------------------------


def evaluate_gates(
    telemetry: dict[str, Any],
    test1: dict[str, Any],
    test2: dict[str, Any],
    test3: dict[str, Any],
    test4: dict[str, Any],
    dmesg_fault_delta: int,
    stray_procs: int,
    rss_limit_gib: float = DEFAULT_RSS_LIMIT_GIB,
    max_prefill_gpu_busy_pct: int = 0,
) -> dict[str, Any]:
    amdgpu_avail = bool(telemetry.get("amdgpu", {}).get("available", False))
    prefill_gpu_busy = telemetry.get("prefill_gpu_busy_max_pct")

    gates = {
        "rss_le_limit": telemetry["peak_rss_gib"] <= rss_limit_gib,
        "swap_eq_zero": telemetry["peak_swap_kib"] == 0,
        "dpm_auto": (len(telemetry.get("dpm_violations", [])) == 0),
        "dmesg_faults_zero": dmesg_fault_delta == 0,
        "stray_procs_zero": stray_procs == 0,
        "test1_short_coding_ok": bool(test1.get("ok")) and bool(test1.get("tool_call_json_valid")),
        "test2_prefill_gpu_zero": (
            True
            if (not amdgpu_avail or prefill_gpu_busy is None)
            else (prefill_gpu_busy <= max_prefill_gpu_busy_pct)
        ),
        "test2_prefix_restore_faster": bool(test2.get("turn2_faster_than_turn1")),
        "test3_parallel_ok": bool(test3.get("ok")) and float(test3.get("aggregate_tok_s", 0.0)) > 0.0,
        "test4_soak_ok": bool(test4.get("ok")),
    }
    overall_pass = all(gates.values())
    return {
        "overall": "PASS" if overall_pass else "FAIL",
        "passed": overall_pass,
        "gates": gates,
    }


def render_markdown_scorecard(scorecard: dict[str, Any]) -> str:
    t1 = scorecard["test1_short_coding"]
    t2 = scorecard["test2_long_context_prefill"]
    t3 = scorecard["test3_parallel_streams"]
    t4 = scorecard["test4_sustained_soak"]
    tel = scorecard["telemetry"]
    hyg = scorecard["hygiene"]
    gates = scorecard["verdict"]["gates"]
    overall = scorecard["verdict"]["overall"]

    lines = [
        f"# nemochonk-16g Flight-Readiness Scorecard ({overall})",
        "",
        f"- **Timestamp:** `{scorecard['timestamp']}`",
        f"- **Mode:** `{scorecard['mode']}` (`{scorecard['base_url']}`)",
        f"- **Model:** `{scorecard['model']}`",
        "",
        "## Key Metrics",
        "",
        "| Metric | Value | Gate |",
        "| --- | ---: | :---: |",
        f"| Test 1 Decode (`n=1`) | `{t1['decode_tok_s']} tok/s` (TTFT `{t1['ttft_ms']} ms`, jitter `{t1['itl_jitter_ms']} ms`) | {'PASS' if gates['test1_short_coding_ok'] else 'FAIL'} |",
        f"| Test 2 Prefill (`{t2['turn1_prompt_tokens']} tok`) | `{t2['turn1_prefill_tok_s']} tok/s` (GPU busy `{tel['prefill_gpu_busy_max_pct']}%`) | {'PASS' if gates['test2_prefill_gpu_zero'] else 'FAIL'} |",
        f"| Test 2 GDP Prefix Restore | Turn-1 `{t2['turn1_ttft_ms']} ms` -> Turn-2 `{t2['turn2_ttft_ms']} ms` (`{t2['prefix_restore_speedup']}x`) | {'PASS' if gates['test2_prefix_restore_faster'] else 'FAIL'} |",
        f"| Test 3 Parallel (`n={t3['n_streams']}`) | `{t3['aggregate_tok_s']} tok/s` aggregate | {'PASS' if gates['test3_parallel_ok'] else 'FAIL'} |",
        f"| Test 4 Sustained Soak | `{t4['turns']}` turns in `{t4['elapsed_s']}s`, mean `{t4['decode_tok_s_mean']} tok/s`, errors `{t4['errors']}` | {'PASS' if gates['test4_soak_ok'] else 'FAIL'} |",
        f"| Peak RSS / Limit | `{tel['peak_rss_gib']} GiB` / `{tel['rss_limit_gib']} GiB` | {'PASS' if gates['rss_le_limit'] else 'FAIL'} |",
        f"| Peak Swap | `{tel['peak_swap_kib']} KiB` | {'PASS' if gates['swap_eq_zero'] else 'FAIL'} |",
        f"| Power (`{tel['power_source']}`) | avg `{tel['avg_power_w']} W` / peak `{tel['peak_power_w']} W` | INFO |",
        f"| Projected Battery (`{tel['battery_wh']} Wh`) | `{tel['projected_battery_hours_70wh']} h` | INFO |",
        f"| AMDGPU DPM State | `{tel['amdgpu'].get('dpm_level')}` (violations: `{len(tel['dpm_violations'])}`) | {'PASS' if gates['dpm_auto'] else 'FAIL'} |",
        f"| Kernel `dmesg` Fault Delta | `{hyg['dmesg_fault_delta']}` (accessible: `{hyg['dmesg_accessible']}`) | {'PASS' if gates['dmesg_faults_zero'] else 'FAIL'} |",
        f"| Stray Processes | `{hyg['stray_procs']}` | {'PASS' if gates['stray_procs_zero'] else 'FAIL'} |",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_flight_soak(
    base_url: str | None = None,
    mock_server: bool = False,
    model: str = "nemochonk-16g",
    prefill_tokens: int = DEFAULT_PREFILL_TOKENS,
    duration_mins: float = 0.05,
    rss_limit_gib: float = DEFAULT_RSS_LIMIT_GIB,
    battery_wh: float = DEFAULT_BATTERY_WH,
    sample_interval_s: float = 1.0,
    server_pid: int | None = None,
    max_prefill_gpu_busy_pct: int = 0,
    json_out: str | None = None,
    md_out: str | None = None,
) -> dict[str, Any]:
    if not mock_server and not base_url:
        raise ValueError("Provide --base-url or --mock-server")

    dmesg_ok_before, dmesg_before = read_dmesg_fault_lines()

    mock_srv: ThreadingHTTPServer | None = None
    mock_thread: threading.Thread | None = None
    if mock_server:
        mock_srv, mock_thread, base_url = start_mock_server()

    assert base_url is not None
    pids = [server_pid] if server_pid else [os.getpid()]
    sampler = HardwareTelemetrySampler(
        pids=pids,
        interval_s=sample_interval_s,
        rss_limit_gib=rss_limit_gib,
        battery_wh=battery_wh,
    )

    try:
        sampler.start()
        test1 = run_test1_short_coding(base_url, model, sampler)
        test2, repo_context = run_test2_long_context_prefill(
            base_url, model, prefill_tokens, sampler
        )
        test3 = run_test3_parallel_streams(base_url, model, repo_context, sampler, n_streams=2)
        test4 = run_test4_sustained_soak(
            base_url, model, repo_context, duration_mins, sampler
        )
    finally:
        sampler.stop()
        if mock_srv is not None:
            mock_srv.shutdown()
            mock_srv.server_close()
        if mock_thread is not None:
            mock_thread.join(timeout=2.0)

    dmesg_ok_after, dmesg_after = read_dmesg_fault_lines()
    dmesg_delta_lines = (
        diff_dmesg_faults(dmesg_before, dmesg_after)
        if (dmesg_ok_before and dmesg_ok_after)
        else []
    )
    stray_count, stray_list = count_stray_child_procs()

    telemetry = sampler.summarize()
    verdict = evaluate_gates(
        telemetry=telemetry,
        test1=test1,
        test2=test2,
        test3=test3,
        test4=test4,
        dmesg_fault_delta=len(dmesg_delta_lines),
        stray_procs=stray_count,
        rss_limit_gib=rss_limit_gib,
        max_prefill_gpu_busy_pct=max_prefill_gpu_busy_pct,
    )

    scorecard = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "mock-server" if mock_server else "live-server",
        "base_url": base_url,
        "model": model,
        "test1_short_coding": test1,
        "test2_long_context_prefill": test2,
        "test3_parallel_streams": test3,
        "test4_sustained_soak": test4,
        "telemetry": telemetry,
        "hygiene": {
            "dmesg_accessible": dmesg_ok_before and dmesg_ok_after,
            "dmesg_fault_delta": len(dmesg_delta_lines),
            "dmesg_new_faults": dmesg_delta_lines,
            "stray_procs": stray_count,
            "stray_proc_details": stray_list,
        },
        "verdict": verdict,
    }

    if json_out:
        p = Path(json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    if md_out:
        p = Path(md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_markdown_scorecard(scorecard), encoding="utf-8")

    return scorecard


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="nemochonk-16g offline flight-readiness soak & telemetry harness"
    )
    ap.add_argument("--base-url", default=None, help="OpenAI server base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--mock-server", action="store_true", help="Run built-in mock SSE server for self-test")
    ap.add_argument("--model", default="nemochonk-16g", help="Model ID for /v1/chat/completions")
    ap.add_argument("--prefill-tokens", type=int, default=DEFAULT_PREFILL_TOKENS, help="Synthetic repo prefill tokens (e.g. 8192 or 20480)")
    ap.add_argument("--duration-mins", type=float, default=0.05, help="Sustained soak duration in minutes")
    ap.add_argument("--rss-limit-gib", type=float, default=DEFAULT_RSS_LIMIT_GIB, help="Hard RSS ceiling in GiB")
    ap.add_argument("--battery-wh", type=float, default=DEFAULT_BATTERY_WH, help="Battery capacity in Wh")
    ap.add_argument("--sample-interval-s", type=float, default=1.0, help="Telemetry sampling interval in seconds")
    ap.add_argument("--server-pid", type=int, default=None, help="Server PID to monitor for VmRSS/VmHWM/VmSwap")
    ap.add_argument("--max-prefill-gpu-busy", type=int, default=0, help="Max allowed gpu_busy_percent during NPU prefill")
    ap.add_argument("--json-out", default="results/flight_soak_scorecard.json", help="Path to write JSON scorecard")
    ap.add_argument("--md-out", default="results/flight_soak_scorecard.md", help="Path to write Markdown scorecard")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.mock_server and not args.base_url:
        args.base_url = "http://127.0.0.1:8080"

    scorecard = run_flight_soak(
        base_url=args.base_url,
        mock_server=args.mock_server,
        model=args.model,
        prefill_tokens=args.prefill_tokens,
        duration_mins=args.duration_mins,
        rss_limit_gib=args.rss_limit_gib,
        battery_wh=args.battery_wh,
        sample_interval_s=args.sample_interval_s,
        server_pid=args.server_pid,
        max_prefill_gpu_busy_pct=args.max_prefill_gpu_busy,
        json_out=args.json_out,
        md_out=args.md_out,
    )
    print(render_markdown_scorecard(scorecard))
    return 0 if scorecard["verdict"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
