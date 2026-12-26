"""rss guard + live telemetry for the nemochtonk-16g serve stack.

stdlib-only. reads /proc/self/status for VmRSS/VmHWM/VmSwap. enforces the
16.00 GiB hard rss cap with a 14.00 GiB warning threshold. never touches
gpu/npu sysfs or device nodes.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HARD_RSS_CAP_GIB = 16.0
WARN_RSS_GIB = 14.0


class RssCapExceeded(MemoryError):
    """raised when process rss (or hwm) exceeds the configured hard cap."""


def _read_proc_status_field(field_name: str, pid: Optional[int] = None) -> int:
    """read a numeric field (in KiB) from /proc/<pid>/status."""
    target = pid if pid is not None else os.getpid()
    try:
        text = Path(f"/proc/{target}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith(field_name + ":"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return 0
    return 0


@dataclass
class RssSnapshot:
    vm_rss_kib: int
    vm_hwm_kib: int
    vm_swap_kib: int
    timestamp: float

    @property
    def vm_rss_gib(self) -> float:
        return self.vm_rss_kib / (1024.0 * 1024.0)

    @property
    def vm_hwm_gib(self) -> float:
        return self.vm_hwm_kib / (1024.0 * 1024.0)

    @property
    def vm_swap_mib(self) -> float:
        return self.vm_swap_kib / 1024.0


def read_rss_snapshot(pid: Optional[int] = None) -> RssSnapshot:
    """read current VmRSS, VmHWM, VmSwap from /proc."""
    return RssSnapshot(
        vm_rss_kib=_read_proc_status_field("VmRSS", pid),
        vm_hwm_kib=_read_proc_status_field("VmHWM", pid),
        vm_swap_kib=_read_proc_status_field("VmSwap", pid),
        timestamp=time.time(),
    )


class RssGuard:
    """monitors process rss and enforces the hard cap.

    - samples /proc/self/status on demand and via an optional background thread
    - check() raises RssCapExceeded when VmRSS or VmHWM exceeds the cap
    - warns (on_warn callback + warnings list) when rss crosses warn_gib
    - tracks peak values across the process lifetime
    """

    def __init__(
        self,
        cap_gib: float = HARD_RSS_CAP_GIB,
        warn_gib: float = WARN_RSS_GIB,
        sample_interval_s: float = 0.5,
        pid: Optional[int] = None,
        on_warn: Optional[Callable[[RssSnapshot], None]] = None,
    ) -> None:
        self.cap_gib = float(cap_gib)
        self.warn_gib = float(warn_gib)
        self.sample_interval_s = float(sample_interval_s)
        self.pid = pid
        self.on_warn = on_warn
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._peak_rss_kib = 0
        self._peak_hwm_kib = 0
        self._peak_swap_kib = 0
        self._samples: List[RssSnapshot] = []
        self._violations: List[dict] = []
        self._warnings: List[dict] = []
        self._warned = False

    def sample(self) -> RssSnapshot:
        """take a single rss snapshot and update peaks/violations/warnings."""
        snap = read_rss_snapshot(self.pid)
        cb: Optional[Callable[[RssSnapshot], None]] = None
        with self._lock:
            self._peak_rss_kib = max(self._peak_rss_kib, snap.vm_rss_kib)
            self._peak_hwm_kib = max(self._peak_hwm_kib, snap.vm_hwm_kib)
            self._peak_swap_kib = max(self._peak_swap_kib, snap.vm_swap_kib)
            self._samples.append(snap)
            if len(self._samples) > 256:
                self._samples = self._samples[-256:]
            if snap.vm_rss_gib > self.cap_gib or snap.vm_hwm_gib > self.cap_gib:
                self._violations.append({
                    "timestamp": snap.timestamp,
                    "vm_rss_gib": round(snap.vm_rss_gib, 4),
                    "vm_hwm_gib": round(snap.vm_hwm_gib, 4),
                    "cap_gib": self.cap_gib,
                })
            over_warn = snap.vm_rss_gib > self.warn_gib
            if over_warn and not self._warned:
                self._warned = True
                self._warnings.append({
                    "timestamp": snap.timestamp,
                    "vm_rss_gib": round(snap.vm_rss_gib, 4),
                    "warn_gib": self.warn_gib,
                })
                cb = self.on_warn
            elif not over_warn:
                self._warned = False
        if cb is not None:
            try:
                cb(snap)
            except Exception:
                pass
        return snap

    def check(self, tag: str = "") -> RssSnapshot:
        """sample and raise RssCapExceeded if over the hard cap."""
        snap = self.sample()
        if snap.vm_rss_gib > self.cap_gib or snap.vm_hwm_gib > self.cap_gib:
            raise RssCapExceeded(
                f"[rss_guard:{tag}] cap exceeded: "
                f"VmRSS={snap.vm_rss_gib:.3f} GiB, VmHWM={snap.vm_hwm_gib:.3f} GiB "
                f"> cap {self.cap_gib:.2f} GiB"
            )
        return snap

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample()
            except OSError:
                pass
            self._stop.wait(self.sample_interval_s)

    def start_background(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self.sample()
        self._thread = threading.Thread(target=self._run, name="rss-guard", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.sample()

    def summary(self) -> dict:
        with self._lock:
            last = self._samples[-1] if self._samples else None
            return {
                "cap_gib": self.cap_gib,
                "warn_gib": self.warn_gib,
                "peak_rss_gib": round(self._peak_rss_kib / (1024.0 * 1024.0), 4),
                "peak_hwm_gib": round(self._peak_hwm_kib / (1024.0 * 1024.0), 4),
                "peak_swap_kib": self._peak_swap_kib,
                "current_rss_gib": round(last.vm_rss_gib, 4) if last else 0.0,
                "current_swap_kib": last.vm_swap_kib if last else 0,
                "sample_count": len(self._samples),
                "violations": list(self._violations),
                "warnings": list(self._warnings),
                "within_cap": len(self._violations) == 0,
                "swap_zero": self._peak_swap_kib == 0,
            }


@dataclass
class RequestTelemetry:
    """per-request telemetry record feeding the /v1/stats aggregates."""

    request_id: str
    timestamp: float
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    ttft_ms: float = 0.0
    prefill_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_ms: float = 0.0
    decode_tok_s: float = 0.0
    decode_ms_tok: float = 0.0
    ssd_misses: int = 0
    gpu_submits: int = 0
    draft_steps: int = 0
    draft_drafted: int = 0
    draft_accepted: int = 0
    suffix_spec_active: bool = False
    prefix_cache_hit: bool = False
    npu_prefill_used: bool = False
    total_ms: float = 0.0
    peak_rss_gib: float = 0.0
    finish_reason: str = ""
    tool_calls_count: int = 0
    aborted: bool = False


class TelemetryCollector:
    """collects and aggregates per-request + cumulative telemetry for /v1/stats.

    draft_al is the speculative-decode acceptance length: accepted draft
    tokens per verification step (tau), aggregated over speculative requests.
    """

    def __init__(self, max_records: int = 1024) -> None:
        self._lock = threading.Lock()
        self._records: List[RequestTelemetry] = []
        self._max_records = max_records
        self._total_requests = 0
        self._total_errors = 0
        self._total_aborted = 0
        self._server_start_ts = time.time()

    def record(self, tel: RequestTelemetry) -> None:
        with self._lock:
            self._records.append(tel)
            if len(self._records) > self._max_records:
                self._records = self._records[-self._max_records:]
            self._total_requests += 1
            if tel.aborted:
                self._total_aborted += 1

    def record_error(self) -> None:
        with self._lock:
            self._total_errors += 1

    def record_abort(self) -> None:
        with self._lock:
            self._total_aborted += 1

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)
            total_req = self._total_requests
            total_err = self._total_errors
            total_aborted = self._total_aborted

        def _mean(xs: List[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        prefill_rates = [r.prefill_tok_s for r in records if r.prefill_tok_s > 0]
        decode_rates = [r.decode_tok_s for r in records if r.decode_tok_s > 0]
        decode_ms_tok = [r.decode_ms_tok for r in records if r.decode_ms_tok > 0]
        cache_hits = sum(1 for r in records if r.prefix_cache_hit)
        cache_misses = sum(1 for r in records if not r.prefix_cache_hit)
        spec = [r for r in records if r.suffix_spec_active]
        draft_steps = sum(r.draft_steps for r in spec)
        draft_drafted = sum(r.draft_drafted for r in spec)
        draft_accepted = sum(r.draft_accepted for r in spec)
        cache_total = cache_hits + cache_misses

        return {
            "total_requests": total_req,
            "total_errors": total_err,
            "total_aborted": total_aborted,
            "uptime_s": round(time.time() - self._server_start_ts, 1),
            "requests_in_window": len(records),
            "prefill_tok_s_mean": round(_mean(prefill_rates), 1),
            "decode_tok_s_mean": round(_mean(decode_rates), 3),
            "decode_ms_tok_mean": round(_mean(decode_ms_tok), 3),
            "ssd_misses_total": sum(r.ssd_misses for r in records),
            "gpu_submits_total": sum(r.gpu_submits for r in records),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_pct": round(100.0 * cache_hits / cache_total, 2) if cache_total else 0.0,
            "spec_requests": len(spec),
            "draft_steps": draft_steps,
            "draft_drafted": draft_drafted,
            "draft_accepted": draft_accepted,
            "draft_al": round(draft_accepted / draft_steps, 4) if draft_steps > 0 else None,
            "total_prompt_tokens": sum(r.prompt_tokens for r in records),
            "total_generated_tokens": sum(r.generated_tokens for r in records),
            "total_cached_tokens": sum(r.cached_tokens for r in records),
        }
