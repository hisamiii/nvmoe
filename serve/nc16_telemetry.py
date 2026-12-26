"""RSS guard + telemetry collector for nemochonk-16g unified server.

Stdlib-only. Reads /proc/self/status for VmRSS/VmHWM/VmSwap.
Enforces the 16.00 GiB hard cap. Never touches GPU/NPU sysfs for writing.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

HARD_RSS_CAP_GIB = 16.0
WARN_RSS_GIB = 14.0


def _read_proc_status_field(field_name: str, pid: Optional[int] = None) -> int:
    """Read a numeric field (in KiB) from /proc/<pid>/status."""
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
    """Read current VmRSS, VmHWM, VmSwap from /proc."""
    return RssSnapshot(
        vm_rss_kib=_read_proc_status_field("VmRSS", pid),
        vm_hwm_kib=_read_proc_status_field("VmHWM", pid),
        vm_swap_kib=_read_proc_status_field("VmSwap", pid),
        timestamp=time.time(),
    )


class RssGuard:
    """Monitors process RSS and enforces the hard cap.

    - Samples /proc/self/status on demand and via optional background thread.
    - Raises MemoryError if VmRSS or VmHWM exceeds the cap.
    - Tracks peak values across the process lifetime.
    """

    def __init__(
        self,
        cap_gib: float = HARD_RSS_CAP_GIB,
        warn_gib: float = WARN_RSS_GIB,
        sample_interval_s: float = 0.5,
        pid: Optional[int] = None,
    ) -> None:
        self.cap_gib = cap_gib
        self.warn_gib = warn_gib
        self.sample_interval_s = sample_interval_s
        self.pid = pid
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._peak_rss_kib = 0
        self._peak_hwm_kib = 0
        self._peak_swap_kib = 0
        self._samples: List[RssSnapshot] = []
        self._violations: List[dict] = []

    def sample(self) -> RssSnapshot:
        """Take a single RSS snapshot and update peaks."""
        snap = read_rss_snapshot(self.pid)
        with self._lock:
            self._peak_rss_kib = max(self._peak_rss_kib, snap.vm_rss_kib)
            self._peak_hwm_kib = max(self._peak_hwm_kib, snap.vm_hwm_kib)
            self._peak_swap_kib = max(self._peak_swap_kib, snap.vm_swap_kib)
            self._samples.append(snap)
            # Keep last 256 samples to bound memory
            if len(self._samples) > 256:
                self._samples = self._samples[-256:]
            if snap.vm_rss_gib > self.cap_gib or snap.vm_hwm_gib > self.cap_gib:
                self._violations.append({
                    "timestamp": snap.timestamp,
                    "vm_rss_gib": round(snap.vm_rss_gib, 4),
                    "vm_hwm_gib": round(snap.vm_hwm_gib, 4),
                    "cap_gib": self.cap_gib,
                })
        return snap

    def check(self, tag: str = "") -> RssSnapshot:
        """Sample and raise MemoryError if over cap."""
        snap = self.sample()
        if snap.vm_rss_gib > self.cap_gib or snap.vm_hwm_gib > self.cap_gib:
            raise MemoryError(
                f"[rss_guard:{tag}] cap exceeded: "
                f"VmRSS={snap.vm_rss_gib:.3f} GiB, VmHWM={snap.vm_hwm_gib:.3f} GiB "
                f"> cap {self.cap_gib:.2f} GiB"
            )
        if snap.vm_swap_kib > 0:
            raise MemoryError(
                f"[rss_guard:{tag}] swap detected: VmSwap={snap.vm_swap_kib} KiB "
                f"(must be 0 on flowz13)"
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
        self._thread = threading.Thread(
            target=self._run, name="rss-guard", daemon=True
        )
        self._thread.start()

    def stop_background(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.sample()

    def summary(self) -> dict:
        with self._lock:
            return {
                "cap_gib": self.cap_gib,
                "warn_gib": self.warn_gib,
                "peak_rss_gib": round(self._peak_rss_kib / (1024.0 * 1024.0), 4),
                "peak_hwm_gib": round(self._peak_hwm_kib / (1024.0 * 1024.0), 4),
                "peak_swap_kib": self._peak_swap_kib,
                "current_rss_gib": round(
                    self._samples[-1].vm_rss_gib if self._samples else 0.0, 4
                ),
                "current_swap_kib": (
                    self._samples[-1].vm_swap_kib if self._samples else 0
                ),
                "sample_count": len(self._samples),
                "violations": list(self._violations),
                "within_cap": len(self._violations) == 0,
                "swap_zero": self._peak_swap_kib == 0,
            }


@dataclass
class RequestTelemetry:
    """Per-request telemetry record."""

    request_id: str
    timestamp: float
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    ttft_ms: float
    prefill_ms: float
    prefill_tok_s: float
    decode_ms: float
    decode_tok_s: float
    uring_wait_ms: float
    spec_prefetch_hit_pct: float
    draft_acceptance_tau: float
    prefix_cache_hit: bool
    npu_prefill_used: bool
    handoff_ms: float
    total_ms: float
    peak_rss_gib: float
    swap_kib: int
    finish_reason: str
    tool_calls_count: int = 0


class TelemetryCollector:
    """Collects and aggregates per-request + cumulative telemetry."""

    def __init__(self, max_records: int = 1024) -> None:
        self._lock = threading.Lock()
        self._records: List[RequestTelemetry] = []
        self._max_records = max_records
        self._total_requests = 0
        self._total_errors = 0
        self._server_start_ts = time.time()

    def record(self, tel: RequestTelemetry) -> None:
        with self._lock:
            self._records.append(tel)
            if len(self._records) > self._max_records:
                self._records = self._records[-self._max_records :]
            self._total_requests += 1

    def record_error(self) -> None:
        with self._lock:
            self._total_errors += 1

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)
            total_req = self._total_requests
            total_err = self._total_errors

        if not records:
            return {
                "total_requests": total_req,
                "total_errors": total_err,
                "uptime_s": round(time.time() - self._server_start_ts, 1),
                "requests_in_window": 0,
            }

        ttfts = [r.ttft_ms for r in records]
        prefill_rates = [r.prefill_tok_s for r in records if r.prefill_tok_s > 0]
        decode_rates = [r.decode_tok_s for r in records if r.decode_tok_s > 0]
        uring_waits = [r.uring_wait_ms for r in records]
        spec_hits = [r.spec_prefetch_hit_pct for r in records if r.spec_prefetch_hit_pct > 0]
        taus = [r.draft_acceptance_tau for r in records if r.draft_acceptance_tau > 0]
        prefix_hits = sum(1 for r in records if r.prefix_cache_hit)
        npu_prefills = sum(1 for r in records if r.npu_prefill_used)

        def _mean(xs: list) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        def _p50(xs: list) -> float:
            s = sorted(xs)
            return s[len(s) // 2] if s else 0.0

        def _p95(xs: list) -> float:
            s = sorted(xs)
            idx = min(len(s) - 1, int(0.95 * len(s)))
            return s[idx] if s else 0.0

        return {
            "total_requests": total_req,
            "total_errors": total_err,
            "uptime_s": round(time.time() - self._server_start_ts, 1),
            "requests_in_window": len(records),
            "ttft_ms": {
                "mean": round(_mean(ttfts), 3),
                "p50": round(_p50(ttfts), 3),
                "p95": round(_p95(ttfts), 3),
                "min": round(min(ttfts), 3),
                "max": round(max(ttfts), 3),
            },
            "prefill_tok_s": {
                "mean": round(_mean(prefill_rates), 1),
                "p50": round(_p50(prefill_rates), 1),
            },
            "decode_tok_s": {
                "mean": round(_mean(decode_rates), 3),
                "p50": round(_p50(decode_rates), 3),
                "min": round(min(decode_rates), 3) if decode_rates else 0.0,
                "max": round(max(decode_rates), 3) if decode_rates else 0.0,
            },
            "uring_wait_ms": {
                "mean": round(_mean(uring_waits), 3),
                "p50": round(_p50(uring_waits), 3),
                "total": round(sum(uring_waits), 3),
            },
            "spec_prefetch_hit_pct": {
                "mean": round(_mean(spec_hits), 4),
                "p50": round(_p50(spec_hits), 4),
            },
            "draft_acceptance_tau": {
                "mean": round(_mean(taus), 4),
                "p50": round(_p50(taus), 4),
            },
            "prefix_cache_hit_rate": round(
                prefix_hits / len(records), 4
            ),
            "npu_prefill_rate": round(npu_prefills / len(records), 4),
            "total_prompt_tokens": sum(r.prompt_tokens for r in records),
            "total_generated_tokens": sum(r.generated_tokens for r in records),
            "total_cached_tokens": sum(r.cached_tokens for r in records),
        }
