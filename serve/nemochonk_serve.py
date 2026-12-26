#!/usr/bin/env python3
"""nemochonk-serve: unified OpenAI-compatible inference server + interactive CLI.

Stdlib-only (no fastapi/uvicorn/pydantic/numpy). Zero GPU/NPU touch:
never opens /dev/kfd or /dev/accel/accel0. Safe to run concurrently with
other GPU/NPU workers on flowz13.

Endpoints:
  GET  /v1/models              OpenAI model list
  POST /v1/chat/completions    SSE streaming + non-streaming + tool calls
  GET  /health                 liveness + RSS vs cap
  GET  /metrics                JSON telemetry (TTFT, prefill/decode tok/s,
                               uring_wait ms, SpecPrefetch hit%, draft tau,
                               VmRSS/VmHWM/VmSwap, prefix cache stats)

CLI:
  nemochonk-serve --cli                     interactive REPL
  nemochonk-serve --port 8080               HTTP server
  nemochonk-serve --backend mock            deterministic mock (default, offline-safe)
  nemochonk-serve --backend ctypes          mock + real C++ radix/gdp rings via ctypes

Backends:
  mock:    pure-Python deterministic backend (bit-exact, zero deps)
  ctypes:  mock inference + real libnc16_suffix_radix.so for RadixPrefixCache,
           GdpSpecRing, GdpEditRing (pure CPU C++20, no GPU/NPU)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serve.nc16_backend import (
    GenStats,
    InProcessHandoff,
    MockBackendConfig,
    MockInferenceBackend,
    MockTokenizer,
    NpuGpuHandoff,
)
from serve.nc16_telemetry import (
    HARD_RSS_CAP_GIB,
    RequestTelemetry,
    RssGuard,
    TelemetryCollector,
    read_rss_snapshot,
)

MODEL_ID = "nemochonk-nano-95b-a7b"
SERVER_VERSION = "0.2.0-serve-unify"

try:
    from serve.nc16_runtime_ctypes import (
        GdpEditRing,
        GdpSpecRing,
        RadixPrefixCache,
        DEFAULT_SO_PATH,
        GDP_STATE_BYTES_FP32,
    )
    _HAVE_CTYPES_RUNTIME = DEFAULT_SO_PATH.exists()
except ImportError:
    _HAVE_CTYPES_RUNTIME = False
    GdpEditRing = None  # type: ignore
    GdpSpecRing = None  # type: ignore
    RadixPrefixCache = None  # type: ignore


# ---------------------------------------------------------------------------
# Unified engine: wires backend + radix cache + gdp ring + handoff + telemetry
# ---------------------------------------------------------------------------


class UnifiedEngine:
    """Top-level engine orchestrating all serving components.

    Wires together:
      - MockInferenceBackend (deterministic token generation)
      - RadixPrefixCache (C++ ctypes, optional) for multi-turn prefix hits
      - GdpSpecRing (C++ ctypes, optional) for speculative decode rollback
      - NpuGpuHandoff (IPC) for clean NPU prefill <-> GPU decode boundary
      - RssGuard for 16 GiB hard cap enforcement
      - TelemetryCollector for /metrics
    """

    def __init__(
        self,
        backend: str = "mock",
        max_rss_gib: float = HARD_RSS_CAP_GIB,
        enable_radix_cache: bool = True,
        enable_gdp_ring: bool = True,
        enable_handoff: bool = True,
        radix_max_ram_bytes: int = 64 * 1024 * 1024,
        gdp_ring_max_k: int = 8,
        backend_config: Optional[MockBackendConfig] = None,
    ) -> None:
        self.backend_name = backend
        self.tokenizer = MockTokenizer()
        self.backend = MockInferenceBackend(backend_config)
        self.rss_guard = RssGuard(cap_gib=max_rss_gib)
        self.telemetry = TelemetryCollector()
        self._gen_lock = threading.Lock()
        self._closed = False

        # C++ ctypes components (pure CPU, no GPU/NPU)
        self.radix_cache = None
        self.gdp_ring = None
        self.gdp_edit_ring = None
        self._ctypes_available = _HAVE_CTYPES_RUNTIME and backend == "ctypes"

        if self._ctypes_available and enable_radix_cache and RadixPrefixCache is not None:
            try:
                self.radix_cache = RadixPrefixCache(
                    chunk_tokens=512,
                    max_ram_bytes=radix_max_ram_bytes,
                    verify_crc=True,
                )
            except Exception as exc:
                print(f"[warn] radix cache init failed: {exc}", file=sys.stderr)
                self.radix_cache = None

        if self._ctypes_available and enable_gdp_ring and GdpSpecRing is not None:
            try:
                self.gdp_ring = GdpSpecRing(max_k=gdp_ring_max_k)
            except Exception as exc:
                print(f"[warn] gdp ring init failed: {exc}", file=sys.stderr)
                self.gdp_ring = None

        # NPU<->GPU handoff (in-process socketpair for offline; Unix socket for real)
        self.handoff = InProcessHandoff() if enable_handoff else None

        # Server state
        self.created_ts = int(time.time())
        self.active_requests = 0
        self.total_requests = 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.radix_cache is not None:
            self.radix_cache.close()
        if self.gdp_ring is not None:
            self.gdp_ring.close()
        if self.gdp_edit_ring is not None:
            self.gdp_edit_ring.close()
        if self.handoff is not None:
            self.handoff.close()
        self.rss_guard.stop_background()

    def _check_rss(self, tag: str = "") -> None:
        """Enforce RSS cap before/after each generation."""
        self.rss_guard.check(tag=tag)

    def health_snapshot(self) -> dict:
        rss = read_rss_snapshot()
        rss_summary = self.rss_guard.summary()
        snap = {
            "status": "ok",
            "model_id": MODEL_ID,
            "version": SERVER_VERSION,
            "backend": self.backend_name,
            "ctypes_runtime": self._ctypes_available,
            "radix_cache_active": self.radix_cache is not None,
            "gdp_ring_active": self.gdp_ring is not None,
            "handoff_active": self.handoff is not None,
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "vm_rss_gib": round(rss.vm_rss_gib, 4),
            "vm_hwm_gib": round(rss.vm_hwm_gib, 4),
            "vm_swap_kib": rss.vm_swap_kib,
            "rss_cap_gib": self.rss_guard.cap_gib,
            "rss_within_cap": rss_summary["within_cap"],
            "swap_zero": rss_summary["swap_zero"],
            "peak_rss_gib": rss_summary["peak_rss_gib"],
        }
        if self.radix_cache is not None:
            snap["radix_stats"] = self.radix_cache.stats()
        if self.gdp_ring is not None:
            snap["gdp_ring_stats"] = self.gdp_ring.stats()
        return snap

    def metrics_snapshot(self) -> dict:
        """Full /metrics JSON telemetry."""
        rss_summary = self.rss_guard.summary()
        tel_summary = self.telemetry.summary()
        backend_totals = self.backend.telemetry_totals()

        metrics = {
            "model_id": MODEL_ID,
            "version": SERVER_VERSION,
            "backend": self.backend_name,
            "timestamp": time.time(),
            "uptime_s": tel_summary.get("uptime_s", 0.0),
            # RSS / memory guard
            "memory": {
                "vm_rss_gib": rss_summary["current_rss_gib"],
                "vm_hwm_gib": rss_summary["peak_hwm_gib"],
                "peak_rss_gib": rss_summary["peak_rss_gib"],
                "vm_swap_kib": rss_summary["current_swap_kib"],
                "peak_swap_kib": rss_summary["peak_swap_kib"],
                "cap_gib": rss_summary["cap_gib"],
                "within_cap": rss_summary["within_cap"],
                "swap_zero": rss_summary["swap_zero"],
            },
            # Request telemetry
            "requests": tel_summary,
            # Backend cumulative totals
            "backend_totals": backend_totals,
            # Component stats
            "components": {},
        }

        if self.radix_cache is not None:
            metrics["components"]["radix_prefix_cache"] = {
                **self.radix_cache.stats(),
                **self.radix_cache.stats_ext(),
            }
        if self.gdp_ring is not None:
            metrics["components"]["gdp_spec_ring"] = self.gdp_ring.stats()
            metrics["components"]["gdp_spec_ring"]["state_bytes"] = self.gdp_ring.state_bytes
            metrics["components"]["gdp_spec_ring"]["total_ram_bytes"] = self.gdp_ring.total_ram_bytes
        if self.handoff is not None:
            metrics["components"]["npu_gpu_handoff"] = {
                **self.handoff.npu_side.stats(),
                **self.handoff.gpu_side.stats(),
            }

        return metrics

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stream: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        stop: Optional[Any] = None,
        seed: Optional[int] = None,
        use_prefix_cache: bool = True,
        use_suffix_spec: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Optional[GenStats]]:
        """Non-streaming chat completion. Returns (response_dict, stats)."""
        request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        prompt_ids = self.tokenizer.format_chat(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )

        self._check_rss(tag="pre-generation")
        self.active_requests += 1
        self.total_requests += 1
        t0 = time.perf_counter()

        try:
            with self._gen_lock:
                gen_tokens, stats = self.backend.generate(
                    prompt_ids,
                    max_tokens=max_tokens,
                    use_prefix_cache=use_prefix_cache,
                    use_suffix_spec=use_suffix_spec,
                    temperature=temperature,
                    seed=seed,
                )
        finally:
            self.active_requests -= 1

        total_ms = (time.perf_counter() - t0) * 1000.0
        self._check_rss(tag="post-generation")

        # Determine finish reason
        finish_reason = "stop" if (gen_tokens and gen_tokens[-1] == self.tokenizer.eos_id) else "length"
        if gen_tokens and gen_tokens[-1] == self.tokenizer.eos_id:
            gen_tokens = gen_tokens[:-1]

        # Decode tokens to text
        content = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

        # Parse tool calls from content
        tool_calls = self._parse_tool_calls(content)
        if tool_calls:
            finish_reason = "tool_calls"

        # Stop strings
        stop_strings = _normalize_stop(stop)
        for s in stop_strings:
            pos = content.find(s)
            if pos != -1:
                content = content[:pos]
                finish_reason = "stop"
                break

        rss = read_rss_snapshot()
        msg: Dict[str, Any] = {
            "role": "assistant",
            "content": content if content else None,
        }
        if tool_calls:
            msg["tool_calls"] = tool_calls

        response = {
            "id": request_id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_tokens),
                "total_tokens": len(prompt_ids) + len(gen_tokens),
                "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
            },
            "nc16_stats": _stats_to_dict(stats, rss, total_ms),
        }

        # Record telemetry
        self.telemetry.record(RequestTelemetry(
            request_id=request_id,
            timestamp=time.time(),
            prompt_tokens=len(prompt_ids),
            cached_tokens=stats.cached_tokens,
            generated_tokens=len(gen_tokens),
            ttft_ms=stats.ttft_ms,
            prefill_ms=stats.prefill_ms,
            prefill_tok_s=stats.prefill_tok_s,
            decode_ms=stats.decode_ms,
            decode_tok_s=stats.decode_tok_s,
            uring_wait_ms=stats.uring_wait_ms,
            spec_prefetch_hit_pct=stats.spec_prefetch_hit_pct,
            draft_acceptance_tau=stats.draft_acceptance_tau,
            prefix_cache_hit=stats.prefix_cache_hit,
            npu_prefill_used=stats.npu_prefill_used,
            handoff_ms=stats.handoff_ms,
            total_ms=total_ms,
            peak_rss_gib=rss.vm_hwm_gib,
            swap_kib=rss.vm_swap_kib,
            finish_reason=finish_reason,
            tool_calls_count=len(tool_calls),
        ))

        return response, stats

    def chat_completion_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 64,
        temperature: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        stop: Optional[Any] = None,
        seed: Optional[int] = None,
        use_prefix_cache: bool = True,
        use_suffix_spec: bool = False,
        reasoning_effort: Optional[str] = None,
    ):
        """Streaming chat completion. Yields SSE-formatted strings."""
        request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        prompt_ids = self.tokenizer.format_chat(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )

        self._check_rss(tag="pre-stream")
        self.active_requests += 1
        self.total_requests += 1
        t0 = time.perf_counter()

        # Initial role delta
        first_chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_ID,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }],
        }
        yield f"data: {json.dumps(first_chunk)}\n\n"

        gen_tokens: List[int] = []
        accum_text = ""
        finish_reason = "length"
        last_stats = GenStats()
        stop_strings = _normalize_stop(stop)

        try:
            with self._gen_lock:
                for tid, st in self.backend.generate_stream(
                    prompt_ids,
                    max_tokens=max_tokens,
                    use_prefix_cache=use_prefix_cache,
                    use_suffix_spec=use_suffix_spec,
                    temperature=temperature,
                    seed=seed,
                ):
                    last_stats = st
                    if tid == self.tokenizer.eos_id:
                        finish_reason = "stop"
                        break
                    gen_tokens.append(tid)
                    piece = self.tokenizer.decode_token(tid, skip_special_tokens=True)
                    accum_text += piece

                    if any(s in accum_text for s in stop_strings):
                        finish_reason = "stop"
                        break

                    chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": None,
                        }],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
        finally:
            self.active_requests -= 1

        total_ms = (time.perf_counter() - t0) * 1000.0
        self._check_rss(tag="post-stream")

        # Tool calls
        tool_calls = self._parse_tool_calls(accum_text)
        if tool_calls:
            finish_reason = "tool_calls"
            tc_chunk = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": tool_calls},
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(tc_chunk)}\n\n"

        # Final chunk with usage + stats
        rss = read_rss_snapshot()
        final_chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_ID,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_tokens),
                "total_tokens": len(prompt_ids) + len(gen_tokens),
                "prompt_tokens_details": {"cached_tokens": last_stats.cached_tokens},
            },
            "nc16_stats": _stats_to_dict(last_stats, rss, total_ms),
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

        # Record telemetry
        self.telemetry.record(RequestTelemetry(
            request_id=request_id,
            timestamp=time.time(),
            prompt_tokens=len(prompt_ids),
            cached_tokens=last_stats.cached_tokens,
            generated_tokens=len(gen_tokens),
            ttft_ms=last_stats.ttft_ms,
            prefill_ms=last_stats.prefill_ms,
            prefill_tok_s=last_stats.prefill_tok_s,
            decode_ms=last_stats.decode_ms,
            decode_tok_s=last_stats.decode_tok_s,
            uring_wait_ms=last_stats.uring_wait_ms,
            spec_prefetch_hit_pct=last_stats.spec_prefetch_hit_pct,
            draft_acceptance_tau=last_stats.draft_acceptance_tau,
            prefix_cache_hit=last_stats.prefix_cache_hit,
            npu_prefill_used=last_stats.npu_prefill_used,
            handoff_ms=last_stats.handoff_ms,
            total_ms=total_ms,
            peak_rss_gib=rss.vm_hwm_gib,
            swap_kib=rss.vm_swap_kib,
            finish_reason=finish_reason,
            tool_calls_count=len(tool_calls),
        ))

    def _parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Parse [TOOL_CALLS]...[/TOOL_CALLS] blocks from generated text."""
        tool_calls: List[Dict[str, Any]] = []
        tag = "[TOOL_CALLS]"
        end_tag = "[/TOOL_CALLS]"
        idx = 0
        while True:
            start = text.find(tag, idx)
            if start == -1:
                break
            end = text.find(end_tag, start)
            if end == -1:
                break
            block = text[start + len(tag):end].strip()
            try:
                parsed = json.loads(block)
                if isinstance(parsed, dict) and "name" in parsed:
                    tool_calls.append({
                        "index": len(tool_calls),
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": parsed["name"],
                            "arguments": json.dumps(parsed.get("arguments", {})),
                        },
                    })
                elif isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict) and "name" in item:
                            tool_calls.append({
                                "index": len(tool_calls),
                                "id": f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": item["name"],
                                    "arguments": json.dumps(item.get("arguments", {})),
                                },
                            })
            except json.JSONDecodeError:
                pass
            idx = end + len(end_tag)
        return tool_calls


def _normalize_stop(stop: Any) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [str(s) for s in stop if s]
    return []


def _stats_to_dict(stats: GenStats, rss: Any, total_ms: float) -> dict:
    return {
        "ttft_ms": round(stats.ttft_ms, 3),
        "prefill_ms": round(stats.prefill_ms, 3),
        "prefill_tok_s": round(stats.prefill_tok_s, 1),
        "decode_ms": round(stats.decode_ms, 3),
        "decode_tok_s": round(stats.decode_tok_s, 3),
        "uring_wait_ms": round(stats.uring_wait_ms, 3),
        "spec_prefetch_hit_pct": round(stats.spec_prefetch_hit_pct, 4),
        "draft_acceptance_tau": round(stats.draft_acceptance_tau, 4),
        "draft_tokens": stats.draft_tokens,
        "draft_accepted": stats.draft_accepted,
        "prefix_cache_hit": stats.prefix_cache_hit,
        "cached_tokens": stats.cached_tokens,
        "npu_prefill_used": stats.npu_prefill_used,
        "handoff_ms": round(stats.handoff_ms, 3),
        "total_ms": round(total_ms, 3),
        "peak_rss_gib": round(rss.vm_hwm_gib, 4),
        "vm_swap_kib": rss.vm_swap_kib,
    }


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class Nc16RequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for all nemochonk-serve endpoints."""

    protocol_version = "HTTP/1.1"
    engine: UnifiedEngine  # set by create_server

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet by default; enable with --verbose
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"error": {"message": message, "type": "invalid_request_error"}}, status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/health":
            self._send_json(self.engine.health_snapshot())
        elif path == "/metrics":
            self._send_json(self.engine.metrics_snapshot())
        elif path == "/v1/models":
            self._send_json({
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "created": self.engine.created_ts,
                    "owned_by": "nemochonk-16g",
                    "max_model_len": 1048576,
                }],
            })
        else:
            self._send_error_json(f"not found: {path}", 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path != "/v1/chat/completions":
            self._send_error_json(f"not found: {path}", 404)
            return

        # Read request body
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json("invalid Content-Length", 400)
            return

        raw_body = self.rfile.read(content_length)
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_error_json(f"invalid JSON: {exc}", 400)
            return

        messages = req.get("messages")
        if not messages or not isinstance(messages, list):
            self._send_error_json("messages must be a non-empty array", 400)
            return

        max_tokens = req.get("max_completion_tokens") or req.get("max_tokens") or 64
        max_tokens = max(1, min(int(max_tokens), 4096))
        temperature = float(req.get("temperature", 0.0))
        stream = bool(req.get("stream", False))
        tools = req.get("tools")
        stop = req.get("stop")
        seed = req.get("seed")
        use_prefix_cache = bool(req.get("use_prefix_cache", True))
        use_suffix_spec = bool(req.get("suffix_spec", False))
        reasoning_effort = req.get("reasoning_effort")

        try:
            if stream:
                self._handle_stream(
                    messages, max_tokens, temperature, tools, stop,
                    seed, use_prefix_cache, use_suffix_spec, reasoning_effort,
                )
            else:
                resp, _ = self.engine.chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tools=tools,
                    stop=stop,
                    seed=seed,
                    use_prefix_cache=use_prefix_cache,
                    use_suffix_spec=use_suffix_spec,
                    reasoning_effort=reasoning_effort,
                )
                self._send_json(resp)
        except MemoryError as exc:
            self.engine.telemetry.record_error()
            self._send_error_json(str(exc), 507)
        except Exception as exc:
            self.engine.telemetry.record_error()
            self._send_error_json(f"internal error: {exc}", 500)

    def _handle_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        tools: Optional[List[Dict[str, Any]]],
        stop: Optional[Any],
        seed: Optional[int],
        use_prefix_cache: bool,
        use_suffix_spec: bool,
        reasoning_effort: Optional[str],
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            for sse_line in self.engine.chat_completion_stream(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools,
                stop=stop,
                seed=seed,
                use_prefix_cache=use_prefix_cache,
                use_suffix_spec=use_suffix_spec,
                reasoning_effort=reasoning_effort,
            ):
                self.wfile.write(sse_line.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except MemoryError:
            self.engine.telemetry.record_error()


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


def create_server(
    engine: UnifiedEngine,
    host: str = "127.0.0.1",
    port: int = 8080,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    handler_cls = type(
        "BoundNc16Handler",
        (Nc16RequestHandler,),
        {"engine": engine},
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.verbose = verbose  # type: ignore
    server.daemon_threads = True
    return server


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------


def run_cli(engine: UnifiedEngine) -> int:
    """Interactive REPL for direct engine interaction."""
    print(f"nemochonk-serve CLI v{SERVER_VERSION}")
    print(f"backend={engine.backend_name} ctypes={engine._ctypes_available}")
    print(f"model={MODEL_ID}")
    print("type /exit to quit, /metrics for telemetry, /health for status")
    print("-" * 60)

    history: List[Dict[str, Any]] = []
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/metrics":
            print(json.dumps(engine.metrics_snapshot(), indent=2))
            continue
        if line == "/health":
            print(json.dumps(engine.health_snapshot(), indent=2))
            continue
        if line == "/clear":
            history.clear()
            print("[history cleared]")
            continue

        history.append({"role": "user", "content": line})
        try:
            resp, stats = engine.chat_completion(
                messages=history,
                max_tokens=64,
                use_prefix_cache=True,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            print(f"assistant> {content}")
            if msg.get("tool_calls"):
                print(f"  tool_calls: {json.dumps(msg['tool_calls'])}")
            nc = resp.get("nc16_stats", {})
            print(
                f"  [ttft={nc.get('ttft_ms')}ms "
                f"decode={nc.get('decode_tok_s')}tok/s "
                f"cached={nc.get('cached_tokens')} "
                f"rss={nc.get('peak_rss_gib')}GiB]"
            )
            history.append({"role": "assistant", "content": content})
        except MemoryError as exc:
            print(f"[rss guard] {exc}")
        except Exception as exc:
            print(f"[error] {exc}")

    print("bye.")
    return 0


# ---------------------------------------------------------------------------
# Argument parsing + main
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="nemochonk-serve",
        description="Unified NemoChonk-16G OpenAI server + CLI (stdlib-only, zero GPU/NPU)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="bind host")
    ap.add_argument("--port", type=int, default=8080, help="bind port")
    ap.add_argument(
        "--backend",
        choices=("mock", "ctypes"),
        default="mock",
        help="mock: pure-python deterministic; ctypes: + real C++ radix/gdp rings",
    )
    ap.add_argument("--cli", action="store_true", help="interactive REPL instead of HTTP server")
    ap.add_argument("--max-rss-gib", type=float, default=HARD_RSS_CAP_GIB, help="hard RSS cap")
    ap.add_argument("--no-radix-cache", action="store_true", help="disable RadixPrefixCache")
    ap.add_argument("--no-gdp-ring", action="store_true", help="disable GdpSpecRing")
    ap.add_argument("--no-handoff", action="store_true", help="disable NPU<->GPU handoff IPC")
    ap.add_argument("--radix-ram-mib", type=int, default=64, help="radix cache RAM cap (MiB)")
    ap.add_argument("--gdp-max-k", type=int, default=8, help="GdpSpecRing max draft K")
    ap.add_argument("--prefill-tok-s", type=float, default=50000.0, help="mock prefill throughput")
    ap.add_argument("--decode-tok-s", type=float, default=28.0, help="mock decode throughput")
    ap.add_argument("--verbose", action="store_true", help="verbose HTTP logging")
    ap.add_argument("--prompt", default=None, help="single-shot prompt (implies --cli once)")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    backend_cfg = MockBackendConfig(
        prefill_tok_s=args.prefill_tok_s,
        decode_tok_s=args.decode_tok_s,
    )

    engine = UnifiedEngine(
        backend=args.backend,
        max_rss_gib=args.max_rss_gib,
        enable_radix_cache=not args.no_radix_cache,
        enable_gdp_ring=not args.no_gdp_ring,
        enable_handoff=not args.no_handoff,
        radix_max_ram_bytes=args.radix_ram_mib * 1024 * 1024,
        gdp_ring_max_k=args.gdp_max_k,
        backend_config=backend_cfg,
    )

    engine.rss_guard.start_background()

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"\n[signal {signum}] shutting down...", file=sys.stderr)
        engine.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        if args.prompt is not None:
            # Single-shot mode
            resp, _ = engine.chat_completion(
                messages=[{"role": "user", "content": args.prompt}],
                max_tokens=64,
            )
            print(json.dumps(resp, indent=2))
            return 0

        if args.cli:
            return run_cli(engine)

        server = create_server(engine, host=args.host, port=args.port, verbose=args.verbose)
        actual_port = server.server_address[1]
        print(f"nemochonk-serve v{SERVER_VERSION} listening on http://{args.host}:{actual_port}")
        print(f"  backend={args.backend} ctypes_runtime={engine._ctypes_available}")
        print(f"  endpoints: /v1/models /v1/chat/completions /health /metrics")
        print(f"  rss_cap={args.max_rss_gib} GiB")
        try:
            server.serve_forever(poll_interval=0.1)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            engine.close()
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
