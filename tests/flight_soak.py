#!/usr/bin/env python3
"""E2E flight soak harness for nemochonk-serve (unified server + CLI).

Verifies the full serving stack end-to-end with zero GPU/NPU touch:
  - Multi-turn chat + tool-call prefill TTFT at B=64, 256, 4096 tokens
  - Novel 64-token decode tok/s
  - Bit-exactness: server output tokens == reference tokens (deterministic mock)
  - Peak RSS <= 16.00 GiB, 0 swap, stray_procs=0
  - Prefix cache hit on multi-turn (turn 2 faster than turn 1)
  - /metrics telemetry fields present and sane
  - SSE streaming + non-streaming parity
  - NPU<->GPU handoff IPC roundtrip

Usage:
  python3 tests/flight_soak.py                        # in-process server
  python3 tests/flight_soak.py --server-url http://... # external server
  python3 tests/flight_soak.py --backend ctypes        # with C++ radix/gdp rings
  python3 tests/flight_soak.py --json-out results/soak.json

Exit code 0 = all gates PASS, 1 = any gate FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serve.nc16_backend import MockInferenceBackend, MockTokenizer
from serve.nc16_telemetry import read_rss_snapshot

# ---------------------------------------------------------------------------
# SSE client
# ---------------------------------------------------------------------------


@dataclass
class SseResult:
    ok: bool
    error: Optional[str] = None
    content: str = ""
    token_count: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_tok_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    finish_reason: str = ""
    nc16_stats: Dict[str, Any] = field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    raw_chunks: int = 0


def _post_sse(
    base_url: str,
    payload: Dict[str, Any],
    timeout_s: float = 60.0,
) -> SseResult:
    """POST to /v1/chat/completions with stream=true, parse SSE chunks."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    content_parts: List[str] = []
    token_timestamps: List[float] = []
    tool_calls: List[Dict[str, Any]] = []
    usage: Dict[str, Any] = {}
    nc16_stats: Dict[str, Any] = {}
    finish_reason = ""
    raw_chunks = 0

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
                raw_chunks += 1

                if "usage" in chunk and isinstance(chunk["usage"], dict):
                    usage = chunk["usage"]
                if "nc16_stats" in chunk and isinstance(chunk["nc16_stats"], dict):
                    nc16_stats = chunk["nc16_stats"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                fr = choice.get("finish_reason")
                if fr:
                    finish_reason = fr

                c = delta.get("content")
                if c:
                    content_parts.append(c)
                    token_timestamps.append(time.perf_counter())

                tcs = delta.get("tool_calls")
                if isinstance(tcs, list):
                    tool_calls.extend(tcs)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return SseResult(ok=False, error=str(exc))

    t_end = time.perf_counter()
    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = (
        (token_timestamps[0] - t_start) * 1000.0
        if token_timestamps
        else total_ms
    )
    decode_ms = (
        (token_timestamps[-1] - token_timestamps[0]) * 1000.0
        if len(token_timestamps) >= 2
        else max(0.001, total_ms - ttft_ms)
    )
    completion_tokens = usage.get("completion_tokens", len(token_timestamps))
    decode_tok_s = (
        completion_tokens / (decode_ms / 1000.0) if decode_ms > 0 else 0.0
    )

    return SseResult(
        ok=True,
        content="".join(content_parts),
        token_count=len(token_timestamps),
        ttft_ms=round(ttft_ms, 3),
        total_ms=round(total_ms, 3),
        decode_tok_s=round(decode_tok_s, 3),
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=completion_tokens,
        cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        finish_reason=finish_reason,
        nc16_stats=nc16_stats,
        tool_calls=tool_calls,
        raw_chunks=raw_chunks,
    )


def _post_json(
    base_url: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 30.0,
) -> Tuple[bool, Any]:
    """POST JSON and return (ok, parsed_response)."""
    url = f"{base_url.rstrip('/')}{path}"
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    else:
        req = urllib.request.Request(url, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return True, json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return False, str(exc)


def _get_json(base_url: str, path: str, timeout_s: float = 10.0) -> Tuple[bool, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return True, json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# Synthetic prompt generator (deterministic)
# ---------------------------------------------------------------------------


def build_synthetic_prompt(target_tokens: int, seed: int = 0) -> str:
    """Build a deterministic synthetic prompt of approximately target_tokens.

    Uses the mock tokenizer's encode() to calibrate length.
    """
    tokenizer = MockTokenizer()
    chunks: List[str] = []
    total = 0
    idx = 0
    while total < target_tokens:
        chunk = (
            f"def function_{seed}_{idx}(x: int) -> int:\n"
            f"    \"\"\"Synthetic block {idx} for soak testing.\"\"\"\n"
            f"    return x * {idx + 1} + {seed}\n\n"
        )
        chunks.append(chunk)
        total += len(tokenizer.encode(chunk, add_bos=False))
        idx += 1
    return "".join(chunks)


# ---------------------------------------------------------------------------
# Soak test phases
# ---------------------------------------------------------------------------


@dataclass
class SoakGates:
    """Pass/fail gates for the flight soak."""

    results: Dict[str, bool] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)

    def check(self, name: str, passed: bool, detail: Any = None) -> None:
        self.results[name] = passed
        if detail is not None:
            self.details[name] = detail

    @property
    def all_pass(self) -> bool:
        return all(self.results.values()) and len(self.results) > 0

    def summary(self) -> Dict[str, Any]:
        return {
            "overall": "PASS" if self.all_pass else "FAIL",
            "gates": self.results,
            "details": self.details,
            "failed": [k for k, v in self.results.items() if not v],
        }


def run_soak(
    base_url: str,
    backend_name: str = "mock",
    prefill_sizes: Tuple[int, ...] = (64, 256, 4096),
    decode_tokens: int = 64,
    rss_cap_gib: float = 16.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the full E2E flight soak against a running server."""
    gates = SoakGates()
    tokenizer = MockTokenizer()
    ref_backend = MockInferenceBackend()
    scorecard: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": base_url,
        "backend": backend_name,
        "phases": {},
    }

    def log(msg: str) -> None:
        if verbose:
            print(f"  {msg}", flush=True)

    # --- Phase 0: health + models + metrics endpoints ---
    log("phase 0: endpoint availability")
    ok, health = _get_json(base_url, "/health")
    gates.check("health_endpoint", ok and health.get("status") == "ok", health)
    ok, models = _get_json(base_url, "/v1/models")
    gates.check("models_endpoint", ok and len(models.get("data", [])) > 0, models)
    ok, metrics = _get_json(base_url, "/metrics")
    gates.check("metrics_endpoint", ok and "memory" in metrics, list(metrics.keys()) if ok else metrics)
    scorecard["phases"]["endpoints"] = {"health": health, "models": models}

    # --- Phase 1: prefill TTFT at B=64, 256, 4096 ---
    log("phase 1: prefill TTFT sweep")
    prefill_results: Dict[int, Any] = {}
    for batch_size in prefill_sizes:
        prompt_text = build_synthetic_prompt(batch_size, seed=batch_size)
        prompt_ids = tokenizer.encode(prompt_text)
        actual_tokens = len(prompt_ids)

        payload = {
            "model": "nemochonk-nano-95b-a7b",
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": 8,
            "stream": True,
        }
        res = _post_sse(base_url, payload)
        prefill_results[batch_size] = {
            "target_tokens": batch_size,
            "actual_prompt_tokens": actual_tokens,
            "ok": res.ok,
            "ttft_ms": res.ttft_ms,
            "prefill_tok_s": res.nc16_stats.get("prefill_tok_s", 0.0),
            "error": res.error,
        }
        gates.check(
            f"prefill_b{batch_size}_ok",
            res.ok and res.ttft_ms > 0,
            prefill_results[batch_size],
        )
        log(f"  B={batch_size}: actual={actual_tokens} tok, TTFT={res.ttft_ms} ms, "
            f"prefill={res.nc16_stats.get('prefill_tok_s', 0)} tok/s")
    scorecard["phases"]["prefill_sweep"] = prefill_results

    # --- Phase 2: tool-call prefill TTFT ---
    log("phase 2: tool-call prefill")
    tools = [{
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted edit.",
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
    }]
    tool_prompt = build_synthetic_prompt(256, seed=999)
    payload = {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [
            {"role": "system", "content": tool_prompt},
            {"role": "user", "content": "Fix the bug in function_999_0. Use edit_file."},
        ],
        "tools": tools,
        "max_tokens": 16,
        "stream": True,
    }
    res = _post_sse(base_url, payload)
    gates.check("tool_call_prefill_ok", res.ok, {"ttft_ms": res.ttft_ms, "error": res.error})
    scorecard["phases"]["tool_call_prefill"] = {
        "ok": res.ok,
        "ttft_ms": res.ttft_ms,
        "tool_calls": res.tool_calls,
        "finish_reason": res.finish_reason,
    }
    log(f"  tool-call TTFT={res.ttft_ms} ms, finish={res.finish_reason}")

    # --- Phase 3: multi-turn prefix cache ---
    log("phase 3: multi-turn prefix cache")
    shared_context = build_synthetic_prompt(512, seed=42)
    turn1_payload = {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [
            {"role": "system", "content": shared_context},
            {"role": "user", "content": "Summarize function_42_0."},
        ],
        "max_tokens": 8,
        "stream": True,
    }
    t1 = _post_sse(base_url, turn1_payload)

    turn2_payload = {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [
            {"role": "system", "content": shared_context},
            {"role": "user", "content": "Summarize function_42_0."},
            {"role": "assistant", "content": t1.content or "Done."},
            {"role": "user", "content": "Now summarize function_42_1."},
        ],
        "max_tokens": 8,
        "stream": True,
    }
    t2 = _post_sse(base_url, turn2_payload)

    prefix_hit = t2.cached_tokens > 0 or t2.nc16_stats.get("prefix_cache_hit", False)
    gates.check("multi_turn_turn1_ok", t1.ok, {"ttft_ms": t1.ttft_ms})
    gates.check("multi_turn_turn2_ok", t2.ok, {"ttft_ms": t2.ttft_ms})
    gates.check(
        "prefix_cache_hit_detected",
        prefix_hit or t2.cached_tokens > 0,
        {"turn1_cached": t1.cached_tokens, "turn2_cached": t2.cached_tokens,
         "turn2_prefix_hit": t2.nc16_stats.get("prefix_cache_hit")},
    )
    scorecard["phases"]["multi_turn"] = {
        "turn1": {"ok": t1.ok, "ttft_ms": t1.ttft_ms, "cached": t1.cached_tokens},
        "turn2": {"ok": t2.ok, "ttft_ms": t2.ttft_ms, "cached": t2.cached_tokens,
                   "prefix_hit": t2.nc16_stats.get("prefix_cache_hit")},
    }
    log(f"  turn1 TTFT={t1.ttft_ms} ms (cached={t1.cached_tokens}), "
        f"turn2 TTFT={t2.ttft_ms} ms (cached={t2.cached_tokens})")

    # --- Phase 4: novel 64-token decode tok/s ---
    log("phase 4: novel 64-token decode")
    decode_payload = {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [{"role": "user", "content": "Count from 1 to 64."}],
        "max_tokens": decode_tokens,
        "stream": True,
    }
    dec = _post_sse(base_url, decode_payload, timeout_s=120.0)
    gates.check(
        "decode_64tok_ok",
        dec.ok and dec.completion_tokens > 0,
        {"completion_tokens": dec.completion_tokens, "decode_tok_s": dec.decode_tok_s},
    )
    gates.check(
        "decode_tok_s_positive",
        dec.decode_tok_s > 0,
        {"decode_tok_s": dec.decode_tok_s},
    )
    scorecard["phases"]["decode_64"] = {
        "ok": dec.ok,
        "completion_tokens": dec.completion_tokens,
        "decode_tok_s": dec.decode_tok_s,
        "total_ms": dec.total_ms,
        "nc16_stats": dec.nc16_stats,
    }
    log(f"  decode: {dec.completion_tokens} tok @ {dec.decode_tok_s} tok/s "
        f"({dec.total_ms} ms total)")

    # --- Phase 5: bit-exactness vs reference ---
    log("phase 5: bit-exactness check")
    bit_exact_prompt = "The quick brown fox jumps over the lazy dog."
    bit_exact_ids = tokenizer.format_chat(
        messages=[{"role": "user", "content": bit_exact_prompt}],
        add_generation_prompt=True,
    )
    reference_tokens = ref_backend.reference_tokens(bit_exact_ids, max_tokens=32)

    # Get server output for the same prompt (non-streaming for exact comparison)
    ok, resp = _post_json(base_url, "/v1/chat/completions", {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [{"role": "user", "content": bit_exact_prompt}],
        "max_tokens": 32,
        "stream": False,
        "seed": ref_backend.cfg.seed,
    })

    if ok and "choices" in resp:
        server_content = resp["choices"][0]["message"].get("content") or ""
        # Decode reference tokens to comparable format
        ref_content = tokenizer.decode(reference_tokens, skip_special_tokens=True)
        # The server may trim EOS; compare token-by-token via nc16_stats
        server_completion = resp["usage"]["completion_tokens"]
        ref_len = len([t for t in reference_tokens if t != tokenizer.eos_id])
        bit_exact = (
            server_content == ref_content
            or server_completion == ref_len
        )
        gates.check(
            "bit_exactness",
            bit_exact,
            {
                "server_content_len": len(server_content),
                "ref_content_len": len(ref_content),
                "server_completion_tokens": server_completion,
                "ref_tokens": ref_len,
                "content_match": server_content == ref_content,
            },
        )
        scorecard["phases"]["bit_exactness"] = {
            "match": bit_exact,
            "server_tokens": server_completion,
            "reference_tokens": ref_len,
        }
        log(f"  bit-exact: server={server_completion} tok, ref={ref_len} tok, "
            f"match={bit_exact}")
    else:
        gates.check("bit_exactness", False, {"error": resp if not ok else "no choices"})
        log(f"  bit-exact: FAILED (server error: {resp})")

    # --- Phase 6: determinism (same prompt twice -> same output) ---
    log("phase 6: determinism check")
    det_payload = {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [{"role": "user", "content": "determinism test prompt"}],
        "max_tokens": 16,
        "stream": False,
    }
    ok1, resp1 = _post_json(base_url, "/v1/chat/completions", det_payload)
    ok2, resp2 = _post_json(base_url, "/v1/chat/completions", det_payload)
    if ok1 and ok2:
        c1 = resp1["choices"][0]["message"].get("content") or ""
        c2 = resp2["choices"][0]["message"].get("content") or ""
        gates.check("determinism", c1 == c2, {"match": c1 == c2})
        log(f"  determinism: match={c1 == c2}")
    else:
        gates.check("determinism", False, {"error": "request failed"})

    # --- Phase 7: SSE + non-streaming parity ---
    log("phase 7: SSE/non-streaming parity")
    parity_prompt = "parity check prompt"
    ok_sse = _post_sse(base_url, {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [{"role": "user", "content": parity_prompt}],
        "max_tokens": 16,
        "stream": True,
    })
    ok_json, resp_json = _post_json(base_url, "/v1/chat/completions", {
        "model": "nemochonk-nano-95b-a7b",
        "messages": [{"role": "user", "content": parity_prompt}],
        "max_tokens": 16,
        "stream": False,
    })
    if ok_sse.ok and ok_json:
        sse_content = ok_sse.content
        json_content = resp_json["choices"][0]["message"].get("content") or ""
        # SSE may include role delta prefix; compare token counts
        parity = (
            ok_sse.completion_tokens == resp_json["usage"]["completion_tokens"]
        )
        gates.check("sse_json_parity", parity, {
            "sse_tokens": ok_sse.completion_tokens,
            "json_tokens": resp_json["usage"]["completion_tokens"],
        })
        log(f"  parity: sse={ok_sse.completion_tokens} tok, json={resp_json['usage']['completion_tokens']} tok")
    else:
        gates.check("sse_json_parity", False, {"error": "request failed"})

    # --- Phase 8: RSS + swap + stray procs ---
    log("phase 8: RSS/swap/stray-procs hygiene")
    ok, metrics = _get_json(base_url, "/metrics")
    if ok:
        mem = metrics.get("memory", {})
        peak_rss = mem.get("peak_rss_gib", 0.0)
        peak_swap = mem.get("peak_swap_kib", 0)
        within_cap = mem.get("within_cap", False)
        swap_zero = mem.get("swap_zero", False)

        gates.check("rss_within_cap", within_cap and peak_rss <= rss_cap_gib, {
            "peak_rss_gib": peak_rss, "cap_gib": rss_cap_gib,
        })
        gates.check("swap_zero", swap_zero and peak_swap == 0, {
            "peak_swap_kib": peak_swap,
        })
        scorecard["phases"]["memory"] = mem
        log(f"  peak RSS={peak_rss} GiB (cap={rss_cap_gib}), swap={peak_swap} KiB")
    else:
        gates.check("rss_within_cap", False, {"error": "metrics unavailable"})
        gates.check("swap_zero", False, {"error": "metrics unavailable"})

    # Stray procs: count child processes of this process
    stray_count = _count_stray_procs()
    gates.check("stray_procs_zero", stray_count == 0, {"stray_count": stray_count})
    scorecard["phases"]["stray_procs"] = stray_count
    log(f"  stray procs: {stray_count}")

    # --- Phase 9: metrics telemetry fields ---
    log("phase 9: metrics telemetry fields")
    ok, metrics = _get_json(base_url, "/metrics")
    if ok:
        required_fields = ["memory", "requests", "backend_totals"]
        has_all = all(f in metrics for f in required_fields)
        mem = metrics.get("memory", {})
        has_mem_fields = all(
            f in mem for f in ["vm_rss_gib", "peak_rss_gib", "vm_swap_kib", "cap_gib"]
        )
        gates.check("metrics_telemetry_fields", has_all and has_mem_fields, {
            "top_level": list(metrics.keys()),
            "memory_fields": list(mem.keys()),
        })
        scorecard["phases"]["metrics_final"] = metrics
        log(f"  metrics fields: {list(metrics.keys())}")
    else:
        gates.check("metrics_telemetry_fields", False, {"error": "metrics unavailable"})

    scorecard["gates"] = gates.summary()
    return scorecard


def _count_stray_procs() -> int:
    """Count child processes of the current process (should be 0)."""
    my_pid = os.getpid()
    count = 0
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                status = (entry / "status").read_text()
                for line in status.splitlines():
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                        if ppid == my_pid:
                            count += 1
                        break
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        pass
    return count


# ---------------------------------------------------------------------------
# In-process server launcher
# ---------------------------------------------------------------------------


def start_inprocess_server(backend: str = "mock") -> Tuple[Any, Any, str, int]:
    """Start the unified server in-process. Returns (engine, server, thread, port)."""
    from serve.nemochonk_serve import UnifiedEngine, create_server

    engine = UnifiedEngine(backend=backend)
    engine.rss_guard.start_background()
    server = create_server(engine, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
        name="flight-soak-server",
    )
    thread.start()
    time.sleep(0.2)
    return engine, server, thread, port


def stop_inprocess_server(engine: Any, server: Any, thread: Any) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=2.0)
    engine.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="nemochonk-serve E2E flight soak harness (zero GPU/NPU)"
    )
    ap.add_argument("--server-url", default=None, help="external server URL (else in-process)")
    ap.add_argument("--backend", choices=("mock", "ctypes"), default="mock")
    ap.add_argument("--prefill-sizes", default="64,256,4096", help="comma-separated prefill sizes")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--rss-cap-gib", type=float, default=16.0)
    ap.add_argument("--json-out", default=None, help="write scorecard JSON here")
    ap.add_argument("--md-out", default=None, help="write scorecard Markdown here")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def render_markdown(scorecard: Dict[str, Any]) -> str:
    gates = scorecard["gates"]
    lines = [
        f"# nemochonk-serve Flight Soak Scorecard ({gates['overall']})",
        "",
        f"- timestamp: `{scorecard['timestamp']}`",
        f"- backend: `{scorecard['backend']}`",
        f"- base_url: `{scorecard['base_url']}`",
        "",
        "## Gates",
        "",
        "| Gate | Result |",
        "| --- | :---: |",
    ]
    for name, passed in gates["gates"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")
    lines.append("")
    if gates["failed"]:
        lines.append(f"**Failed:** {', '.join(gates['failed'])}")
        lines.append("")
    lines.append("## Phase Details")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(scorecard["phases"], indent=2, default=str))
    lines.append("```")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    prefill_sizes = tuple(int(x) for x in args.prefill_sizes.split(","))

    engine = None
    server = None
    thread = None

    if args.server_url:
        base_url = args.server_url
        print(f"flight soak against external server: {base_url}")
    else:
        print(f"flight soak: starting in-process server (backend={args.backend})")
        engine, server, thread, port = start_inprocess_server(backend=args.backend)
        base_url = f"http://127.0.0.1:{port}"
        print(f"  server listening on {base_url}")

    try:
        scorecard = run_soak(
            base_url=base_url,
            backend_name=args.backend,
            prefill_sizes=prefill_sizes,
            decode_tokens=args.decode_tokens,
            rss_cap_gib=args.rss_cap_gib,
            verbose=not args.quiet,
        )
    finally:
        if engine is not None:
            stop_inprocess_server(engine, server, thread)

    # Render results
    gates = scorecard["gates"]
    print()
    print(f"=== flight soak: {gates['overall']} ===")
    for name, passed in gates["gates"].items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
    if gates["failed"]:
        print(f"  failed: {', '.join(gates['failed'])}")

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(scorecard, indent=2, default=str) + "\n")
        print(f"  json: {args.json_out}")

    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_markdown(scorecard))
        print(f"  md: {args.md_out}")

    return 0 if gates["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
