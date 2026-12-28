"""clean openai-compatible http server core for nemochtonk-16g (stdlib-only).

endpoints:
  GET  /v1/models            openai model list
  POST /v1/chat/completions  sse streaming + non-streaming + tool calls
  POST /v1/completions       text completion (sse + non-streaming)
  GET  /health               liveness + rss vs the 16.00 GiB cap
  GET  /v1/stats             live telemetry: archive_version, prefill_backend,
                             prefill_tok_s, decode_tok_s, decode_ms_tok,
                             ssd_misses, cache_hit_pct, draft_al, gpu_submits,
                             peak_rss_gib, active_requests, ...

design notes:
  - engine and tokenizer are duck-typed (TokenizerLike / EngineLike). the real
    NemoChonkEngine is wired lazily by `python -m serve`; tests inject the
    cpu-only MockEngine from serve.mock_engine.
  - a single decode lock serializes generation (single-gpu decode). requests
    queue on it up to config.queue_slots waiters, then fail fast with 429.
  - client disconnect during sse closes the event generator, which closes the
    engine stream and releases the decode lock in a finally block, so the lock
    can never wedge.
  - multi-turn kv prefix reuse hook: ExactPrefixCache tracks prompt prefixes
    with exact token-id prefix matching plus invalidation; the engine performs
    the actual kv restore when called with use_prefix_cache=True (radix
    checkpoints on the real engine, lcp cache on the mock).
  - x_nemochonk carries per-request telemetry metadata in responses and in the
    final sse chunk when config.include_x_nemochonk is on.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import urlparse

from .telemetry import (
    HARD_RSS_CAP_GIB,
    WARN_RSS_GIB,
    RequestTelemetry,
    RssCapExceeded,
    RssGuard,
    TelemetryCollector,
    read_rss_snapshot,
)

try:  # canonical mistral/nemochonk output parser (stdlib-only module)
    from engine.tokenizer import parse_assistant_output as _engine_parse_assistant_output
except Exception:  # engine tree absent: fall back to the local parser below
    _engine_parse_assistant_output = None

MODEL_ID = "nemochonk-nano-95b-a7b"
SERVER_VERSION = "6.0.0"

CHAT_PATH = "/v1/chat/completions"
TEXT_PATH = "/v1/completions"
GET_PATHS = ("/health", "/v1/models", "/v1/stats")
POST_PATHS = (CHAT_PATH, TEXT_PATH)


# ---------------------------------------------------------------------------
# output parsing (mistral tekken v15 + json tool-call formats)
# ---------------------------------------------------------------------------


def _local_parse_assistant_output(text: str) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """stdlib fallback for engine.tokenizer.parse_assistant_output.

    supports [THINK]...[/THINK] reasoning, the json-array [TOOL_CALLS][{...}]
    format, and the native tekken format name[CALL_ID]id[ARGS]json.
    """
    reasoning: Optional[str] = None
    rem = text
    if "[THINK]" in rem:
        m = re.search(r"\[THINK\](.*?)\[/THINK\]", rem, flags=re.S)
        if m:
            reasoning = m.group(1)
            rem = rem[: m.start()] + rem[m.end():]
        else:
            idx = rem.find("[THINK]")
            reasoning = rem[idx + len("[THINK]"):]
            rem = rem[:idx]
    tool_calls: List[Dict[str, Any]] = []
    if "[TOOL_CALLS]" in rem:
        first_idx = rem.find("[TOOL_CALLS]")
        content = rem[:first_idx].strip()
        tail = rem[first_idx:]
        for seg in [s for s in tail.split("[TOOL_CALLS]") if s]:
            seg_s = seg.strip()
            if seg_s.startswith("[") or seg_s.startswith("{"):
                try:
                    parsed = json.loads(seg_s)
                    items = parsed if isinstance(parsed, list) else [parsed]
                    for it in items:
                        args = it.get("arguments", {})
                        args_s = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                        tool_calls.append({
                            "id": str(it.get("id") or f"call_{uuid.uuid4().hex[:9]}"),
                            "type": "function",
                            "function": {"name": str(it.get("name", "")), "arguments": args_s},
                        })
                    continue
                except json.JSONDecodeError:
                    pass
            name_part = seg_s
            call_id = f"call_{uuid.uuid4().hex[:9]}"
            args_str = "{}"
            if "[ARGS]" in name_part:
                name_part, args_str = name_part.split("[ARGS]", 1)
                args_str = args_str.strip()
            if "[CALL_ID]" in name_part:
                name_part, cid = name_part.split("[CALL_ID]", 1)
                if cid.strip():
                    call_id = cid.strip()
            name = name_part.strip()
            if name:
                tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                })
        return content, reasoning, tool_calls
    return rem, reasoning, tool_calls


def _default_output_parser() -> Callable[[str], Tuple[str, Optional[str], List[Dict[str, Any]]]]:
    return _engine_parse_assistant_output or _local_parse_assistant_output


def _resolve_special_token_id(
    tokenizer: Any, token_str: str, default_id: int
) -> Optional[int]:
    """Resolves a special marker token ID cleanly from a tokenizer or mock tokenizer."""
    mapping = getattr(tokenizer, "special_str_to_id", None)
    if isinstance(mapping, dict) and token_str in mapping:
        try:
            return int(mapping[token_str])
        except (TypeError, ValueError):
            pass
    decode_tok = getattr(tokenizer, "decode_token", None)
    if callable(decode_tok):
        try:
            raw = decode_tok(default_id, skip_special_tokens=False)
            stripped = decode_tok(default_id, skip_special_tokens=True)
            if raw == token_str and stripped == "":
                return int(default_id)
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# duck-typed protocols + small value types
# ---------------------------------------------------------------------------


class TokenizerLike(Protocol):
    eos_id: int
    bos_id: int

    def format_chat(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]: ...

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...

    def decode_token(self, token_id: int, skip_special_tokens: bool = False) -> str: ...


class EngineLike(Protocol):
    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        params: Any = None,
        use_prefix_cache: bool = True,
        use_suffix_spec: Optional[bool] = None,
    ) -> Iterator[Tuple[int, Any]]: ...

    def health_snapshot(self) -> dict: ...

    def close(self) -> None: ...


@dataclass
class SamplingParams:
    """server-side default sampling params (the real engine gets its own
    engine.model_engine.SamplingParams via the injected params_factory)."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.005
    max_tokens: int = 256
    stop_token_ids: Tuple[int, ...] = (2,)
    seed: Optional[int] = None
    abliterate: bool = False


class ApiError(Exception):
    """http-mappable api error with an openai-style error body."""

    def __init__(
        self,
        status: int,
        message: str,
        err_type: str = "invalid_request_error",
        retry_after_s: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.err_type = err_type
        self.retry_after_s = retry_after_s


def _coerce_int(value: Any, default: int, name: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ApiError(400, f"{name} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be an integer") from None


def _coerce_float(value: Any, default: float, name: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ApiError(400, f"{name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be a number") from None


def _normalize_stop(stop: Any) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [str(s) for s in stop if s]
    return []


def _stat(obj: Any, *names: str, default: Any = None) -> Any:
    """tolerant attribute/dict lookup across engine stats shapes."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
        else:
            value = getattr(obj, name, None)
            if value is not None:
                return value
    return default


def _first_float(*values: Any) -> float:
    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


def _first_int(*values: Any) -> int:
    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            return int(v)
        if isinstance(v, float):
            return int(v)
    return 0


def _map_prefill_backend(health: Dict[str, Any]) -> str:
    """map engine health fields to prefill_backend in {npu, gpu, mock, unknown}."""
    mode = str(health.get("npu_prefill_mode") or "").lower()
    backend = str(health.get("backend") or "").lower()
    if "xdna" in mode or "aie" in mode:
        return "npu"  # real npu prefill driver (xdna_aie2p_live)
    if backend == "loom_gpu":
        return "gpu"  # prefill steps run on the gpu (honestly counted)
    if backend == "cpu_mock" or "mock" in mode:
        return "mock"
    if "npu" in mode:
        return "npu"
    return "unknown"


# ---------------------------------------------------------------------------
# multi-turn kv prefix reuse hook
# ---------------------------------------------------------------------------


class ExactPrefixCache:
    """server-side multi-turn kv prefix reuse hook.

    tracks prompt token prefixes with exact token-id prefix matching so
    repeated system prompts / repo context are recognized before prefill;
    supports exact prefix match invalidation (drop every entry that starts
    with a given token prefix). the engine performs the actual kv restore
    when called with use_prefix_cache=True.
    """

    def __init__(self, max_entries: int = 256, min_match_tokens: int = 1) -> None:
        self._lock = threading.Lock()
        self._entries: List[Tuple[int, ...]] = []
        self._max_entries = max(1, int(max_entries))
        self._min_match = max(1, int(min_match_tokens))
        self._hits = 0
        self._misses = 0

    def longest_match(self, prompt_ids: Sequence[int]) -> int:
        """longest exact common prefix (tokens) against tracked prompts; pure lookup."""
        pt = tuple(int(t) for t in prompt_ids)
        if not pt:
            return 0
        with self._lock:
            best = 0
            for entry in self._entries:
                limit = min(len(entry), len(pt))
                lcp = 0
                while lcp < limit and entry[lcp] == pt[lcp]:
                    lcp += 1
                if lcp > best:
                    best = lcp
            return best if best >= self._min_match else 0

    def record(self, prompt_ids: Sequence[int], cached_tokens: int = 0) -> None:
        """track a prompt after generation; accounts a cache hit/miss for stats."""
        pt = tuple(int(t) for t in prompt_ids)
        with self._lock:
            if cached_tokens > 0:
                self._hits += 1
            else:
                self._misses += 1
            if not pt:
                return
            if pt in self._entries:
                self._entries.remove(pt)
            self._entries.append(pt)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries:]

    def invalidate(self, prefix_ids: Sequence[int]) -> int:
        """exact prefix match invalidation: drop entries starting with prefix_ids."""
        prefix = tuple(int(t) for t in prefix_ids)
        if not prefix:
            return 0
        with self._lock:
            before = len(self._entries)
            self._entries = [e for e in self._entries if e[: len(prefix)] != prefix]
            return before - len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries = []

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_pct": round(100.0 * self._hits / total, 2) if total else 0.0,
            }


# ---------------------------------------------------------------------------
# server config + decode-lock slot
# ---------------------------------------------------------------------------


@dataclass
class ServerConfig:
    model_id: str = MODEL_ID
    max_rss_gib: float = HARD_RSS_CAP_GIB
    warn_rss_gib: float = WARN_RSS_GIB
    queue_slots: int = 4          # max concurrent waiters on the decode lock
    queue_timeout_s: float = 60.0  # max queue time before 429
    default_max_tokens: int = 256
    max_tokens_cap: int = 4096
    max_body_bytes: int = 1 << 20
    include_x_nemochonk: bool = True
    default_abliterate: bool = True
    drain_timeout_s: float = 5.0
    verbose: bool = False


class _GenSlot:
    """handle for the single decode lock; release() is idempotent."""

    def __init__(self, server: "NemoChonkServer") -> None:
        self._server = server
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._server._release_gen_lock()

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released


# ---------------------------------------------------------------------------
# core server state
# ---------------------------------------------------------------------------


class NemoChonkServer:
    """engine-agnostic openai-compatible serving state + request logic."""

    def __init__(
        self,
        engine: EngineLike,
        tokenizer: TokenizerLike,
        config: Optional[ServerConfig] = None,
        params_factory: Optional[Callable[..., Any]] = None,
        prefix_hook: Optional[ExactPrefixCache] = None,
        output_parser: Optional[Callable[[str], Tuple[str, Optional[str], List[Dict[str, Any]]]]] = None,
        rss_guard: Optional[RssGuard] = None,
        telemetry: Optional[TelemetryCollector] = None,
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.config = config or ServerConfig()
        self.params_factory = params_factory or (lambda **kw: SamplingParams(**kw))
        self.prefix_hook = prefix_hook or ExactPrefixCache()
        self._custom_output_parser = output_parser is not None
        self.output_parser = output_parser or _default_output_parser()
        self.rss_guard = rss_guard or RssGuard(
            cap_gib=self.config.max_rss_gib, warn_gib=self.config.warn_rss_gib
        )
        self.telemetry = telemetry or TelemetryCollector()

        self.created_ts = int(time.time())
        self._start_ts = time.time()
        self._gen_lock = threading.Lock()
        self._counters_lock = threading.Lock()
        self._waiters = 0
        self._generating = 0
        self.active_requests = 0
        self.total_requests = 0
        self.draining = False
        self.closed = False
        try:
            self.rss_guard.sample()  # seed peaks so /health is live from the start
        except Exception:
            pass
        self._info = self._derive_engine_info()

    # -- lifecycle ------------------------------------------------------

    def begin_drain(self) -> None:
        """stop accepting new work: new completion requests get 503."""
        self.draining = True

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.draining = True
        try:
            self.engine.close()
        except Exception:
            pass
        try:
            self.rss_guard.stop_background()
        except Exception:
            pass

    # -- engine info ----------------------------------------------------

    def _derive_engine_info(self) -> dict:
        info = {"archive_version": "unknown", "prefill_backend": "unknown", "max_model_len": 1048576}
        av = getattr(self.engine, "archive_version", None)
        if isinstance(av, str) and av:
            info["archive_version"] = av
        pb = getattr(self.engine, "prefill_backend", None)
        if isinstance(pb, str) and pb:
            info["prefill_backend"] = pb
        mml = getattr(self.engine, "max_model_len", None)
        if isinstance(mml, int) and not isinstance(mml, bool) and mml > 0:
            info["max_model_len"] = mml
        else:
            cfg = getattr(self.engine, "cfg", None)
            v = getattr(cfg, "max_position_embeddings", None) if cfg is not None else None
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                info["max_model_len"] = v
        try:
            health = self.engine.health_snapshot() or {}
        except Exception:
            health = {}
        if not isinstance(health, dict):
            health = {}
        if info["archive_version"] == "unknown":
            nv = health.get("nc16_version")
            if isinstance(nv, int) and not isinstance(nv, bool) and nv > 0:
                info["archive_version"] = f"v{nv}"
            else:
                av2 = health.get("archive_version")
                if isinstance(av2, str) and av2:
                    info["archive_version"] = av2
        if info["prefill_backend"] == "unknown":
            info["prefill_backend"] = _map_prefill_backend(health)
        return info

    def refresh_engine_info(self) -> dict:
        self._info = self._derive_engine_info()
        return self._info

    # -- counters / decode-lock queue ------------------------------------

    def _release_gen_lock(self) -> None:
        with self._counters_lock:
            self._generating = max(0, self._generating - 1)
        self._gen_lock.release()

    def try_acquire_slot(self, timeout_s: Optional[float] = None) -> _GenSlot:
        """acquire the single decode lock, queueing up to config.queue_slots waiters.

        raises ApiError(503) when draining, ApiError(429) when the queue is
        full or the queue timeout expires.
        """
        if self.draining or self.closed:
            raise ApiError(503, "server is shutting down", "server_error", retry_after_s=5.0)
        with self._counters_lock:
            if self._waiters >= max(0, int(self.config.queue_slots)):
                raise ApiError(429, "request queue full, retry later", "rate_limit_error", retry_after_s=1.0)
            self._waiters += 1
        try:
            acquired = self._gen_lock.acquire(
                timeout=float(timeout_s if timeout_s is not None else self.config.queue_timeout_s)
            )
        finally:
            with self._counters_lock:
                self._waiters -= 1
        if not acquired:
            raise ApiError(429, "decode queue timeout, retry later", "rate_limit_error", retry_after_s=1.0)
        with self._counters_lock:
            self._generating += 1
        return _GenSlot(self)

    def check_ready(self) -> None:
        if self.draining or self.closed:
            raise ApiError(503, "server is shutting down", "server_error", retry_after_s=5.0)
        closed = getattr(self.engine, "closed", None)
        if closed is None:
            closed = getattr(self.engine, "_closed", None)
        if closed:
            raise ApiError(503, "engine is not available", "server_error", retry_after_s=30.0)

    @contextlib.contextmanager
    def request_scope(self) -> Iterator[None]:
        with self._counters_lock:
            self.active_requests += 1
            self.total_requests += 1
        try:
            yield
        finally:
            with self._counters_lock:
                self.active_requests -= 1

    # -- request preparation ---------------------------------------------

    def prepare(self, kind: str, req: Dict[str, Any]) -> dict:
        """validate + tokenize a completion request; raises ApiError(400/503)."""
        if kind == "chat":
            messages = req.get("messages")
            if not isinstance(messages, list) or len(messages) == 0:
                raise ApiError(400, "messages must be a non-empty array")
            for m in messages:
                if not isinstance(m, dict) or not isinstance(m.get("role"), str):
                    raise ApiError(400, "each message must be an object with a string role")
            tools = req.get("tools")
            if tools is not None and not isinstance(tools, list):
                raise ApiError(400, "tools must be an array")
            reasoning_effort = req.get("reasoning_effort")
            if reasoning_effort is not None and not isinstance(reasoning_effort, str):
                raise ApiError(400, "reasoning_effort must be a string")
            prompt_ids = list(self.tokenizer.format_chat(
                messages=messages,
                tools=tools,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            ))
        elif kind == "text":
            prompt = req.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise ApiError(400, "prompt must be a non-empty string")
            encode = getattr(self.tokenizer, "encode", None)
            if not callable(encode):
                encode = getattr(self.tokenizer, "encode_text", None)
            if not callable(encode):
                raise ApiError(500, "tokenizer exposes no encode method", "internal_error")
            prompt_ids = list(encode(prompt))
        else:
            raise ApiError(500, f"unknown completion kind {kind!r}", "internal_error")

        if not prompt_ids:
            raise ApiError(400, "prompt produced zero tokens")

        max_tokens = _coerce_int(
            req.get("max_completion_tokens", req.get("max_tokens")),
            self.config.default_max_tokens,
            "max_tokens",
        )
        max_tokens = max(1, min(max_tokens, int(self.config.max_tokens_cap)))
        temperature = _coerce_float(req.get("temperature"), 0.0, "temperature")
        top_p = _coerce_float(req.get("top_p"), 1.0, "top_p")
        top_k = _coerce_int(req.get("top_k"), 0, "top_k")
        min_p = _coerce_float(req.get("min_p"), 0.005, "min_p")
        seed_raw = req.get("seed")
        seed = None if seed_raw is None else _coerce_int(seed_raw, 0, "seed")
        stop_strings = _normalize_stop(req.get("stop"))
        stream = bool(req.get("stream", False))
        use_prefix_cache = bool(req.get("use_prefix_cache", True))
        suffix_spec_raw = req.get("suffix_spec")
        use_suffix_spec = None if suffix_spec_raw is None else bool(suffix_spec_raw)
        ablit_raw = req.get("abliterate")
        abliterate = self.config.default_abliterate if ablit_raw is None else bool(ablit_raw)

        params = self.params_factory(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            max_tokens=max_tokens,
            stop_token_ids=(int(self.tokenizer.eos_id),),
            seed=seed,
            abliterate=abliterate,
        )
        prefix_matched = self.prefix_hook.longest_match(prompt_ids) if use_prefix_cache else 0
        try:
            self.rss_guard.check(tag="prepare")
        except RssCapExceeded as exc:
            raise ApiError(503, str(exc), "rss_cap_exceeded", retry_after_s=30.0) from exc

        return {
            "kind": kind,
            "request_id": (f"chatcmpl-{uuid.uuid4().hex[:16]}" if kind == "chat"
                           else f"cmpl-{uuid.uuid4().hex[:16]}"),
            "created": int(time.time()),
            "model": self.config.model_id,
            "prompt_ids": prompt_ids,
            "params": params,
            "max_tokens": max_tokens,
            "stop_strings": stop_strings,
            "stream": stream,
            "use_prefix_cache": use_prefix_cache,
            "use_suffix_spec": use_suffix_spec,
            "prefix_matched": prefix_matched,
        }

    # -- generation events ------------------------------------------------

    def _decode_piece(self, tid: int, skip_special: bool) -> str:
        try:
            return self.tokenizer.decode_token(tid, skip_special_tokens=skip_special) or ""
        except Exception:
            return ""

    def _events(self, prep: dict, slot: _GenSlot) -> Iterator[Dict[str, Any]]:
        """generate completion events; releases the decode slot on every exit path.

        event types: role, content, reasoning, tool_calls, final. raises ApiError for
        engine/rss failures. generator close (client disconnect) unwinds
        through the finally block: the engine stream is closed and the decode
        lock is released, so the single-gpu decode lock can never wedge.
        """
        kind = prep["kind"]
        eos_id = int(self.tokenizer.eos_id)
        think_id = _resolve_special_token_id(self.tokenizer, "[THINK]", 34)
        think_end_id = _resolve_special_token_id(self.tokenizer, "[/THINK]", 35)
        tool_calls_id = _resolve_special_token_id(self.tokenizer, "[TOOL_CALLS]", 9)
        inst_id = _resolve_special_token_id(self.tokenizer, "[INST]", 3)
        inst_end_id = _resolve_special_token_id(self.tokenizer, "[/INST]", 4)

        # Detect pre-opened [THINK] in prompt (e.g., chat templates that emit
        # a trailing [THINK] token so generation begins inside reasoning).
        prompt_in_think = False
        if kind == "chat" and think_id is not None:
            reset_ids = {eos_id}
            if inst_id is not None:
                reset_ids.add(inst_id)
            if inst_end_id is not None:
                reset_ids.add(inst_end_id)
            for ptid in prep["prompt_ids"]:
                ptid_i = int(ptid)
                if ptid_i == think_id:
                    prompt_in_think = True
                elif think_end_id is not None and ptid_i == think_end_id:
                    prompt_in_think = False
                elif ptid_i in reset_ids:
                    prompt_in_think = False

        in_think = prompt_in_think
        saw_think = prompt_in_think
        in_tool_calls = False
        params = prep["params"]
        stop_ids = set(_stat(params, "stop_token_ids", default=()) or ())
        stop_ids.add(eos_id)
        max_tokens = int(prep["max_tokens"])
        gen_tokens: List[int] = []
        accum_raw = ""
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_raw_parts: List[str] = []
        finish = "length"
        last_stats: Any = None
        engine_stream: Any = None
        t0 = time.perf_counter()
        try:
            if kind == "chat":
                yield {"type": "role"}
            engine_stream = self.engine.generate_stream(
                prep["prompt_ids"],
                params=params,
                use_prefix_cache=prep["use_prefix_cache"],
                use_suffix_spec=prep["use_suffix_spec"],
            )
            for tid, stats in engine_stream:
                last_stats = stats
                tid = int(tid)
                if tid in stop_ids:
                    finish = "stop"
                    break
                gen_tokens.append(tid)
                raw_piece = self._decode_piece(tid, skip_special=False)
                accum_raw += raw_piece
                delta = self._decode_piece(tid, skip_special=True)
                # Track reasoning and tool-call regions by special token IDs rather
                # than string matching so literal "[THINK]" or "[TOOL_CALLS]" quoted
                # in ordinary prose/code can never hijack streaming or non-streaming
                # channels, and [TOOL_CALLS] inside a think block never suppresses
                # subsequent visible content.
                if kind == "chat":
                    if think_id is not None and tid == think_id:
                        in_think = True
                        saw_think = True
                    elif think_end_id is not None and tid == think_end_id:
                        in_think = False
                    elif in_think:
                        if delta:
                            reasoning_parts.append(delta)
                            yield {"type": "reasoning", "text": delta}
                    else:
                        if (tool_calls_id is not None and tid == tool_calls_id) or (
                            tool_calls_id is None and "[TOOL_CALLS]" in raw_piece
                        ):
                            in_tool_calls = True
                            tool_raw_parts.append(raw_piece)
                        elif in_tool_calls:
                            tool_raw_parts.append(raw_piece)
                        elif delta:
                            content_parts.append(delta)
                            yield {"type": "content", "text": delta}
                else:
                    if delta:
                        content_parts.append(delta)
                        yield {"type": "content", "text": delta}
                if any(s in accum_raw for s in prep["stop_strings"]):
                    finish = "stop"
                    break
                if len(gen_tokens) >= max_tokens:
                    finish = "length"
                    break
        except RssCapExceeded as exc:
            raise ApiError(503, str(exc), "rss_cap_exceeded", retry_after_s=30.0) from exc
        except MemoryError as exc:
            raise ApiError(503, f"rss cap exceeded: {exc}", "rss_cap_exceeded", retry_after_s=30.0) from exc
        except ApiError:
            raise
        except Exception as exc:
            raise ApiError(500, f"engine error: {exc}", "internal_error") from exc
        finally:
            if engine_stream is not None:
                close = getattr(engine_stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            slot.release()

        # normal completion path (not reached on generator close or error)
        if finish == "length" and len(gen_tokens) < max_tokens:
            finish = "stop"  # engine ended on its own before max_tokens
        total_ms = (time.perf_counter() - t0) * 1000.0
        if self._custom_output_parser or (kind == "chat" and think_id is None):
            parse_input = ("[THINK]" + accum_raw) if prompt_in_think else accum_raw
            content, reasoning, tool_calls = self.output_parser(parse_input)
        elif kind == "chat":
            reasoning = "".join(reasoning_parts) if saw_think else None
            content = "".join(content_parts)
            tool_calls = []
            if tool_raw_parts:
                _, _, tool_calls = self.output_parser("".join(tool_raw_parts))
                if tool_calls:
                    content = content.strip()
        else:
            content = "".join(content_parts)
            reasoning = None
            tool_calls = []
        if tool_calls:
            finish = "tool_calls"
        for s in prep["stop_strings"]:
            pos = content.find(s)
            if pos != -1:
                content = content[:pos]
                if finish == "length":
                    finish = "stop"
        cached = int(_stat(last_stats, "cached_tokens", default=0) or 0)
        completion_tokens = len(gen_tokens)
        prompt_tokens = len(prep["prompt_ids"])
        self.prefix_hook.record(prep["prompt_ids"], cached)

        decode_tok_s = _first_float(_stat(last_stats, "decode_tok_s", default=0.0))
        if decode_tok_s <= 0.0:
            decode_ms = _first_float(_stat(last_stats, "decode_ms", default=0.0))
            if decode_ms <= 0.0:
                decode_ms = _first_float(_stat(last_stats, "decode_sec", default=0.0)) * 1000.0
            decode_tok_s = (completion_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
        decode_ms_tok = (1000.0 / decode_tok_s) if decode_tok_s > 0 else 0.0
        prefill_tok_s = _first_float(_stat(last_stats, "prefill_tok_s", default=0.0))
        prefill_ms = _first_float(_stat(last_stats, "prefill_ms", default=0.0))
        if prefill_ms <= 0.0:
            prefill_ms = _first_float(_stat(last_stats, "prefill_sec", default=0.0)) * 1000.0
        if prefill_tok_s <= 0.0 and prefill_ms > 0:
            prefill_tok_s = prompt_tokens / (prefill_ms / 1000.0)
        ttft_ms = _first_float(_stat(last_stats, "ttft_ms", "prefill_ms", default=0.0))
        spec_active = bool(_stat(last_stats, "suffix_spec_active", default=False))
        draft_steps = _first_int(_stat(last_stats, "suffix_spec_steps", "draft_steps", default=0))
        draft_drafted = _first_int(_stat(last_stats, "suffix_spec_drafted", "draft_drafted", default=0))
        draft_accepted = _first_int(_stat(last_stats, "suffix_spec_accepted_draft", "draft_accepted", default=0))
        draft_al = round(draft_accepted / draft_steps, 4) if (spec_active and draft_steps > 0) else None
        ssd_misses = _first_int(_stat(last_stats, "ssd_misses", "rls_misses", default=0))
        gpu_submits = _first_int(_stat(last_stats, "prefill_gpu_dispatches", "gpu_submits", default=0))
        peak_rss_gib = _first_float(_stat(last_stats, "peak_rss_gib", default=0.0))
        if peak_rss_gib <= 0.0:
            peak_rss_gib = self.rss_guard.summary()["peak_hwm_gib"]

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        x_nemochonk = None
        if self.config.include_x_nemochonk:
            x_nemochonk = {
                "request_id": prep["request_id"],
                "archive_version": self._info["archive_version"],
                "prefill_backend": self._info["prefill_backend"],
                "prefill_tok_s": round(prefill_tok_s, 1),
                "decode_tok_s": round(decode_tok_s, 3),
                "decode_ms_tok": round(decode_ms_tok, 3),
                "ttft_ms": round(ttft_ms, 3),
                "total_ms": round(total_ms, 3),
                "cached_tokens": cached,
                "prefix_matched_tokens": int(prep["prefix_matched"]),
                "ssd_misses": ssd_misses,
                "draft_al": draft_al,
                "gpu_submits": gpu_submits,
                "suffix_spec_active": spec_active,
                "peak_rss_gib": round(peak_rss_gib, 4),
                "finish_reason": finish,
            }

        self.telemetry.record(RequestTelemetry(
            request_id=prep["request_id"],
            timestamp=time.time(),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached,
            generated_tokens=completion_tokens,
            ttft_ms=ttft_ms,
            prefill_ms=prefill_ms,
            prefill_tok_s=prefill_tok_s,
            decode_ms=_first_float(_stat(last_stats, "decode_ms", default=0.0)),
            decode_tok_s=decode_tok_s,
            decode_ms_tok=decode_ms_tok,
            ssd_misses=ssd_misses,
            gpu_submits=gpu_submits,
            draft_steps=draft_steps,
            draft_drafted=draft_drafted,
            draft_accepted=draft_accepted,
            suffix_spec_active=spec_active,
            prefix_cache_hit=cached > 0,
            npu_prefill_used=bool(_stat(last_stats, "npu_prefill_used", default=False)),
            total_ms=total_ms,
            peak_rss_gib=peak_rss_gib,
            finish_reason=finish,
            tool_calls_count=len(tool_calls),
        ))
        try:
            self.rss_guard.sample()
        except Exception:
            pass

        if tool_calls:
            yield {"type": "tool_calls", "tool_calls": tool_calls}
        yield {
            "type": "final",
            "finish_reason": finish,
            "usage": usage,
            "x_nemochonk": x_nemochonk,
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "request_id": prep["request_id"],
            "created": prep["created"],
            "model": prep["model"],
        }

    # -- response assembly -------------------------------------------------

    def run_nonstream(self, prep: dict, slot: _GenSlot) -> Dict[str, Any]:
        events = self._events(prep, slot)
        try:
            final: Optional[Dict[str, Any]] = None
            for ev in events:
                if ev.get("type") == "final":
                    final = ev
            if final is None:
                raise ApiError(500, "generation produced no final event", "internal_error")
            return self._build_response(prep, final)
        finally:
            close = getattr(events, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def sse_lines(self, prep: dict, slot: _GenSlot) -> Iterator[str]:
        events = self._events(prep, slot)
        try:
            for ev in events:
                for line in self._event_to_sse(prep, ev):
                    yield line
            yield "data: [DONE]\n\n"
        finally:
            # client disconnect: closing propagates into _events, which closes
            # the engine stream and releases the decode lock in its finally.
            close = getattr(events, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _event_to_sse(self, prep: dict, ev: Dict[str, Any]) -> Iterator[str]:
        kind = prep["kind"]
        base = {"id": prep["request_id"], "created": prep["created"], "model": prep["model"]}
        etype = ev.get("type")
        chunk: Optional[Dict[str, Any]] = None
        if etype == "role":
            chunk = {**base, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
        elif etype == "content":
            if kind == "chat":
                chunk = {**base, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}]}
            else:
                chunk = {**base, "object": "text_completion", "choices": [
                    {"index": 0, "text": ev["text"], "finish_reason": None}]}
        elif etype == "reasoning":
            if kind == "chat":
                chunk = {**base, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}]}
            else:
                chunk = {**base, "object": "text_completion", "choices": [
                    {"index": 0, "text": ev["text"], "finish_reason": None}]}
        elif etype == "tool_calls":
            tcs = [dict(tc, index=i) for i, tc in enumerate(ev["tool_calls"])]
            chunk = {**base, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": {"tool_calls": tcs}, "finish_reason": None}]}
        elif etype == "final":
            if kind == "chat":
                chunk = {**base, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": ev["finish_reason"]}],
                    "usage": ev["usage"]}
            else:
                chunk = {**base, "object": "text_completion", "choices": [
                    {"index": 0, "text": "", "finish_reason": ev["finish_reason"]}],
                    "usage": ev["usage"]}
            if ev.get("x_nemochonk") is not None:
                chunk["x_nemochonk"] = ev["x_nemochonk"]
        if chunk is None:
            return
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    def _build_response(self, prep: dict, final: Dict[str, Any]) -> Dict[str, Any]:
        kind = prep["kind"]
        base = {"id": prep["request_id"], "created": prep["created"], "model": prep["model"]}
        if kind == "chat":
            msg: Dict[str, Any] = {"role": "assistant"}
            content = final.get("content") or ""
            tool_calls = final.get("tool_calls") or []
            msg["content"] = content if (content or not tool_calls) else None
            if final.get("reasoning") is not None:
                msg["reasoning_content"] = final["reasoning"]
            if tool_calls:
                msg["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(tool_calls)]
            resp = {
                **base,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": final["finish_reason"]}],
                "usage": final["usage"],
            }
        else:
            resp = {
                **base,
                "object": "text_completion",
                "choices": [{"index": 0, "text": final.get("content") or "",
                             "finish_reason": final["finish_reason"]}],
                "usage": final["usage"],
            }
        if final.get("x_nemochonk") is not None:
            resp["x_nemochonk"] = final["x_nemochonk"]
        return resp

    # -- prefix invalidation hook ------------------------------------------

    def invalidate_prefix(self, prefix_ids: Sequence[int]) -> Dict[str, int]:
        """exact prefix match invalidation across the server hook and the engine."""
        removed_hook = self.prefix_hook.invalidate(prefix_ids)
        removed_engine = 0
        fn = getattr(self.engine, "invalidate_prefix", None)
        if callable(fn):
            try:
                removed_engine = int(fn(list(prefix_ids)) or 0)
            except Exception:
                removed_engine = 0
        return {"hook_entries_removed": int(removed_hook), "engine_entries_removed": int(removed_engine)}

    # -- payloads -----------------------------------------------------------

    def models_payload(self) -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{
                "id": self.config.model_id,
                "object": "model",
                "created": self.created_ts,
                "owned_by": "nemochonk-16g",
                "max_model_len": int(self._info.get("max_model_len", 1048576)),
            }],
        }

    def health_payload(self) -> Tuple[Dict[str, Any], int]:
        try:
            self.rss_guard.sample()
        except Exception:
            pass
        rss = self.rss_guard.summary()
        snap = read_rss_snapshot()
        try:
            engine_health = self.engine.health_snapshot() or {}
        except Exception:
            engine_health = {}
        if not isinstance(engine_health, dict):
            engine_health = {}
        status = "ok"
        http_status = 200
        if self.draining or self.closed:
            status = "shutting_down"
            http_status = 503
        elif not rss["within_cap"]:
            status = "degraded"
            http_status = 503
        payload = dict(engine_health)  # live engine telemetry (backend, rls, memory, ...)
        payload.update({
            "status": status,
            "version": SERVER_VERSION,
            "model_id": self.config.model_id,
            "archive_version": self._info["archive_version"],
            "prefill_backend": self._info["prefill_backend"],
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "generating": self._generating,
            "queue_waiters": self._waiters,
            "uptime_s": round(time.time() - self._start_ts, 1),
            "vm_rss_gib": round(snap.vm_rss_gib, 4),
            "vm_hwm_gib": round(snap.vm_hwm_gib, 4),
            "vm_swap_kib": snap.vm_swap_kib,
            "peak_rss_gib": rss["peak_hwm_gib"],
            "rss_cap_gib": self.config.max_rss_gib,
            "rss_warn_gib": self.config.warn_rss_gib,
            "rss_within_cap": rss["within_cap"],
            "swap_zero": rss["swap_zero"],
        })
        return payload, http_status

    def stats_payload(self) -> Dict[str, Any]:
        """live /v1/stats telemetry.

        draft_al is the speculative acceptance length (accepted draft tokens
        per verification step); it is null until a speculative request has
        run or the engine reports speculative decoding active.
        """
        self.refresh_engine_info()
        try:
            self.rss_guard.sample()
        except Exception:
            pass
        rss = self.rss_guard.summary()
        tel = self.telemetry.summary()
        hook = self.prefix_hook.stats()
        try:
            engine_health = self.engine.health_snapshot() or {}
        except Exception:
            engine_health = {}
        if not isinstance(engine_health, dict):
            engine_health = {}

        decode_tok_s = _first_float(engine_health.get("decode_tok_s"), tel["decode_tok_s_mean"])
        prefill_tok_s = _first_float(tel["prefill_tok_s_mean"], engine_health.get("prefill_tok_s"))
        decode_ms_tok = (1000.0 / decode_tok_s) if decode_tok_s > 0 else _first_float(tel["decode_ms_tok_mean"])
        ssd_misses = _first_int(engine_health.get("ssd_misses"), tel["ssd_misses_total"])
        gpu_submits = _first_int(engine_health.get("gpu_submits"), tel["gpu_submits_total"])
        if (hook["hits"] + hook["misses"]) > 0:
            cache_hit_pct = float(hook["hit_pct"])
        else:
            cache_hit_pct = _first_float(engine_health.get("rls_hit_rate")) * 100.0
        draft_al = tel["draft_al"]
        if draft_al is None:
            suf = engine_health.get("suffix_spec") or engine_health.get("draft_minmax") or {}
            if isinstance(suf, dict):
                steps = _first_int(suf.get("steps"), suf.get("suffix_spec_steps"))
                accepted = _first_int(suf.get("accepted_draft"), suf.get("accepted"))
                if steps > 0:
                    draft_al = round(accepted / steps, 4)
        spec_active = bool(engine_health.get("suffix_spec_enabled")) or tel["spec_requests"] > 0

        return {
            "object": "nemochonk.stats",
            "version": SERVER_VERSION,
            "model_id": self.config.model_id,
            "timestamp": time.time(),
            "uptime_s": round(time.time() - self._start_ts, 1),
            "archive_version": self._info["archive_version"],
            "prefill_backend": self._info["prefill_backend"],
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_tok_s": round(decode_tok_s, 3),
            "decode_ms_tok": round(decode_ms_tok, 3),
            "ssd_misses": int(ssd_misses),
            "cache_hit_pct": round(float(cache_hit_pct), 2),
            "draft_al": draft_al,
            "speculative_active": spec_active,
            "gpu_submits": int(gpu_submits),
            "peak_rss_gib": rss["peak_hwm_gib"],
            "active_requests": self.active_requests,
            "generating": self._generating,
            "queue_waiters": self._waiters,
            "total_requests": self.total_requests,
            "total_errors": tel["total_errors"],
            "total_aborted": tel["total_aborted"],
            "rss": {
                "cap_gib": self.config.max_rss_gib,
                "warn_gib": self.config.warn_rss_gib,
                "current_rss_gib": rss["current_rss_gib"],
                "peak_rss_gib": rss["peak_hwm_gib"],
                "within_cap": rss["within_cap"],
                "swap_zero": rss["swap_zero"],
                "violations": rss["violations"],
                "warnings": rss["warnings"],
            },
            "prefix_cache": hook,
            "requests": tel,
            "engine": {
                "backend": engine_health.get("backend"),
                "draft_mode": engine_health.get("draft_mode"),
                "suffix_spec_enabled": engine_health.get("suffix_spec_enabled"),
                "npu_prefill_mode": engine_health.get("npu_prefill_mode"),
                "nc16_version": engine_health.get("nc16_version"),
                "rls_hit_rate": engine_health.get("rls_hit_rate"),
                "total_tokens_decoded": engine_health.get("total_tokens_decoded"),
                "k_decode": engine_health.get("k_decode"),
            },
        }


# ---------------------------------------------------------------------------
# http layer
# ---------------------------------------------------------------------------


class Nc16RequestHandler(BaseHTTPRequestHandler):
    """http request handler for all nemochtonk-serve endpoints."""

    protocol_version = "HTTP/1.1"
    state: NemoChonkServer  # bound by create_server

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    # -- helpers ----------------------------------------------------------

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(
        self,
        status: int,
        message: str,
        err_type: str = "invalid_request_error",
        retry_after_s: Optional[float] = None,
        allow: Optional[str] = None,
    ) -> None:
        body = json.dumps(
            {"error": {"message": message, "type": err_type, "code": str(status)}},
            ensure_ascii=False,
        ).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if retry_after_s is not None:
                self.send_header("Retry-After", str(max(1, int(retry_after_s))))
            if allow:
                self.send_header("Allow", allow)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json_body(self) -> Dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            raise ApiError(400, "invalid Content-Length") from None
        if length <= 0:
            raise ApiError(400, "empty request body")
        if length > int(self.state.config.max_body_bytes):
            raise ApiError(413, "request body too large")
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ApiError(400, f"invalid JSON: {exc}") from None
        if not isinstance(req, dict):
            raise ApiError(400, "request body must be a JSON object")
        return req

    def _serve_sse(self, lines: Iterator[str]) -> None:
        state = self.state
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True
            for line in lines:
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            # client disconnected: closing the generator releases the decode lock
            state.telemetry.record_abort()
        except ApiError as exc:
            state.telemetry.record_error()
            if state.config.verbose:
                print(f"[sse] stream error: {exc.message}", file=sys.stderr)
        finally:
            close = getattr(lines, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        state = self.state
        if path == "/health":
            payload, status = state.health_payload()
            self._send_json(payload, status)
        elif path == "/v1/models":
            self._send_json(state.models_payload())
        elif path == "/v1/stats":
            self._send_json(state.stats_payload())
        elif path in POST_PATHS:
            self._send_error_json(405, "method not allowed: use POST", allow="POST")
        else:
            self._send_error_json(404, f"not found: {path}")

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        state = self.state
        if path not in POST_PATHS:
            if path in GET_PATHS:
                self._send_error_json(405, "method not allowed: use GET", allow="GET")
            else:
                self._send_error_json(404, f"not found: {path}")
            return
        kind = "chat" if path == CHAT_PATH else "text"
        with state.request_scope():
            slot: Optional[_GenSlot] = None
            try:
                req = self._read_json_body()
                prep = state.prepare(kind, req)
                state.check_ready()
                slot = state.try_acquire_slot()
                if prep["stream"]:
                    self._serve_sse(state.sse_lines(prep, slot))
                else:
                    self._send_json(state.run_nonstream(prep, slot))
            except ApiError as exc:
                state.telemetry.record_error()
                self._send_error_json(exc.status, exc.message, exc.err_type, exc.retry_after_s)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                state.telemetry.record_error()
                self._send_error_json(500, f"internal error: {exc}", "internal_error")
            finally:
                if slot is not None:
                    slot.release()

    def _method_not_allowed(self) -> None:
        self._send_error_json(405, "method not allowed", allow="GET, POST")

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed


class Nc16HttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def create_server(
    state: NemoChonkServer,
    host: str = "127.0.0.1",
    port: int = 8000,
    verbose: bool = False,
) -> Nc16HttpServer:
    """bind the http server for a NemoChonkServer state (port 0 = ephemeral)."""
    handler_cls = type("BoundNc16Handler", (Nc16RequestHandler,), {"state": state})
    httpd = Nc16HttpServer((host, port), handler_cls)
    httpd.state = state  # type: ignore[attr-defined]
    httpd.verbose = verbose  # type: ignore[attr-defined]
    return httpd


__all__ = [
    "MODEL_ID",
    "SERVER_VERSION",
    "ApiError",
    "EngineLike",
    "ExactPrefixCache",
    "Nc16HttpServer",
    "Nc16RequestHandler",
    "NemoChonkServer",
    "SamplingParams",
    "ServerConfig",
    "TokenizerLike",
    "create_server",
]
