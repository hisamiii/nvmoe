"""cpu-only deterministic mock engine + tokenizer for nemochtonk-serve.

implements the duck-typed tokenizer/engine protocols from serve.server so the
full http surface can be integration-tested with zero gpu/npu touch and zero
third-party dependencies. also used by `python -m serve --mock` for offline
smoke runs.

the mock is deterministic: same prompt + seed -> same tokens, always. timing
is simulated arithmetically (no real sleeps) unless MockEngineConfig
.token_delay_s > 0, which adds a real per-token sleep for abort/queue tests.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .telemetry import read_rss_snapshot

VOCAB_SIZE = 262144
BOS_ID = 1
EOS_ID = 2
PAD_ID = 11

_SPECIAL_TOKENS = {
    "<s>": BOS_ID,
    "</s>": EOS_ID,
    "[INST]": 3,
    "[/INST]": 4,
    "[AVAILABLE_TOOLS]": 5,
    "[/AVAILABLE_TOOLS]": 6,
    "[TOOL_CALLS]": 9,
    "[/TOOL_CALLS]": 10,
    "<pad>": PAD_ID,
    "[SYSTEM_PROMPT]": 17,
    "[/SYSTEM_PROMPT]": 18,
    "[CALL_ID]": 19,
    "[ARGS]": 20,
    "[TOOL_RESULTS]": 21,
    "[/TOOL_RESULTS]": 22,
    "[MODEL_SETTINGS]": 23,
    "[/MODEL_SETTINGS]": 24,
    "[THINK]": 34,
    "[/THINK]": 35,
}
_ID_TO_SPECIAL = {v: k for k, v in _SPECIAL_TOKENS.items()}


class EngineUnavailable(RuntimeError):
    """raised when generation is attempted on a closed mock engine."""


def _stable_hash(data: bytes) -> int:
    """deterministic 64-bit fnv-1a style hash (platform independent)."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class MockTokenizer:
    """deterministic byte-chunk tokenizer with exact decode roundtrip.

    encode() maps 4-byte utf-8 chunks through a stable hash into the vocab
    range and remembers the chunk text per token id, so decode() reproduces
    the original text exactly for anything this instance encoded. tekken-style
    special markers are matched literally.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        self.vocab_size = vocab_size
        self.eos_id = EOS_ID
        self.bos_id = BOS_ID
        self.pad_id = PAD_ID
        self.special_str_to_id: Dict[str, int] = dict(_SPECIAL_TOKENS)
        self._id_to_text: Dict[int, str] = {}

    def _hash_chunk(self, chunk: str) -> int:
        tid = 1000 + (_stable_hash(chunk.encode("utf-8", errors="replace")) % (self.vocab_size - 1000))
        self._id_to_text[tid] = chunk
        return tid

    def encode(self, text: str, add_bos: bool = True, allow_special: bool = True) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(BOS_ID)
        specials: List[Tuple[int, int, str]] = []
        if allow_special:
            for tok_str, tok_id in _SPECIAL_TOKENS.items():
                start = 0
                while True:
                    pos = text.find(tok_str, start)
                    if pos == -1:
                        break
                    specials.append((pos, tok_id, tok_str))
                    start = pos + 1
            specials.sort(key=lambda x: x[0])
        i = 0
        n = len(text)
        for pos, tok_id, tok_str in specials:
            while i < pos:
                chunk_end = min(i + 4, pos)
                ids.append(self._hash_chunk(text[i:chunk_end]))
                i = chunk_end
            ids.append(tok_id)
            i = pos + len(tok_str)
        while i < n:
            chunk_end = min(i + 4, n)
            ids.append(self._hash_chunk(text[i:chunk_end]))
            i = chunk_end
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: List[str] = []
        for tid in token_ids:
            tid = int(tid)
            if tid in _ID_TO_SPECIAL:
                if not skip_special_tokens:
                    parts.append(_ID_TO_SPECIAL[tid])
                continue
            parts.append(self._id_to_text.get(tid, f"<tok_{tid}>"))
        return "".join(parts)

    def decode_token(self, token_id: int, skip_special_tokens: bool = False) -> str:
        tid = int(token_id)
        if tid in _ID_TO_SPECIAL:
            return "" if skip_special_tokens else _ID_TO_SPECIAL[tid]
        return self._id_to_text.get(tid, f"<tok_{tid}>")

    def format_chat(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        """format openai messages into token ids (tekken-style template)."""
        parts: List[str] = ["<s>"]
        if reasoning_effort in ("low", "high", "max"):
            parts.append("[MODEL_SETTINGS]")
            parts.append(json.dumps({"reasoning_effort": reasoning_effort}))
            parts.append("[/MODEL_SETTINGS]")
        if tools:
            parts.append("[AVAILABLE_TOOLS]")
            parts.append(json.dumps(list(tools), separators=(",", ":"), ensure_ascii=False))
            parts.append("[/AVAILABLE_TOOLS]")
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if role == "system":
                parts.append("[SYSTEM_PROMPT]")
                parts.append(content)
                parts.append("[/SYSTEM_PROMPT]")
            elif role == "user":
                parts.append("[INST]")
                parts.append(content)
                parts.append("[/INST]")
            elif role == "assistant":
                reasoning = msg.get("reasoning_content")
                if reasoning:
                    parts.append("[THINK]")
                    parts.append(str(reasoning))
                    parts.append("[/THINK]")
                if content:
                    parts.append(content)
                for tc in (msg.get("tool_calls") or []):
                    fn = tc.get("function", {})
                    parts.append("[TOOL_CALLS]")
                    parts.append(str(fn.get("name", "")))
                    if tc.get("id"):
                        parts.append("[CALL_ID]")
                        parts.append(str(tc["id"]))
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    parts.append("[ARGS]")
                    parts.append(args)
                parts.append("</s>")
            elif role == "tool":
                parts.append("[TOOL_RESULTS]")
                parts.append(content)
                parts.append("[/TOOL_RESULTS]")
        if add_generation_prompt:
            parts.append("[INST]")
        return self.encode("".join(parts), add_bos=False)


@dataclass
class MockGenStats:
    """per-generation stats snapshot yielded alongside each mock token."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    prefill_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_ms: float = 0.0
    decode_tok_s: float = 0.0
    npu_prefill_used: bool = True
    prefill_gpu_dispatches: int = 0
    suffix_spec_active: bool = False
    draft_steps: int = 0
    draft_drafted: int = 0
    draft_accepted: int = 0
    ssd_misses: int = 0
    peak_rss_gib: float = 0.0


@dataclass
class MockEngineConfig:
    prefill_tok_s: float = 50000.0        # simulated npu prefill throughput
    decode_tok_s: float = 28.0            # simulated gpu decode throughput
    token_delay_s: float = 0.0            # real per-token sleep (abort/queue tests)
    min_prefix_tokens: int = 8            # shorter prompts never hit the prefix cache
    max_cache_entries: int = 32
    script: Optional[Dict[str, str]] = None  # marker substring -> emission text
    emit_eos: bool = True                 # append eos after a scripted emission
    seed: int = 0xDEADBEEFCAFEBABE
    archive_version: str = "v6"
    prefill_backend: str = "npu"          # simulated pure-npu prefill
    suffix_spec_enabled: bool = False     # engine-level speculative default
    draft_acceptance: float = 0.5
    draft_max_k: int = 4
    ssd_misses_cold: int = 3              # simulated nvme misses on a cold prefill
    max_model_len: int = 1048576


class MockEngine:
    """deterministic cpu-only mock of the nemochtonk engine protocol.

    simulates: npu prefill with exact prefix reuse (lcp over cached prompts),
    gpu decode, nvme ssd misses, and optional suffix speculative drafting.
    generate_stream yields (token_id, MockGenStats) with cumulative stats and
    unwinds cleanly when the consumer closes the generator (client abort).
    """

    def __init__(self, config: Optional[MockEngineConfig] = None, tokenizer: Optional[MockTokenizer] = None) -> None:
        self.cfg = config or MockEngineConfig()
        self.tokenizer = tokenizer or MockTokenizer()
        self.closed = False
        self.archive_version = self.cfg.archive_version
        self.prefill_backend = self.cfg.prefill_backend
        self.max_model_len = self.cfg.max_model_len
        self._lock = threading.Lock()
        self._cache: List[Tuple[int, ...]] = []
        self._active = 0
        self.max_concurrent = 0
        self.total_decode_tokens = 0
        self.total_ssd_misses = 0
        self.total_prefill_tokens = 0
        self._decode_tok_s_measured = 0.0

    # -- prefix cache ---------------------------------------------------

    def _lcp(self, prompt: Tuple[int, ...]) -> int:
        best = 0
        for entry in self._cache:
            limit = min(len(entry), len(prompt))
            lcp = 0
            while lcp < limit and entry[lcp] == prompt[lcp]:
                lcp += 1
            if lcp > best:
                best = lcp
        return best

    def invalidate_prefix(self, prefix_ids: Sequence[int]) -> int:
        """exact prefix match invalidation of cached prompts."""
        prefix = tuple(int(t) for t in prefix_ids)
        if not prefix:
            return 0
        with self._lock:
            before = len(self._cache)
            self._cache = [e for e in self._cache if e[: len(prefix)] != prefix]
            return before - len(self._cache)

    @property
    def active_generations(self) -> int:
        with self._lock:
            return self._active

    # -- generation -----------------------------------------------------

    def _next_token(self, context: Sequence[int], position: int, seed: int) -> int:
        h = seed
        for tid in context[-8:]:
            h = ((h ^ int(tid)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = ((h ^ position) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return 1000 + (h % (VOCAB_SIZE - 1000))

    def _emission_plan(self, prompt_ids: List[int], max_tokens: int, seed: int) -> List[int]:
        script = self.cfg.script or {}
        if script:
            prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
            for marker, emission in script.items():
                if marker in prompt_text:
                    ids = self.tokenizer.encode(emission, add_bos=False)
                    if self.cfg.emit_eos:
                        ids = ids + [EOS_ID]
                    return ids[:max_tokens]
        plan: List[int] = []
        context = list(prompt_ids)
        pos = len(context)
        for _ in range(max_tokens):
            nid = self._next_token(context, pos, seed)
            plan.append(nid)
            context.append(nid)
            pos += 1
        return plan

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        params: Any = None,
        use_prefix_cache: bool = True,
        use_suffix_spec: Optional[bool] = None,
        **kwargs: Any,
    ) -> Iterator[Tuple[int, MockGenStats]]:
        if self.closed:
            raise EngineUnavailable("mock engine is closed")
        prompt = [int(t) for t in prompt_ids]
        max_tokens = int(getattr(params, "max_tokens", None) or kwargs.get("max_tokens") or 64)
        seed = getattr(params, "seed", None)
        if seed is None:
            seed = kwargs.get("seed")
        seed = int(seed) if seed is not None else int(self.cfg.seed)
        spec_on = bool(self.cfg.suffix_spec_enabled if use_suffix_spec is None else use_suffix_spec)

        with self._lock:
            self._active += 1
            self.max_concurrent = max(self.max_concurrent, self._active)
        stats = MockGenStats(prompt_tokens=len(prompt), suffix_spec_active=spec_on)
        try:
            cached = 0
            if use_prefix_cache and len(prompt) >= self.cfg.min_prefix_tokens:
                with self._lock:
                    cached = self._lcp(tuple(prompt))
            stats.cached_tokens = cached
            novel = max(0, len(prompt) - cached)
            prefill_s = (novel / self.cfg.prefill_tok_s) if self.cfg.prefill_tok_s > 0 else 0.0
            stats.prefill_ms = prefill_s * 1000.0
            stats.ttft_ms = stats.prefill_ms
            stats.prefill_tok_s = (len(prompt) / prefill_s) if prefill_s > 0 else float(self.cfg.prefill_tok_s)
            stats.npu_prefill_used = True
            frac_cached = (cached / len(prompt)) if prompt else 0.0
            stats.ssd_misses = int(round(self.cfg.ssd_misses_cold * (1.0 - frac_cached)))
            stats.peak_rss_gib = read_rss_snapshot().vm_hwm_gib
            with self._lock:
                self.total_prefill_tokens += len(prompt)
                self.total_ssd_misses += stats.ssd_misses
                if use_prefix_cache and len(prompt) >= self.cfg.min_prefix_tokens:
                    pt = tuple(prompt)
                    if pt in self._cache:
                        self._cache.remove(pt)
                    self._cache.append(pt)
                    if len(self._cache) > self.cfg.max_cache_entries:
                        self._cache = self._cache[-self.cfg.max_cache_entries:]

            plan = self._emission_plan(prompt, max_tokens, seed)
            decode_start = time.perf_counter()
            for i, tid in enumerate(plan):
                if self.cfg.token_delay_s > 0:
                    time.sleep(self.cfg.token_delay_s)
                if spec_on and i % 4 == 0:
                    draft_k = min(self.cfg.draft_max_k, max(0, len(plan) - i - 1))
                    accepted = int(round(draft_k * self.cfg.draft_acceptance))
                    stats.draft_steps += 1
                    stats.draft_drafted += draft_k
                    stats.draft_accepted += accepted
                stats.completion_tokens += 1
                with self._lock:
                    self.total_decode_tokens += 1
                elapsed = time.perf_counter() - decode_start
                if self.cfg.token_delay_s > 0 and elapsed > 0:
                    stats.decode_ms = elapsed * 1000.0
                    stats.decode_tok_s = stats.completion_tokens / elapsed
                    with self._lock:
                        self._decode_tok_s_measured = stats.decode_tok_s
                else:
                    stats.decode_ms = (stats.completion_tokens / self.cfg.decode_tok_s) * 1000.0 if self.cfg.decode_tok_s > 0 else 0.0
                    stats.decode_tok_s = float(self.cfg.decode_tok_s)
                stats.peak_rss_gib = read_rss_snapshot().vm_hwm_gib
                yield tid, stats
                if tid == EOS_ID:
                    break
        finally:
            with self._lock:
                self._active -= 1

    # -- introspection ----------------------------------------------------

    def health_snapshot(self) -> dict:
        with self._lock:
            cache_entries = len(self._cache)
            total_decode = self.total_decode_tokens
            measured = self._decode_tok_s_measured
            total_ssd = self.total_ssd_misses
            max_concurrent = self.max_concurrent
        snap = read_rss_snapshot()
        try:
            nc16_version = int(str(self.cfg.archive_version).lower().lstrip("v"))
        except ValueError:
            nc16_version = 0
        return {
            "status": "ok" if not self.closed else "closed",
            "backend": "cpu_mock",
            "model": "NemoChonk-Nano-95B-A7B (mock)",
            "nc16_version": nc16_version,
            "archive_version": self.cfg.archive_version,
            "prefill_backend": self.cfg.prefill_backend,
            "npu_prefill_mode": "npu_mock",
            "draft_mode": "suffix" if self.cfg.suffix_spec_enabled else "off",
            "suffix_spec_enabled": self.cfg.suffix_spec_enabled,
            "k_decode": 1,
            "mtp_enabled": False,
            "decode_tok_s": round(measured if measured > 0 else self.cfg.decode_tok_s, 3),
            "total_tokens_decoded": total_decode,
            "prefill_gpu_dispatches": 0,
            "gpu_submits": 0,
            "ssd_misses": total_ssd,
            "rls_hit_rate": 0.0,
            "rls_policy": "mock",
            "peak_rss_gib": round(snap.vm_hwm_gib, 4),
            "vm_rss_gib": round(snap.vm_rss_gib, 4),
            "rss_cap_gib": 16.0,
            "warm_prefill": {"enabled": False},
            "memory_breakdown": {
                "live_total_gib": round(snap.vm_rss_gib, 4),
                "vm_rss_gib": round(snap.vm_rss_gib, 4),
                "peak_total_gib": round(snap.vm_hwm_gib, 4),
            },
            "prefix_cache_entries": cache_entries,
            "max_concurrent_generate": max_concurrent,
        }

    def close(self) -> None:
        self.closed = True
