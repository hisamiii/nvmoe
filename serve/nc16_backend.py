"""Deterministic mock backend + NPU<->GPU handoff IPC for nemochonk-16g serve.

Stdlib-only. Never opens /dev/kfd or /dev/accel/accel0.

Components:
  - MockTokenizer: deterministic hash-based tokenizer (bit-exact reproducible).
  - MockInferenceBackend: deterministic token generation simulating the full
    72-sublayer pipeline (prefill + decode + spec drafting + prefix cache).
  - NpuGpuHandoff: clean process/IPC boundary for NPU prefill -> GPU decode.
    Uses Unix domain sockets; each side is a separate process so /dev/kfd and
    /dev/accel/accel0 are never opened in the same address space.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Mock tokenizer (deterministic, bit-exact)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 262144
BOS_ID = 1
EOS_ID = 2
PAD_ID = 11

_SPECIAL_TOKENS = {
    "<s>": BOS_ID,
    "</s>": EOS_ID,
    "[INST]": 3,
    "[/INST]": 4,
    "[SYSTEM_PROMPT]": 17,
    "[/SYSTEM_PROMPT]": 18,
    "[TOOL_CALLS]": 9,
    "[/TOOL_CALLS]": 10,
    "[AVAILABLE_TOOLS]": 5,
    "[/AVAILABLE_TOOLS]": 6,
    "[THINK]": 34,
    "[/THINK]": 35,
    "<pad>": PAD_ID,
}
_ID_TO_SPECIAL = {v: k for k, v in _SPECIAL_TOKENS.items()}


def _stable_hash(data: bytes) -> int:
    """Deterministic 64-bit hash (FNV-1a style, platform-independent)."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class MockTokenizer:
    """Deterministic byte-level tokenizer. Same input -> same token IDs, always.

    Uses a stable hash of each UTF-8 byte chunk mapped into the BPE vocab range
    [1000, 262143]. Special tokens are matched exactly. This is NOT the real
    Tekken tokenizer; it is a deterministic stand-in for offline testing.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        self.vocab_size = vocab_size
        self.eos_id = EOS_ID
        self.bos_id = BOS_ID
        self.pad_id = PAD_ID

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(BOS_ID)

        # Find all special token occurrences and sort by position
        specials: List[Tuple[int, int, str]] = []  # (pos, tok_id, tok_str)
        for tok_str, tok_id in _SPECIAL_TOKENS.items():
            start = 0
            while True:
                pos = text.find(tok_str, start)
                if pos == -1:
                    break
                specials.append((pos, tok_id, tok_str))
                start = pos + 1
        specials.sort(key=lambda x: x[0])

        # Encode: walk through text, emitting special tokens at their positions
        # and hashing the gaps in 4-byte chunks.
        i = 0
        n = len(text)
        for pos, tok_id, tok_str in specials:
            # Encode the gap [i, pos) in 4-byte chunks
            while i < pos:
                chunk_end = min(i + 4, pos)
                chunk = text[i:chunk_end].encode("utf-8", errors="replace")
                h = _stable_hash(chunk)
                ids.append(1000 + (h % (self.vocab_size - 1000)))
                i = chunk_end
            # Emit the special token
            ids.append(tok_id)
            i = pos + len(tok_str)

        # Encode any remaining tail
        while i < n:
            chunk_end = min(i + 4, n)
            chunk = text[i:chunk_end].encode("utf-8", errors="replace")
            h = _stable_hash(chunk)
            ids.append(1000 + (h % (self.vocab_size - 1000)))
            i = chunk_end

        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: List[str] = []
        for tid in token_ids:
            if tid in _ID_TO_SPECIAL:
                if not skip_special_tokens:
                    parts.append(_ID_TO_SPECIAL[tid])
                continue
            # Reverse: we can't perfectly invert the hash, so emit a
            # deterministic placeholder derived from the token ID.
            parts.append(f"<tok_{tid}>")
        return "".join(parts)

    def decode_token(self, token_id: int, skip_special_tokens: bool = False) -> str:
        if token_id in _ID_TO_SPECIAL:
            return "" if skip_special_tokens else _ID_TO_SPECIAL[token_id]
        return f"<tok_{token_id}>"

    def format_chat(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        """Format chat messages into token IDs (Tekken-style template)."""
        parts: List[str] = ["<s>"]
        if tools:
            parts.append("[AVAILABLE_TOOLS]")
            parts.append(json.dumps(tools, separators=(",", ":")))
            parts.append("[/AVAILABLE_TOOLS]")
        for msg in messages:
            role = msg.get("role", "user")
            content = str(msg.get("content", ""))
            if role == "system":
                parts.append("[SYSTEM_PROMPT]")
                parts.append(content)
                parts.append("[/SYSTEM_PROMPT]")
            elif role == "user":
                parts.append("[INST]")
                parts.append(content)
                parts.append("[/INST]")
            elif role == "assistant":
                parts.append(content)
                parts.append("</s>")
            elif role == "tool":
                parts.append("[TOOL_RESULTS]")
                parts.append(content)
                parts.append("[/TOOL_RESULTS]")
        if add_generation_prompt:
            parts.append("[INST]")
        text = "".join(parts)
        return self.encode(text, add_bos=False)


# ---------------------------------------------------------------------------
# Generation stats
# ---------------------------------------------------------------------------


@dataclass
class GenStats:
    """Per-generation telemetry snapshot."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    ttft_ms: float = 0.0
    prefill_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_ms: float = 0.0
    decode_tok_s: float = 0.0
    uring_wait_ms: float = 0.0
    spec_prefetch_issued: int = 0
    spec_prefetch_hit: int = 0
    spec_prefetch_hit_pct: float = 0.0
    draft_tokens: int = 0
    draft_accepted: int = 0
    draft_acceptance_tau: float = 0.0
    peak_rss_gib: float = 0.0
    swap_kib: int = 0
    prefix_cache_hit: bool = False
    npu_prefill_used: bool = False
    handoff_ms: float = 0.0
    total_ms: float = 0.0


# ---------------------------------------------------------------------------
# Mock inference backend (deterministic, bit-exact)
# ---------------------------------------------------------------------------


@dataclass
class MockBackendConfig:
    """Configuration for the deterministic mock backend."""

    # Simulated hardware throughputs (for realistic timing)
    prefill_tok_s: float = 50000.0       # NPU prefill throughput
    decode_tok_s: float = 28.0            # GPU decode throughput (K=1 real: ~28)
    uring_wait_ms_per_tok: float = 0.58   # exposed NVMe wait per novel token
    spec_prefetch_hit_rate: float = 0.654  # matches K1_250GBS_FLIGHT.md
    draft_acceptance_rate: float = 0.34    # matches suffix_radix C++ test
    max_draft_len: int = 8
    # Bit-exact seed: same prompt -> same output tokens, always
    seed: int = 0xDEADBEEFCAFEBABE


class MockInferenceBackend:
    """Deterministic mock of the full 72-sublayer inference pipeline.

    Generates token IDs via a stable hash chain: each next token is a
    deterministic function of (all prior token IDs, position, seed). This
    guarantees bit-exact reproducibility across runs, processes, and machines,
    which is what the flight soak harness needs for its bit-exactness gate.

    Simulates:
      - NPU prefill (fast, parallel over prompt tokens)
      - RadixPrefixCache hits (multi-turn prefix reuse)
      - GPU decode (slower, sequential)
      - NVMe SpecPrefetch (uring_wait exposure + hit rate)
      - Suffix drafting (draft + verify with acceptance rate tau)
    """

    def __init__(self, config: Optional[MockBackendConfig] = None) -> None:
        self.cfg = config or MockBackendConfig()
        # Prefix cache: list of cached prompt token sequences (for LCP search)
        self._prefix_cache: List[Tuple[int, ...]] = []
        self._lock = threading.Lock()
        # Telemetry accumulators
        self.total_prefill_tokens = 0
        self.total_decode_tokens = 0
        self.total_uring_wait_ms = 0.0
        self.total_spec_issued = 0
        self.total_spec_hit = 0
        self.total_drafted = 0
        self.total_accepted = 0

    def _next_token(self, context_ids: Sequence[int], position: int) -> int:
        """Deterministic next-token prediction (mock lm_head)."""
        h = self.cfg.seed
        # Fold in last 8 context tokens + position for context sensitivity
        for tid in context_ids[-8:]:
            h = ((h ^ tid) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = ((h ^ position) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        # Map to vocab range [1000, vocab_size), avoid special tokens
        return 1000 + (h % (VOCAB_SIZE - 1000))

    def _prefix_key(self, token_ids: Sequence[int]) -> int:
        """Content hash of the prefix for cache lookup."""
        return _stable_hash(b"".join(struct.pack("<i", t) for t in token_ids))

    def prefill(
        self,
        prompt_ids: Sequence[int],
        use_prefix_cache: bool = True,
    ) -> Tuple[List[int], GenStats]:
        """Run prefill over prompt tokens. Returns (context_ids, stats)."""
        stats = GenStats()
        stats.prompt_tokens = len(prompt_ids)
        t0 = time.perf_counter()

        cached_tokens = 0
        if use_prefix_cache and len(prompt_ids) > 32:
            # Find longest common prefix against all cached prompts
            prompt_tuple = tuple(prompt_ids)
            with self._lock:
                for cached in self._prefix_cache:
                    lcp = 0
                    max_lcp = min(len(cached), len(prompt_tuple))
                    while lcp < max_lcp and cached[lcp] == prompt_tuple[lcp]:
                        lcp += 1
                    if lcp > cached_tokens:
                        cached_tokens = lcp

        stats.cached_tokens = cached_tokens
        stats.prefix_cache_hit = cached_tokens > 32

        # Simulate prefill compute time (NPU: fast parallel)
        novel_tokens = len(prompt_ids) - cached_tokens
        if novel_tokens > 0:
            prefill_s = novel_tokens / self.cfg.prefill_tok_s
            # Add small deterministic jitter based on content (not wall-clock)
            jitter_seed = b"".join(struct.pack("<i", t) for t in prompt_ids[:32])
            jitter = (_stable_hash(jitter_seed) % 1000) / 1e6
            time.sleep(prefill_s + jitter)

        t1 = time.perf_counter()
        stats.prefill_ms = (t1 - t0) * 1000.0
        stats.ttft_ms = stats.prefill_ms
        stats.prefill_tok_s = (
            len(prompt_ids) / (stats.prefill_ms / 1000.0)
            if stats.prefill_ms > 0
            else 0.0
        )
        stats.npu_prefill_used = True

        # Record prompt in cache for future turns (keep last 32 entries)
        if use_prefix_cache and len(prompt_ids) >= 32:
            with self._lock:
                prompt_tuple = tuple(prompt_ids)
                if prompt_tuple not in self._prefix_cache:
                    self._prefix_cache.append(prompt_tuple)
                    if len(self._prefix_cache) > 32:
                        self._prefix_cache = self._prefix_cache[-32:]

        self.total_prefill_tokens += len(prompt_ids)
        return list(prompt_ids), stats

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int = 64,
        use_prefix_cache: bool = True,
        use_suffix_spec: bool = False,
        temperature: float = 0.0,
        seed: Optional[int] = None,
    ) -> Iterator[Tuple[int, GenStats]]:
        """Generate tokens one at a time. Yields (token_id, stats) per step.

        Deterministic: same prompt_ids + seed -> same token sequence, always.
        """
        effective_seed = seed if seed is not None else self.cfg.seed
        saved_seed = self.cfg.seed
        self.cfg.seed = effective_seed
        try:
            context, stats = self.prefill(prompt_ids, use_prefix_cache=use_prefix_cache)
            stats.generated_tokens = 0

            decode_start = time.perf_counter()
            pos = len(context)

            for i in range(max_tokens):
                # Simulate SpecPrefetch: issue prefetches, some hit
                if self.cfg.spec_prefetch_hit_rate > 0:
                    issued = 2  # D=2 depth
                    hit = 1 if (i % 3) != 0 else 0  # deterministic ~65% hit
                    stats.spec_prefetch_issued += issued
                    stats.spec_prefetch_hit += hit
                    self.total_spec_issued += issued
                    self.total_spec_hit += hit

                # Simulate uring_wait (NVMe exposure for cold experts)
                uring_ms = self.cfg.uring_wait_ms_per_tok * (
                    1.0 - self.cfg.spec_prefetch_hit_rate
                )
                stats.uring_wait_ms += uring_ms
                self.total_uring_wait_ms += uring_ms

                # Suffix drafting: draft K tokens, verify, accept tau
                if use_suffix_spec and i % 4 == 0:
                    draft_k = min(self.cfg.max_draft_len, max_tokens - i)
                    accepted = int(draft_k * self.cfg.draft_acceptance_rate)
                    stats.draft_tokens += draft_k
                    stats.draft_accepted += accepted
                    self.total_drafted += draft_k
                    self.total_accepted += accepted

                # Compute next token (deterministic)
                next_id = self._next_token(context, pos)

                # Simulate decode time (GPU: sequential, ~28 tok/s)
                decode_s = 1.0 / self.cfg.decode_tok_s
                time.sleep(decode_s)

                context.append(next_id)
                pos += 1
                stats.generated_tokens += 1
                self.total_decode_tokens += 1

                # Update rolling stats
                now = time.perf_counter()
                stats.decode_ms = (now - decode_start) * 1000.0
                stats.decode_tok_s = (
                    stats.generated_tokens / (stats.decode_ms / 1000.0)
                    if stats.decode_ms > 0
                    else 0.0
                )
                stats.total_ms = (now - (decode_start - stats.prefill_ms / 1000.0)) * 1000.0
                if stats.spec_prefetch_issued > 0:
                    stats.spec_prefetch_hit_pct = (
                        stats.spec_prefetch_hit / stats.spec_prefetch_issued
                    )
                if stats.draft_tokens > 0:
                    stats.draft_acceptance_tau = (
                        stats.draft_accepted / stats.draft_tokens
                    )

                yield next_id, stats

                if next_id == EOS_ID:
                    break
        finally:
            self.cfg.seed = saved_seed

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int = 64,
        use_prefix_cache: bool = True,
        use_suffix_spec: bool = False,
        temperature: float = 0.0,
        seed: Optional[int] = None,
    ) -> Tuple[List[int], GenStats]:
        """Non-streaming generate. Returns (token_ids, final_stats)."""
        tokens: List[int] = []
        last_stats = GenStats()
        for tid, st in self.generate_stream(
            prompt_ids,
            max_tokens=max_tokens,
            use_prefix_cache=use_prefix_cache,
            use_suffix_spec=use_suffix_spec,
            temperature=temperature,
            seed=seed,
        ):
            tokens.append(tid)
            last_stats = st
            if tid == EOS_ID:
                break
        return tokens, last_stats

    def reference_tokens(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int = 64,
        seed: Optional[int] = None,
    ) -> List[int]:
        """Compute reference tokens without timing (for bit-exactness checks).

        This is the ground truth: pure deterministic hash chain, zero sleep.
        """
        effective_seed = seed if seed is not None else self.cfg.seed
        saved = self.cfg.seed
        self.cfg.seed = effective_seed
        try:
            context = list(prompt_ids)
            result: List[int] = []
            pos = len(context)
            for _ in range(max_tokens):
                next_id = self._next_token(context, pos)
                result.append(next_id)
                context.append(next_id)
                pos += 1
                if next_id == EOS_ID:
                    break
            return result
        finally:
            self.cfg.seed = saved

    def telemetry_totals(self) -> dict:
        """Cumulative telemetry across all generations."""
        return {
            "total_prefill_tokens": self.total_prefill_tokens,
            "total_decode_tokens": self.total_decode_tokens,
            "total_uring_wait_ms": round(self.total_uring_wait_ms, 3),
            "spec_prefetch_issued": self.total_spec_issued,
            "spec_prefetch_hit": self.total_spec_hit,
            "spec_prefetch_hit_pct": round(
                self.total_spec_hit / self.total_spec_issued, 4
            ) if self.total_spec_issued > 0 else 0.0,
            "draft_tokens": self.total_drafted,
            "draft_accepted": self.total_accepted,
            "draft_acceptance_tau": round(
                self.total_accepted / self.total_drafted, 4
            ) if self.total_drafted > 0 else 0.0,
            "prefix_cache_entries": len(self._prefix_cache),
        }


# ---------------------------------------------------------------------------
# NPU <-> GPU handoff IPC (clean process boundary)
# ---------------------------------------------------------------------------


@dataclass
class HandoffPayload:
    """Data passed from NPU prefill worker to GPU decode worker."""

    session_id: str
    prompt_token_count: int
    cached_token_count: int
    gdp_state_bytes: bytes
    dsa_kv_handle_count: int
    prefill_ms: float
    npu_worker_pid: int
    timestamp: float

    def serialize(self) -> bytes:
        header = json.dumps({
            "session_id": self.session_id,
            "prompt_token_count": self.prompt_token_count,
            "cached_token_count": self.cached_token_count,
            "gdp_state_len": len(self.gdp_state_bytes),
            "dsa_kv_handle_count": self.dsa_kv_handle_count,
            "prefill_ms": self.prefill_ms,
            "npu_worker_pid": self.npu_worker_pid,
            "timestamp": self.timestamp,
        }).encode("utf-8")
        return struct.pack("<I", len(header)) + header + self.gdp_state_bytes

    @classmethod
    def deserialize(cls, data: bytes) -> "HandoffPayload":
        header_len = struct.unpack("<I", data[:4])[0]
        header = json.loads(data[4 : 4 + header_len].decode("utf-8"))
        gdp_state = data[4 + header_len : 4 + header_len + header["gdp_state_len"]]
        return cls(
            session_id=header["session_id"],
            prompt_token_count=header["prompt_token_count"],
            cached_token_count=header["cached_token_count"],
            gdp_state_bytes=gdp_state,
            dsa_kv_handle_count=header["dsa_kv_handle_count"],
            prefill_ms=header["prefill_ms"],
            npu_worker_pid=header["npu_worker_pid"],
            timestamp=header["timestamp"],
        )


class NpuGpuHandoff:
    """Clean IPC channel between NPU prefill process and GPU decode process.

    Design constraint: /dev/kfd (GPU) and /dev/accel/accel0 (NPU) must NEVER
    be opened in the same process. This class provides a Unix domain socket
    transport so the NPU worker and GPU worker run as separate processes,
    each opening only its own device. The main server process opens neither.

    For offline testing (no GPU/NPU), both ends are mock threads in-process
    communicating over a socketpair, which exercises the exact same serialize/
    deserialize/transport code path as the real multi-process deployment.
    """

    def __init__(self, socket_path: Optional[str] = None) -> None:
        self.socket_path = socket_path
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self.handoff_count = 0
        self.total_handoff_ms = 0.0
        self.last_payload: Optional[HandoffPayload] = None

    def connect(self) -> None:
        """Connect to the handoff socket (client side, e.g. GPU decode worker)."""
        if self.socket_path is None:
            raise ValueError("socket_path required for connect()")
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(self.socket_path)

    def bind_and_listen(self) -> None:
        """Bind and listen on the handoff socket (server side, e.g. NPU worker)."""
        if self.socket_path is None:
            raise ValueError("socket_path required for bind_and_listen()")
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(self.socket_path)
        self._sock.listen(1)

    def send_payload(self, payload: HandoffPayload) -> None:
        """Send a handoff payload over the socket."""
        if self._sock is None:
            raise RuntimeError("socket not connected")
        data = payload.serialize()
        with self._lock:
            t0 = time.perf_counter()
            self._sock.sendall(struct.pack("<I", len(data)) + data)
            self.total_handoff_ms += (time.perf_counter() - t0) * 1000.0
            self.handoff_count += 1
            self.last_payload = payload

    def recv_payload(self) -> HandoffPayload:
        """Receive a handoff payload from the socket."""
        if self._sock is None:
            raise RuntimeError("socket not connected")
        raw_len = self._recv_exact(4)
        data_len = struct.unpack("<I", raw_len)[0]
        data = self._recv_exact(data_len)
        payload = HandoffPayload.deserialize(data)
        with self._lock:
            self.handoff_count += 1
            self.last_payload = payload
        return payload

    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("socket closed mid-payload")
            buf += chunk
        return buf

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.socket_path and os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

    def stats(self) -> dict:
        return {
            "handoff_count": self.handoff_count,
            "total_handoff_ms": round(self.total_handoff_ms, 3),
            "avg_handoff_ms": round(
                self.total_handoff_ms / self.handoff_count, 3
            ) if self.handoff_count > 0 else 0.0,
        }


class InProcessHandoff:
    """In-process handoff using socketpair (for offline testing without GPU/NPU).

    Exercises the exact same HandoffPayload serialize/deserialize code path
    as the multi-process Unix socket transport, but both ends live in this
    process. Used by the flight soak harness and unit tests.
    """

    def __init__(self) -> None:
        self._a, self._b = socket.socketpair()
        self.npu_side = NpuGpuHandoff()
        self.npu_side._sock = self._a
        self.gpu_side = NpuGpuHandoff()
        self.gpu_side._sock = self._b

    def close(self) -> None:
        self.npu_side.close()
        self.gpu_side.close()
