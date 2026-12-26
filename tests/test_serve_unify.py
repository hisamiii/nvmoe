#!/usr/bin/env python3
"""Unit tests for the nemochonk-serve unified serving stack.

Covers all server/CLI/telemetry/RSS-guard/IPC paths with the fast mock
backend. Zero GPU/NPU touch: never opens /dev/kfd or /dev/accel/accel0.

Run: python3 tests/test_serve_unify.py -v
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serve.nc16_backend import (
    HandoffPayload,
    InProcessHandoff,
    MockBackendConfig,
    MockInferenceBackend,
    MockTokenizer,
)
from serve.nc16_telemetry import (
    RequestTelemetry,
    RssGuard,
    TelemetryCollector,
    read_rss_snapshot,
)
from serve.nemochonk_serve import (
    MODEL_ID,
    UnifiedEngine,
    create_server,
    parse_args,
)

# ---------------------------------------------------------------------------
# Mock tokenizer
# ---------------------------------------------------------------------------


class TestMockTokenizer(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = MockTokenizer()

    def test_encode_deterministic(self) -> None:
        ids1 = self.tok.encode("hello world")
        ids2 = self.tok.encode("hello world")
        self.assertEqual(ids1, ids2)

    def test_encode_different_inputs_differ(self) -> None:
        ids1 = self.tok.encode("hello")
        ids2 = self.tok.encode("world")
        self.assertNotEqual(ids1, ids2)

    def test_special_tokens_recognized(self) -> None:
        ids = self.tok.encode("[INST]hello[/INST]")
        self.assertIn(3, ids)  # [INST]
        self.assertIn(4, ids)  # [/INST]

    def test_decode_roundtrip_shape(self) -> None:
        ids = self.tok.encode("test")
        text = self.tok.decode(ids, skip_special_tokens=True)
        self.assertIsInstance(text, str)

    def test_format_chat_produces_tokens(self) -> None:
        ids = self.tok.format_chat(
            messages=[{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
        )
        self.assertGreater(len(ids), 0)
        self.assertEqual(ids[0], 1)  # BOS

    def test_format_chat_with_tools(self) -> None:
        ids = self.tok.format_chat(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "f"}}],
            add_generation_prompt=True,
        )
        self.assertGreater(len(ids), 0)

    def test_format_chat_multi_turn(self) -> None:
        ids = self.tok.format_chat(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"},
            ],
            add_generation_prompt=True,
        )
        self.assertGreater(len(ids), 0)


# ---------------------------------------------------------------------------
# Mock inference backend
# ---------------------------------------------------------------------------


class TestMockBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = MockInferenceBackend(
            MockBackendConfig(prefill_tok_s=1e9, decode_tok_s=1e9)
        )
        self.tok = MockTokenizer()

    def test_reference_tokens_deterministic(self) -> None:
        prompt = self.tok.encode("test prompt")
        r1 = self.backend.reference_tokens(prompt, max_tokens=16)
        r2 = self.backend.reference_tokens(prompt, max_tokens=16)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 16)

    def test_reference_tokens_context_sensitive(self) -> None:
        p1 = self.tok.encode("prompt A")
        p2 = self.tok.encode("prompt B")
        r1 = self.backend.reference_tokens(p1, max_tokens=8)
        r2 = self.backend.reference_tokens(p2, max_tokens=8)
        self.assertNotEqual(r1, r2)

    def test_generate_matches_reference(self) -> None:
        prompt = self.tok.encode("generate test")
        ref = self.backend.reference_tokens(prompt, max_tokens=16)
        gen, _ = self.backend.generate(prompt, max_tokens=16)
        # generate() may stop at EOS; compare prefix
        gen_no_eos = [t for t in gen if t != self.tok.eos_id]
        ref_no_eos = [t for t in ref if t != self.tok.eos_id]
        self.assertEqual(gen_no_eos[: len(ref_no_eos)], ref_no_eos[: len(gen_no_eos)])

    def test_prefix_cache_hit_on_repeat(self) -> None:
        prompt = self.tok.encode("cache test prompt " * 20)
        # First call: cold
        _, stats1 = self.backend.generate(prompt, max_tokens=4, use_prefix_cache=True)
        # Second call: should hit cache
        _, stats2 = self.backend.generate(prompt, max_tokens=4, use_prefix_cache=True)
        self.assertGreater(stats2.cached_tokens, 0)
        self.assertTrue(stats2.prefix_cache_hit)

    def test_prefix_cache_miss_on_novel(self) -> None:
        p1 = self.tok.encode("unique prompt alpha " * 20)
        p2 = self.tok.encode("unique prompt beta " * 20)
        self.backend.generate(p1, max_tokens=4, use_prefix_cache=True)
        _, stats2 = self.backend.generate(p2, max_tokens=4, use_prefix_cache=True)
        # Different prompt -> no (or minimal) cache hit
        self.assertLess(stats2.cached_tokens, len(p2))

    def test_seed_changes_output(self) -> None:
        prompt = self.tok.encode("seed test")
        r1 = self.backend.reference_tokens(prompt, max_tokens=8, seed=12345)
        r2 = self.backend.reference_tokens(prompt, max_tokens=8, seed=67890)
        self.assertNotEqual(r1, r2)

    def test_telemetry_totals_accumulate(self) -> None:
        prompt = self.tok.encode("telemetry test")
        self.backend.generate(prompt, max_tokens=8)
        self.backend.generate(prompt, max_tokens=8)
        totals = self.backend.telemetry_totals()
        self.assertGreater(totals["total_decode_tokens"], 0)
        self.assertGreater(totals["total_prefill_tokens"], 0)

    def test_spec_prefetch_stats(self) -> None:
        prompt = self.tok.encode("spec test")
        _, stats = self.backend.generate(prompt, max_tokens=16)
        self.assertGreater(stats.spec_prefetch_issued, 0)
        self.assertGreaterEqual(stats.spec_prefetch_hit_pct, 0.0)
        self.assertLessEqual(stats.spec_prefetch_hit_pct, 1.0)

    def test_suffix_spec_drafting(self) -> None:
        prompt = self.tok.encode("draft test")
        _, stats = self.backend.generate(
            prompt, max_tokens=32, use_suffix_spec=True
        )
        self.assertGreater(stats.draft_tokens, 0)
        self.assertGreaterEqual(stats.draft_acceptance_tau, 0.0)
        self.assertLessEqual(stats.draft_acceptance_tau, 1.0)


# ---------------------------------------------------------------------------
# NPU<->GPU handoff IPC
# ---------------------------------------------------------------------------


class TestHandoff(unittest.TestCase):
    def test_payload_serialize_deserialize_roundtrip(self) -> None:
        payload = HandoffPayload(
            session_id="test-session-123",
            prompt_token_count=256,
            cached_token_count=128,
            gdp_state_bytes=b"\x00" * 1024,
            dsa_kv_handle_count=8,
            prefill_ms=12.5,
            npu_worker_pid=12345,
            timestamp=1700000000.0,
        )
        data = payload.serialize()
        restored = HandoffPayload.deserialize(data)
        self.assertEqual(restored.session_id, payload.session_id)
        self.assertEqual(restored.prompt_token_count, payload.prompt_token_count)
        self.assertEqual(restored.cached_token_count, payload.cached_token_count)
        self.assertEqual(restored.gdp_state_bytes, payload.gdp_state_bytes)
        self.assertEqual(restored.dsa_kv_handle_count, payload.dsa_kv_handle_count)
        self.assertAlmostEqual(restored.prefill_ms, payload.prefill_ms)
        self.assertEqual(restored.npu_worker_pid, payload.npu_worker_pid)

    def test_inprocess_handoff_roundtrip(self) -> None:
        handoff = InProcessHandoff()
        try:
            payload = HandoffPayload(
                session_id="ipc-test",
                prompt_token_count=64,
                cached_token_count=32,
                gdp_state_bytes=b"\xAB" * 256,
                dsa_kv_handle_count=4,
                prefill_ms=5.0,
                npu_worker_pid=os.getpid(),
                timestamp=time.time(),
            )
            # Send from NPU side, receive on GPU side (in separate threads)
            received: list[HandoffPayload] = []

            def _recv() -> None:
                received.append(handoff.gpu_side.recv_payload())

            t = threading.Thread(target=_recv)
            t.start()
            handoff.npu_side.send_payload(payload)
            t.join(timeout=5.0)

            self.assertEqual(len(received), 1)
            self.assertEqual(received[0].session_id, "ipc-test")
            self.assertEqual(received[0].gdp_state_bytes, b"\xAB" * 256)
            self.assertEqual(handoff.npu_side.handoff_count, 1)
            self.assertEqual(handoff.gpu_side.handoff_count, 1)
        finally:
            handoff.close()

    def test_handoff_stats(self) -> None:
        handoff = InProcessHandoff()
        try:
            stats = handoff.npu_side.stats()
            self.assertIn("handoff_count", stats)
            self.assertIn("total_handoff_ms", stats)
            self.assertIn("avg_handoff_ms", stats)
        finally:
            handoff.close()


# ---------------------------------------------------------------------------
# RSS guard
# ---------------------------------------------------------------------------


class TestRssGuard(unittest.TestCase):
    def test_read_rss_snapshot(self) -> None:
        snap = read_rss_snapshot()
        self.assertGreater(snap.vm_rss_kib, 0)
        self.assertGreaterEqual(snap.vm_hwm_kib, snap.vm_rss_kib)
        self.assertGreaterEqual(snap.vm_swap_kib, 0)

    def test_rss_guard_sample(self) -> None:
        guard = RssGuard(cap_gib=16.0)
        snap = guard.sample()
        self.assertGreater(snap.vm_rss_kib, 0)
        summary = guard.summary()
        self.assertTrue(summary["within_cap"])
        self.assertTrue(summary["swap_zero"])
        self.assertLess(summary["peak_rss_gib"], 16.0)

    def test_rss_guard_check_passes_under_cap(self) -> None:
        guard = RssGuard(cap_gib=16.0)
        # Should not raise
        snap = guard.check(tag="test")
        self.assertGreater(snap.vm_rss_kib, 0)

    def test_rss_guard_detects_cap_violation(self) -> None:
        # Set an impossibly low cap to trigger violation
        guard = RssGuard(cap_gib=0.0001)
        with self.assertRaises(MemoryError):
            guard.check(tag="tiny-cap")

    def test_rss_guard_background_sampler(self) -> None:
        guard = RssGuard(cap_gib=16.0, sample_interval_s=0.05)
        guard.start_background()
        time.sleep(0.15)
        guard.stop_background()
        summary = guard.summary()
        self.assertGreater(summary["sample_count"], 0)


# ---------------------------------------------------------------------------
# Telemetry collector
# ---------------------------------------------------------------------------


class TestTelemetryCollector(unittest.TestCase):
    def test_record_and_summary(self) -> None:
        col = TelemetryCollector()
        col.record(RequestTelemetry(
            request_id="r1",
            timestamp=time.time(),
            prompt_tokens=100,
            cached_tokens=50,
            generated_tokens=20,
            ttft_ms=10.0,
            prefill_ms=10.0,
            prefill_tok_s=10000.0,
            decode_ms=500.0,
            decode_tok_s=40.0,
            uring_wait_ms=5.0,
            spec_prefetch_hit_pct=0.65,
            draft_acceptance_tau=0.34,
            prefix_cache_hit=True,
            npu_prefill_used=True,
            handoff_ms=0.5,
            total_ms=510.0,
            peak_rss_gib=1.5,
            swap_kib=0,
            finish_reason="stop",
        ))
        summary = col.summary()
        self.assertEqual(summary["total_requests"], 1)
        self.assertEqual(summary["requests_in_window"], 1)
        self.assertIn("ttft_ms", summary)
        self.assertIn("decode_tok_s", summary)
        self.assertEqual(summary["prefix_cache_hit_rate"], 1.0)

    def test_empty_summary(self) -> None:
        col = TelemetryCollector()
        summary = col.summary()
        self.assertEqual(summary["total_requests"], 0)
        self.assertEqual(summary["requests_in_window"], 0)

    def test_error_counting(self) -> None:
        col = TelemetryCollector()
        col.record_error()
        col.record_error()
        summary = col.summary()
        self.assertEqual(summary["total_errors"], 2)


# ---------------------------------------------------------------------------
# Ctypes runtime bindings (skip if .so not built)
# ---------------------------------------------------------------------------


try:
    from serve.nc16_runtime_ctypes import (
        DEFAULT_SO_PATH,
        GdpSpecRing,
        RadixPrefixCache,
        GDP_STATE_BYTES_FP32,
        PRECISION_FP32,
    )
    _HAVE_RUNTIME = DEFAULT_SO_PATH.exists()
except ImportError:
    _HAVE_RUNTIME = False


@unittest.skipUnless(_HAVE_RUNTIME, "libnc16_suffix_radix.so not built")
class TestCtypesRadixCache(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = RadixPrefixCache(
            chunk_tokens=64,
            max_ram_bytes=16 * 1024 * 1024,
            verify_crc=True,
        )

    def tearDown(self) -> None:
        self.cache.close()

    def test_insert_and_match(self) -> None:
        tokens = list(range(1000, 1000 + 128))
        gdp_state = b"\x42" * 4096
        node_id = self.cache.insert(tokens, gdp_state)
        self.assertGreater(node_id, 0)

        result = self.cache.match(tokens)
        self.assertTrue(result["found"])
        self.assertEqual(result["matched_tokens"], 128)
        self.assertEqual(result["node_id"], node_id)

    def test_match_partial_prefix(self) -> None:
        # Insert checkpoint at 64 tokens first
        tokens_64 = list(range(2000, 2064))
        gdp_state = b"\x43" * 4096
        self.cache.insert(tokens_64, gdp_state)

        # Insert checkpoint at 128 tokens (shares first 64 as prefix)
        tokens_128 = list(range(2000, 2128))
        self.cache.insert(tokens_128, gdp_state)

        # Query with first 64 tokens + different tail -> should match at 64
        partial = tokens_64 + list(range(9000, 9064))
        result = self.cache.match(partial)
        self.assertTrue(result["found"])
        self.assertGreaterEqual(result["matched_tokens"], 64)

    def test_match_miss_on_novel(self) -> None:
        tokens = list(range(3000, 3000 + 128))
        self.cache.insert(tokens, b"\x44" * 4096)

        novel = list(range(8000, 8000 + 128))
        result = self.cache.match(novel)
        self.assertFalse(result["found"])

    def test_restore_roundtrip(self) -> None:
        tokens = list(range(4000, 4000 + 128))
        gdp_state = bytes(range(256)) * 16  # 4096 bytes patterned
        node_id = self.cache.insert(tokens, gdp_state)
        self.assertGreater(node_id, 0)

        restored_state, _ = self.cache.restore(node_id, gdp_capacity=8192)
        self.assertEqual(restored_state[: len(gdp_state)], gdp_state)

    def test_stats(self) -> None:
        tokens = list(range(5000, 5000 + 128))
        self.cache.insert(tokens, b"\x45" * 4096)
        self.cache.match(tokens)
        stats = self.cache.stats()
        self.assertGreaterEqual(stats["inserts"], 1)
        self.assertGreaterEqual(stats["lookup_calls"], 1)

    def test_clear(self) -> None:
        tokens = list(range(6000, 6000 + 128))
        self.cache.insert(tokens, b"\x46" * 4096)
        self.cache.clear()
        result = self.cache.match(tokens)
        self.assertFalse(result["found"])


@unittest.skipUnless(_HAVE_RUNTIME, "libnc16_suffix_radix.so not built")
class TestCtypesGdpSpecRing(unittest.TestCase):
    def setUp(self) -> None:
        # Use tiny geometry for fast tests (1 layer, 1 head, small dims)
        self.ring = GdpSpecRing(
            n_layers=1,
            n_heads=1,
            n_hh=1,
            k_dim=4,
            v_dim=4,
            conv_width=0,
            max_k=4,
            state_precision=PRECISION_FP32,
            delta_precision=PRECISION_FP32,
            replay_threads=1,
        )

    def tearDown(self) -> None:
        self.ring.close()

    def _make_deltas(self, seed: int) -> tuple:
        """Create deterministic (k, v, alpha, beta) for one draft token."""
        n_k = 1 * 1 * 1 * 4  # layers * heads * hh * k_dim
        n_v = 1 * 1 * 1 * 4
        n_a = 1 * 1
        n_b = 1 * 1 * 1
        k = [((seed + i) % 7 - 3) * 0.1 for i in range(n_k)]
        v = [((seed + i) % 5 - 2) * 0.2 for i in range(n_v)]
        alpha = [0.9 + (seed % 3) * 0.03]
        beta = [0.1 + (seed % 4) * 0.05 for _ in range(n_b)]
        return k, v, alpha, beta

    def test_state_bytes_positive(self) -> None:
        self.assertGreater(self.ring.state_bytes, 0)
        self.assertGreater(self.ring.delta_slot_bytes, 0)
        self.assertGreater(self.ring.total_ram_bytes, 0)

    def test_begin_and_commit_fast_path(self) -> None:
        state = bytearray(self.ring.state_bytes)
        # Initialize with pattern
        for i in range(len(state)):
            state[i] = i % 256

        rc = self.ring.begin_spec_step(bytes(state))
        self.assertEqual(rc, 0)

        # Record K=2 drafts
        for slot in range(2):
            k, v, a, b = self._make_deltas(slot)
            rc = self.ring.record_draft_delta(slot, k, v, a, b)
            self.assertEqual(rc, 0)

        # Commit with all accepted (fast path: a == K)
        rc, ms = self.ring.commit_or_rollback(state, n_accepted=2, k_drafted=2)
        self.assertEqual(rc, 0)

        stats = self.ring.stats()
        self.assertEqual(stats["spec_steps_begun"], 1)
        self.assertEqual(stats["fast_path_commits"], 1)

    def test_rollback_zero_accept(self) -> None:
        state = bytearray(self.ring.state_bytes)
        for i in range(len(state)):
            state[i] = (i * 7) % 256
        original = bytes(state)

        self.ring.begin_spec_step(bytes(state))
        for slot in range(2):
            k, v, a, b = self._make_deltas(slot + 10)
            self.ring.record_draft_delta(slot, k, v, a, b)

        # Roll back with 0 accepted -> state should be restored to anchor
        rc, ms = self.ring.commit_or_rollback(state, n_accepted=0, k_drafted=2)
        self.assertEqual(rc, 0)
        self.assertEqual(bytes(state), original)

        stats = self.ring.stats()
        self.assertEqual(stats["rollbacks"], 1)
        self.assertEqual(stats["rollback_zero_accept"], 1)

    def test_step_and_record_advances_state(self) -> None:
        state = bytearray(self.ring.state_bytes)
        for i in range(len(state)):
            state[i] = 0

        self.ring.begin_spec_step(bytes(state))
        k, v, a, b = self._make_deltas(42)
        rc = self.ring.step_and_record(state, k, v, a, b)
        self.assertEqual(rc, 0)
        # State should have changed (non-zero somewhere)
        self.assertTrue(any(b != 0 for b in state))

    def test_apply_direct_matches_step_and_record(self) -> None:
        """0-ULP parity: direct step == step_and_record result."""
        state1 = bytearray(self.ring.state_bytes)
        state2 = bytearray(self.ring.state_bytes)
        for i in range(len(state1)):
            state1[i] = (i * 13) % 256
            state2[i] = (i * 13) % 256

        k, v, a, b = self._make_deltas(99)

        # Path 1: apply_direct
        self.ring.apply_step_direct(state1, k, v, a, b)

        # Path 2: step_and_record (also records into ring)
        self.ring.begin_spec_step(bytes(state2))
        self.ring.step_and_record(state2, k, v, a, b)

        # Both should produce identical state (0-ULP)
        self.assertEqual(bytes(state1), bytes(state2))

    def test_stats_accumulate(self) -> None:
        state = bytearray(self.ring.state_bytes)
        self.ring.begin_spec_step(bytes(state))
        stats = self.ring.stats()
        self.assertEqual(stats["spec_steps_begun"], 1)
        self.assertGreater(stats["anchor_bytes"], 0)


# ---------------------------------------------------------------------------
# Unified engine
# ---------------------------------------------------------------------------


class TestUnifiedEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = UnifiedEngine(
            backend="mock",
            backend_config=MockBackendConfig(prefill_tok_s=1e9, decode_tok_s=1e9),
        )

    def tearDown(self) -> None:
        self.engine.close()

    def test_health_snapshot(self) -> None:
        h = self.engine.health_snapshot()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["model_id"], MODEL_ID)
        self.assertIn("vm_rss_gib", h)
        self.assertIn("vm_swap_kib", h)
        self.assertTrue(h["rss_within_cap"])

    def test_metrics_snapshot(self) -> None:
        m = self.engine.metrics_snapshot()
        self.assertIn("memory", m)
        self.assertIn("requests", m)
        self.assertIn("backend_totals", m)
        self.assertIn("components", m)

    def test_chat_completion_non_streaming(self) -> None:
        resp, stats = self.engine.chat_completion(
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=8,
        )
        self.assertEqual(resp["object"], "chat.completion")
        self.assertIn("choices", resp)
        self.assertIn("usage", resp)
        self.assertIn("nc16_stats", resp)
        self.assertEqual(len(resp["choices"]), 1)
        self.assertIn("message", resp["choices"][0])
        self.assertIn("finish_reason", resp["choices"][0])

    def test_chat_completion_deterministic(self) -> None:
        msgs = [{"role": "user", "content": "determinism"}]
        r1, _ = self.engine.chat_completion(messages=msgs, max_tokens=16)
        r2, _ = self.engine.chat_completion(messages=msgs, max_tokens=16)
        c1 = r1["choices"][0]["message"].get("content") or ""
        c2 = r2["choices"][0]["message"].get("content") or ""
        self.assertEqual(c1, c2)

    def test_chat_completion_streaming(self) -> None:
        chunks = list(self.engine.chat_completion_stream(
            messages=[{"role": "user", "content": "stream test"}],
            max_tokens=8,
        ))
        self.assertGreater(len(chunks), 0)
        # First chunk is role delta
        self.assertTrue(chunks[0].startswith("data: "))
        # Last chunk is [DONE]
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        # Parse all chunks as valid SSE
        for chunk in chunks:
            self.assertTrue(chunk.startswith("data: "))
            self.assertTrue(chunk.endswith("\n\n"))

    def test_chat_completion_with_tools(self) -> None:
        resp, _ = self.engine.chat_completion(
            messages=[{"role": "user", "content": "use a tool"}],
            max_tokens=8,
            tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
        )
        self.assertIn("choices", resp)

    def test_chat_completion_with_stop(self) -> None:
        resp, _ = self.engine.chat_completion(
            messages=[{"role": "user", "content": "stop test"}],
            max_tokens=16,
            stop=["<tok_"],
        )
        self.assertIn("choices", resp)

    def test_chat_completion_with_seed(self) -> None:
        msgs = [{"role": "user", "content": "seeded"}]
        r1, _ = self.engine.chat_completion(messages=msgs, max_tokens=8, seed=111)
        r2, _ = self.engine.chat_completion(messages=msgs, max_tokens=8, seed=222)
        c1 = r1["choices"][0]["message"].get("content") or ""
        c2 = r2["choices"][0]["message"].get("content") or ""
        self.assertNotEqual(c1, c2)

    def test_prefix_cache_across_turns(self) -> None:
        shared = "shared context " * 50
        # Turn 1
        self.engine.chat_completion(
            messages=[
                {"role": "system", "content": shared},
                {"role": "user", "content": "q1"},
            ],
            max_tokens=4,
        )
        # Turn 2 (same system prompt)
        _, stats2 = self.engine.chat_completion(
            messages=[
                {"role": "system", "content": shared},
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
            max_tokens=4,
        )
        self.assertGreater(stats2.cached_tokens, 0)

    def test_telemetry_recorded(self) -> None:
        self.engine.chat_completion(
            messages=[{"role": "user", "content": "tel"}],
            max_tokens=4,
        )
        m = self.engine.metrics_snapshot()
        self.assertGreater(m["requests"]["total_requests"], 0)

    def test_active_requests_tracking(self) -> None:
        self.assertEqual(self.engine.active_requests, 0)
        self.engine.chat_completion(
            messages=[{"role": "user", "content": "track"}],
            max_tokens=4,
        )
        self.assertEqual(self.engine.active_requests, 0)
        self.assertGreater(self.engine.total_requests, 0)


# ---------------------------------------------------------------------------
# HTTP server integration
# ---------------------------------------------------------------------------


class TestHttpServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = UnifiedEngine(
            backend="mock",
            backend_config=MockBackendConfig(prefill_tok_s=1e9, decode_tok_s=1e9),
        )
        cls.server = create_server(cls.engine, host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        cls.thread.start()
        time.sleep(0.2)
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2.0)
        cls.engine.close()

    def _get(self, path: str) -> tuple[bool, any]:
        try:
            with urllib.request.urlopen(f"{self.base}{path}", timeout=5) as r:
                return True, json.loads(r.read())
        except Exception as exc:
            return False, str(exc)

    def _post(self, path: str, payload: dict) -> tuple[bool, any]:
        try:
            req = urllib.request.Request(
                f"{self.base}{path}",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                return True, json.loads(r.read())
        except Exception as exc:
            return False, str(exc)

    def test_health_endpoint(self) -> None:
        ok, data = self._get("/health")
        self.assertTrue(ok)
        self.assertEqual(data["status"], "ok")

    def test_models_endpoint(self) -> None:
        ok, data = self._get("/v1/models")
        self.assertTrue(ok)
        self.assertEqual(data["object"], "list")
        self.assertGreater(len(data["data"]), 0)
        self.assertEqual(data["data"][0]["id"], MODEL_ID)

    def test_metrics_endpoint(self) -> None:
        ok, data = self._get("/metrics")
        self.assertTrue(ok)
        self.assertIn("memory", data)
        self.assertIn("requests", data)

    def test_chat_completions_non_streaming(self) -> None:
        ok, data = self._post("/v1/chat/completions", {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "http test"}],
            "max_tokens": 8,
        })
        self.assertTrue(ok)
        self.assertEqual(data["object"], "chat.completion")
        self.assertIn("choices", data)

    def test_chat_completions_empty_messages_rejected(self) -> None:
        ok, data = self._post("/v1/chat/completions", {
            "model": MODEL_ID,
            "messages": [],
        })
        self.assertFalse(ok)  # Should be a 400 error

    def test_chat_completions_sse_streaming(self) -> None:
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            data=json.dumps({
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": "sse test"}],
                "max_tokens": 8,
                "stream": True,
            }).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        chunks = []
        done = False
        with urllib.request.urlopen(req, timeout=10) as r:
            for raw_line in r:
                line = raw_line.decode().strip()
                if line.startswith("data:"):
                    d = line[5:].strip()
                    if d == "[DONE]":
                        done = True
                        break
                    chunks.append(json.loads(d))
        self.assertTrue(done)
        self.assertGreater(len(chunks), 0)

    def test_404_on_unknown_path(self) -> None:
        ok, _ = self._get("/nonexistent")
        self.assertFalse(ok)

    def test_404_on_unknown_post(self) -> None:
        ok, _ = self._post("/v1/unknown", {})
        self.assertFalse(ok)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


class TestCliArgs(unittest.TestCase):
    def test_default_args(self) -> None:
        args = parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8080)
        self.assertEqual(args.backend, "mock")
        self.assertFalse(args.cli)

    def test_backend_ctypes(self) -> None:
        args = parse_args(["--backend", "ctypes"])
        self.assertEqual(args.backend, "ctypes")

    def test_cli_flag(self) -> None:
        args = parse_args(["--cli"])
        self.assertTrue(args.cli)

    def test_custom_port(self) -> None:
        args = parse_args(["--port", "9999"])
        self.assertEqual(args.port, 9999)

    def test_no_radix_cache(self) -> None:
        args = parse_args(["--no-radix-cache"])
        self.assertTrue(args.no_radix_cache)

    def test_rss_cap(self) -> None:
        args = parse_args(["--max-rss-gib", "8.0"])
        self.assertEqual(args.max_rss_gib, 8.0)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    unittest.main(verbosity=2)
