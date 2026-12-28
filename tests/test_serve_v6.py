#!/usr/bin/env python3
"""cpu-only mock-engine integration tests for the nemochtonk-16g serve v6 stack.

covers: sse streaming framing, client abort recovery (the single decode lock
never wedges), tool calls (json + native tekken formats, streaming +
non-streaming), multi-turn prefix reuse + exact prefix invalidation,
/v1/stats telemetry, concurrent request queuing + 429, error codes
(400/404/405/413/429/503), graceful shutdown (in-process + subprocess
sigterm/sigint), rss guard, cli parsing, output-parser parity, and a
/proc/self/fd scan proving zero gpu/npu device fds.

run: python3 tests/test_serve_v6.py -v
zero gpu/npu touch: never opens /dev/kfd, /dev/dri/*, /dev/accel/*.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serve import NemoChonkServer, ServerConfig, create_server
from serve.mock_engine import EOS_ID, EngineUnavailable, MockEngine, MockEngineConfig, MockTokenizer
from serve.server import _local_parse_assistant_output
from serve.telemetry import RssCapExceeded, RssGuard, read_rss_snapshot

SYSTEM_PROMPT = (
    "you are a repository assistant for the nemochtonk project. "
    "answer questions about the codebase precisely and concisely. "
    "always cite file paths when you reference code. "
) * 2

WEATHER_EMISSION = 'lets check.[TOOL_CALLS][{"name":"get_weather","arguments":{"city":"paris"}}]'
NATIVE_EMISSION = '[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"city":"paris"}'


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env() -> dict:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    return env


class ServerFixture:
    """in-process http server backed by a deterministic mock engine."""

    def __init__(self, mock_cfg=None, config=None, rss_guard=None):
        self.engine = MockEngine(mock_cfg or MockEngineConfig())
        self.config = config or ServerConfig()
        self.state = NemoChonkServer(
            self.engine, self.engine.tokenizer, config=self.config, rss_guard=rss_guard
        )
        self.httpd = create_server(self.state, host="127.0.0.1", port=0)
        self.port = int(self.httpd.server_address[1])
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        self.state.begin_drain()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.state.close()
        self.thread.join(timeout=5)

    # -- http helpers ----------------------------------------------------

    def get(self, path: str, timeout: float = 5.0):
        try:
            with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
                return r.status, dict(r.headers), json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            try:
                return e.code, dict(e.headers), json.loads(e.read().decode())
            finally:
                e.close()

    def post(self, path: str, payload, timeout: float = 15.0, raw: bytes = None):
        data = raw if raw is not None else json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base + path, data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, dict(r.headers), json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode()
                try:
                    return e.code, dict(e.headers), json.loads(body)
                except json.JSONDecodeError:
                    return e.code, dict(e.headers), body
            finally:
                e.close()

    def post_stream(self, path: str, payload, timeout: float = 15.0):
        """returns (status, headers, data_payloads, raw_body)."""
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base + path, data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            headers = dict(r.headers)
            raw = r.read().decode()
        payloads = []
        for block in raw.split("\n\n"):
            block = block.strip()
            if block.startswith("data: "):
                payloads.append(block[len("data: "):])
        return status, headers, payloads, raw

    def raw_post(self, path: str, payload, read_until: bytes = b"data: ", timeout: float = 5.0):
        """raw socket post; reads until read_until appears; returns (sock, bytes)."""
        body = json.dumps(payload).encode()
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
        head = (
            f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode()
        sock.sendall(head + body)
        sock.settimeout(timeout)
        data = b""
        while read_until not in data and len(data) < (1 << 20):
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        return sock, data


def _wait_for(predicate, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class FixtureTestCase(unittest.TestCase):
    mock_cfg = None
    config = None
    rss_guard = None

    def setUp(self):
        self.fx = ServerFixture(mock_cfg=self.mock_cfg, config=self.config, rss_guard=self.rss_guard)
        self.addCleanup(self.fx.close)

    @property
    def state(self):
        return self.fx.state

    @property
    def engine(self):
        return self.fx.engine


# ---------------------------------------------------------------------------
# models / health / routing
# ---------------------------------------------------------------------------


class TestModelsHealthRouting(FixtureTestCase):
    def test_models_shape(self):
        status, _, body = self.fx.get("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "list")
        self.assertEqual(len(body["data"]), 1)
        model = body["data"][0]
        self.assertEqual(model["id"], self.state.config.model_id)
        self.assertEqual(model["object"], "model")
        self.assertEqual(model["owned_by"], "nemochonk-16g")
        self.assertIsInstance(model["created"], int)
        self.assertGreater(model["max_model_len"], 0)

    def test_health_shape(self):
        status, _, body = self.fx.get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["rss_cap_gib"], 16.0)
        self.assertEqual(body["archive_version"], "v6")
        self.assertEqual(body["prefill_backend"], "npu")
        self.assertEqual(body["active_requests"], 0)
        self.assertGreater(body["vm_rss_gib"], 0)
        self.assertGreater(body["peak_rss_gib"], 0)
        self.assertLessEqual(body["peak_rss_gib"], 16.0)
        self.assertTrue(body["rss_within_cap"])
        self.assertIn("version", body)

    def test_unknown_path_404(self):
        status, _, body = self.fx.get("/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", body)
        status, _, body = self.fx.post("/nope", {"messages": []})
        self.assertEqual(status, 404)
        self.assertIn("error", body)

    def test_method_not_allowed(self):
        status, headers, _ = self.fx.get("/v1/chat/completions")
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "POST")
        status, headers, _ = self.fx.post("/health", {})
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "GET")
        req = urllib.request.Request(self.fx.base + "/v1/models", method="PUT")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 405)
        ctx.exception.close()


# ---------------------------------------------------------------------------
# chat completions (non-streaming)
# ---------------------------------------------------------------------------


class TestChatNonStreaming(FixtureTestCase):
    def test_usage_and_finish_length(self):
        messages = [{"role": "user", "content": "hi there"}]
        status, _, body = self.fx.post(
            "/v1/chat/completions", {"messages": messages, "max_tokens": 4}
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "chat.completion")
        expected_prompt = len(self.engine.tokenizer.format_chat(messages=messages, add_generation_prompt=True))
        usage = body["usage"]
        self.assertEqual(usage["prompt_tokens"], expected_prompt)
        self.assertEqual(usage["completion_tokens"], 4)
        self.assertEqual(usage["total_tokens"], expected_prompt + 4)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertTrue(choice["message"]["content"])
        xnm = body["x_nemochonk"]
        self.assertEqual(xnm["archive_version"], "v6")
        self.assertEqual(xnm["prefill_backend"], "npu")
        self.assertEqual(xnm["gpu_submits"], 0)
        self.assertGreater(xnm["peak_rss_gib"], 0)
        self.assertTrue(xnm["request_id"].startswith("chatcmpl-"))

    def test_stop_on_eos(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"hello": "hi"}))
        self.addCleanup(fx.close)
        status, _, body = fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64},
        )
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "hi")
        expected_completion = len(fx.engine.tokenizer.encode("hi", add_bos=False))
        self.assertEqual(body["usage"]["completion_tokens"], expected_completion)

    def test_stop_strings_truncate(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"hello": "abcXYZdef"}))
        self.addCleanup(fx.close)
        status, _, body = fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64, "stop": ["XYZ"]},
        )
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "abc")

    def test_max_tokens_clamped_to_one(self):
        status, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["usage"]["completion_tokens"], 1)

    def test_invalid_max_tokens_400(self):
        status, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "abc"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["type"], "invalid_request_error")

    def test_seed_determinism(self):
        payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "seed": 7}
        _, _, a = self.fx.post("/v1/chat/completions", payload)
        _, _, b = self.fx.post("/v1/chat/completions", payload)
        self.assertEqual(a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"])
        payload2 = dict(payload, seed=8)
        _, _, c = self.fx.post("/v1/chat/completions", payload2)
        self.assertNotEqual(
            a["choices"][0]["message"]["content"], c["choices"][0]["message"]["content"]
        )


# ---------------------------------------------------------------------------
# sse streaming
# ---------------------------------------------------------------------------


class TestStreamingSSE(FixtureTestCase):
    def test_sse_framing_and_done(self):
        payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True}
        sock, data = self.fx.raw_post("/v1/chat/completions", payload, read_until=b"\r\n\r\n")
        # read the rest of the response until the server closes the connection
        sock.settimeout(5)
        while True:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            data += chunk
        sock.close()
        text = data.decode()
        head, _, body = text.partition("\r\n\r\n")
        self.assertIn("200", head.split("\r\n")[0])
        self.assertIn("text/event-stream", head.lower())
        self.assertTrue(body.endswith("data: [DONE]\n\n"), repr(body[-40:]))
        blocks = [b for b in body.split("\n\n") if b.strip()]
        self.assertTrue(all(b.startswith("data: ") for b in blocks))
        payloads = [b[len("data: "):] for b in blocks]
        self.assertEqual(payloads[-1], "[DONE]")
        first = json.loads(payloads[0])
        self.assertEqual(first["object"], "chat.completion.chunk")
        self.assertEqual(first["choices"][0]["delta"]["role"], "assistant")
        final = json.loads(payloads[-2])
        self.assertIn("usage", final)
        self.assertEqual(final["usage"]["completion_tokens"], 3)
        self.assertIn(final["choices"][0]["finish_reason"], ("length", "stop", "tool_calls"))

    def test_sse_matches_nonstreaming_content(self):
        messages = [{"role": "user", "content": "hi there"}]
        _, _, nonstream = self.fx.post(
            "/v1/chat/completions", {"messages": messages, "max_tokens": 5}
        )
        status, headers, payloads, _ = self.fx.post_stream(
            "/v1/chat/completions", {"messages": messages, "max_tokens": 5, "stream": True}
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        self.assertEqual(payloads[-1], "[DONE]")
        streamed = ""
        for p in payloads[:-1]:
            chunk = json.loads(p)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                streamed += delta["content"]
        self.assertEqual(streamed, nonstream["choices"][0]["message"]["content"])
        final = json.loads(payloads[-2])
        self.assertEqual(final["usage"], nonstream["usage"])

    def test_sse_tool_calls_delta_and_suppression(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"weather": WEATHER_EMISSION}))
        self.addCleanup(fx.close)
        status, _, payloads, _ = fx.post_stream(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "what is the weather in paris?"}],
             "max_tokens": 64, "stream": True},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payloads[-1], "[DONE]")
        tool_delta = None
        streamed_content = ""
        for p in payloads[:-1]:
            chunk = json.loads(p)
            delta = chunk["choices"][0]["delta"]
            if "tool_calls" in delta:
                tool_delta = delta["tool_calls"]
            if "content" in delta:
                streamed_content += delta["content"]
                self.assertNotIn("[TOOL_CALLS]", delta["content"])
        self.assertIsNotNone(tool_delta, "no tool_calls delta in stream")
        self.assertEqual(tool_delta[0]["function"]["name"], "get_weather")
        self.assertEqual(streamed_content, "lets check.")
        final = json.loads(payloads[-2])
        self.assertEqual(final["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("x_nemochonk", final)


REASON_EMISSION = "[THINK]secret thoughts[/THINK]visible answer"


class TestReasoningSplit(FixtureTestCase):
    """A [THINK] block must be reported as reasoning_content, never as content.

    Regression: streaming used to decode deltas with skip_special_tokens=True,
    which stripped the [THINK]/[/THINK] markers while the reasoning text between
    them survived as ordinary tokens. The chain-of-thought therefore streamed
    out as visible content with its delimiters removed, and reasoning_content
    was never populated on the streaming path at all.
    """

    mock_cfg = MockEngineConfig(script={"REASON-NOW": REASON_EMISSION})

    def test_nonstreaming_splits_reasoning_from_content(self):
        status, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "REASON-NOW"}], "max_tokens": 32},
        )
        self.assertEqual(status, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg.get("reasoning_content"), "secret thoughts")
        self.assertEqual(msg.get("content"), "visible answer")

    def test_streaming_splits_reasoning_from_content(self):
        status, _, payloads, _ = self.fx.post_stream(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "REASON-NOW"}],
             "max_tokens": 32, "stream": True},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payloads[-1], "[DONE]")
        reasoning = ""
        content = ""
        for p in payloads[:-1]:
            delta = json.loads(p)["choices"][0].get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning += delta["reasoning_content"]
            if delta.get("content"):
                content += delta["content"]
        self.assertEqual(reasoning, "secret thoughts")
        self.assertEqual(content, "visible answer")
        # the markers themselves must never leak into either channel
        self.assertNotIn("[THINK]", reasoning + content)
        self.assertNotIn("[/THINK]", reasoning + content)

    def test_streaming_reasoning_matches_nonstreaming(self):
        _, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "REASON-NOW"}], "max_tokens": 32},
        )
        _, _, payloads, _ = self.fx.post_stream(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "REASON-NOW"}],
             "max_tokens": 32, "stream": True},
        )
        msg = body["choices"][0]["message"]
        reasoning = ""
        content = ""
        for p in payloads[:-1]:
            delta = json.loads(p)["choices"][0].get("delta") or {}
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
        self.assertEqual(reasoning, msg.get("reasoning_content") or "")
        self.assertEqual(content, msg.get("content") or "")

    def test_quoted_think_in_prose_never_hijacks_content(self):
        """Ordinary prose quoting literal '[THINK]' (non-special tokens) stays in content."""

        class QuotedThinkEngine(MockEngine):
            def _emission_plan(self, prompt_ids, max_tokens, seed):
                # allow_special=False encodes literal "[THINK]" as ordinary BPE tokens
                ids = self.tokenizer.encode(
                    'in docs we write "[THINK]" and "[/THINK]" literally',
                    add_bos=False,
                    allow_special=False,
                )
                return (ids + [EOS_ID])[:max_tokens]

        engine = QuotedThinkEngine(MockEngineConfig())
        state = NemoChonkServer(engine, engine.tokenizer, config=ServerConfig())
        httpd = create_server(state, host="127.0.0.1", port=0)
        port = int(httpd.server_address[1])
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        th.start()
        try:
            # Non-streaming
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "quote think"}],
                    "max_tokens": 64,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                body = json.loads(r.read().decode())
            msg = body["choices"][0]["message"]
            self.assertEqual(
                msg["content"], 'in docs we write "[THINK]" and "[/THINK]" literally'
            )
            self.assertIsNone(msg.get("reasoning_content"))

            # Streaming
            req_s = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "quote think"}],
                    "max_tokens": 64,
                    "stream": True,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_s, timeout=10) as r:
                raw = r.read().decode()
            reasoning = ""
            content = ""
            for blk in raw.split("\n\n"):
                blk = blk.strip()
                if blk.startswith("data: ") and blk != "data: [DONE]":
                    delta = json.loads(blk[6:])["choices"][0].get("delta") or {}
                    reasoning += delta.get("reasoning_content") or ""
                    content += delta.get("content") or ""
            self.assertEqual(reasoning, "")
            self.assertEqual(
                content, 'in docs we write "[THINK]" and "[/THINK]" literally'
            )
        finally:
            state.begin_drain()
            httpd.shutdown()
            httpd.server_close()
            state.close()
            th.join(timeout=5)

    def test_tool_calls_inside_reasoning_does_not_suppress_content(self):
        """[TOOL_CALLS] inside [THINK]...[/THINK] (literal OR special token) never hides content."""
        # Test both special token ID 9 inside think AND ordinary text "[TOOL_CALLS]" inside think
        fx = ServerFixture(
            mock_cfg=MockEngineConfig(
                script={
                    "TC-IN-THINK": "[THINK]maybe [TOOL_CALLS]foo later[/THINK]visible reply"
                }
            )
        )
        self.addCleanup(fx.close)
        # Non-streaming
        status, _, body = fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "TC-IN-THINK"}], "max_tokens": 64},
        )
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "visible reply")
        self.assertNotIn("tool_calls", choice["message"])
        self.assertIn("maybe", choice["message"]["reasoning_content"])

        # Streaming
        status, _, payloads, _ = fx.post_stream(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "TC-IN-THINK"}],
             "max_tokens": 64, "stream": True},
        )
        self.assertEqual(status, 200)
        reasoning = ""
        content = ""
        for p in payloads[:-1]:
            delta = json.loads(p)["choices"][0].get("delta") or {}
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            self.assertNotIn("tool_calls", delta)
        self.assertEqual(content, "visible reply")
        self.assertIn("maybe", reasoning)

    def test_preopened_think_in_prompt_routes_initial_tokens_to_reasoning(self):
        """If chat template pre-opens [THINK] in prompt_ids, generation starts in reasoning."""

        class PreOpenThinkTokenizer(MockTokenizer):
            def format_chat(self, messages, tools=None, add_generation_prompt=True, reasoning_effort=None):
                ids = super().format_chat(
                    messages=messages,
                    tools=tools,
                    add_generation_prompt=add_generation_prompt,
                    reasoning_effort=reasoning_effort,
                )
                if add_generation_prompt:
                    ids.append(self.special_str_to_id["[THINK]"])
                return ids

        tok = PreOpenThinkTokenizer()
        engine = MockEngine(
            MockEngineConfig(script={"PREOPEN": "inner thought[/THINK]final answer"}),
            tokenizer=tok,
        )
        state = NemoChonkServer(engine, tok, config=ServerConfig())
        httpd = create_server(state, host="127.0.0.1", port=0)
        port = int(httpd.server_address[1])
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        th.start()
        try:
            # Non-streaming
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "PREOPEN"}],
                    "max_tokens": 64,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                body = json.loads(r.read().decode())
            msg = body["choices"][0]["message"]
            self.assertEqual(msg.get("reasoning_content"), "inner thought")
            self.assertEqual(msg.get("content"), "final answer")

            # Streaming
            req_s = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "PREOPEN"}],
                    "max_tokens": 64,
                    "stream": True,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_s, timeout=10) as r:
                raw = r.read().decode()
            reasoning = ""
            content = ""
            for blk in raw.split("\n\n"):
                blk = blk.strip()
                if blk.startswith("data: ") and blk != "data: [DONE]":
                    delta = json.loads(blk[6:])["choices"][0].get("delta") or {}
                    reasoning += delta.get("reasoning_content") or ""
                    content += delta.get("content") or ""
            self.assertEqual(reasoning, "inner thought")
            self.assertEqual(content, "final answer")
        finally:
            state.begin_drain()
            httpd.shutdown()
            httpd.server_close()
            state.close()
            th.join(timeout=5)


# ---------------------------------------------------------------------------
# tool calls + output parsing
# ---------------------------------------------------------------------------


class TestToolCalls(FixtureTestCase):
    def test_tool_calls_json_format(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"weather": WEATHER_EMISSION}))
        self.addCleanup(fx.close)
        status, _, body = fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "what is the weather in paris?"}],
             "max_tokens": 64},
        )
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertEqual(msg["content"], "lets check.")
        tcs = msg["tool_calls"]
        self.assertEqual(len(tcs), 1)
        tc = tcs[0]
        self.assertEqual(tc["index"], 0)
        self.assertEqual(tc["type"], "function")
        self.assertTrue(tc["id"].startswith("call_"))
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "paris"})

    def test_tool_calls_native_tekken_format(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"weather": NATIVE_EMISSION}))
        self.addCleanup(fx.close)
        status, _, body = fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "weather?"}], "max_tokens": 64},
        )
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        tc = choice["message"]["tool_calls"][0]
        self.assertEqual(tc["id"], "abc123")
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(tc["function"]["arguments"], '{"city":"paris"}')

    def test_reasoning_content(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"think": "[THINK]hmm[/THINK]answer"}))
        self.addCleanup(fx.close)
        status, _, body = fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "think hard"}], "max_tokens": 64},
        )
        self.assertEqual(status, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "hmm")
        self.assertEqual(msg["content"], "answer")

    def test_parser_parity_with_engine(self):
        from engine.tokenizer import parse_assistant_output as engine_parse

        samples = [
            "Hello there",
            'Let me check.[TOOL_CALLS][{"name":"get_weather","arguments":{"city":"paris"}}]',
            "[THINK]hmm[/THINK]answer",
            '[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"city":"paris"}',
            "plain text no markers",
        ]
        for s in samples:
            with self.subTest(sample=s[:40]):
                c1, r1, t1 = _local_parse_assistant_output(s)
                c2, r2, t2 = engine_parse(s)
                self.assertEqual(c1, c2)
                self.assertEqual(r1, r2)
                self.assertEqual([t["function"]["name"] for t in t1],
                                 [t["function"]["name"] for t in t2])
                self.assertEqual([t["function"]["arguments"] for t in t1],
                                 [t["function"]["arguments"] for t in t2])


# ---------------------------------------------------------------------------
# text completions
# ---------------------------------------------------------------------------


class TestTextCompletions(FixtureTestCase):
    def test_text_nonstreaming(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"hello": "hi there"}))
        self.addCleanup(fx.close)
        status, _, body = fx.post("/v1/completions", {"prompt": "hello world", "max_tokens": 32})
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "text_completion")
        choice = body["choices"][0]
        self.assertEqual(choice["text"], "hi there")
        self.assertEqual(choice["finish_reason"], "stop")
        expected_prompt = len(fx.engine.tokenizer.encode("hello world"))
        self.assertEqual(body["usage"]["prompt_tokens"], expected_prompt)
        self.assertEqual(
            body["usage"]["completion_tokens"],
            len(fx.engine.tokenizer.encode("hi there", add_bos=False)),
        )
        self.assertTrue(body["id"].startswith("cmpl-"))

    def test_text_streaming(self):
        fx = ServerFixture(mock_cfg=MockEngineConfig(script={"hello": "hi there"}))
        self.addCleanup(fx.close)
        status, headers, payloads, _ = fx.post_stream(
            "/v1/completions", {"prompt": "hello world", "max_tokens": 32, "stream": True}
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        self.assertEqual(payloads[-1], "[DONE]")
        chunks = [json.loads(p) for p in payloads[:-1]]
        self.assertTrue(all(c["object"] == "text_completion" for c in chunks))
        text = "".join(c["choices"][0].get("text", "") for c in chunks)
        self.assertEqual(text, "hi there")
        self.assertIn("usage", chunks[-1])

    def test_text_missing_prompt_400(self):
        for payload in ({}, {"prompt": ""}, {"prompt": 123}):
            with self.subTest(payload=payload):
                status, _, body = self.fx.post("/v1/completions", payload)
                self.assertEqual(status, 400)
                self.assertIn("error", body)


# ---------------------------------------------------------------------------
# error codes
# ---------------------------------------------------------------------------


class TestErrors(FixtureTestCase):
    def test_invalid_json_400(self):
        status, _, body = self.fx.post("/v1/chat/completions", None, raw=b"{not json")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["type"], "invalid_request_error")

    def test_empty_messages_400(self):
        for payload in ({"messages": []}, {"messages": "x"}, {"messages": [{"content": "hi"}]},
                        {"messages": [{"role": 1, "content": "hi"}]}):
            with self.subTest(payload=payload):
                status, _, body = self.fx.post("/v1/chat/completions", payload)
                self.assertEqual(status, 400)
                self.assertIn("error", body)

    def test_body_too_large_413(self):
        # the server rejects on Content-Length before reading the body, so the
        # client must not still be sending: use a raw socket and send headers only.
        body_len = (1 << 20) + 128
        sock = socket.create_connection(("127.0.0.1", self.fx.port), timeout=5)
        head = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\nContent-Length: {body_len}\r\n\r\n"
        ).encode()
        sock.sendall(head)
        sock.settimeout(5)
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        sock.close()
        status_line = data.split(b"\r\n", 1)[0].decode()
        self.assertIn("413", status_line)

    def test_engine_closed_503(self):
        self.engine.close()
        status, headers, body = self.fx.post(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertIn("Retry-After", headers)

    def test_draining_503(self):
        self.state.begin_drain()
        status, headers, body = self.fx.post(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 503)
        self.assertIn("Retry-After", headers)
        hstatus, _, health = self.fx.get("/health")
        self.assertEqual(hstatus, 503)
        self.assertEqual(health["status"], "shutting_down")


class TestRssCapError(FixtureTestCase):
    rss_guard = RssGuard(cap_gib=1e-9)  # any real rss exceeds this cap

    def test_rss_cap_violation_503(self):
        status, _, body = self.fx.post(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["type"], "rss_cap_exceeded")
        hstatus, _, health = self.fx.get("/health")
        self.assertEqual(hstatus, 503)
        self.assertEqual(health["status"], "degraded")
        self.assertFalse(health["rss_within_cap"])


# ---------------------------------------------------------------------------
# concurrency, queuing, 429
# ---------------------------------------------------------------------------


class TestConcurrencyQueuing(FixtureTestCase):
    mock_cfg = MockEngineConfig(token_delay_s=0.03)
    config = ServerConfig(queue_slots=1, queue_timeout_s=10.0)

    def test_concurrent_requests_serialize_on_decode_lock(self):
        results = {}

        def worker(name):
            results[name] = self.fx.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": f"hi {name}"}], "max_tokens": 20},
                timeout=30,
            )

        threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(results["a"][0], 200)
        self.assertEqual(results["b"][0], 200)
        self.assertEqual(self.engine.max_concurrent, 1, "decode lock did not serialize generation")
        self.assertTrue(_wait_for(lambda: self.state.active_requests == 0, timeout=5))

    def test_queue_full_returns_429(self):
        results = {}

        def slow_stream():
            results["a"] = self.fx.post_stream(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "slow"}], "max_tokens": 60, "stream": True},
                timeout=30,
            )

        def queued():
            results["b"] = self.fx.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "queued"}], "max_tokens": 5},
                timeout=30,
            )

        ta = threading.Thread(target=slow_stream)
        ta.start()
        self.assertTrue(_wait_for(lambda: self.state._generating >= 1, timeout=5),
                        "request a never acquired the decode lock")
        tb = threading.Thread(target=queued)
        tb.start()
        self.assertTrue(_wait_for(lambda: self.state._waiters >= 1, timeout=5),
                        "request b never queued on the decode lock")
        # queue_slots=1 and one waiter already: request c must fail fast with 429
        status, headers, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "third"}], "max_tokens": 5},
            timeout=10,
        )
        self.assertEqual(status, 429)
        self.assertEqual(body["error"]["type"], "rate_limit_error")
        self.assertIn("Retry-After", headers)
        ta.join(timeout=30)
        tb.join(timeout=30)
        self.assertEqual(results["a"][0], 200)
        self.assertEqual(results["b"][0], 200)
        self.assertTrue(_wait_for(lambda: self.state.active_requests == 0, timeout=5))


class TestQueueTimeout(FixtureTestCase):
    mock_cfg = MockEngineConfig(token_delay_s=0.03)
    config = ServerConfig(queue_slots=4, queue_timeout_s=0.3)

    def test_queue_timeout_returns_429(self):
        results = {}

        def slow_stream():
            results["a"] = self.fx.post_stream(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "slow"}], "max_tokens": 60, "stream": True},
                timeout=30,
            )

        ta = threading.Thread(target=slow_stream)
        ta.start()
        self.assertTrue(_wait_for(lambda: self.state._generating >= 1, timeout=5))
        t0 = time.monotonic()
        status, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "waiter"}], "max_tokens": 5},
            timeout=15,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(status, 429)
        self.assertEqual(body["error"]["type"], "rate_limit_error")
        self.assertLess(elapsed, 5.0, "queue timeout took too long")
        ta.join(timeout=30)
        self.assertEqual(results["a"][0], 200)


# ---------------------------------------------------------------------------
# client abort recovery
# ---------------------------------------------------------------------------


class TestClientAbort(FixtureTestCase):
    mock_cfg = MockEngineConfig(token_delay_s=0.03)

    def test_abort_releases_decode_lock(self):
        payload = {"messages": [{"role": "user", "content": "long stream"}],
                   "max_tokens": 200, "stream": True}
        sock, data = self.fx.raw_post("/v1/chat/completions", payload, read_until=b"data: ")
        self.assertIn(b"data: ", data)
        # abrupt reset: linger(1, 0) sends RST on close
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()
        # the server must notice the disconnect and release everything
        self.assertTrue(
            _wait_for(lambda: self.state.active_requests == 0, timeout=5),
            "active_requests never returned to 0 after client abort",
        )
        self.assertTrue(
            _wait_for(lambda: self.engine.active_generations == 0, timeout=5),
            "engine generation never unwound after client abort",
        )
        # the decode lock must be free: a new request completes quickly
        t0 = time.monotonic()
        status, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "after abort"}], "max_tokens": 3},
            timeout=10,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(status, 200)
        self.assertEqual(body["usage"]["completion_tokens"], 3)
        self.assertLess(elapsed, 5.0, "decode lock appears wedged after client abort")
        _, _, stats = self.fx.get("/v1/stats")
        self.assertGreaterEqual(stats["total_aborted"], 1)

    def test_no_thread_leak_after_fixture_close(self):
        before = threading.active_count()
        fx = ServerFixture()
        status, _, _ = fx.post(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        )
        self.assertEqual(status, 200)
        fx.close()
        time.sleep(0.2)
        after = threading.active_count()
        self.assertEqual(before, after, f"thread leak: before={before} after={after}")


# ---------------------------------------------------------------------------
# prefix reuse + invalidation
# ---------------------------------------------------------------------------


class TestPrefixReuse(FixtureTestCase):
    def _messages(self):
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "summarize the readme"},
        ]

    def test_second_turn_reuses_prefix(self):
        messages = self._messages()
        payload = {"messages": messages, "max_tokens": 4}
        _, _, first = self.fx.post("/v1/chat/completions", payload)
        self.assertEqual(first["x_nemochonk"]["cached_tokens"], 0)
        self.assertEqual(first["x_nemochonk"]["prefix_matched_tokens"], 0)
        _, _, second = self.fx.post("/v1/chat/completions", payload)
        xnm = second["x_nemochonk"]
        self.assertGreater(xnm["cached_tokens"], 0, "second turn did not reuse the prefix")
        self.assertGreater(xnm["prefix_matched_tokens"], 0)
        self.assertEqual(
            second["usage"]["prompt_tokens_details"]["cached_tokens"], xnm["cached_tokens"]
        )
        _, _, stats = self.fx.get("/v1/stats")
        self.assertGreater(stats["cache_hit_pct"], 0)
        self.assertGreaterEqual(stats["prefix_cache"]["hits"], 1)

    def test_exact_prefix_invalidation(self):
        messages = self._messages()
        payload = {"messages": messages, "max_tokens": 4}
        self.fx.post("/v1/chat/completions", payload)
        _, _, second = self.fx.post("/v1/chat/completions", payload)
        self.assertGreater(second["x_nemochonk"]["cached_tokens"], 0)
        prompt_ids = self.engine.tokenizer.format_chat(messages=messages, add_generation_prompt=True)
        result = self.state.invalidate_prefix(prompt_ids[:12])
        self.assertGreaterEqual(result["hook_entries_removed"], 1)
        self.assertGreaterEqual(result["engine_entries_removed"], 1)
        _, _, third = self.fx.post("/v1/chat/completions", payload)
        self.assertEqual(third["x_nemochonk"]["cached_tokens"], 0,
                         "prefix cache was not invalidated")
        self.assertEqual(third["x_nemochonk"]["prefix_matched_tokens"], 0)

    def test_use_prefix_cache_false(self):
        messages = self._messages()
        payload = {"messages": messages, "max_tokens": 4, "use_prefix_cache": False}
        self.fx.post("/v1/chat/completions", payload)
        _, _, second = self.fx.post("/v1/chat/completions", payload)
        self.assertEqual(second["x_nemochonk"]["cached_tokens"], 0)
        self.assertEqual(second["x_nemochonk"]["prefix_matched_tokens"], 0)


# ---------------------------------------------------------------------------
# /v1/stats telemetry
# ---------------------------------------------------------------------------


class TestStatsTelemetry(FixtureTestCase):
    def test_required_fields_after_requests(self):
        self.fx.post("/v1/chat/completions",
                     {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        self.fx.post("/v1/chat/completions",
                     {"messages": [{"role": "user", "content": "spec"}], "max_tokens": 8,
                      "suffix_spec": True})
        status, _, stats = self.fx.get("/v1/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["archive_version"], "v6")
        self.assertEqual(stats["prefill_backend"], "npu")
        self.assertGreater(stats["prefill_tok_s"], 0)
        self.assertGreater(stats["decode_tok_s"], 0)
        self.assertGreater(stats["decode_ms_tok"], 0)
        self.assertIsInstance(stats["ssd_misses"], int)
        self.assertGreaterEqual(stats["ssd_misses"], 0)
        self.assertGreaterEqual(stats["cache_hit_pct"], 0.0)
        self.assertLessEqual(stats["cache_hit_pct"], 100.0)
        self.assertIsNotNone(stats["draft_al"], "draft_al missing after a speculative request")
        self.assertGreater(stats["draft_al"], 0)
        self.assertTrue(stats["speculative_active"])
        self.assertEqual(stats["gpu_submits"], 0, "cpu-only mock must report zero gpu submits")
        self.assertGreater(stats["peak_rss_gib"], 0)
        self.assertLessEqual(stats["peak_rss_gib"], 16.0)
        self.assertEqual(stats["active_requests"], 0)
        self.assertGreaterEqual(stats["total_requests"], 2)
        self.assertEqual(stats["rss"]["cap_gib"], 16.0)
        self.assertIn("prefix_cache", stats)
        self.assertIn("requests", stats)
        self.assertEqual(stats["object"], "nemochonk.stats")

    def test_draft_al_null_without_speculative(self):
        self.fx.post("/v1/chat/completions",
                     {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        _, _, stats = self.fx.get("/v1/stats")
        self.assertIsNone(stats["draft_al"])
        self.assertFalse(stats["speculative_active"])


class TestXNNemochonkDisabled(FixtureTestCase):
    config = ServerConfig(include_x_nemochonk=False)

    def test_no_x_nemochonk_in_response_or_stream(self):
        _, _, body = self.fx.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
        )
        self.assertNotIn("x_nemochonk", body)
        _, _, payloads, _ = self.fx.post_stream(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": True},
        )
        for p in payloads[:-1]:
            self.assertNotIn("x_nemochonk", json.loads(p))


# ---------------------------------------------------------------------------
# graceful shutdown
# ---------------------------------------------------------------------------


class TestGracefulShutdown(FixtureTestCase):
    def test_inprocess_drain_then_shutdown(self):
        self.state.begin_drain()
        status, _, _ = self.fx.post(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 503)
        self.fx.close()
        self.assertFalse(self.fx.thread.is_alive())
        self.assertTrue(self.state.closed)
        self.assertTrue(self.engine.closed)

    def _spawn_mock_server(self, port: int) -> subprocess.Popen:
        cmd = [sys.executable, "-m", "serve", "--mock", "--host", "127.0.0.1", "--port", str(port)]
        return subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=_clean_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    def _wait_ready(self, proc: subprocess.Popen, port: int, timeout: float = 20.0) -> dict:
        deadline = time.monotonic() + timeout
        base = f"http://127.0.0.1:{port}"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                self.fail(f"server exited early rc={proc.returncode}:\n{out}")
            try:
                with urllib.request.urlopen(base + "/health", timeout=1.0) as r:
                    if r.status == 200:
                        return json.loads(r.read().decode())
            except Exception:
                time.sleep(0.1)
        self.fail("server did not become ready in time")

    def test_subprocess_sigterm_clean_exit(self):
        port = _free_port()
        proc = self._spawn_mock_server(port)
        try:
            health = self._wait_ready(proc, port)
            self.assertEqual(health["status"], "ok")
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                models = json.loads(r.read().decode())
            self.assertEqual(models["data"][0]["id"], "nemochonk-nano-95b-a7b")
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                 "max_tokens": 3}).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                body = json.loads(r.read().decode())
            self.assertEqual(body["usage"]["completion_tokens"], 3)
            with urllib.request.urlopen(base + "/v1/stats", timeout=5) as r:
                stats = json.loads(r.read().decode())
            self.assertEqual(stats["archive_version"], "v6")
            self.assertEqual(stats["prefill_backend"], "npu")
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=15)
            self.assertEqual(rc, 0, f"sigterm exit rc={rc}")
            self.assertIsNotNone(proc.poll(), "stray process still running")
            with self.assertRaises(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=1.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_subprocess_sigint_clean_exit(self):
        port = _free_port()
        proc = self._spawn_mock_server(port)
        try:
            self._wait_ready(proc, port)
            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=15)
            self.assertEqual(rc, 0, f"sigint exit rc={rc}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_subprocess_help_and_bad_flag(self):
        env = _clean_env()
        help_run = subprocess.run(
            [sys.executable, "-m", "serve", "--help"], cwd=str(REPO_ROOT), env=env,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(help_run.returncode, 0)
        for flag in ("--nc16", "--drafter", "--prefill-backend", "--port", "--mock"):
            self.assertIn(flag, help_run.stdout)
        bad = subprocess.run(
            [sys.executable, "-m", "serve", "--prefill-backend", "bogus"],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(bad.returncode, 2)


# ---------------------------------------------------------------------------
# rss guard
# ---------------------------------------------------------------------------


class TestRssGuard(unittest.TestCase):
    def test_read_rss_snapshot(self):
        snap = read_rss_snapshot()
        self.assertGreater(snap.vm_rss_kib, 0)
        self.assertGreaterEqual(snap.vm_hwm_kib, snap.vm_rss_kib)
        self.assertGreater(snap.timestamp, 0)
        self.assertGreater(snap.vm_rss_gib, 0)

    def test_check_passes_under_cap(self):
        guard = RssGuard(cap_gib=16.0)
        snap = guard.check(tag="test")
        self.assertGreater(snap.vm_rss_gib, 0)

    def test_check_raises_over_cap(self):
        guard = RssGuard(cap_gib=1e-9)
        with self.assertRaises(RssCapExceeded) as ctx:
            guard.check(tag="test")
        self.assertIsInstance(ctx.exception, MemoryError)
        summary = guard.summary()
        self.assertFalse(summary["within_cap"])
        self.assertTrue(summary["violations"])

    def test_summary_and_background_thread(self):
        before = threading.active_count()
        guard = RssGuard(cap_gib=16.0, sample_interval_s=0.05)
        guard.start_background()
        time.sleep(0.15)
        guard.stop_background()
        summary = guard.summary()
        for key in ("cap_gib", "warn_gib", "peak_rss_gib", "peak_hwm_gib", "within_cap",
                    "swap_zero", "sample_count", "violations", "warnings"):
            self.assertIn(key, summary)
        self.assertTrue(summary["within_cap"])
        self.assertGreaterEqual(summary["sample_count"], 1)
        self.assertEqual(threading.active_count(), before, "rss guard thread leaked")

    def test_warn_callback_fires_once(self):
        calls = []
        guard = RssGuard(cap_gib=16.0, warn_gib=1e-9, on_warn=lambda snap: calls.append(snap))
        guard.sample()
        guard.sample()
        self.assertEqual(len(calls), 1, "warn callback should fire once per crossing")
        self.assertTrue(guard.summary()["warnings"])


# ---------------------------------------------------------------------------
# cli parsing + import safety
# ---------------------------------------------------------------------------


class TestCli(unittest.TestCase):
    def test_parse_defaults(self):
        from serve.__main__ import parse_args

        ns = parse_args([])
        self.assertEqual(ns.port, 8000)
        self.assertEqual(ns.host, "127.0.0.1")
        self.assertEqual(ns.prefill_backend, "npu")
        self.assertEqual(ns.drafter, "off")
        self.assertEqual(ns.backend, "loom_gpu")
        self.assertEqual(ns.max_rss_gib, 16.0)
        self.assertEqual(ns.warn_rss_gib, 14.0)
        self.assertEqual(ns.queue_slots, 4)
        self.assertFalse(ns.mock)
        self.assertTrue(str(ns.nc16).endswith(".nc16"))

    def test_maps(self):
        from serve.__main__ import DRAFTER_MAP, PREFILL_BACKEND_MAP

        # unified v6 tree: --drafter tlwu must select the native
        # draft_mode="tlwu" path (engine/tlwu_spec.py TlwuSpeculativeDriver +
        # generate_speculative). the legacy hybrid_dflash2 mode is disabled on
        # v6 archives (tlwu_spec V6_VERIFY_K_AUDIT: no multi-token verify-k
        # kernels), so mapping tlwu there would silently fall back to pure K=1.
        self.assertEqual(DRAFTER_MAP["tlwu"], "tlwu")
        self.assertEqual(DRAFTER_MAP["off"], "off")
        self.assertEqual(PREFILL_BACKEND_MAP, {"npu": "xdna", "gpu": "mock"})

    def test_parse_custom(self):
        from serve.__main__ import parse_args

        ns = parse_args([
            "--nc16", "/tmp/x.nc16", "--port", "9000", "--drafter", "tlwu",
            "--drafter-bin", "/tmp/b.bin", "--prefill-backend", "gpu", "--mock",
            "--queue-slots", "2", "--max-rss-gib", "12.5",
        ])
        self.assertEqual(str(ns.nc16), "/tmp/x.nc16")
        self.assertEqual(ns.port, 9000)
        self.assertEqual(ns.drafter, "tlwu")
        self.assertEqual(str(ns.drafter_bin), "/tmp/b.bin")
        self.assertEqual(ns.prefill_backend, "gpu")
        self.assertTrue(ns.mock)
        self.assertEqual(ns.queue_slots, 2)
        self.assertEqual(ns.max_rss_gib, 12.5)

    def test_import_safety_zero_gpu_npu_fds(self):
        code = (
            "import os\n"
            "import serve, serve.__main__, serve.server, serve.mock_engine, serve.telemetry\n"
            "from serve.mock_engine import MockEngine\n"
            "from serve import NemoChonkServer, ServerConfig\n"
            "e = MockEngine()\n"
            "s = NemoChonkServer(e, e.tokenizer, config=ServerConfig())\n"
            "bad = []\n"
            "for fd in os.listdir('/proc/self/fd'):\n"
            "    try:\n"
            "        t = os.readlink(f'/proc/self/fd/{fd}')\n"
            "    except OSError:\n"
            "        continue\n"
            "    if any(k in t for k in ('/dev/kfd', '/dev/dri', '/dev/accel')):\n"
            "        bad.append(t)\n"
            "assert not bad, bad\n"
            "print('FDCHECK OK')\n"
        )
        run = subprocess.run(
            [sys.executable, "-c", code], cwd=str(REPO_ROOT), env=_clean_env(),
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("FDCHECK OK", run.stdout)


# ---------------------------------------------------------------------------
# mock engine units
# ---------------------------------------------------------------------------


class TestMockEngine(unittest.TestCase):
    def test_tokenizer_roundtrip(self):
        tok = MockTokenizer()
        text = "hi [INST]yo[/INST] there [TOOL_CALLS]x"
        ids = tok.encode(text, add_bos=False)
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), text)

    def test_deterministic_generation(self):
        engine = MockEngine()
        prompt = engine.tokenizer.encode("hello world")
        a = [t for t, _ in engine.generate_stream(prompt, max_tokens=8)]
        b = [t for t, _ in engine.generate_stream(prompt, max_tokens=8)]
        self.assertEqual(a, b)
        c = [t for t, _ in engine.generate_stream(prompt, max_tokens=8, seed=123)]
        self.assertNotEqual(a, c)

    def test_prefix_cache_lcp_and_invalidation(self):
        engine = MockEngine(MockEngineConfig(min_prefix_tokens=4))
        prompt = engine.tokenizer.encode("a reasonably long prompt for caching")
        self.assertGreaterEqual(len(prompt), 4)
        list(engine.generate_stream(prompt, max_tokens=2))
        _, stats = next(iter(engine.generate_stream(prompt, max_tokens=2)))
        # second run: cached tokens reported on the first yielded stats
        gen = engine.generate_stream(prompt, max_tokens=2)
        _, st = next(gen)
        self.assertEqual(st.cached_tokens, len(prompt))
        gen.close()
        removed = engine.invalidate_prefix(prompt[:4])
        self.assertGreaterEqual(removed, 1)
        gen2 = engine.generate_stream(prompt, max_tokens=2)
        _, st2 = next(gen2)
        self.assertEqual(st2.cached_tokens, 0)
        gen2.close()

    def test_closed_engine_raises(self):
        engine = MockEngine()
        engine.close()
        with self.assertRaises(EngineUnavailable):
            list(engine.generate_stream([1, 2, 3], max_tokens=2))

    def test_eos_token_id(self):
        self.assertEqual(EOS_ID, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
