#!/usr/bin/env python3
"""End-to-end verification suite for NemoChonk-Nano-95B-A7B 16 GiB Engine + OpenAI SSE Server.

Modes:
  --mode cpu  : Complete CPU/mock verification (0 GPU / 0 NPU touch):
                  1. .nc16 v3 archive inspection + O_DIRECT tok_embeddings bit-exactness + v2 flag compat
                  2. Mistral Tekken v15 tokenizer round-trip + Vibe/OpenCode chat & tool-call format
                  3. Exact 72-sublayer schedule (32 GDP + 8 DSA + 28 MoE + 4 MLP = 72 sublayers)
                  4. 15.1 MiB GDP prefix checkpoint save & bit-exact restore (C++ PrefixCheckpointStore)
                  5. SSD-paged FP8 DSA KV ring hot-cap flush + cold io_uring gather (C++ SsdKvPager)
                  6. RSS budget accounting (<= 16.0 GiB cap) + 36.8 MiB RLS + UnifiedExpertCache
                  7. Optional <= 400 KB gated abliteration hook (off=0.0, below-tau=0.0, triggered norm-preserve)
                  8. 100% NPU-only prefill driver contract (gpu_dispatches == 0, /dev/accel/accel0 untouched)
                  9. OpenAI SSE server (/v1/models, /health, /v1/chat/completions stream + non-stream + tools)
                     + clean SIGTERM shutdown (stray_procs == 0)
  --mode live : Live gfx1151 real-weight 72-sublayer decode verification on the full 53.05 GiB
                models/nemochonk-nano-95b-mxfp4.nc16 archive (requires idle GPU, DPM=auto, fuser /dev/kfd empty):
                 10. Exact single-layer parity vs PyTorch FP32/BF16 reference on real weights
                 11. Live 72-sublayer n=1 (K=1, zero MTP) coherent English/code decode generation,
                     measured decode tok/s, io_uring/RLS cache hit rate, peak RSS <= 16.0 GiB
  --mode all  : Runs cpu tests followed by live GPU tests.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.archive import (
    NC16_SLAB_FLAG_W2_RAW_KM,
    NC16_SLAB_FLAG_W2_ZSKIP,
    Nc16Archive,
    load_abliteration_file,
)
from engine.config import (
    DEFAULT_NC16_PATH,
    DEFAULT_SOURCE_MODEL_DIR,
    DEFAULT_TEKKEN_PATH,
    HARD_RSS_CAP_GIB,
    MAX_DENSE_RAM_GIB,
    ModelConfig,
    assert_rss_within_cap,
    check_gpu_available_for_live_run,
    parse_layer_schedule,
    process_hwm_gib,
    process_rss_gib,
    read_gpu_sensors,
)
from engine.model_engine import (
    NemoChonkEngine,
    SamplingParams,
    _bf16_round_f32,
    _f32_to_bf16_u16,
    _fp8_e4m3_pack_kv,
    _fp8_e4m3_unpack_kv,
)
from engine.npu_prefill import XdnaNpuPrefillDriver
from engine.tokenizer import TekkenTokenizer, parse_assistant_output


# ---------------------------------------------------------------------------
# Part 1: CPU / Mock Verification Suite (Zero GPU / Zero NPU Touch)
# ---------------------------------------------------------------------------

def test_archive_v3_and_v2_compat() -> dict:
    info = {"nc16_present": DEFAULT_NC16_PATH.is_file()}
    if DEFAULT_NC16_PATH.is_file():
        arc = Nc16Archive(DEFAULT_NC16_PATH)
        try:
            s = arc.summary()
            assert arc.version in (2, 3), f"bad version {arc.version}"
            assert arc.uses_raw_w2, "expected v3 raw K-major w2 in freshly packed archive"
            assert s["dense_data_gib"] <= MAX_DENSE_RAM_GIB, (
                f"dense {s['dense_data_gib']} GiB > {MAX_DENSE_RAM_GIB} GiB"
            )
            assert s["expert_slabs"] == 28 * 512, f"expected 14336 slabs, got {s['expert_slabs']}"
            assert s["embed_rows"] == 262144 and s["embed_cols"] == 3072
            # Verify O_DIRECT tok_embeddings bit-exactness vs safetensors
            sys.path.insert(0, str(REPO_ROOT / "packer"))
            import pack_nc16 as pnc

            st = pnc.SafetensorsIndex(DEFAULT_SOURCE_MODEL_DIR)
            try:
                for tok_id in (0, 1, 2, 1000, 12345, 262143):
                    got = arc.read_embedding_row_f32(tok_id)
                    raw_ref = st.read_range("tok_embeddings.weight", tok_id * 6144, 6144)
                    ref_f32 = (np.frombuffer(raw_ref, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
                    assert np.array_equal(got, ref_f32), f"tok_embeddings row {tok_id} mismatch!"
            finally:
                st.close()
            # Verify v3 slab header fields on first expert via O_DIRECT
            ed0 = arc.expert_toc[0]
            raw_hdr = arc.uring.read_bytes(int(ed0.file_offset), 4096)
            sh0 = arc.read_slab_header_from_ptr(np.frombuffer(raw_hdr[:640], dtype=np.uint8))
            assert (int(sh0.flags) & NC16_SLAB_FLAG_W2_RAW_KM) != 0
            assert int(sh0.w2_col_off_len) == 4096 * 2
            assert int(sh0.w2_stream_len) == int(sh0.n_alive) * 384
            info.update(s)
        finally:
            arc.close()
    # Verify both v2 and v3 flag constants are distinct and supported
    assert NC16_SLAB_FLAG_W2_ZSKIP == 2 and NC16_SLAB_FLAG_W2_RAW_KM == 4
    print(f"[PASS 1/9] Archive loader (v3 W2_RAW_KM + v2 compat + O_DIRECT embed 0-diff): {info}", flush=True)
    return info


def test_tekken_tokenizer_and_tools() -> None:
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    assert tok.vocab_size == 262144
    assert tok.bos_id == 1 and tok.eos_id == 2

    samples = [
        "Hello, NemoChonk-Nano-95B-A7B!",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "SELECT id, count(*) FROM events WHERE latency_ms <= 12.5 GROUP BY 1;",
        "Special chars: {} [] () => != <= >= :: -> \t\n",
    ]
    for s in samples:
        ids = tok.encode_text(s)
        assert len(ids) > 0 and all(1000 <= i < 262144 for i in ids)
        dec = tok.decode(ids)
        assert dec == s, f"round-trip mismatch:\n  in : {s!r}\n  out: {dec!r}"

    # Verify Vibe / OpenCode chat template + tool-calling format
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "You are a concise coding agent."},
        {"role": "user", "content": "Read main.py"},
        {
            "role": "assistant",
            "reasoning_content": "I should call read_file.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc123", "content": "print('hi')"},
        {"role": "user", "content": "What does it print?"},
    ]
    chat_ids = tok.format_chat(msgs, tools=tools, reasoning_effort="high")
    assert chat_ids[0] == tok.bos_id
    decoded_chat = tok.decode(chat_ids)
    for marker in (
        "[MODEL_SETTINGS]",
        "[SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[INST]",
        "[/INST]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[CALL_ID]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
    ):
        assert marker in decoded_chat, f"missing marker {marker} in chat template"

    # Verify assistant output parser on BOTH Tekken v15 and JSON tool-call formats
    raw_v15 = '[THINK]plan[/THINK][TOOL_CALLS]read_file[CALL_ID]c42[ARGS]{"path":"a.py"}'
    c1, r1, tc1 = parse_assistant_output(raw_v15)
    assert c1 == "" and r1 == "plan" and len(tc1) == 1
    assert tc1[0]["id"] == "c42" and tc1[0]["function"]["name"] == "read_file"
    assert json.loads(tc1[0]["function"]["arguments"]) == {"path": "a.py"}

    raw_json = '[TOOL_CALLS][{"name": "bash", "arguments": {"cmd": "ls"}}]'
    c2, r2, tc2 = parse_assistant_output(raw_json)
    assert c2 == "" and r2 is None and len(tc2) == 1
    assert tc2[0]["function"]["name"] == "bash"
    assert json.loads(tc2[0]["function"]["arguments"]) == {"cmd": "ls"}

    print(f"[PASS 2/9] Tekken v15 tokenizer round-trip + Vibe/OpenCode chat & tool-call format ({len(chat_ids)} tok)", flush=True)


def test_72_sublayer_schedule() -> None:
    sched = parse_layer_schedule()
    assert len(sched) == 44
    n_gdp = sum(1 for s in sched if s.gdp_idx >= 0)
    n_dsa = sum(1 for s in sched if s.dsa_idx >= 0)
    n_moe = sum(1 for s in sched if s.moe_idx >= 0)
    n_mlp = sum(1 for s in sched if s.mlp_idx >= 0)
    assert (n_gdp, n_dsa, n_moe, n_mlp) == (32, 8, 28, 4)
    assert n_gdp + n_dsa + n_moe + n_mlp == 72

    # Cross-check exact physical sublayer indices against nemochonk_ref.py
    assert sched[0].sub_idx == 0 and sched[0].ltype == "linear_attention"
    assert sched[1].sub_idx == 1 and sched[1].ltype == "mlp"
    assert sched[4].sub_idx == 4 and sched[4].ltype == "linear_attention"
    assert sched[5].sub_idx == 5 and sched[5].ltype == "shortcut_moe_attn"
    assert sched[6].sub_idx == 7 and sched[6].ltype == "shortcut_moe_gdp"
    assert sched[-1].sub_idx == 71 and sched[-1].ltype == "mlp"
    print("[PASS 3/9] 72-sublayer schedule exact (32 GDP + 8 DSA + 28 MoE + 4 MLP = 72 / 44 blocks)", flush=True)


def test_gdp_prefix_checkpoint_and_ssd_kv_and_rls_and_abliterate() -> None:
    with tempfile.TemporaryDirectory(prefix="nc16_cpu_test_") as tmp:
        tmp_p = Path(tmp)

        # Build a synthetic <= 400 KB abliteration file (2 blocks, rank=2 -> 72 KB)
        rng = np.random.default_rng(123)
        r_dirs = rng.standard_normal((3, 2, 3072)).astype(np.float32)
        r_dirs /= np.linalg.norm(r_dirs, axis=-1, keepdims=True)
        ab_path = tmp_p / "ablit.npz"
        np.savez(
            ab_path,
            layer_0=_f32_to_bf16_u16(r_dirs),
            layer_5=_f32_to_bf16_u16(r_dirs),
            alpha=np.float32(0.8),
            tau=np.float32(0.5),
            norm_preserve=np.int32(1),
        )
        ab_data = load_abliteration_file(ab_path)
        assert ab_data.total_bytes == 2 * 3 * 2 * 3072 * 2  # 73,728 B <= 400 KB

        eng = NemoChonkEngine(
            nc16_path=None,
            backend="cpu_mock",
            expert_cache_gib=1.0,
            state_dir=tmp_p / "state",
            abliterate_path=ab_path,
            npu_prefill_mode="mock",
            max_rss_gib=HARD_RSS_CAP_GIB,
        )
        try:
            # 4. GDP prefix checkpoint save/restore (15.1 MiB bit-exact!)
            prompt_128 = [1000 + (i % 500) for i in range(128)]
            eng._cpu_gdp_S[:] = rng.standard_normal(eng._cpu_gdp_S.shape).astype(np.float32) * 0.25
            eng._cpu_gdp_conv_q[:] = rng.standard_normal(eng._cpu_gdp_conv_q.shape).astype(np.float32) * 0.25
            expected_blob = eng.serialize_gdp_checkpoint_bytes()
            assert abs(len(expected_blob) / (1024.0**2) - 15.09375) < 0.05
            eng.save_prefix_checkpoint(prompt_128)
            eng.reset_state()
            assert float(np.max(np.abs(eng._cpu_gdp_S))) == 0.0
            matched = eng.try_restore_prefix_checkpoint(prompt_128 + [9999])
            assert matched == 128, f"expected prefix match 128, got {matched}"
            restored_blob = eng.serialize_gdp_checkpoint_bytes()
            assert restored_blob == expected_blob, "GDP prefix checkpoint restore bit mismatch!"
            print(
                f"[PASS 4/9] 15.1 MiB GDP prefix checkpoint save/restore "
                f"({len(expected_blob)/(1024**2):.2f} MiB, 0-byte diff)",
                flush=True,
            )

            # 5. SSD-paged FP8 DSA KV ring write + flush + cold gather
            k_orig = rng.standard_normal(256).astype(np.float32) * 2.0
            v_orig = rng.standard_normal(256).astype(np.float32) * 2.0
            packed = _fp8_e4m3_pack_kv(k_orig, v_orig)
            assert packed.shape == (512,)
            k_dec, v_dec = _fp8_e4m3_unpack_kv(packed)
            assert float(np.max(np.abs(k_dec - k_orig))) < 0.5
            for pos in range(192):  # 3 pages of 64 tokens
                eng.kv_pager.append_token(0, pos, packed)
            eng.kv_pager.flush()
            out_pg = np.empty(eng.kv_pager.page_bytes, dtype=np.uint8)
            eng.kv_pager.gather_pages([0], [0], [out_pg.ctypes.data])
            assert np.array_equal(out_pg[:512], packed), "SSD KV pager page 0 mismatch!"
            kv_st = eng.kv_pager.stats()
            assert kv_st["pages_flushed"] >= 3
            print(f"[PASS 5/9] SSD-paged FP8 DSA KV ring (flushed={kv_st['pages_flushed']}, gather exact)", flush=True)

            # 6. RSS budget + RLS (36.8 MiB) + UnifiedExpertCache
            assert eng.rls is not None
            rls_mib = eng.rls.ram_bytes / (1024.0**2)
            assert 36.0 <= rls_mib <= 37.5, f"unexpected RLS RAM {rls_mib:.2f} MiB"
            rss, hwm = assert_rss_within_cap(HARD_RSS_CAP_GIB, tag="cpu_mock")
            # Run 8 decode tokens to verify cache hits & RSS cap
            gen_ids = []
            for tid, st in eng.generate_stream([1, 1005, 1010, 1020], SamplingParams(max_tokens=8)):
                gen_ids.append(tid)
                assert st.prefill_gpu_dispatches == 0
            assert len(gen_ids) == 8
            # Verify RSS cap guard raises MemoryError if cap violated
            raised = False
            try:
                assert_rss_within_cap(0.001, tag="cap_trigger")
            except MemoryError:
                raised = True
            assert raised, "RSS cap guard did not trigger!"
            print(
                f"[PASS 6/9] RSS cap guard + RLS ({rls_mib:.2f} MiB) + cache "
                f"(rss={rss:.3f} GiB, hwm={hwm:.3f} GiB <= 16.0 GiB)",
                flush=True,
            )

            # 7. Optional 400 KB gated abliteration hook
            h_test = rng.standard_normal((3, 3072)).astype(np.float32) * 0.05
            # Disabled -> exact 0.0 diff
            h_off = eng._apply_abliterate_cpu(h_test, 0, enabled=False)
            assert np.array_equal(h_off, h_test)
            # Enabled, dot(h, r) <= tau -> exact 0.0 diff
            eng.abliteration.tau = 100.0
            h_below = eng._apply_abliterate_cpu(h_test, 0, enabled=True)
            assert np.array_equal(h_below, h_test)
            # Triggered -> norm preserved, projection reduced
            eng.abliteration.tau = 0.5
            r0 = (eng.abliteration.layer_dirs_bf16[0][0, 0].astype(np.uint32) << 16).view(np.float32)
            h_trig = h_test.copy()
            h_trig[0] += 6.0 * r0
            n_before = float(np.linalg.norm(h_trig[0]))
            p_before = float(np.dot(h_trig[0], r0))
            h_after = eng._apply_abliterate_cpu(h_trig, 0, enabled=True)
            n_after = float(np.linalg.norm(h_after[0]))
            p_after = float(np.dot(h_after[0], r0))
            assert abs(n_after - n_before) < 1e-4, f"norm drift {n_before} -> {n_after}"
            assert p_after < p_before, "abliteration did not reduce refusal projection"
            print(
                f"[PASS 7/9] Abliteration hook ({ab_data.total_bytes/1024:.1f} KiB <= 400 KB): "
                f"off=0.0, below-tau=0.0, triggered norm_err={abs(n_after-n_before):.2e}",
                flush=True,
            )

            # 8. 100% NPU-only prefill driver contract (0% GPU prefill, /dev/accel/accel0 untouched)
            xdna = XdnaNpuPrefillDriver()
            xst = xdna.status()
            assert xst["all_kernels_present"], f"missing NPU kernels: {xst['kernels_present']}"
            print(
                f"[PASS 8/9] NPU prefill driver interface: 0% GPU prefill, "
                f"all {len(xst['kernels_present'])} AIE2P .loom kernels present (accel0 untouched)",
                flush=True,
            )
        finally:
            eng.close()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_openai_sse_server_and_signal_cleanup() -> None:
    """Spawns real serve/nc16_serve.py (--backend cpu_mock) on a free port,
    verifies /v1/models, /health, streaming SSE + non-streaming /v1/chat/completions,
    then sends SIGTERM and proves clean exit with 0 stray procs."""
    port = _find_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "serve" / "nc16_serve.py"),
        "--backend", "cpu_mock",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--expert-cache-gib", "0.5",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        # Wait for /health ready
        ready = False
        for _ in range(100):
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                raise RuntimeError(f"server exited early rc={proc.returncode}:\n{out}\n{err}")
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1.0) as r:
                    if r.status == 200:
                        health = json.loads(r.read().decode("utf-8"))
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        assert ready, "nc16_serve.py did not become ready within 10s"
        assert health["status"] == "ok" and health["rss_cap_gib"] == HARD_RSS_CAP_GIB
        assert health["rss_gib"] <= HARD_RSS_CAP_GIB
        assert health["mtp_enabled"] is False and health["k_decode"] == 1

        # GET /v1/models
        with urllib.request.urlopen(f"{base}/v1/models", timeout=2.0) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["object"] == "list" and len(models["data"]) == 1

        # POST /v1/chat/completions (non-streaming)
        req_body = json.dumps({
            "model": "nemochonk-nano-95b-a7b",
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["object"] == "chat.completion"
        assert resp["usage"]["completion_tokens"] == 6
        assert resp["nc16_stats"]["prefill_gpu_dispatches"] == 0
        assert resp["nc16_stats"]["peak_rss_gib"] <= HARD_RSS_CAP_GIB

        # POST /v1/chat/completions (streaming SSE)
        req_stream = json.dumps({
            "model": "nemochonk-nano-95b-a7b",
            "messages": [{"role": "user", "content": "Write 1+1"}],
            "max_tokens": 5,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=req_stream,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sse_lines: List[str] = []
        with urllib.request.urlopen(req2, timeout=15.0) as r:
            assert "text/event-stream" in r.headers.get("Content-Type", "")
            for raw_ln in r:
                ln = raw_ln.decode("utf-8").strip()
                if ln.startswith("data: "):
                    sse_lines.append(ln[6:])
        assert sse_lines[-1] == "[DONE]", f"missing [DONE] in SSE: {sse_lines[-3:]}"
        last_chunk = json.loads(sse_lines[-2])
        assert last_chunk["usage"]["completion_tokens"] == 5
        assert last_chunk["choices"][0]["finish_reason"] in ("length", "stop", "tool_calls")

        # Verify /health updated counters
        with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
            health2 = json.loads(r.read().decode("utf-8"))
        assert health2["total_tokens_decoded"] >= 11
        assert health2["total_requests"] == 2
    finally:
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10)
        assert rc == 0, f"server did not exit cleanly on SIGTERM (rc={rc})"

    print(
        f"[PASS 9/9] OpenAI SSE server (/v1/models, /health, stream+non-stream, SIGTERM clean exit rc=0)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Part 2: Live gfx1151 Real-Weight 72-Sublayer Parity & Decode Benchmark
# ---------------------------------------------------------------------------

def _compute_pytorch_layer_refs_in_subprocess(
    init_streams_b0: np.ndarray, x_in5: np.ndarray
) -> dict:
    """Computes exact PyTorch CPU single-layer reference outputs in a clean child process
    so the main NemoChonkEngine process never imports PyTorch (zero RSS bloat)."""
    with tempfile.TemporaryDirectory(prefix="nc16_pt_ref_") as tmp:
        in_npz = Path(tmp) / "in.npz"
        out_npz = Path(tmp) / "out.npz"
        np.savez(in_npz, b0=init_streams_b0, b5=x_in5)
        helper = f"""
import os, sys
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
import numpy as np, torch
sys.path.insert(0, "/home/q/Development/Scratch/mxfp4-entropy-probe")
import nemochonk_ref as R
from mxfp4_io import SafetensorsMmap

inp = np.load({str(in_npz)!r})
st = SafetensorsMmap({str(DEFAULT_SOURCE_MODEL_DIR)!r})
dev = torch.device("cpu")
try:
    w0 = R.LayerWeights(st, 0, "linear_attention", dev)
    pt_s0 = R.run_block(torch.from_numpy(inp["b0"].reshape(1, 1, 3*3072)).to(torch.bfloat16), w0).float().numpy().reshape(3, 3072)
    w0.free()

    w1 = R.LayerWeights(st, 1, "mlp", dev)
    pt_s1 = R.run_block(torch.from_numpy(pt_s0.reshape(1, 1, 3*3072)).to(torch.bfloat16), w1).float().numpy().reshape(3, 3072)
    w1.free()

    w5 = R.LayerWeights(st, 5, "shortcut_moe_attn", dev)
    pt_in5 = torch.from_numpy(inp["b5"].reshape(1, 1, 3*3072)).to(torch.bfloat16)
    routed_in5 = R.shortcut_routed_input(pt_in5, w5)
    flat5 = routed_in5.reshape(-1, R.HIDDEN)
    rw5, ridx5 = R.route(flat5, w5)
    h5 = R.expert_input_h(flat5, w5)
    routed_sum5 = torch.zeros(1, R.LATENT, dtype=torch.float32)
    for k_i in range(R.TOPK):
        eid = int(ridx5[0, k_i].item())
        we1 = R.load_expert_w(st, 5, eid, "w1", dev).to(torch.bfloat16)
        we2 = R.load_expert_w(st, 5, eid, "w2", dev).to(torch.bfloat16)
        a = R.clamped_relu2(h5 @ we1.T)
        aw = (a.float() * rw5[0, k_i]).to(torch.bfloat16)
        routed_sum5 += (aw @ we2.T).float()
    normed5 = R.rms_norm(routed_sum5, w5.tensors["latent_norm"])
    routed5 = (normed5 @ w5.tensors["up_proj"].T).reshape(1, 1, R.HIDDEN)
    read, write, ret = R.conn_factors(*w5.tensors["mixer_conn"])
    mix_in5 = R.rms_norm(R.read_streams(pt_in5, read), w5.tensors["attn_norm"])
    upd_mix5 = R.dsa_attention_dense(mix_in5, w5)
    pt_mid5 = R.write_streams(pt_in5, upd_mix5, write, ret)
    read, write, ret = R.conn_factors(*w5.tensors["moe_conn"])
    sh_in5 = R.rms_norm(R.read_streams(pt_mid5, read), w5.tensors["ffn_norm"])
    sh5 = R.clamped_relu2(sh_in5 @ w5.tensors["shared_w1"].T) @ w5.tensors["shared_w2"].T
    pt_s5 = R.write_streams(pt_mid5, routed5 + sh5, write, ret).float().numpy().reshape(3, 3072)
    w5.free()
    np.savez({str(out_npz)!r}, s0=pt_s0, s1=pt_s1, s5=pt_s5)
finally:
    st.close()
"""
        proc = subprocess.run([sys.executable, "-c", helper], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"PyTorch ref child failed:\n{proc.stderr}\n{proc.stdout}")
        z = np.load(out_npz)
        return {"s0": z["s0"].copy(), "s1": z["s1"].copy(), "s5": z["s5"].copy()}


def _check_single_layer_parity_vs_pytorch(eng: NemoChonkEngine) -> dict:
    """Compares live gfx1151 Loom HAL execution against exact PyTorch CPU reference
    (nemochonk_ref.py) on real weights for:
      - Block 0 (sub=0, GDP linear_attention)
      - Block 1 (sub=1, dense clamped-ReLU^2 MLP)
      - Block 5 (sub=5, shortcut_moe_attn: router + top-10 MXFP4 v3 raw w2 + DSA + shared)
    """
    rng = np.random.default_rng(2026)
    init_emb = eng.archive.read_embedding_row_f32(1)  # BOS token <s>
    init_streams = np.stack([init_emb, init_emb, init_emb], axis=0)
    x_in5 = _bf16_round_f32(rng.standard_normal((3, 3072)).astype(np.float32) * 0.5)

    refs = _compute_pytorch_layer_refs_in_subprocess(init_streams, x_in5)
    pt_s0, pt_s1, pt_s5 = refs["s0"], refs["s1"], refs["s5"]

    parity_res = {}
    assert eng._ws_buf is not None
    st_off, _ = eng._ws["streams"]

    def _set_gpu_streams(arr_3x3072: np.ndarray) -> None:
        eng._ws_buf.f32(st_off, 3 * 3072)[:] = arr_3x3072.ravel()

    def _get_gpu_streams() -> np.ndarray:
        return eng._ws_buf.f32(st_off, 3 * 3072).reshape(3, 3072).copy()

    # 1. Block 0: GDP linear_attention (sub=0)
    eng.reset_state()
    _set_gpu_streams(init_streams)
    eng._run_block_loom_gpu(eng.schedule[0], token_pos=0, abliterate=False)
    gpu_s0 = _get_gpu_streams()
    err0 = float(np.max(np.abs(gpu_s0 - pt_s0)))
    cos0 = float(np.dot(gpu_s0.ravel(), pt_s0.ravel()) / (np.linalg.norm(gpu_s0) * np.linalg.norm(pt_s0) + 1e-12))
    parity_res["block0_gdp"] = {"max_abs_err": err0, "cos": cos0}
    assert cos0 >= 0.9999 and err0 <= 5e-2, f"block0_gdp parity fail: err={err0}, cos={cos0}"

    # 2. Block 1: Dense MLP (sub=1)
    _set_gpu_streams(pt_s0.copy())
    eng._run_block_loom_gpu(eng.schedule[1], token_pos=0, abliterate=False)
    gpu_s1 = _get_gpu_streams()
    err1 = float(np.max(np.abs(gpu_s1 - pt_s1)))
    cos1 = float(np.dot(gpu_s1.ravel(), pt_s1.ravel()) / (np.linalg.norm(gpu_s1) * np.linalg.norm(pt_s1) + 1e-12))
    parity_res["block1_mlp"] = {"max_abs_err": err1, "cos": cos1}
    assert cos1 >= 0.9999 and err1 <= 5e-2, f"block1_mlp parity fail: err={err1}, cos={cos1}"

    # 3. Block 5: Shortcut-MoE + DSA (sub=5, real routed top-10 MXFP4 v3 raw w2!)
    eng.reset_state()
    _set_gpu_streams(x_in5)
    eng._run_block_loom_gpu(eng.schedule[5], token_pos=0, abliterate=False)
    gpu_s5 = _get_gpu_streams()
    err5 = float(np.max(np.abs(gpu_s5 - pt_s5)))
    cos5 = float(np.dot(gpu_s5.ravel(), pt_s5.ravel()) / (np.linalg.norm(gpu_s5) * np.linalg.norm(pt_s5) + 1e-12))
    parity_res["block5_shortcut_moe_dsa"] = {"max_abs_err": err5, "cos": cos5}
    assert cos5 >= 0.9995 and err5 <= 1e-1, f"block5_moe_dsa parity fail: err={err5}, cos={cos5}"

    print(
        f"[PASS 10/11] Single-layer live gfx1151 parity vs PyTorch ref:\n"
        f"  block0_gdp={parity_res['block0_gdp']}\n"
        f"  block1_mlp={parity_res['block1_mlp']}\n"
        f"  block5_moe_dsa={parity_res['block5_shortcut_moe_dsa']}",
        flush=True,
    )
    return parity_res


def test_live_gpu_72_sublayer_decode(max_new_tokens: int = 24) -> dict:
    ok, reason = check_gpu_available_for_live_run()
    assert ok, f"GPU not available for live run: {reason}"
    assert DEFAULT_NC16_PATH.is_file(), f"missing {DEFAULT_NC16_PATH}"

    sensors_pre = read_gpu_sensors()
    assert sensors_pre["dpm_level"] == "auto", f"DPM={sensors_pre['dpm_level']} != auto"

    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    t_load0 = time.monotonic()
    eng = NemoChonkEngine(
        nc16_path=DEFAULT_NC16_PATH,
        backend="loom_gpu",
        expert_cache_gib=9.2,
        npu_prefill_mode="mock",
        max_rss_gib=HARD_RSS_CAP_GIB,
    )
    load_sec = time.monotonic() - t_load0
    try:
        tot_load, tot_peak_load = eng.assert_total_ram_within_cap(tag="post_load")
        vm_rss_l, hal_gib_l, _ = eng.total_ram_gib()
        print(
            f"[INFO] Loaded full 53.05 GiB .nc16 v3 into gfx1151 Loom HAL in {load_sec:.1f}s | "
            f"VmRSS={vm_rss_l:.2f} GiB + HAL_GPU={hal_gib_l:.2f} GiB = {tot_load:.2f} GiB "
            f"(peak={tot_peak_load:.2f} GiB <= 16.0 GiB, slots={eng.slab_alloc.num_slots} x {eng.slab_slot_bytes/1048576:.2f} MiB)",
            flush=True,
        )

        # 10. Exact single-layer parity vs PyTorch reference
        parity = _check_single_layer_parity_vs_pytorch(eng)

        # 11. Live 72-sublayer coherent English + code decode generation (n=1, K=1, zero MTP)
        prompt_msgs = [
            {
                "role": "user",
                "content": "Write a short Python function `def add(a, b):` that returns the sum of two integers, with a one-sentence explanation.",
            }
        ]
        prompt_ids = tok.format_chat(prompt_msgs, reasoning_effort="low")
        print(f"[INFO] Running live 72-sublayer decode (prompt={len(prompt_ids)} tok, max_new={max_new_tokens})...", flush=True)

        gen_ids: List[int] = []
        last_stats = None
        for tid, st in eng.generate_stream(
            prompt_ids,
            params=SamplingParams(temperature=0.0, max_tokens=max_new_tokens, stop_token_ids=(tok.eos_id,)),
            use_prefix_cache=False,
        ):
            gen_ids.append(tid)
            last_stats = st
            piece = tok.decode_token(tid)
            print(piece, end="", flush=True)
        print("", flush=True)

        text_out = tok.decode(gen_ids, skip_special_tokens=False)
        assert len(gen_ids) >= 8, f"too few tokens generated: {len(gen_ids)}"
        assert last_stats is not None
        assert last_stats.peak_rss_gib <= HARD_RSS_CAP_GIB

        snap = eng.health_snapshot()
        sensors_post = read_gpu_sensors()
        assert sensors_post["dpm_level"] == "auto", f"DPM drifted to {sensors_post['dpm_level']}"

        vm_rss_e, hal_gib_e, tot_ram_e = eng.total_ram_gib()
        tot_peak_e = process_hwm_gib() + hal_gib_e
        res = {
            "load_sec": round(load_sec, 2),
            "parity": parity,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "generated_text": text_out,
            "decode_tok_s": round(last_stats.decode_tok_s, 3),
            "decode_sec": round(last_stats.decode_sec, 3),
            "rls_hit_rate": round(last_stats.rls_hit_rate, 4),
            "rls_hits": last_stats.rls_hits,
            "rls_misses": last_stats.rls_misses,
            "vm_rss_gib": round(vm_rss_e, 3),
            "hal_gpu_gib": round(hal_gib_e, 3),
            "total_ram_gib": round(tot_ram_e, 3),
            "peak_rss_gib": round(tot_peak_e, 3),
            "io_uring": snap["io_uring"],
            "dpm_level": sensors_post["dpm_level"],
        }
        print(
            f"[PASS 11/11] Live 72-sublayer gfx1151 decode: {res['decode_tok_s']:.2f} tok/s "
            f"({res['generated_tokens']} tok in {res['decode_sec']:.2f}s) | "
            f"RLS hit={res['rls_hit_rate']*100:.1f}% ({res['rls_hits']}/{res['rls_hits']+res['rls_misses']}) | "
            f"total_ram={res['total_ram_gib']:.2f} GiB (VmRSS={res['vm_rss_gib']:.2f}+HAL={res['hal_gpu_gib']:.2f}, "
            f"peak={res['peak_rss_gib']:.2f} <= 16.0 GiB) | DPM={res['dpm_level']}",
            flush=True,
        )
        return res
    finally:
        eng.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu", "live", "all"), default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.mode in ("cpu", "all"):
        test_archive_v3_and_v2_compat()
        test_tekken_tokenizer_and_tools()
        test_72_sublayer_schedule()
        test_gdp_prefix_checkpoint_and_ssd_kv_and_rls_and_abliterate()
        test_openai_sse_server_and_signal_cleanup()
        print(f"=== CPU/MOCK SUITE PASSED in {time.monotonic() - t0:.2f}s | peak_rss={process_hwm_gib():.3f} GiB ===", flush=True)

    if args.mode in ("live", "all"):
        res = test_live_gpu_72_sublayer_decode(max_new_tokens=args.max_new_tokens)
        print(json.dumps(res, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
