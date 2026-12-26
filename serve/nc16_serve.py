#!/usr/bin/env python3
"""OpenAI-compatible local inference server for NemoChonk-Nano-95B-A7B (16 GiB).

Endpoints:
  - GET  /v1/models
  - POST /v1/chat/completions  (streaming SSE + non-streaming + tool calls +
                                reasoning_content + usage + prefix-cache stats)
  - GET  /health               (live RSS GiB, peak RSS vs 16.0 GiB cap, RLS hit
                                rate, decode tok/s, GDP prefix checkpoints)

Compatible with `mistral-vibe`, `opencode`, and standard OpenAI Python clients.
Clean SIGINT/SIGTERM teardown guarantees zero stray processes and clean release
of io_uring rings, Loom HAL buffers, and KV/checkpoint file descriptors.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from engine.config import (
    DEFAULT_EXPERT_CACHE_GIB,
    DEFAULT_HSACO_DIR,
    DEFAULT_NC16_PATH,
    DEFAULT_TEKKEN_PATH,
    HARD_RSS_CAP_GIB,
)
from engine.model_engine import NemoChonkEngine, SamplingParams
from engine.tokenizer import TekkenTokenizer, parse_assistant_output

MODEL_ID = "nemochonk-nano-95b-a7b"


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.005
    max_tokens: Optional[int] = 512
    max_completion_tokens: Optional[int] = None
    stream: bool = False
    stop: Optional[Any] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    reasoning_effort: Optional[str] = None
    seed: Optional[int] = None
    # Optional per-request toggle; has 0 effect unless server loaded --abliterate
    abliterate: bool = False
    use_prefix_cache: bool = True
    # Optional per-request toggle for opt-in --suffix-spec (None inherits server default)
    suffix_spec: Optional[bool] = None


class ServerState:
    def __init__(
        self,
        engine: NemoChonkEngine,
        tokenizer: TekkenTokenizer,
        model_id: str = MODEL_ID,
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.created_ts = int(time.time())
        self.gen_lock = threading.Lock()
        self.active_requests = 0
        self.total_requests = 0

    def close(self) -> None:
        self.engine.close()


def _normalize_stop_strings(stop: Any) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [str(s) for s in stop if s]
    return []


def create_app(
    engine: NemoChonkEngine,
    tokenizer: TekkenTokenizer,
    model_id: str = MODEL_ID,
) -> FastAPI:
    state = ServerState(engine=engine, tokenizer=tokenizer, model_id=model_id)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            state.close()

    app = FastAPI(title="NemoChonk-16G Inference Server", version="0.1.0", lifespan=lifespan)
    app.state.nc16 = state

    @app.get("/health")
    async def health() -> JSONResponse:
        snap = state.engine.health_snapshot()
        snap["model_id"] = state.model_id
        snap["active_requests"] = state.active_requests
        snap["total_requests"] = state.total_requests
        return JSONResponse(content=snap)

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(
            content={
                "object": "list",
                "data": [
                    {
                        "id": state.model_id,
                        "object": "model",
                        "created": state.created_ts,
                        "owned_by": "nemochonk-16g",
                        "max_model_len": state.engine.cfg.max_position_embeddings
                        if hasattr(state.engine.cfg, "max_position_embeddings")
                        else 1048576,
                    }
                ],
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")

        prompt_ids = state.tokenizer.format_chat(
            messages=req.messages,
            tools=req.tools,
            add_generation_prompt=True,
            reasoning_effort=req.reasoning_effort,
        )
        max_toks = req.max_completion_tokens if req.max_completion_tokens is not None else (req.max_tokens or 512)
        max_toks = max(1, int(max_toks))
        stop_strings = _normalize_stop_strings(req.stop)
        params = SamplingParams(
            temperature=float(req.temperature),
            top_p=float(req.top_p),
            top_k=int(req.top_k),
            min_p=float(req.min_p),
            max_tokens=max_toks,
            stop_token_ids=(state.tokenizer.eos_id,),
            seed=req.seed,
            abliterate=bool(req.abliterate),
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        state.total_requests += 1

        if req.stream:
            async def _sse_stream() -> AsyncIterator[str]:
                state.active_requests += 1
                try:
                    # Initial role delta
                    first_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model or state.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

                    gen_tokens: List[int] = []
                    accum_text = ""
                    finish_reason = "length"
                    last_stats = None

                    with state.gen_lock:
                        for tid, st in state.engine.generate_stream(
                            prompt_ids,
                            params=params,
                            use_prefix_cache=req.use_prefix_cache,
                            use_suffix_spec=req.suffix_spec,
                        ):
                            last_stats = st
                            if tid == state.tokenizer.eos_id:
                                finish_reason = "stop"
                                break
                            gen_tokens.append(tid)
                            piece = state.tokenizer.decode_token(tid, skip_special_tokens=False)
                            accum_text += piece

                            hit_stop = any(s in accum_text for s in stop_strings)
                            if hit_stop:
                                finish_reason = "stop"
                                break

                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model or state.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": piece},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            await asyncio.sleep(0)

                    # Emit parsed tool_calls delta if model emitted [TOOL_CALLS]
                    _, _, parsed_tcs = parse_assistant_output(accum_text)
                    if parsed_tcs:
                        finish_reason = "tool_calls"
                        tc_delta = [
                            {
                                "index": idx,
                                "id": tc["id"],
                                "type": "function",
                                "function": tc["function"],
                            }
                            for idx, tc in enumerate(parsed_tcs)
                        ]
                        tc_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model or state.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": tc_delta},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"

                    p_toks = len(prompt_ids)
                    c_toks = len(gen_tokens)
                    cached_toks = last_stats.cached_tokens if last_stats else 0
                    final_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model or state.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": p_toks,
                            "completion_tokens": c_toks,
                            "total_tokens": p_toks + c_toks,
                            "prompt_tokens_details": {"cached_tokens": cached_toks},
                        },
                        "nc16_stats": {
                            "prefix_cached_tokens": cached_toks,
                            "warm_prefill_restored_tokens": last_stats.warm_prefill_restored_tokens if last_stats else 0,
                            "decode_tok_s": round(last_stats.decode_tok_s, 3) if last_stats else 0.0,
                            "rls_hit_rate": round(last_stats.rls_hit_rate, 4) if last_stats else 0.0,
                            "peak_rss_gib": round(last_stats.peak_rss_gib, 4) if last_stats else 0.0,
                            "prefill_gpu_dispatches": last_stats.prefill_gpu_dispatches if last_stats else 0,
                            "suffix_spec_active": bool(last_stats.suffix_spec_active) if last_stats else False,
                            "suffix_spec_accepted_draft": last_stats.suffix_spec_accepted_draft if last_stats else 0,
                            "suffix_spec_drafted": last_stats.suffix_spec_drafted if last_stats else 0,
                        },
                    }
                    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    state.active_requests -= 1

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        # Non-streaming completion
        state.active_requests += 1
        try:
            gen_tokens: List[int] = []
            finish_reason = "length"
            last_stats = None
            raw_text = ""

            with state.gen_lock:
                for tid, st in state.engine.generate_stream(
                    prompt_ids,
                    params=params,
                    use_prefix_cache=req.use_prefix_cache,
                    use_suffix_spec=req.suffix_spec,
                ):
                    last_stats = st
                    if tid == state.tokenizer.eos_id:
                        finish_reason = "stop"
                        break
                    gen_tokens.append(tid)
                    raw_text = state.tokenizer.decode(gen_tokens, skip_special_tokens=False)
                    if any(s in raw_text for s in stop_strings):
                        for s in stop_strings:
                            pos = raw_text.find(s)
                            if pos != -1:
                                raw_text = raw_text[:pos]
                        finish_reason = "stop"
                        break

            content, reasoning, tool_calls = parse_assistant_output(raw_text)
            if tool_calls:
                finish_reason = "tool_calls"

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content if (content or not tool_calls) else None,
            }
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls

            p_toks = len(prompt_ids)
            c_toks = len(gen_tokens)
            cached_toks = last_stats.cached_tokens if last_stats else 0

            resp = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model or state.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
                "nc16_stats": {
                    "prefix_cached_tokens": cached_toks,
                    "warm_prefill_restored_tokens": last_stats.warm_prefill_restored_tokens if last_stats else 0,
                    "decode_tok_s": round(last_stats.decode_tok_s, 3) if last_stats else 0.0,
                    "rls_hit_rate": round(last_stats.rls_hit_rate, 4) if last_stats else 0.0,
                    "peak_rss_gib": round(last_stats.peak_rss_gib, 4) if last_stats else 0.0,
                    "prefill_gpu_dispatches": last_stats.prefill_gpu_dispatches if last_stats else 0,
                    "suffix_spec_active": bool(last_stats.suffix_spec_active) if last_stats else False,
                    "suffix_spec_accepted_draft": last_stats.suffix_spec_accepted_draft if last_stats else 0,
                    "suffix_spec_drafted": last_stats.suffix_spec_drafted if last_stats else 0,
                },
            }
            return JSONResponse(content=resp)
        finally:
            state.active_requests -= 1

    return app


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B-A7B 16 GiB OpenAI SSE Server")
    ap.add_argument("--model", type=Path, default=DEFAULT_NC16_PATH, help="Path to .nc16 archive")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TEKKEN_PATH, help="Path to tekken.json")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=("loom_gpu", "cpu_mock"), default="loom_gpu")
    ap.add_argument("--npu-prefill", choices=("mock", "xdna"), default="mock")
    ap.add_argument(
        "--prefill-backend",
        choices=("auto", "npu", "gpu"),
        default="auto",
        help=(
            "Prefill backend for the FD-isolated pure-NPU prefill -> GPU v6 decode "
            "bridge. auto: NPU only when --npu-prefill=xdna and a node exists, else "
            "GPU. npu: force the isolated NPU child (parent never opens "
            "/dev/accel/accel0, child never opens /dev/kfd). gpu: GPU prefill."
        ),
    )
    ap.add_argument("--expert-cache-gib", type=float, default=DEFAULT_EXPERT_CACHE_GIB)
    ap.add_argument("--max-rss-gib", type=float, default=HARD_RSS_CAP_GIB)
    ap.add_argument("--hsaco-dir", type=Path, default=DEFAULT_HSACO_DIR)
    ap.add_argument("--state-dir", type=Path, default=None)
    ap.add_argument(
        "--abliterate",
        type=Path,
        default=None,
        help=(
            "Optional <= 512 KiB gated abliteration hook, disabled by default. "
            "Accepts NCAB v2 .bin (CG-NPA-RMD, magic NCAB\\x00\\x00\\x00\\x02) or "
            "legacy .npz. Per-request `abliterate: true` maps to steer_mode 1 "
            "(false-refusal-only, harm-guarded); steering is strictly post-prefill."
        ),
    )
    ap.add_argument("--device", type=str, default="rdna://0?completion_spin_ns=0")
    ap.add_argument(
        "--suffix-spec",
        action="store_true",
        default=False,
        help="Opt-in 100%% bit-exact SuffixDecoding (#878) + K=4/8/16 GPU verify (#884)",
    )
    ap.add_argument(
        "--draft-mode",
        type=str,
        default="off",
        choices=["off", "suffix", "omni_suffix", "hybrid_dflash2"],
        help="Speculative drafting engine: off, suffix (#878), omni_suffix (2026), or hybrid_dflash2 (OmniSuffix+232MiB DFlash2+PEARL)",
    )
    ap.add_argument(
        "--dflash2-bin",
        type=Path,
        default=None,
        help="Optional path to packed 232 MiB dflash2_pruned.bin for --draft-mode=hybrid_dflash2",
    )
    ap.add_argument("--suffix-max-draft", type=int, default=8, help="Max suffix draft length (1..15)")
    ap.add_argument("--suffix-repo-curve", action="store_true", default=False)
    ap.add_argument("--no-penumbra", action="store_true", default=False, help="Disable zero-dup Penumbra lm_head")
    ap.add_argument("--no-warm-prefill", action="store_true", default=False, help="Disable WarmPrefillEngine / FP32 RadixPrefix")
    ap.add_argument("--legacy-rls", action="store_true", default=False, help="Use legacy v3 EMA+RLS instead of v5 dual-ema+rls")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    import uvicorn

    args = parse_args(argv)
    nc16_path = args.model if (args.backend == "loom_gpu" or args.model.is_file()) else None
    engine = NemoChonkEngine(
        nc16_path=nc16_path,
        backend=args.backend,
        expert_cache_gib=args.expert_cache_gib,
        hsaco_dir=args.hsaco_dir,
        state_dir=args.state_dir,
        abliterate_path=args.abliterate,
        npu_prefill_mode=args.npu_prefill,
        prefill_backend=args.prefill_backend,
        device_uri=args.device,
        max_rss_gib=args.max_rss_gib,
        enable_penumbra_lm_head=(not args.no_penumbra),
        enable_suffix_spec=bool(args.suffix_spec or args.draft_mode != "off"),
        draft_mode=(
            args.draft_mode
            if args.draft_mode != "off"
            else ("suffix" if args.suffix_spec else "off")
        ),
        dflash2_bin_path=args.dflash2_bin,
        suffix_max_draft_len=int(args.suffix_max_draft),
        suffix_use_repo_curve=bool(args.suffix_repo_curve),
        enable_warm_prefill=(not args.no_warm_prefill),
        use_v5_rls_cache=(not args.legacy_rls),
    )
    tokenizer = TekkenTokenizer(args.tokenizer if args.tokenizer.is_file() else None)
    app = create_app(engine=engine, tokenizer=tokenizer)

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        lifespan="on",
    )
    server = uvicorn.Server(config)

    def _handle_signal(signum, _frame):
        server.should_exit = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        server.run()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
