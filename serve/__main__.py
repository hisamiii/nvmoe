"""`python -m serve` cli: clean v6 default startup for the nemochtonk-16g server.

examples:
  python -m serve --nc16 models/x.nc16 --port 8000 --drafter tlwu \
      --drafter-bin models/dflash2-tlwu/dflash2_pruned.bin --prefill-backend npu
  python -m serve --mock --port 8000     # cpu-only smoke server (no gpu/npu)

the real engine (engine.model_engine, numpy) is imported lazily inside
build_real_state only; --mock never imports it. sigint/sigterm drain new
requests (503), stop the http loop, wait briefly for in-flight requests, then
close the engine and the rss guard: zero stray processes, zero leaked fds.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional

from .mock_engine import MockEngine, MockEngineConfig
from .server import (
    MODEL_ID,
    SERVER_VERSION,
    NemoChonkServer,
    ServerConfig,
    create_server,
)
from .telemetry import HARD_RSS_CAP_GIB, WARN_RSS_GIB, RssGuard

# --prefill-backend npu -> real xdna npu prefill driver; gpu -> mock driver
# whose prefill steps run on the gpu (honestly counted as gpu dispatches).
PREFILL_BACKEND_MAP = {"npu": "xdna", "gpu": "mock"}

# tlwu is the arch-a dflash2 drafter pack. on the unified v6 tree it runs
# through the native draft_mode="tlwu" path (engine/tlwu_spec.py
# TlwuSpeculativeDriver + generate_speculative, exact sequential verify);
# the legacy hybrid_dflash2 mode is disabled on v6 archives (no multi-token
# verify-k kernels, see V6_VERIFY_K_AUDIT) and would silently fall back to
# pure K=1.
DRAFTER_MAP = {
    "off": "off",
    "suffix": "suffix",
    "omni_suffix": "omni_suffix",
    "hybrid_dflash2": "hybrid_dflash2",
    "tlwu": "tlwu",
}

_FALLBACK_NC16 = Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16"
)
_DEFAULT_TLWU_BIN = Path(
    "/home/q/Development/Projects/nemochonk-16g/models/dflash2-tlwu/dflash2_tlwu_q3.bin"
)
_FALLBACK_TEKKEN = Path(
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/tekken.json"
)


def _default_nc16_path() -> Path:
    try:
        from engine.config import DEFAULT_NC16_PATH
        return Path(DEFAULT_NC16_PATH)
    except Exception:
        return _FALLBACK_NC16


def _default_tokenizer_path() -> Path:
    try:
        from engine.config import DEFAULT_TEKKEN_PATH
        return Path(DEFAULT_TEKKEN_PATH)
    except Exception:
        return _FALLBACK_TEKKEN


class _TekkenAdapter:
    """adapts engine.tokenizer.TekkenTokenizer to the server tokenizer protocol
    (the real tokenizer names its encode method encode_text)."""

    def __init__(self, tok: Any) -> None:
        self._tok = tok

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        ids = list(self._tok.encode_text(text))
        bos = int(self._tok.bos_id)
        if add_bos and (not ids or ids[0] != bos):
            ids.insert(0, bos)
        return ids


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m serve",
        description="nemochonk-16g openai-compatible flight server (v7.nc16 + tlwu xdna2 + pure-npu prefill)",
    )
    ap.add_argument("--nc16", type=Path, default=_default_nc16_path(),
                    help="path to the .nc16 archive (default: v7.nc16)")
    ap.add_argument("--tokenizer", type=Path, default=_default_tokenizer_path(),
                    help="path to tekken.json")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=("loom_gpu", "cpu_mock"), default="loom_gpu",
                    help="decode backend for the real engine")
    ap.add_argument("--prefill-backend", choices=("npu", "gpu"), default="npu",
                    help="prefill backend: npu (xdna driver) or gpu (honest gpu prefill steps)")
    ap.add_argument("--drafter", choices=tuple(DRAFTER_MAP.keys()), default="off",
                    help="speculative drafter: off/suffix/omni_suffix/hybrid_dflash2/tlwu (scripts/start_flight.sh passes tlwu)")
    ap.add_argument("--drafter-bin", type=Path,
                    default=_DEFAULT_TLWU_BIN if _DEFAULT_TLWU_BIN.is_file() else None,
                    help="drafter bin path (dflash2/tlwu pack) for hybrid_dflash2/tlwu")
    ap.add_argument("--suffix-max-draft", type=int, default=12,
                    help="max draft tokens per verify step (default 12 -> K=1..13 on v7.nc16; real-trace AL saturates at 12)")
    ap.add_argument("--crystalball-bin", type=Path,
                    default=(Path(os.environ["NC16_CRYSTALBALL_BIN"])
                             if os.environ.get("NC16_CRYSTALBALL_BIN") else None),
                    help="optional #1018 AVX-512 VNNI Crystal-Ball prefetch head .bin (graceful no-op if absent)")
    ap.add_argument("--ncab-v2-bin", type=Path,
                    default=(Path(os.environ["NC16_NCAB_V2_BIN"])
                             if os.environ.get("NC16_NCAB_V2_BIN") else None),
                    help="optional NCAB v2 false-refusal steering vectors .bin/.npz")
    ap.add_argument("--no-abliterate", action="store_true",
                    help="default false-refusal steering OFF for 12/12 lossless golden exact mode")
    ap.add_argument("--expert-cache-gib", type=float, default=9.2)
    ap.add_argument("--state-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="rdna://0?completion_spin_ns=0")
    ap.add_argument("--max-rss-gib", type=float, default=HARD_RSS_CAP_GIB,
                    help="hard rss cap in GiB (default 16.00)")
    ap.add_argument("--warn-rss-gib", type=float, default=WARN_RSS_GIB,
                    help="rss warning threshold in GiB (default 14.00)")
    ap.add_argument("--model-id", type=str, default=MODEL_ID)
    ap.add_argument("--queue-slots", type=int, default=4,
                    help="max concurrent requests waiting on the decode lock before 429")
    ap.add_argument("--queue-timeout-s", type=float, default=60.0)
    ap.add_argument("--mock", action="store_true",
                    help="cpu-only deterministic mock engine (no archive, no gpu/npu)")
    ap.add_argument("--no-x-nemochonk", action="store_true",
                    help="disable x_nemochonk telemetry metadata in responses")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--version", action="version", version=f"%(prog)s {SERVER_VERSION}")
    return ap.parse_args(argv)


def build_mock_state(args: argparse.Namespace, config: ServerConfig, rss_guard: RssGuard) -> NemoChonkServer:
    mock_cfg = MockEngineConfig(
        suffix_spec_enabled=(args.drafter != "off"),
        prefill_backend=("npu" if args.prefill_backend == "npu" else "gpu"),
    )
    engine = MockEngine(mock_cfg)
    return NemoChonkServer(engine, engine.tokenizer, config=config, rss_guard=rss_guard)


def build_real_state(args: argparse.Namespace, config: ServerConfig, rss_guard: RssGuard) -> NemoChonkServer:
    # the server runs generate_stream on threadinghttpserver worker threads,
    # but every nc16 io_uring ring is created during engine init on this
    # (main) thread. IORING_SETUP_SINGLE_ISSUER rings reject submits from any
    # other task with -EEXIST, so opt into multi-issuer ring setup BEFORE the
    # engine (and its rings) are constructed. single-threaded benches leave
    # this unset and keep the proven SINGLE_ISSUER fast paths.
    os.environ.setdefault("NC16_URING_MULTI_ISSUER", "1")
    os.environ.setdefault("NC16_HAL_SPIN_US", "0")
    os.environ.setdefault("NC16_READY_FIRST_MOE", "1")
    try:
        from engine.model_engine import NemoChonkEngine, SamplingParams as EngineSamplingParams
        from engine.tokenizer import TekkenTokenizer
    except Exception as exc:
        print(f"[serve] real engine unavailable: {exc}", file=sys.stderr)
        print("[serve] hint: engine.model_engine requires numpy; "
              "run with --mock for a cpu-only smoke server", file=sys.stderr)
        raise SystemExit(2)
    if args.ncab_v2_bin is not None and not args.ncab_v2_bin.is_file():
        print(f"[serve] error: --ncab-v2-bin file not found: {args.ncab_v2_bin}", file=sys.stderr)
        raise SystemExit(2)
    draft_mode = DRAFTER_MAP[args.drafter]
    engine_kwargs: dict = dict(
        nc16_path=args.nc16,
        backend=args.backend,
        # Strict FD isolation: never instantiate in-process XdnaNpuPrefillDriver inside the
        # /dev/kfd GPU server process. FD-isolated child NPU prefill runs via prefill_backend="npu"
        # when NC16_NPU_CHILD_PACK_FN is configured; interactive exact chat uses honest GPU prefill.
        npu_prefill_mode="mock",
        prefill_backend=args.prefill_backend,
        draft_mode=draft_mode,
        dflash2_bin_path=args.drafter_bin,
        suffix_max_draft_len=int(args.suffix_max_draft),
        device_uri=args.device,
        max_rss_gib=float(args.max_rss_gib),
        enable_suffix_spec=(draft_mode != "off"),
        # v7 batch verify_k rolls back GDP via the 0.15 ms GPU snapshot; the
        # host GdpSpecRing is dead on v7 and wastes ~28.8 MiB.
        enable_gdp_ring=False,
        crystalball_bin_path=args.crystalball_bin,
        ncab_v2_path=args.ncab_v2_bin,
    )
    if args.expert_cache_gib is not None:
        engine_kwargs["expert_cache_gib"] = float(args.expert_cache_gib)
    if args.state_dir is not None:
        engine_kwargs["state_dir"] = args.state_dir
    if draft_mode == "tlwu":
        # the native tlwu path reads its drafter pack from tlwu_bin_path
        # (TlwuSpeculativeDriver explicit_bin), not dflash2_bin_path.
        engine_kwargs["tlwu_bin_path"] = args.drafter_bin
    engine = NemoChonkEngine(**engine_kwargs)
    if draft_mode == "tlwu" and args.backend == "loom_gpu":
        # Eagerly start FD-isolated XDNA2 nc16_tlwu_daemon at boot (strictly
        # serialized with NPU prefill via engine._npu_device_lock, kfd_fds=0).
        engine._ensure_tlwu_daemon()
    tok_path = args.tokenizer if (args.tokenizer and args.tokenizer.is_file()) else None
    tokenizer = _TekkenAdapter(TekkenTokenizer(tok_path))

    def params_factory(**kw: Any) -> Any:
        return EngineSamplingParams(**kw)

    return NemoChonkServer(
        engine, tokenizer, config=config,
        params_factory=params_factory, rss_guard=rss_guard,
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    rss_guard = RssGuard(
        cap_gib=args.max_rss_gib,
        warn_gib=args.warn_rss_gib,
        on_warn=lambda snap: print(
            f"[serve] warning: rss {snap.vm_rss_gib:.2f} GiB above warn threshold "
            f"{args.warn_rss_gib:.2f} GiB", file=sys.stderr,
        ),
    )
    config = ServerConfig(
        model_id=args.model_id,
        max_rss_gib=args.max_rss_gib,
        warn_rss_gib=args.warn_rss_gib,
        queue_slots=args.queue_slots,
        queue_timeout_s=args.queue_timeout_s,
        include_x_nemochonk=not args.no_x_nemochonk,
        default_abliterate=not args.no_abliterate,
        verbose=args.verbose,
    )
    if args.mock:
        state = build_mock_state(args, config, rss_guard)
        engine_desc = f"mock (prefill_backend={args.prefill_backend}, drafter={args.drafter})"
    else:
        state = build_real_state(args, config, rss_guard)
        engine_desc = (f"real (backend={args.backend}, prefill_backend={args.prefill_backend}, "
                       f"drafter={args.drafter})")
    rss_guard.start_background()
    httpd = create_server(state, host=args.host, port=args.port, verbose=args.verbose)
    port = int(httpd.server_address[1])

    def _on_signal(signum: int, _frame: Any) -> None:
        state.begin_drain()
        # httpd.shutdown() must run outside the serve_forever thread
        threading.Thread(target=httpd.shutdown, name="serve-shutdown", daemon=True).start()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    ncab_desc = str(args.ncab_v2_bin) if args.ncab_v2_bin is not None else "off"
    print(f"nemochonk-serve v{SERVER_VERSION} listening on http://{args.host}:{port}", flush=True)
    print(f"  model={args.model_id} engine={engine_desc}", flush=True)
    print(f"  ncab_v2={ncab_desc} default_abliterate={'on' if config.default_abliterate else 'off'}", flush=True)
    print("  endpoints: /v1/chat/completions /v1/completions /v1/models /health /v1/stats", flush=True)
    print(f"  rss_cap={args.max_rss_gib:.2f} GiB warn={args.warn_rss_gib:.2f} GiB "
          f"queue_slots={args.queue_slots}", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    finally:
        state.begin_drain()
        httpd.server_close()
        deadline = time.monotonic() + float(config.drain_timeout_s)
        while state.active_requests > 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
