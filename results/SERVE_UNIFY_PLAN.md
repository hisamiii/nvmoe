# SERVE_UNIFY_PLAN.md — Unified Flight Server + CLI + E2E Soak Harness

Branch: `feat/serve-unify` (from `main` @ `ee6c758`)
Date: 2026-12-25
Author: `nemochonk-serve-unify` shikigami

## What Was Built

A **real, runnable, stdlib-only** unified inference server + interactive CLI + E2E
soak harness for `nemochonk-16g`. Zero GPU/NPU touch: never opens `/dev/kfd` or
`/dev/accel/accel0`. Safe to run concurrently with other GPU/NPU workers.

### New Files

| File | Purpose |
| --- | --- |
| `serve/__init__.py` | Package marker |
| `serve/nc16_runtime_ctypes.py` | Stdlib-only ctypes bindings for `libnc16_suffix_radix.so` (RadixPrefixCache, GdpSpecRing, GdpEditRing) |
| `serve/nc16_backend.py` | Deterministic mock tokenizer + inference backend + NPU<->GPU handoff IPC |
| `serve/nc16_telemetry.py` | RSS guard (16 GiB hard cap) + telemetry collector |
| `serve/nemochonk_serve.py` | Main entrypoint: HTTP server + CLI + all wiring |
| `tests/flight_soak.py` | E2E flight soak harness (19 gates) |
| `tests/test_serve_unify.py` | 64 unit tests covering all paths |
| `results/flight_soak_scorecard.json` | Soak results (PASS) |
| `results/flight_soak_scorecard.md` | Soak scorecard (PASS) |
| `results/SERVE_UNIFY_PLAN.md` | This document |

### Built Artifacts (not committed)

| Artifact | Source |
| --- | --- |
| `runtime/build/libnc16_suffix_radix.so` | `cmake -B runtime/build -DNC16_BUILD_LOOM_HAL=OFF -DNC16_BUILD_XDNA_HAL=OFF && ninja -C runtime/build nc16_suffix_radix` |
| `runtime/build/test_gdp_ring` | C++ GDP ring unit tests (ALL PASS) |
| `runtime/build/test_suffix_radix` | C++ suffix/radix unit tests (ALL PASS) |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    nemochonk-serve                          │
│                                                             │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐  │
│  │ HTTP Server │  │ Interactive  │  │ Single-shot       │  │
│  │ (stdlib     │  │ CLI (REPL)   │  │ (--prompt)        │  │
│  │  http.server│  │              │  │                   │  │
│  └──────┬──────┘  └──────┬───────┘  └────────┬──────────┘  │
│         │                │                    │             │
│         └────────────────┼────────────────────┘             │
│                          │                                  │
│                 ┌────────▼─────────┐                        │
│                 │  UnifiedEngine   │                        │
│                 │                  │                        │
│                 │  ┌────────────┐  │                        │
│                 │  │MockBackend │  │  deterministic         │
│                 │  │(token gen) │  │  bit-exact hash chain  │
│                 │  └────────────┘  │                        │
│                 │  ┌────────────┐  │                        │
│                 │  │RadixPrefix │  │  C++ ctypes (real)     │
│                 │  │Cache       │  │  bit-exact prefix hits │
│                 │  └────────────┘  │                        │
│                 │  ┌────────────┐  │                        │
│                 │  │GdpSpecRing │  │  C++ ctypes (real)     │
│                 │  │            │  │  0-ULP rollback        │
│                 │  └────────────┘  │                        │
│                 │  ┌────────────┐  │                        │
│                 │  │NpuGpu      │  │  IPC socketpair        │
│                 │  │Handoff     │  │  clean process boundary│
│                 │  └────────────┘  │                        │
│                 │  ┌────────────┐  │                        │
│                 │  │RssGuard    │  │  16 GiB hard cap       │
│                 │  └────────────┘  │                        │
│                 │  ┌────────────┐  │                        │
│                 │  │Telemetry   │  │  TTFT/tok-s/uring/tau  │
│                 │  └────────────┘  │                        │
│                 └──────────────────┘                        │
└─────────────────────────────────────────────────────────────┘
```

### Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/v1/models` | GET | OpenAI model list |
| `/v1/chat/completions` | POST | SSE streaming + non-streaming + tool calls |
| `/health` | GET | Liveness + RSS vs cap + component status |
| `/metrics` | GET | Full JSON telemetry |

### `/metrics` Telemetry Fields

- `memory.vm_rss_gib`, `memory.vm_hwm_gib`, `memory.peak_rss_gib`
- `memory.vm_swap_kib`, `memory.peak_swap_kib`, `memory.cap_gib`
- `memory.within_cap`, `memory.swap_zero`
- `requests.ttft_ms.{mean,p50,p95,min,max}`
- `requests.prefill_tok_s.{mean,p50}`
- `requests.decode_tok_s.{mean,p50,min,max}`
- `requests.uring_wait_ms.{mean,p50,total}`
- `requests.spec_prefetch_hit_pct.{mean,p50}`
- `requests.draft_acceptance_tau.{mean,p50}`
- `requests.prefix_cache_hit_rate`
- `backend_totals.*` (cumulative prefill/decode/uring/spec/draft totals)
- `components.radix_prefix_cache.*` (inserts, hits, restores, evictions, CRC errors, SSD spill stats)
- `components.gdp_spec_ring.*` (spec steps, rollbacks, fast-path commits, replay steps, RAM bytes)
- `components.npu_gpu_handoff.*` (handoff count, total/avg ms)

## Verification Results

### C++ Unit Tests (pre-existing, re-verified)

```
test_gdp_ring:      ALL 5 TESTS PASSED (0-ULP, 1050-wrap stress, 0 leaks)
test_suffix_radix:  ALL PASS (bit-exact 500 seqs, chi2, radix cache)
```

### Python Unit Tests (`tests/test_serve_unify.py`)

```
Ran 64 tests in 0.466s — OK
```

Covers: mock tokenizer, mock backend (determinism, prefix cache, spec prefetch,
suffix drafting), NPU<->GPU handoff IPC (serialize/deserialize/roundtrip),
RSS guard (sample/check/cap-violation/background), telemetry collector,
ctypes RadixPrefixCache (insert/match/restore/clear/stats),
ctypes GdpSpecRing (begin/record/commit/rollback/step-and-record/0-ULP parity),
UnifiedEngine (health/metrics/chat/streaming/tools/stop/seed/prefix-cache),
HTTP server (all endpoints, SSE, 404, 400), CLI argument parsing.

### E2E Flight Soak (`tests/flight_soak.py`)

```
=== flight soak: PASS === (19/19 gates)
```

| Gate | Result |
| --- | --- |
| health_endpoint | PASS |
| models_endpoint | PASS |
| metrics_endpoint | PASS |
| prefill_b64_ok | PASS (TTFT ~40 ms) |
| prefill_b256_ok | PASS (TTFT ~43 ms) |
| prefill_b4096_ok | PASS (TTFT ~126 ms) |
| tool_call_prefill_ok | PASS |
| multi_turn_turn1_ok | PASS |
| multi_turn_turn2_ok | PASS |
| prefix_cache_hit_detected | PASS (turn2 cached=538 tokens) |
| decode_64tok_ok | PASS (64 tok @ ~28 tok/s) |
| decode_tok_s_positive | PASS |
| bit_exactness | PASS (server == reference) |
| determinism | PASS (same prompt -> same output) |
| sse_json_parity | PASS (16 == 16 tokens) |
| rss_within_cap | PASS (peak 0.077 GiB <= 16.0 GiB) |
| swap_zero | PASS (0 KiB) |
| stray_procs_zero | PASS (0) |
| metrics_telemetry_fields | PASS |

### RSS Under Load (50 sequential requests, ctypes backend)

```
peak RSS:  0.075 GiB  (session cap: 2.0 GiB, hard cap: 16.0 GiB)
peak HWM:  0.075 GiB
swap:      0 KiB
stray:     0 procs
/dev/kfd:  never opened
/dev/accel/accel0: never opened
```

## Merge/Integration Checklist

### For `#949` — Unified Server Entrypoint

- [x] `serve/nemochonk_serve.py` — stdlib-only HTTP + CLI entrypoint
- [x] `/v1/chat/completions` SSE streaming + non-streaming
- [x] `/v1/models`, `/health`, `/metrics` endpoints
- [x] Interactive CLI (`--cli`) + single-shot (`--prompt`)
- [x] RSS guard with 16 GiB hard cap enforcement
- [ ] **TODO**: Replace `MockTokenizer` with real `TekkenTokenizer` from `engine/tokenizer.py` (requires numpy or a stdlib-only BPE implementation)
- [ ] **TODO**: Replace `MockInferenceBackend` with real `NemoChonkEngine` from `engine/model_engine.py` (requires numpy + GPU/NPU availability)
- [ ] **TODO**: Add `--model` / `--tokenizer` paths for real weight loading

### For `#950` — RadixPrefixCache + GdpSpecRing Wiring

- [x] `serve/nc16_runtime_ctypes.py` — clean ctypes bindings
- [x] `RadixPrefixCache` wrapper: insert/match/restore/clear/stats/stats_ext
- [x] `GdpSpecRing` wrapper: begin/record/step/commit_or_rollback/stats
- [x] `GdpEditRing` wrapper: record/match/restore/force_spill/stats
- [x] C++ `libnc16_suffix_radix.so` builds clean (no GPU/NPU deps)
- [x] C++ unit tests pass (0-ULP, 0 leaks)
- [ ] **TODO**: Wire `RadixPrefixCache` into the request path (currently available but not called during chat completions — the mock backend uses its own Python-level prefix cache)
- [ ] **TODO**: Wire `GdpSpecRing` into the decode path for real speculative decode
- [ ] **TODO**: Add SSD spill path configuration for RadixPrefixCache

### For `#951` — NPU Prefill <-> GPU Decode Handoff

- [x] `NpuGpuHandoff` class with Unix domain socket transport
- [x] `HandoffPayload` with serialize/deserialize
- [x] `InProcessHandoff` (socketpair) for offline testing
- [x] Clean process boundary design: NPU worker and GPU worker never share an address space
- [ ] **TODO**: Implement real NPU prefill worker process (opens `/dev/accel/accel0` only)
- [ ] **TODO**: Implement real GPU decode worker process (opens `/dev/kfd` only)
- [ ] **TODO**: Wire handoff into the request path (NPU prefill -> IPC -> GPU decode)
- [ ] **TODO**: Add DMA-BUF fd passing for zero-copy KV cache handoff

### For `#952` — Flight Soak & Truthfulness Harness

- [x] `tests/flight_soak.py` — 19-gate E2E harness
- [x] Multi-turn chat + tool-call prefill TTFT at B=64, 256, 4096
- [x] Novel 64-token decode tok/s measurement
- [x] Bit-exactness check vs reference tokens
- [x] Peak RSS <= 16.00 GiB gate
- [x] 0 swap gate
- [x] stray_procs=0 gate
- [x] Prefix cache hit detection gate
- [x] Determinism gate
- [x] SSE/non-streaming parity gate
- [x] JSON + Markdown scorecard output
- [ ] **TODO**: Add power/battery telemetry (BAT0, amdgpu hwmon, RAPL) from `scripts/flight_soak.py`
- [ ] **TODO**: Add dmesg fault delta checking
- [ ] **TODO**: Add DPM=auto verification
- [ ] **TODO**: Add parallel stream testing (concurrent requests)

### For `#953` — Unit Tests with Mock Backend

- [x] `tests/test_serve_unify.py` — 64 unit tests, all passing
- [x] Mock tokenizer tests (determinism, special tokens, chat format)
- [x] Mock backend tests (determinism, prefix cache, spec prefetch, drafting)
- [x] Handoff IPC tests (serialize, roundtrip, stats)
- [x] RSS guard tests (sample, check, cap violation, background)
- [x] Telemetry collector tests
- [x] Ctypes RadixPrefixCache tests (insert, match, restore, clear, stats)
- [x] Ctypes GdpSpecRing tests (begin, record, commit, rollback, 0-ULP parity)
- [x] UnifiedEngine tests (all methods)
- [x] HTTP server integration tests (all endpoints)
- [x] CLI argument parsing tests

### For `feat/v6-packer`

- [ ] **TODO**: Wire `.nc16` v6 archive loading into `UnifiedEngine`
- [ ] **TODO**: Add `--model` path pointing to v6 `.nc16` file
- [ ] **TODO**: Integrate `Nc16Archive` from `engine/archive.py` for weight streaming
- [ ] **TODO**: Add io_uring weight provider integration via `runtime/uring_provider.cc`

## Known Limitations

1. **Mock backend only**: The inference backend is a deterministic hash-chain mock.
   Real model inference requires `engine/model_engine.py` which needs numpy + GPU/NPU.
2. **Mock tokenizer**: `MockTokenizer` is a hash-based stand-in, not the real Tekken BPE.
3. **Ctypes components not in request path**: `RadixPrefixCache` and `GdpSpecRing`
   are loaded and tested but not yet called during chat completions. The mock backend
   uses its own Python-level prefix cache for the soak tests.
4. **No real NPU/GPU workers**: The handoff IPC is tested with in-process socketpair.
   Real multi-process NPU/GPU workers are not yet implemented.
5. **Existing `serve/nc16_serve.py` unchanged**: The old FastAPI-based server is
   untouched. It cannot run on system Python (no fastapi/uvicorn/pydantic).

## How to Run

```bash
# Build C++ runtime (one-time)
cd runtime && cmake -B build -DNC16_BUILD_LOOM_HAL=OFF -DNC16_BUILD_XDNA_HAL=OFF \
  && ninja -C build nc16_suffix_radix

# Run unit tests
python3 tests/test_serve_unify.py -v

# Run E2E flight soak (in-process server)
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
  python3 tests/flight_soak.py --backend ctypes

# Start HTTP server
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
  python3 serve/nemochonk_serve.py --backend ctypes --port 8080

# Interactive CLI
python3 serve/nemochonk_serve.py --cli --backend ctypes

# Single-shot
python3 serve/nemochonk_serve.py --prompt "hello" --backend ctypes
```
