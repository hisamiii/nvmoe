# #1166 100% Masked NVMe Wiring Report (feat/v8-nvme-mask on 31d35e7)

## Headline (real trace `/home/q/Development/Scratch/trace_v7_scaled`, test split, 50,000 tokens, 14,000,000 requests, 3,392 slots / 10.055 GiB)

| policy (same 3,392-slot UnifiedExpertCache) | hit rate | miss rate | cold-tail miss rate | simulated uring_wait (wired depth-4) | projected early-dispatch wait |
|---|---:|---:|---:|---:|---:|
| baseline `31d35e7` (V5DualEmaRls, depth 2) | 84.018% | 15.982% | 42.749% | 7.921 ms | 7.921 ms |
| + `SetEvictionGuidance` (real CrystalBall v3 p_need) | 85.579% (+1.561 pp) | 14.421% (-1.561 pp) | 41.977% (-0.772 pp) | 5.413 ms (-2.508 ms, -31.7%) | 3.934 ms (-3.987 ms, -50.3%) |
| + CrystalBall cross-block prefetch admission (top-24, p>=0.35, 21.46 MiB/tok) | 87.905% (+3.887 pp) | 12.095% (-3.887 pp) | 35.424% (-7.324 pp) | 4.326 ms (-3.595 ms, -45.4%) | 3.102 ms (-4.819 ms, -60.8%) |

- Baseline depth-4 only (same baseline cache, depth 2 -> 4): simulated wait 7.921 -> 6.907 ms (-1.014 ms).
- `kBeladyHazard` opt-in policy measured 82.671% hit / 8.472 ms wait (honest negative vs V5DualEmaRls+guidance on this trace); kept opt-in, not the live default.
- Causal EMA guidance measured 82.855% hit / 8.172 ms wait (honest negative); real CrystalBall v3 p_need is the wired live guidance source.
- Cold-tail = bottom-50% empirical-frequency experts (matches `train_crystalball` `cold_tail_quantile=0.5`).

## Wiring closed
- `runtime/rls_cache.{h,cc}`: `SetEvictionGuidance` (copied guidance, zero-parity nullptr/weight=0), `SetEvictionProtectMask` / `SetEvictionProtectMaskPtr` (pinned/in-flight items never evicted; stream-through when only protected remain), `EvictionPolicy::kBeladyHazard` (causal next-use distance * slab size from RLS hazard + guidance), `MetadataBytes()`.
- `runtime/nc16_decode_{core,internal,step}.cc/.h`, `nc16_block_record.cc`, `nc16_verify_k.cc`: live `nc16_decode_set_eviction_guidance` C API, guidance buffer wired into `UnifiedExpertCache`, per-layer active/in-flight items protected, prefetch mask kept in sync with protect mask, ReadyFirst demand wait now does non-blocking batch CQE harvest before blocking, lookahead depth 2 -> 4, max active 6 -> 10.
- `runtime/uring_provider.{h,cc}`: `ValidateSlabRequests` O_DIRECT alignment/overflow guards on all submit paths (no partial SQE submit on misalignment), `SubmitAsyncNonBlocking`, `io_uring_peek_batch_cqe` batch harvest in `ReapReadyCompletions`/`WaitCompletions`, staged prefetch alignment rejection, batch/queue stats.
- `runtime/ram_budget.h`: strict 16.00 GiB atomic `RamBudget`; `nc16_decode_ctx_create` enforces named accounting before allocation.
- `engine/crystalball_head.py`, `engine/model_engine.py`, `engine/runtime_bridge.py`: `plan_prefetch(return_p_need=True)` returns raw unmasked P_need (resident experts keep nonzero guidance), live `_plan_and_stage_crystalball_raw` calls `set_eviction_guidance(p_need)`, ctypes bindings added.
- `scripts/gen_crystalball_guidance.py`: deterministic CPU-only per-token CrystalBall v3 guidance generator (target_offset=1, causal h_{t-1}); 50k tokens in 4.99 s, mean p_need 0.0328.

## Verification
- Production build (LOOM HAL on, XDNA off, C++20): `nc16_decode`, `nc16_runtime`, `nc16_runtime_c`, test binaries built clean; `prod_san_syms=0` verified with `nm` on all.
- `test_nvme_mask` prod + ASAN/UBSAN: PASS (guidance, Belady/pin protection, O_DIRECT alignment guards, batched submit/batch harvest, QD=4 demand-first backfill, zero-I/O epoch cancel, RamBudget).
- `test_eviction_guidance` prod + ASAN/UBSAN: PASS.
- `test_ready_first_moe` prod + ASAN/UBSAN: PASS.
- `test_uring_rls` prod: PASS (O_DIRECT QD=64 6.35 GB/s, wait_cqe=75, io_err=0, peak RSS 0.167 GiB). Sanitizer run: PASS with sanitizer-overhead timing assert relaxed (0.256 ms/tok vs 0.25 threshold); memory/UB clean.
- `bench_nvme_mask_replay` ASAN/UBSAN (200 tok) and prod (50k tok): PASS, 0 sanitizer reports.
- `tests/test_nvme_mask_wiring.py` (Python 3.14 + numpy): 18/18 PASS.
- `tests/test_draft_h1c_ram_offline.py`: 4/4 PASS.
- `tests/test_v7_runtime_plumb.py`: 96/96 PASS.
- `tests/test_draft_minmax.py`: 5/5 PASS (0 bit-exact mismatches).
- `tests/test_crystalball_1018.py`: 5/5 PASS (0 GPU/NPU FDs, peak RSS 1.106 GiB).

## Not exercised
- Live GPU/NPU decode of the new guidance/protect/ReadyFirst hooks (offline CPU-only guardrail; 0 `/dev/kfd` or `/dev/accel` opens).
- Per-miss early GPU dispatch inside `ReadyFirstWaitDemand` (simulated only as projected early-dispatch column; runtime keeps descriptor-bank ordering and materializes headers incrementally).
- Live NVMe throughput under cross-block CrystalBall prefetch (replay timing model uses 5.2 GB/s thermal-gated BW and accounts prefetch bus time; no live drive run).
- Real end-to-end engine init with CrystalBall model loaded on GPU (only offline replay and CPU head/guidance verification).
