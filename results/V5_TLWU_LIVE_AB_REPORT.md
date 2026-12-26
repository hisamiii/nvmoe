# V5 TLWU Live Real-Tap Acceptance A/B + Verify-K Baseline (`perf/v5-tlwu-ab-r2`)

Date: 2026-12-26. Worker: `nemochonk-v5-tlwu-ab-r2` (worktree `e92a1a9a`), exclusive `/dev/kfd` owner.
Base: `perf/gpu-22ms-v6` @ `dddc344` (branch fast-forwarded `ee6c758` -> `dddc344`, ff-only, `dddc344..HEAD` was empty).
Hook: 0-FLOP 5-tap capture pulled cleanly from prior worker `e261723f`'s worktree via `git diff` (254 insertions across
`engine/model_engine.py`, `engine/runtime_bridge.py`, `kernels/gpu/nc16_decode_ops.loom`, `runtime/nc16_decode_step.{cc,h}`)
plus `tests/tlwu_capture_taps.py`, `tests/tlwu_eval_al.py`, `tests/tap_capture_smoke.py`.

## 1. Headline: live real-tap acceptance length (AL), 3 real prompts x 96 decode tokens

Teacher-forced greedy eval on REAL captured v5 GPU trajectories (taps ON during capture). AL(acc) = mean accepted
draft prefix; AL(emit) = AL(acc)+1 (anchor token), comparable to TensorFold `alpha`. 96 eval calls per prompt.

| variant | coding AL(acc)/emit | reasoning_cot | prose | pooled AL(acc)/emit |
|---|---|---|---|---|
| `bf16` (1.12 GB ckpt) | 2.646 / 3.646 | 5.083 / 6.083 | 1.771 / 2.771 | 3.167 / 4.167 |
| `mxfp4` (~220 MiB core) | 2.490 / 3.490 | 4.938 / 5.938 | 1.646 / 2.646 | 3.024 / 4.024 |
| `q3_g64` (164.85 MiB bin) | 2.521 / 3.521 | 5.042 / 6.042 | 1.531 / 2.531 | 3.031 / 4.031 |
| TensorFold baseline (alpha) | 4.562 | 2.875 | 2.062 | - |
| **delta bf16 vs TF (emit)** | **-0.92** | **+3.21** | **+0.71** | - |

- Quantization cost is small and `q3_g64` (165 MiB) matches `mxfp4` (~220 MiB) acceptance at 25% smaller:
  pooled AL(acc) 3.167 (bf16) -> 3.024 (mxfp4, -4.5%) / 3.031 (q3_g64, -4.3%).
- vs the old TensorFold baseline (`next_reader_logit_norm` tap mode, different prompt set): tlwu 5-tap wins big on
  CoT (+3.21) and prose (+0.71) but trails on coding (-0.92). Caveat: different trajectories/prompts and tap mode,
  so this is a side-by-side indicator, not a controlled comparison.

Step-0..5 acceptance rates (pooled, conditional on reaching the step, as printed by the eval):

| variant | s0 | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|---|
| bf16 | 74.0% | 70.5% | 72.8% | 79.2% | 83.3% | 78.6% |
| mxfp4 | 71.2% | 70.4% | 73.4% | 76.9% | 78.8% | 81.0% |
| q3_g64 | 72.6% | 69.6% | 74.8% | 75.5% | 77.5% | 82.3% |

Unconditional per-step rates (hit/calls, computed from raw counts in `results/tlwu_al_results.json`), bf16:
coding 75.0/52.1/37.5/28.1/24.0/17.7%, cot 77.1/62.5/51.0/43.8/36.5/31.2%, prose 69.8/39.6/22.9/15.6/12.5/8.3%.
(TensorFold's published s0..s5 are unconditional; compare against these, not the conditional table.)

Full data: `results/tlwu_al_results.json`, log `results/tlwu_eval_al_r2.log`.

## 2. Capture (deliverable for #984 reuse)

- Script: `tests/tlwu_capture_taps.py` (reusable; `NC16_TAP_CAPTURE=1`, per-prompt invocation under `timeout 60`).
- Dumps: `results/taps/{coding,reasoning_cot,prose}.npz` (force-added; `*.npz` is gitignored) + smoke dump
  `results/tap_smoke.npz`. Each npz has `prompt_ids, seq, gen, xnorm [M,5,3072] f32, router [M,28,16] i32,
  meta [M,8] i32, lat_ms, ssd_misses`.
- Prompts: same-repo coding question (P=52), CoT train problem (P=46), novel prose (P=27); 96 decode tokens each;
  2 autoregressive warm passes + 1 measured teacher-forced greedy pass (mode=1 on every step).
- Sanity PASS on all 3: meta token_id/pos align with seq; 5 x_norm slots finite, distinct (slot0-vs-slot1 corr
  ~0.22), per-token variation > 0; router expert IDs vary in [0,511].
- Capture-pass caveat: the 123-148-token working sets exceed the 3591-slot expert slab pool, so the measured passes
  were NOT cache-hot (ssd_misses 7365/5070/4867, decode p50 49.7-53.5 ms vs 35 ms hot). Weights are exact from
  NVMe, and (seq, taps) pairs are self-consistent within each pass, which is what the AL eval consumes; latency
  numbers from these passes are not steady-state throughput numbers.
- Peak VmHWM 10.32 GiB, VmSwap 0 in all capture runs.

## 3. Golden parity with taps ON (hook verification)

`NC16_TAP_CAPTURE=1 timeout 60 python tests/bench_k1_v5_72l.py --mode e2e_gpu` (flight config, k1+spec_prefetch+penumbra):

- greedy tokens `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]` = **12/12 golden exact**.
- taps ON: p50 35.289 ms (28.34 tok/s), mean 37.522, min 34.601, ssd_misses=0, peak 15.90 GiB, swap 0,
  gpu_submits 1.0/tok, penumbra 12/12 hits 0 fallbacks. (`results/e2e_gpu_taps_on_r2.json`)
- taps OFF: p50 36.754 ms, same 12/12 golden, peak 15.90 GiB. (`results/e2e_gpu_taps_off_r2.json`)
- Tap overhead is within run-to-run noise (ON 35.29 vs OFF 36.75 ms p50): the 5 `nc16_tap_copy` dispatches are
  chained into the same command buffer (submits stay 1.0/tok) - 0-FLOP claim holds.
- Smoke test (`tests/tap_capture_smoke.py`) taps ON vs OFF produce bit-identical token sequences.
- Build: cmake+ninja 61/61 targets, packer make OK, loom-compile deploy **17/17 kernels status=OK hazards=0
  spills=0** (`results/loom_compile_deploy_r2.log`); `libnc16_decode.so` byte-size identical (713072 B) to
  e261723f's verified build.

## 4. Eval-script bugs found and fixed (prior worker's `tests/tlwu_eval_al.py`)

1. **`load_exact_lm_head` read raw bytes assuming RAW bf16.** v5 `.nc16` stores `output.weight` as
   `NC16_CODEC_BF16_SHIFT_K2` (codec 4; streams 2.4 MB + 465 MB + 604 MB vs 1.61 GB raw), so the raw read yielded
   compressed-stream garbage and slot-4 validation scored 0/21. Fixed: decode via the runtime's MT CPU repack
   library (`libnc16_npu_repack.so`, `nc16_repack_decode_dense_bf16_mt`) - pure host file decode, no NPU/GPU device
   opened (verified: no `/dev/` references in `npu_repack_mt.cc`). Decode takes 0.7 s.
2. **`validate_slot4` checked teacher-forced prompt positions**, where `seq[i+1]` is a human prompt token, not the
   model's greedy choice (capped validation at ~76%). Fixed: only positions `i >= P-1` (generated next tokens).
- After fixes, independent full-position verification (every position, not every 7th): slot-4 tap @ exact bf16
  lm_head argmax == next greedy token **96/96 (100%) on all three captures**. The eval's built-in validation now
  reports 14/14 (100%) per capture.

## 5. Live Verify-K baseline on dddc344 (post-revert), `tests/bench_verify_k_72l.py`

Cold-DRAM 72-sublayer microbenchmark suite (loom-benchmark, DPM=auto, GPU lock rule before every dispatch).
Ran on this branch = dddc344 + tap hook; the hook is inert for these microbenchmarks (they never load the engine
or `nc16_decode_ops`), and the two script fixes below only affect harness generation, not measured kernels.

```
=== 72-SUBLAYER COLD-DRAM GPU VERIFY-K SCALING (gfx1151, DPM=auto) ===
  K |  32L GDP | Dense+DSA |  28L MoE | lm_head |  ms/batch |  ms/tok | GPU tok/s | vs K=1
  1 |   13.285 |     9.187 |    3.755 |   2.549 |    28.776 |  28.776 |     34.75 |  1.00x
  4 |   15.817 |    15.318 |   12.050 |   3.738 |    46.924 |  11.731 |     85.24 |  2.45x
  8 |   21.081 |    17.913 |   19.581 |  11.846 |    70.420 |   8.803 |    113.60 |  3.27x
 16 |   49.383 |    40.293 |   37.799 |   12.896 |   140.371 |   8.773 |    113.98 |  3.28x
--- Warm Code-Edit Shared-Expert Regime (U=20/28/40) ---
K= 4 (edit): ms/batch=44.590 ms | ms/tok=11.148 ms | GPU= 89.71 tok/s (2.58x vs K=1)
K= 8 (edit): ms/batch=65.280 ms | ms/tok= 8.160 ms | GPU=122.55 tok/s (3.53x vs K=1)
K=16 (edit): ms/batch=125.375 ms | ms/tok= 7.836 ms | GPU=127.62 tok/s (3.67x vs K=1)
```

- Novel (CoT U=10/29/48/78): **K=8 8.803 ms/tok (113.60 tok/s, 3.27x)**, K=16 8.773 ms/tok (113.98 tok/s, 3.28x) -
  K=16 gains ~nothing over K=8 cold (MoE union U 48->78 and lm_head 11.8->12.9 ms eat the batching win).
- Warm code-edit (U=20/28/40): **K=8 8.160 ms/tok (122.55 tok/s, 3.53x)**, K=16 7.836 ms/tok (127.62 tok/s, 3.67x) -
  K=16 still pays off in the warm shared-expert regime.
- Full log: `results/verify_k_r2.log` (bench exit 0).

Bench-script bug fixed to get these numbers: `_extract_combine_kernels_as_vk` extracted the 3 combine kernels but
not the inline helper `@nc16_bf16_clamped_relu2` that `ksplit_combine_relu2` calls, so every kv>1 ksplit harness
failed to parse (ERR_SYMBOL_002) - the script had never run end-to-end at this commit. Fixed by recursively
pulling in helper `func.def`s. Also patched `timeout 60` into `_run_bench`'s loom-benchmark invocation (redline);
no invocation hit the bound.

## 6. Redlines

- 0% NPU: `/dev/accel/accel0` never opened (all GPU work via `/dev/kfd`; the lm-head decode uses the CPU repack lib).
- `timeout 60` on GPU cmds: smoke/golden/capture invocations each under `timeout 60`; verify-k loom-benchmark calls
  wrapped in `timeout 60`.
- `scf.while` matches in `kernels/gpu/`: 0. DPM=auto throughout (verified before each bench).
- HARD <= 16.00 GiB RSS: peak 15.90 GiB (engine benches), 10.32 GiB (captures), VmSwap = 0 KiB in every run.
- Final state: `gpu_busy_percent=0`, `fuser /dev/kfd` empty, 0 stray processes from this worker.

## 7. Caveats / not exercised

- AL eval is CPU torch (drafter + exact bf16 lm head on host); no live GPU drafter wire-up was exercised.
- TensorFold comparison uses different prompts/trajectories and tap mode (see section 1 caveat).
- Capture passes were not cache-hot (section 2); steady-state throughput with taps ON was only measured on the
  12-token golden bench (35.29 ms p50).
- Verify-K numbers are microbenchmark sums, not end-to-end engine K>1 decode (engine verify-K wire path not run).
- Board `start`/`ship` not called: no board item id was present in the handoff.
- Router expert-ID taps are captured and dumped but not consumed by the AL eval (drafter ingests x_norm taps only).
