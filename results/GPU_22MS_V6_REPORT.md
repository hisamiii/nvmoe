# GPU 22ms v6 pass - merged tree report (branch `perf/gpu-22ms-v6`)

Date: 2026-12-26. Host: flowz13 (gfx1151, 30 GiB RAM, 0 swap). Agent: `nemochonk-gpu-22ms-v6`.

## headline: correctness fire found and fixed; honest perf is ~36 ms warm K=1, NOT 22-24 ms

the merge brought in a **numerically broken kernel salvage** from the forbidden #962
branch (commit `67576d3`). live bisect proved it produced **wrong tokens from token 1**
and pass-to-pass nondeterminism. fixed by reverting only that salvage (commit `7561447`).
a second real bug (RAM cap breach, peak 16.01 GiB > hard 16.00) was fixed in the
loom_gpu slab clamp (commit `3527f05`). after both fixes the tree is golden-parity
clean, deterministic, and under the cap - but the merge delivers **no speedup**:
its claimed kernel "wins" were exactly the broken salvage that got reverted.

## primary metric (live, real 49 GiB v5 model, this session, same conditions)

| measurement | pre-merge `ee6c758` | merged+broken | merged+fixed (this branch) | flight historical |
|---|---|---|---|---|
| warm K=1 `e2e_gpu` p50 (12 tok, 0 SSD misses) | 38.05 ms | wrong tokens (invalid) | **36.41 ms** (min 34.93, run2 37.42/39.99) | 32.83 ms |
| golden token parity 12/12 | PASS | **FAIL** (wrong from tok 1) | **PASS x3 runs** | PASS |
| pass1==pass2 determinism | PASS | **FAIL** (chained 1-CB on) | **PASS** (chained 1-CB on, 1 submit/tok) | PASS |
| `e2e_nvme` p50 (32 novel tok) | not measured | not measured | **52.40 ms** (19.09 tok/s, hit 83.1%, 135.6 MiB/tok cold, uring_wait 20.5 ms) | 49.51 ms |
| peak total RAM | 15.97 GiB | 16.01 GiB (**cap breach**) | **15.90 GiB** | 15.97 GiB |

target was 22-24 ms: **not reached**. the gap vs the 32.8 ms flight baseline is
within session-to-session clock/cache variation (pre-merge measured 38.05 ms in this
same session), i.e. the fixed merged tree is at parity with its own pre-merge base,
not faster. no honest 22-24 ms measurement exists on this tree.

## root cause of the correctness regression (bisect evidence)

1. `ee6c758` (pre-merge) full build + bench: golden 12/12
   `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]`
   (matches `results/K1_250GBS_FLIGHT.md:120` golden record), p50 38.05 ms.
2. `ee6c758` runtime + only `67576d3`'s 3 salvaged `.loom` kernels
   (`nc16_k1_dense`, `nc16_k1_moe_mix`, `nc16_penumbra_lmhead`): **wrong tokens from
   token 1** `[13125, 1044, 10544, ...]`, penumbra fallbacks 1->7, lmh 8.3->21.4 ms.
3. full merged tree with salvage: wrong tokens AND pass1!=pass2 (the broken kernels
   read varying memory; chained 1-CB looked guilty but was only a victim).
4. fix: `nc16_k1_dense.loom` restored to `ee6c758` (bf6b465 never touched it);
   `nc16_k1_moe_mix.loom` + `nc16_penumbra_lmhead.loom` restored to `54a0afa`
   (bf6b465's verified flight state, which the merged runtime requires, e.g.
   `nc16_penumbra_screen_w`). keeps the clean cf6f0b0 line + bf6b465 weighted-CS
   penumbra/wave32 fleet; drops only the #962 salvage. after fix: golden 12/12,
   deterministic with chained 1-CB active, penumbra 12/12 hits 0 fallbacks.

the previous handoff's diagnosis ("`nc16_tans_bf16_v5_build_ksplit` dominates at
~131 ms/tok across 372 dispatches") was **an artifact**: those 372 dispatches are the
one-time `InitV5Ksplit` init submission (one build per registered tensor) that the
NC16_HAL_PROFILE sink averages into the per-token rate (it averages all
submissions with >=300 dispatches, including init, over the last <=8 "big" subs).
re-running with 12 vs 24 measured tokens produced identical per-token rows,
confirming the init-contamination. the real steady-state top kernel is
`nc16_k1_bf16_v5_multi` (~10 ms/tok, GDP 6-way in-proj stacks streaming ~114 MB
each at ~230 GB/s) - the dense BF16 DRAM bandwidth wall is real, but build_ksplit
is not per-token work.

## sanity (live, end of session)

- `scf.while` matches in `kernels/gpu/`: **0** (zero GPU spin-waits)
- DPM: **auto**; gpu_busy_percent: **0** at idle; SCLK boosts 600->2366 MHz under
  load (verified with 200 ms sysfs sampling during runs); MCLK 1000 MHz
- stray procs (this agent's benches/compiles): **0**; /dev/accel/accel0 never opened
- peak total RAM **15.90 GiB** (RSS+HAL accounting), **VmSwap = 0 KiB** in every run
- sanitizer gate (`--sanitizer=all`, 1-WG compile gate): **17/17 kernels**
  status=OK, hazards=0, spills=0 (logs: `results/loom_compile_gate.log`);
  deploy builds without sanitizer instrumentation (sanitizer hsacos cannot load:
  HAL does not provision `iree_asan_config`) - `results/loom_compile_deploy.log`

## checks run (all on the final fixed tree unless noted)

- build: cmake+ninja **61/61** targets OK
- loom compile gate: **17/17** kernels hazards=0 spills=0 status=OK (incl. the 3
  reverted kernels re-gated after restore)
- C++ unit binaries: **7/7 PASS** (test_uring_rls, test_ready_first_moe,
  test_penumbra_lmhead, test_suffix_radix, test_gdp_ring, test_warm_prefill_minmax,
  test_radix_prefill_floor)
- python: `test_dense_w2_zskip.py` ALL CHECKS PASS; `test_nc16_v6.py` **148/148**;
  `test_dflash2_tlwu.py` **9/9**
- live `e2e_gpu` (flight-methodology bench, k1 on, chained 1-CB on): **golden 12/12
  x3 independent runs**, deterministic pass1==pass2, ssd_misses=0, penumbra 12/12
- live `e2e_nvme` (32 novel tokens, O_DIRECT io_uring): p50 52.40 ms, hit 83.1%,
  spec_prefetch 851 issued / 226 ready + 335 inflight hits / 290 wasted, peak 15.90 GiB
- packer: `make -C packer` clean (0 warnings), incl. new `libdense_w2_zskip.so` +
  `libk1repack.so` (makefile conflict resolved as union)

## merges on this branch

`perf/k1-22ms-v6` (3d30036), `feat/v6-pack-slim` (4a2a6fd), `perf/dense-w2-zskip`
(1bfdee4), `feat/tlwu-dflash2` (227792f) - all forked from ee6c758, merged cleanly
(one makefile conflict, resolved as union). then two fix commits on top:
`7561447` (kernel salvage revert) and `3527f05` (RAM clamp fix).

## skipped / not done (honest list)

- **22-24 ms target: not reached.** best honest warm K=1 p50 is 36.4 ms. the merge
  added no speed; its kernel wins were the broken #962 salvage (reverted).
- **DWZ-48 runtime wiring: not done.** the merge brought the kernel
  (`nc16_dense_w2_zskip.loom`, gate-passing), packer codec, and tests, but no
  dispatch site exists in `runtime/nc16_decode_step.cc` / `engine/*` (verified by
  grep: zero `dwz` references in runtime/engine sources). wiring it needs a
  sidecar build + loader + dispatch integration - a large task, not started.
  offline audit data: dwz48 packs the 32 dense/shared w2 to 710.26 MiB vs live
  k1zskip16 842.97 MiB, with ~0 MiB/tok read at measured activation sparsity.
- **v6.nc16 live load: not possible yet.** `engine/archive.py:320` rejects
  version 6 ("expected 2, 3, or 5"); the C++ `Nc16V6Loader` exists and its python
  format tests pass (148/148) but nothing connects it to the engine. all live
  numbers above are on the v5 model (the default path symlink).
- **SHK2_4W into more dense tensors: not extended.** `sfc_bf16_shk2_gemv` is
  wired only via the `.k1shk2` sidecar (gdp 6-way in-proj, mlp w1, shared w1) and
  `NC16_K1_SHK2` defaults to 0 (the 3.08 GB sidecar does not fit the RAM cap
  together with a useful expert cache). left off.
- **tlwu live real-tap A/B (BF16 vs MXFP4 vs Q3_G64 AL): not done.** needs new
  tap-capture plumbing in the runtime (read `ws.x_norm` at sublayers
  [5,21,39,57,72] during live decode) plus a drafter-in-the-loop harness; the
  CPU drafter itself is verified (9/9 tests, Q3_G64 pack 164.85 MiB bit-exact
  round-trip) but no live acceptance length was measured.
- **Verify-K (K=4/8/16) live bench: not run** (bench_verify_k_72l.py exists;
  suffix-spec paths not exercised this session).
- warm-cache 32.8 ms flight baseline could not be reproduced exactly (different
  session/clock conditions); comparison is against same-session pre-merge 38.05 ms.

## not exercised

verify-k K=4/8/16 live decode, suffix-spec/OmniSuffix live paths, NC16_K1_SHK2=1
configuration, v6.nc16 engine load, DWZ-48 dispatch, tlwu live acceptance,
multi-token (K>1) verify paths, NPU prefill paths (never opened /dev/accel/accel0),
abliteration live path, cold-cache first-token prefill latency as a metric.
