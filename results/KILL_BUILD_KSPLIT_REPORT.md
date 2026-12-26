# kill build_ksplit: the premise was wrong, and here is the proof

branch `perf/kill-build-ksplit`, worktree `/home/q/.local/share/seimei/worktrees/659f7961-nemochonk-kill-build-ksplit`,
based on `a612f84`. `gfx1151` 40 CU, `DPM=auto`, `0` swap, `/dev/accel/accel0` never opened, no `rocprofv3`,
no `expandable_segments`, no `torch.compile`.

**headline: `nc16_tans_bf16_v5_build_ksplit` does not run per token. it is a load-time kernel that
`InitV5Ksplit()` dispatches 372 times, once per dense tensor, into a persistent 48.25 MiB buffer, and it is
dispatched zero times per token. path a of the mission ("precompute once at model load") is already the shipped
design. the `~20.05 ms/tok` (warm K=1) and `~45 of 71 ms` (live verify) attributed to it by #994 are a profiler
accounting artifact: the model-load submission (372 dispatches, ~100 ms) cleared the profiler's
`>= 300 dispatches` filter and was averaged into the per-token window. that arithmetic reproduces the claimed
numbers exactly. the profiler is fixed in this branch, the real per-token profile is below, and the one
measurable win taken from it is a bounded spin at the wait site worth `+0.8%` on warm K=1 p50 (3/3 pairs).**

## 1. metric deltas vs `a612f84`

| measurement | base | this branch | delta |
|---|---|---|---|
| warm K=1 `e2e_gpu` p50, 12 tok, interleaved A/B, 3 pairs | `36.198 ms` mean | `35.951 ms` mean | **`-0.68%`**, 2/3 pairs |
| live 16-token `verify_k` `ms_min`, interleaved A/B, 5 pairs | `171.07 ms` mean | `163.86 ms` mean | **`1.044x`**, 4/5 pairs, ids identical |
| live 16-token `verify_k` `ms_p50`, same pairs | `194.37 ms` mean | `191.60 ms` mean | `1.014x`, 4/5 pairs |
| warm K=1 p50, spin on vs off, same binary, 3 interleaved pairs | `36.815 ms` mean (spin 0) | `36.535 ms` mean (spin 2000) | `-0.76%`, 3/3 pairs |
| per-token GPU span (warm K=1, corrected profiler) | n/a | `37.753 ms/tok`, 747 dispatches | baseline for §5 |
| live verify `verify_k` GPU per call (corrected, whole-run) | n/a | `~159 ms`, over ~500 submissions of a few dispatches each | 82 submits/token: host-driven loop |

the only behavioural runtime change is `NC16_HAL_SPIN_US` (default `2000`): `nc16_hal_wait` now polls
`iree_hal_semaphore_query` for a bounded budget before falling back to the blocking
`loom_run_hal_semaphore_wait`. everything else is diagnostics behind env vars, inert unless set.

## 2. the `build_ksplit` claim, disproven four ways

1. **call site.** `grep InitV5Ksplit runtime/*.cc` returns the definition (`nc16_decode_step.cc:2018`) and one
   caller, `nc16_decode_step.cc:8607`, inside `nc16_decode_create`. the kernel's only two dispatch sites
   (`:2019`, `:2135`) are both inside that function. nothing on the token path can reach it.
2. **trace.** new `NC16_V5_KSPLIT_TRACE=1` prints, exactly once per process:
   `[InitV5Ksplit] tensors=372 total_bytes=50593792 (48.250 MiB)`
   (`results/kill_build_ksplit_logs/dispatch_tally_k1.log`).
3. **host dispatch tally.** new `NC16_DISPATCH_TALLY=1` counts dispatches by the export name the runtime
   actually loaded (independent of the device profiler). over a 4-token run the tally totals
   `nc16_tans_bf16_v5_build_ksplit` at **exactly 372 dispatches**, and per grid shape
   `100 [48x1] + 36 [64x1] + 32 [144x1] + 32 [1x1] + 32 [24x1] + 32 [2x1] + 32 [72x1] + 28 [12x1] + 28 [8x1]
   + 16 [4x1] + 4 [192x1] = 372`, i.e. one per entry of the init list, no per-token repetitions.
4. **corrected device profile.** same 747-dispatch token, `NC16_HAL_PROFILE=1`, fixed accounting:
   **zero `build_ksplit` rows**
   (`results/kill_build_ksplit_logs/k1_profile_fixed.log`). the rows are replaced by the kernels that really
   run, listed in §5.

the 48.25 MiB figure also settles the RAM question the mission raised: the persistent k-split tables cost
`48.25 MiB` of device memory, allocated once, and peak RSS stays at `15.90 GiB` against the `16.00 GiB` cap
with `0` swap, so they do not break `can_chained_1cb` either (`gpu_submits=1.0`, `ssd_misses=0`).

## 3. the actual profiler bug (why #994 saw a phantom 20 ms)

`loom_gpu_hal.cc` summarized "steady 1-CB submissions" by keeping every submission with
`>= 300 dispatches`. the model-load batch is one such submission: `InitV5Ksplit` issues 372 dispatches in a
single blocking batch. with only 4-5 token submissions recorded, that load batch landed inside the averaging
window and its one-time cost was divided by the token count and credited to whichever kernel it ran:

```
warm K=1   #994: "nc16_tans_bf16_v5_build_ksplit, 11 grid shapes ~20.05 ms/tok"
           model-load batch 100.2 ms / 5 subs                          = 20.05 ms/tok   (exact)
live vk16  #994: "~45 of 71 ms"
           2 InitV5Ksplit batches 136.0 ms / 3 subs                     = 45.30 ms/tok   (exact)
```

the same dilution inflated the reported span (`58.165 ms/tok` warm, `71.193 ms/tok` verify) because
`tot_span_ms` averaged over the window too. the true warm K=1 span on this box today is `37.753 ms/tok`.

fix: skip the first big submission of the process (model load) whenever a steady submission exists, and print
`load_subs_skipped=` in the header so the skip is visible rather than silent. also added
`NC16_HAL_PROFILE=2`, which sums every submission after load instead of averaging the last few: required for
the live verify path, which is a host-driven loop with ~500 submissions and no single dominant one.

## 4. what shuts the mission's two paths down

| mission path | verdict |
|---|---|
| A: precompute k-split tables once at load | **already shipped.** 372 tensors, 48.25 MiB, one blocking batch in `nc16_decode_create`. nothing to move. |
| B: dispatch a direct kernel instead of `build_ksplit + ksplit` | **moot.** `build_ksplit` is not on the token path, so there is nothing to replace at decode time. the per-token `ksplit` GEMV family is a separate kernel and §5 measures it. |

## 5. the real per-token profile (warm K=1, corrected)

`NC16_HAL_PROFILE=1`, 8 steady subs, 747 dispatches/tok, span `37.753 ms/tok`
(`results/kill_build_ksplit_logs/k1_profile_fixed.log`):

| kernel | n/tok | ms/tok | share | avg us |
|---|---|---|---|---|
| `nc16_k1_bf16_v5_multi [291x1]` | 32 | **13.065** | 34.6% | 408.3 |
| `nc16_k1_mxfp4_v5_w1_batch [32x10]` | 28 | 3.178 | 8.4% | 113.5 |
| `nc16_k1_bf16_v5_ksplit [64x4]` | 28 | 2.866 | 7.6% | 102.3 |
| `nc16_k1_e8m0_v5_batch [20x1]` | 28 | 2.726 | 7.2% | 97.4 |
| `nc16_k1_mxfp4_v5_w2_zskip_batch [8x10]` | 28 | 2.425 | 6.4% | 86.6 |
| `nc16_k1_bf16_v5_w2_zskip [64x3]` | 32 | 2.090 | 5.5% | 65.3 |
| `nc16_k1_bf16_v5_ksplit [192x4]` | 4 | 1.689 | 4.5% | 422.2 |
| `nc16_k1_bf16_v5_ksplit [48x4]` | 36 | 1.431 | 3.8% | 39.8 |
| `nc16_k1_bf16_v5_ksplit [48x8]` | 32 | 1.308 | 3.5% | 40.9 |
| `nc16_k1_gpu_route_top10 [1x1]` | 28 | 1.029 | 2.7% | 36.8 |
| `nc16_k1_bf16_v5_multi_ks [72x8]` | 8 | 0.998 | 2.6% | 124.7 |
| `nc16_k1_ksplit_combine [12x1]` | 100 | 0.990 | 2.6% | 9.9 |

family sums: `ksplit` GEMV `8.48 ms` (156 dispatches), `ksplit_combine` `1.22 ms` (192 dispatches),
`e8m0` `2.73 ms`. the single biggest item, `multi`, is 34.6% of the token on its own.

the direct-path bandwidth context (`--mode sublayers`, same box, same run):
`4493.4 MB phys in 28.019 ms = 160.4 GB/s phys / 240.7 GB/s raw`, with the worst classes
`dense_ffn_w2 90.9 GB/s`, `moe_gate_down 107.7`, `dsa_qkv_3way 125.9`. the mission's
`35.8 -> 20-26 ms` K=1 target needs the dense classes at `240 GB/s` phys; today they run at `160`.
that is a codec/kernel project (TANS decode is compute-bound per byte), not a dispatch fix.

## 6. the real profile of the live 16-token `verify_k`

one call: **47 submits, 29 blocking waits, `161-234 ms` wall, `~159 ms` GPU** (82 submits/token). the waits
average `2.9 ms` and a 2 ms spin does not reduce them, so they are real GPU time, not wakeup latency: the
path is GPU-bound, but spread over ~500 submissions of a few dispatches each, which is why the old
per-batch summary only ever showed one of them.

whole-run aggregate, `NC16_HAL_PROFILE=2`, 493 submissions / 21281 dispatches / `953.430 ms` GPU over ~6 calls
(`results/kill_build_ksplit_logs/vk16_profile_wholerun.log`), top rows:

| kernel | n | ms | share |
|---|---|---|---|
| `nc16_mxfp4_v5_w2_zskip_verify_k_batch [8x10]` | 168 | 147.716 | 15.5% |
| `nc16_k1_bf16_v5_multi [291x1]` | 192 | 83.970 | 8.8% |
| `nc16_tans_bf16_v5_verify_ksplit_k16 [48x8]` | 300 | 45.295 | 4.8% |
| `nc16_mxfp4_v5_w1_verify_k_batch [32x10]` | 168 | 44.444 | 4.7% |
| `nc16_tans_e8m0_v5_decode_batch [10x1]` | 336 | 40.473 | 4.2% |
| `nc16_k1_bf16_v5_ksplit [48x8]` | 384 | 35.672 | 3.7% |
| `nc16_read_streams_rmsnorm [1x1]` | 4848 | 32.016 | 3.4% |
| `nc16_lm_head_verify_k16_screen_q4 [256x1]` | 3 | 29.685 | 3.1% |
| `nc16_tans_bf16_v5_verify_ksplit_k16 [144x4]` | 96 | 42.705 | 4.5% |
| `nc16_penumbra_eval_ids [1024x16]` | 3 | 24.149 | 2.5% |

so the 16-token verify is MoE GEMV bound (`w2_zskip_verify_k_batch` at `879 us` for a 28-layer sweep is the
biggest single line), and `lm_head screen` is `~9.9 ms` per call in 3 dispatches. the `build_ksplit` rows that
#994 put at `~45 ms` are not there.

## 7. interleaved A/B vs `a612f84`

both arms run byte-identical `.hsaco` (no `.loom` file changed on this branch), so this measures the runtime
change only: `log: results/kill_build_ksplit_logs/ab.log`, script: `results/kill_build_ksplit_logs/ab.sh`.

| measurement | base `a612f84` | this branch | delta |
|---|---|---|---|
| warm K=1 `e2e_gpu` p50, 12 tok, 3 interleaved pairs | `36.161 / 36.195 / 36.237` (mean `36.198`) | `35.635 / 36.622 / 35.596` (mean `35.951`) | **`-0.68%` mean**, new faster in 2/3 pairs |
| live 16-token `verify_k` `ms_min`, 5 interleaved pairs | `164.799 / 170.267 / 182.149 / 171.543 / 166.570` (mean `171.07`) | `163.827 / 161.325 / 161.859 / 164.564 / 167.702` (mean `163.86`) | **`1.044x`**, new faster in 4/5 pairs |
| live 16-token `verify_k` `ms_p50`, same pairs | mean `194.37` | mean `191.60` | `1.014x`, 4/5 pairs |
| 16-token verify **id parity** across both arms | 1 unique 16-id vector | the same vector | **identical set**, 16/16 |
| warm K=1 p50, spin on vs off, same binary, 3 pairs | `36.815` mean (spin 0) | `36.535` mean (spin 2000) | `-0.76%`, 3/3 pairs |

read the K=1 row as "about `-0.7%`, at the edge of this box's noise": the separate same-binary spin A/B
disagrees on nothing and is also `-0.76%`, so 5 of 6 paired comparisons favour the branch, but the effect is
small and pair 2 went the other way by `+0.43 ms`. the verify row is the more solid one: `1.044x` on best-of-5
with 4/5 pairs and identical ids.

the first verify A/B attempt (`.../ab.log`) produced nothing: `live_vk_tokblk_bench.py` opens the GPU
synchronously and refused all 10 runs with `GPU busy is 17-19%` right after the K=1 sweep. it was re-run alone
with a settle loop (`ab_vk.sh`) and is the `ab_vk.log` table above; `gpu_busy=0` and `/dev/kfd` free were
confirmed before it started.

## 8. checks run, with result

| check | result |
|---|---|
| runtime rebuild (`cmake --build runtime/build -j8`) | OK, `libnc16_loom_hal.so` + `libnc16_decode.so` current, 0 errors |
| `InitV5Ksplit` call count (`NC16_V5_KSPLIT_TRACE=1`) | 1 per process, `372 tensors / 48.250 MiB` |
| host dispatch tally (`NC16_DISPATCH_TALLY=1`) | `build_ksplit` = 372 dispatches total, 0 per token |
| warm K=1 golden, 12 tokens, 3 runs taps OFF | **12/12 exact in 3/3**, `ssd_misses=0`, `gpu_submits=1.0`, `gpu_waits=1.0`, `penumbra_hits=12`, `penumbra_fallbacks=0`, peak `15.90 GiB`, `swap 0 KiB` |
| warm K=1 golden, 1 run `NC16_TAP_CAPTURE=1` | **12/12 exact**, same counters (`results/kill_build_ksplit_logs/k1_golden_3x.log`) |
| golden token list | `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]` = the `GPU_FUSED_WMMA_K1_REPORT.md` list |
| spin A/B, 3 interleaved pairs, same binary | p50 `36.815 -> 36.535 ms`, `-0.76%`, spin wins 3/3 |
| live verify ids, base vs new, 5 pairs | see §7 |
| kernel compile / 1-WG sanitizer gate | **not applicable: no `.loom` file was edited on this branch.** verified instead: all 17 `kernels/gpu/*.loom` recompiled with `loom-compile --target=amdgpu:gfx1151` and `sha256` match the `runtime/build/kernels/*.hsaco` in use, 17/17 identical |
| GPU left clean | see §9 |

## 9. state left behind

GPU idle, `/dev/kfd` released, `0` stray processes, `0` swap. no kernel, no dispatch decision and no
`.hsaco` differs from `a612f84`; the branch adds diagnostics plus one bounded spin at the wait site.

## 10. what I did not do, and what the next worker should pick up

1. **no 1.5x-3x exists behind `build_ksplit`.** there was nothing to kill. any future effort aimed at that
   kernel name is wasted; the tally and the corrected header line now make the mistake visible in one run.
2. the live verify path is MoE-GEMV bound: `mxfp4_v5_w2_zskip_verify_k_batch [8x10]` alone is 15.5% of all
   verify GPU time at `879 us` per 28-layer sweep with an 80-workgroup grid. that is the place a real
   `1.5x` lives, and it is a kernel project, not plumbing.
3. warm K=1 is dominated by `nc16_k1_bf16_v5_multi [291x1]` (`13.07 ms`, 34.6%). its dispatches differ by
   `4x` in duration (`max 1708 us` vs `avg 408 us`), so a per-dispatch byte count is the first thing to add
   before touching it. i did not add one: the runtime window-binds the whole slab pool for several of these
   kernels, so `sum(binding lengths)` is meaningless for them (`246 GB` of "traffic" on a 12 GiB buffer) and
   a column that looks precise but is wrong is worse than no column.
4. "every wait costs 2.9 ms" is worth a second look on a quiet box: the spin measured `-0.76%`, so most of
   that is real GPU time, but the tail (`max` values 3-5x `avg`) suggests scheduling, not arithmetic.
