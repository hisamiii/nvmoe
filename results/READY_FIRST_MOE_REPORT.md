# Ready-First Out-of-Order MoE Execution + Low-Rank Router Probe + Dynamic Prefill RAM Reclamation

**Branch:** `perf/ready-first-moe` (base `ee6c758` + merge of `perf/decode-ssd-overlap` @ `c84813d` (#952))
**Hardware:** `flowz13` (Ryzen AI MAX+ 395, 30 GiB RAM, 0 swap, `WD PC SN5000S` 1 TB QLC NVMe Gen4)
**Safety & Coexistence:** Strictly `0%` GPU / `0%` NPU (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on every command; zero `/dev/kfd` or `/dev/accel/accel0` opens; `#949` owns GPU, `#950` owns NPU). Read-only on `models/nemochonk-nano-95b-mxfp4-v5.nc16`. Benchmark peak RSS `675-969 MiB` (`<= 2.0 GiB` cap), `nice -n 10`, `stray_procs = 0`. NVMe contention audited per row via `/sys/block/nvme0n1/stat` (`sys` ratio): `1.00-1.09x` (a background tenant pushed ~101 MB/s of unrelated NVMe reads during runs 1-2; run 3's 64-token rows measured at `sys = 1.00x`).

---

## 1. Executive Summary

| Deliverable | Result | Verdict |
|---|---|---|
| **1. Ready-first out-of-order MoE execution** | Live SN5000S trace replay: exposed SSD wait **`9.51-10.73 ms` -> `5.44-7.17 ms/tok` (`-33% to -45%`)** vs the faithful current-runtime baseline; p50 **`43.8 -> 40.9 ms/tok`**. Beats even #952's optimistic timing model row (`6.7-7.0 ms`). | **WIN** (bench-proven; runtime hook compile-verified, GPU path not exercisable under the 0% GPU rule) |
| **2. Tiny low-rank `L -> L+1/L+2/L+3` router probe** | Rank-32 shared-trunk probe (`3.70 MiB` fp16, fits `<= 4 MiB`): held-out top-10 recall `13-20%`, **cold-miss recall `7.5-8.0%`, cold precision `2.6-2.7%`**; every live probe-lookahead row is **worse** than both #952's stack and no-lookahead ready-first (`16.3-42.5 ms` wait vs `5.4-7.0 ms`). | **LOSES** to #952's `TokenExpertTable` + progressive RLS (honest negative) |
| **3. Dynamic prefill-mode RAM reclamation** | `ModeSwitchPoolManager` lends `+661 MiB` decode-only RAM to the prefill expert pool (`+234` v5 slots @ 2.82 MiB, `+260` v6 slots @ ~2.54 MiB) inside the `16.00 GiB` cap, zero-leak over 10k mode cycles; live cold-SSD byte cut on the real `prefill_code` trace: **`0%` (B=16) to `-7.5%` (B=4096)**. | **WIN** (modest but real, grows with B) |

---

## 2. Deliverable 1: Ready-First Out-of-Order MoE Execution

### 2.1 Root Cause (primary source: `runtime/nc16_decode_step.cc`)
Within one MoE layer body (`RunMoeBodyAndChainTail`), cache-hit expert compute is already dispatched before the demand wait and overlaps the NVMe DMA, but **all miss expert compute is dispatched only after `UringWeightProvider::WaitForTags` returns for EVERY demand tag** (three identical wait sites in the K=1, CB-MS-prelaunch, and ordinary branches). The slowest 1-2 cold SSD misses therefore stall the whole layer: GPU idles during the residual wait, then all miss compute serializes on the critical path.

### 2.2 Implementation
- **`runtime/ready_first_moe.{h,cc}`** (new): `PartitionByReadiness` (deterministic `ready_ram` / `pending_ssd` split), `ReadyFirstMissTracker` (per-`io_tag` incremental completion tracking; **fixed accumulation order = (top-k rank, slab slot), independent of completion order**), `DeterministicAccumulate` (CPU reference proving out-of-order compute + fixed-order FP32 accumulate is **0-ULP bit-exact**), and `ReadyFirstLayerModel` (analytic critical-path model of baseline vs ready-first semantics).
- **`runtime/nc16_decode_step.cc`** (env-gated hook, `NC16_READY_FIRST_MOE=1`, **default OFF** so #949's GPU path is untouched): demand tags registered in the tracker at collection; `ProcessCqeCompletions` marks completions incrementally; new `ReadyFirstWaitDemand` + `MaterializeReadyMisses` helpers reap CQEs one at a time and materialize each miss slab header the moment its own read completes, wired into all three K=1 wait sites with a defensive wait-all fallback (exits when in-flight drains; never hangs, never changes results vs the default path). GPU miss-compute dispatch is unchanged in the hook (descriptor-bank layout constraint); per-miss early GPU dispatch is the documented integration seam.
- **`tests/bench_ready_first_moe.cc`** (new): live O_DIRECT io_uring replay on the real 49 GiB `v5.nc16` + real `decode_cot_code` 28-layer trace, real `UnifiedExpertCache` (V5DualEmaRls), GPU time modeled with the same calibrated busy-waits as #952 (`prolog 3.8 ms + 28x0.95 ms + lmh 1.75 ms`, anchored to `K1_250GBS_FLIGHT.md`). Rows model three wait semantics: `R0` = #952's timing model (flat 950 us spin, wait-all, miss compute unmodeled), `R1` = faithful current-runtime semantics (hit compute overlaps DMA, wait-all, then all miss compute serializes), `R2` = ready-first (each miss expert's compute dispatched the moment its own read(s) complete + incremental QD=4 refill as CQEs arrive).

### 2.3 Live SN5000S Results (warm=2560, real trace replay, 3 independent runs)

**32-token window:**

| Row | run 1 wait | run 2 wait | run 3 wait | run 3 p50 |
|---|---:|---:|---:|---:|
| R0: #952 M6-ref model (repro) | 6.68 ms | 7.02 ms | 6.68 ms | 41.72 ms |
| R1: faithful base (wait-all + serialized miss compute) | 8.56 ms | 9.91 ms | 9.51 ms | 43.77 ms |
| **R2: READY-FIRST** | **5.48 ms** | **5.44 ms** | **5.92 ms** | **40.85 ms** |
| R2 delta vs R1 | **-3.08 ms (-36%)** | **-4.47 ms (-45%)** | **-3.59 ms (-38%)** | **-2.92 ms** |

**64-token window:** R1 `9.93 / 10.73 ms` -> R2 `6.31 / 7.17 ms` (**-3.62 / -3.56 ms, -36% / -33%**); p50 `43.70 / 42.74` -> `40.82 / 40.21 ms` (run 3 rows at `sys = 1.00x`).

All rows: `44.9-46.4` cold misses/tok (`124.8-129.2 MiB/tok` demand), identical I/O volume (`131.9-136.8 MiB/tok` total) — ready-first hides latency, it does not change bytes. Effective demand bandwidth during exposed wait rises `13.2-13.8 -> 18.9-24.0 GB/s`.

**Honest notes:** (a) R1 is *more* pessimistic than #952's published model because it charges the miss-compute serialization #952's sim did not model; R2 beats R0 as well, so the win does not depend on that modeling choice. (b) The win is proven in a faithful *model* of the runtime's dispatch semantics with real NVMe; the real GPU dispatch rewiring is **not** exercised (0% GPU constraint, see Not Exercised). (c) Run-to-run wait variance is +/-1 ms (QLC burstiness + background tenant).

---

## 3. Deliverable 2: Tiny Low-Rank Residual Router Probe (honest negative)

### 3.1 Setup
`scripts/ready_first_router_probe.py`: ridge + truncated-SVD reduced-rank regression, fit **strictly** on `H_28L_prefill.npy` + `routing_28L_prefill.npz` (4096 tok), evaluated **strictly held-out** on `H_28L_decode.npy` + `routing_28L_decode.npz`. Task: from hidden state at layer L of token t, predict the top-10 routed experts of layers L+1..L+3 of the **same** token (1-3 layers of io_uring runway). Two architectures: `independent` (per (L,d) 768->r->512) and `shared` (per-L trunk 768->r + per-(L,d) r->512 head).

### 3.2 RAM Accounting (fp16 storage)
| Config | Params | fp16 | `<= 4 MiB`? |
|---|---:|---:|---|
| shared trunk r=16, 3 heads | 970,752 | 1.85 MiB | fits |
| **shared trunk r=32, 3 heads (exported)** | 1,941,504 | **3.70 MiB** | **fits** |
| shared trunk r=64, 3 heads | 3,883,008 | 7.41 MiB | over |
| independent r=64 (78 pairs) | 6,389,760 | 12.19 MiB | over |
| literal "768->64->512 per layer", one horizon | ~2.1M | ~4.1-4.4 MiB | marginally over (noted) |

### 3.3 Held-Out Results (decode trace)
Top-10 recall (all experts): window [2048,4096): **L+1 `20.4%`, L+2 `20.1%`, L+3 `19.9%`** (persistence baseline `IDX[L,t] -> IDX[L+d,t]`: `2.0%`; random: `2.0%`). Window [2560,2624): `13.1 / 13.2 / 12.8%` (python and C++ evaluators agree exactly — cross-validated).

**Cold-miss metrics with REAL cache residency** (V5DualEmaRls, 3850-slot capacity, residency snapshotted per layer per token in `bench_ready_first_moe` Part C, eval tok [2560,2624)):

| Horizon | top-10 recall | cold-miss recall | cold precision |
|---|---:|---:|---:|
| L+1 | 13.1% | **7.5%** (2670 cold) | **2.7%** |
| L+2 | 13.2% | **7.8%** (2494 cold) | **2.6%** |
| L+3 | 12.8% | **8.0%** (2322 cold) | **2.7%** |

### 3.4 Live SN5000S Verdict: the probe LOSES
Every probe-driven lookahead row is worse than both the #952-calibrated stack (R0) and no-lookahead ready-first (R2):

| Row (32-tok, run 3) | wait | total I/O | pf precision |
|---|---:|---:|---:|
| R0: #952 stack (calibrated r=90/p=85) | 6.68 ms | 131.9 MiB | 89.0% |
| R2: ready-first, no extra lookahead | 5.92 ms | 131.9 MiB | 89.0% |
| R6: ready-first + probe L+1..L+3 (top-3 gate) | 16.52 ms | 225.1 MiB | 6.4% |
| R7: ready-first + probe (top-10 ungated) | 42.49 ms | 254.5 MiB | 5.3% |

At `2.6-2.7%` cold precision, prefetch candidates are ~97% wasted reads; they occupy the QD=4 NVMe slots and starve demand misses (total I/O nearly doubles). **Two to three layers of extra runway does not help when per-prediction precision is single-digit.** #952's `TokenExpertTable` + progressive RLS (86-90% fused recall) remains the winning lookahead source. (Rows R3/R4, my simplified RLS-score staging, also flood — they do not replicate the runtime's full gating chain (`spec_cand` precompute, cutoff vs topk-th key + depth margin, `consec_zero_miss_layers`, call-site frequency), so they are reported as an upper bound on ungated RLS staging, not as the shipping configuration; the shipping #952 stack is represented by R0.)

---

## 4. Deliverable 3: Dynamic Prefill-Mode RAM Reclamation

### 4.1 Implementation
**`runtime/mode_pool.{h,cc}`** (new): `ModeSwitchPoolManager` — registers decode-only regions, `EnterPrefillMode()` lends them to the expert slab pool, `EnterDecodeMode()` restores them; hard `<= 16.00 GiB` truthful-total cap enforced on every transition; double-enter/double-exit/unbalanced transitions rejected; `AuditZeroLeak()` verifies every region's borrowed flag matches the mode. Wired into `tests/bench_ready_first_moe.cc` Part D, which drives the mode transitions around each measurement arm.

Region sizes: Penumbra screen `400 MiB` (verified against `engine/model_engine.py`: legacy Q4_CS `lmh_gib = 0.40`); DFlash2 drafter `232 MiB` and GDP spec ring `29 MiB` are **task-specified, not independently verified** against engine sources (the drafter exists: `engine/dflash2_drafter.py`, 921.72M params; the ring exists: `GdpSpecRing` BF16 config in `engine/model_engine.py:504`).

### 4.2 Live Cold-SSD Byte Cut (real `prefill_code` routing trace, V5DualEmaRls both arms, base pool = 3596 v5 slots)
`+661 MiB` borrowed = `+234` v5 slots @ 2.82 MiB mean slab (`+260` v6 slots @ ~2.54 MiB):

| B | decode pool cold | prefill pool cold (+661 MiB) | byte cut |
|---:|---:|---:|---:|
| 16 | 6.15 GiB (2248 miss) | 6.15 GiB (2248 miss) | 0.0% |
| 64 | 14.59 GiB | 14.43 GiB | 1.1% |
| 128 | 24.83 GiB | 24.09 GiB | 3.0% |
| 256 | 39.01 GiB | 37.14 GiB | 4.8% |
| 1024 | 123.50 GiB | 115.38 GiB | 6.6% |
| 4096 | 452.39 GiB | 418.41 GiB | **7.5%** |

The cut grows with B because extra capacity only pays off when experts are re-touched across tokens (B=16 has almost no reuse). Zero-leak asserts held across all mode transitions; peak RSS `675 MiB`.

---

## 5. Verification Ledger

| Check | Result |
|---|---|
| Full CMake build, all targets (`-O3 -Wall -Wextra`, C++20, incl. `nc16_decode` with the hook) | **PASS, 0 warnings** |
| `test_ready_first_moe` (new): partition determinism; tracker out-of-order completion + fixed accumulation order; **2000-trial 0-ULP bit-exact** out-of-order-compute + fixed-order-accumulate; layer model 20000 random configs never regress; pool manager 10k mode cycles zero-leak + cap enforcement | **PASS** |
| `bench_decode_ssd_overlap` (#952 anchor, rebuilt and rerun): unit tests (DEFER_TASKRUN/FIXED_FILE bit-exact, priority queue, progressive RLS) + M6 repro | **PASS** (M6 wait `5.90 ms` vs reported `6.09 ms`; peak RSS `969 MiB`) |
| `bench_ready_first_moe` (new): 3 full live runs, all rows | **PASS** (peak RSS `675-818 MiB <= 2 GiB`; `sys = 1.00-1.09x` audited per row) |
| Probe python/C++ metric cross-validation on identical window | **PASS** (exact match, `13.1/13.2/12.8%`) |
| Safety audit: `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on every command; no `/dev/kfd`/`/dev/accel/accel0` opens; v5.nc16 read-only; `stray_procs = 0` (all background processes awaited) | **PASS** |
| `test_uring_rls` standalone | not rerun (its components are exercised by the #952 anchor run above; `uring_provider.cc`/`rls_cache.cc` unmodified by this branch) |

## 6. Not Exercised
- Live GPU/NPU execution of the `NC16_READY_FIRST_MOE` hook in `libnc16_decode.so` (0% GPU hard constraint; #949 owns the GPU) — the hook is compile-verified and default-OFF only; the ms/tok win is proven in the faithful live-NVMe bench model, not on real GPU dispatch.
- Per-miss early GPU compute dispatch inside the real runtime (descriptor-bank layout constraint) — documented integration seam only.
- Verify-K path (`VkRunMoeBodyAndChainTail`) ready-first wiring — not wired.
- Live I/O on a packed `v6.nc16` (only `v5.nc16` exists on disk); v6 slot counts are projections from slab-size arithmetic.
- DFlash2 `232 MiB` / GDP spec ring `29 MiB` exact region sizes (task-specified; engine sources confirm the components exist but not these exact figures).
- R3/R4 rows do not replicate the runtime's full RLS gating chain (see 3.4).
