# Cross-Block "Draft-as-Crystal-Ball" NVMe Prefetch Specification (`#1018` + `PEARL`)

**Branch:** `feat/v7-crystalball-ddtree` (base `96ebe09`)  
**Target:** `NemoChonk-Nano-95B-A7B` (`72` sublayers: `32` GDP + `8` DSA + `28` Shortcut-MoE `512` experts `top-10` + `4` dense MLP) on `flowz13` (AMD Strix Halo `gfx1151` GPU + XDNA2 AIE2P NPU + `WD PC SN5000S` QLC PCIe Gen4 NVMe, `16.00 GiB` hard RAM cap, `0` swap).  
**Invariant:** **100% Strictly Lossless (`0.0 ULP`)**. Crystal-Ball only prefetches immutable `.nc16` expert weight slabs into RAM ahead of block `t+1`. It never drops experts, never biases target routing, and never alters FP32/BF16/MXFP4 compute order.

---

## 1. Motivation & Physical Timing Window

Under `PEARL` (`runtime/pearl_dflash.h`, `engine/pearl_dflash.py`), the XDNA2 NPU executes `DFlash2` (`tlwu` 5-layer `Q3_G64`, `164.85 MiB` weights, `B = 16` block draft) for block `t+1` concurrently while the `gfx1151` GPU verifies block `t`:

| Pipeline Phase | Measured / v7 Timing (`flowz13`) | Notes |
|---|---:|---|
| GPU Verify Block `t` (`K = 4..16`, `v7` target) | **`31.6 - 48.4 ms`** | `~31.6 ms` (`K=4`), `~38.0 ms` (`K=8`), `~44.0 ms` (`K=12`), `~48.4 ms` (`K=16`) |
| NPU `DFlash2` Block-16 Draft (`t+1`) | **`~2.0 - 4.0 ms`** | `1.95 ms` INT4 / `3.21 ms` `bfp16ebs8` / `<= 4.0 ms` `Q3_G64` block-16 |
| `#1018` Router-Predictor Head (`t+1`) | **`< 0.5 ms`** (`~0.18 ms` NPU / `~0.38 ms` CPU) | Runs immediately on `DFlash2` `[16, 3072]` final hidden states |
| **Available Cross-Block NVMe Window** | **`~27 - 44 ms`** (minus block-`t` demand I/O) | Idle NVMe tail after block `t`'s own cold misses complete |
| Thermal-Gated NVMe Budget (`<= 5.2 GB/s`) | **`~140 - 228 MiB`** (gross) | `~51 - 83` full `v6` slabs (`2.755 MiB` mean) or `~100 - 164` `w1`-only slabs (`1.39 MiB`) |
| Burst NVMe Ceiling (`5.786 - 6.00 GB/s`) | **`~156 - 264 MiB`** (gross) | Measured live on `SN5000S` with `SINGLE\|DEFER` + `IOSQE_FIXED_FILE` |

### Why Existing Within-Block `SpecPrefetch` Hits a Wall
As established in `results/DECODE_SSD_OVERLAP.md`, within-block lookahead (`L -> L+1`) has only `~0.95 - 1.5 ms` of per-layer GPU compute to hide `11.6+ MiB` cold-miss bursts (`>= 4` cold misses in a single layer occur on `12.5%` of layers). Furthermore, the `~4 ms` dense prologue (`4x MLP + 4x GDP`, blocks `0..4`) only has `TokenExpertTable` (`22-32%` recall on `M00..M02`).

**Cross-Block Crystal-Ball** breaks this per-layer barrier: because `DFlash2` produces the draft hidden states `H_draft[0..15]` for block `t+1` **30-40 ms before block `t+1` enters MoE layer `M00`**, we can predict the cold `(layer, expert_id)` union for ALL 28 MoE layers of block `t+1` and stream them in layer order (`M00 -> M27`) during block `t`'s idle NVMe tail.

---

## 2. `#1018` Router-Predictor Head Architecture (`< 0.5 ms`, `< 32 MiB` RAM)

### 2.1 Inputs & Outputs
- **Input:** `H_draft` of shape `[B, 3072]` (`B <= 16`, BF16/FP16) from `DFlash2Drafter.forward_block()` (`engine/dflash2_drafter.py:608-704`), plus per-position path acceptance probabilities `w[0..B-1]` (from `DFlash2` unary/selector probs or `DDTree` node path probs `P(path)`).
- **Target:** For each Shortcut-MoE layer `l in [0..27]` and expert `e in [0..511]`, predict the marginal activation probability `q_{p, l, e} = P(e in Top10_target(l, pos=p) | H_draft[p])`.

### 2.2 Factorized Low-Rank Head (Exact Shapes & Budgets)
A naive dense projection `3072 -> 14,336` requires `44.04M` params (`88.1 MiB` BF16). Instead, `#1018` uses a **2-stage factorized bottleneck** matching NemoChonk's `768`-dim expert latent geometry:

1. **Shared Bottleneck Projection:**
   - `W_shared`: `[3072, r]` with `r = 256` (default; `r = 512` high-accuracy option).
   - `z_p = SiLU(RMSNorm(H_draft[p] @ W_shared))` -> shape `[B, r]`.
2. **Per-Layer Router Heads:**
   - `W_route`: `[28, r, 512]` (INT8 per-channel quantized with FP16 scales) + `b_route: [28, 512]` (FP16, initialized from target `r_bias`).
   - `logits[p, l, e] = z_p @ W_route[l] + b_route[l]`.
   - `q_{p, l, e} = sigmoid(logits[p, l, e])`.

| Config | Params | Weight RAM (INT8) | Weight RAM (BF16) | Scratch RAM (`B=16`) | Total RAM | MACs (`B=16`) | XDNA2 NPU Latency | CPU 1-Thread (AVX-512 VNNI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r = 256` (Default)** | `4.47M` | **`4.32 MiB`** | `8.58 MiB` | `1.12 MiB` | **`5.44 MiB`** (`<= 32 MiB`) | `71.3M` | **`~0.14 ms`** | **`~0.38 ms`** |
| `r = 512` (High-Acc) | `8.93M` | **`8.60 MiB`** | `17.13 MiB` | `1.25 MiB` | **`9.85 MiB`** (`<= 32 MiB`) | `142.6M` | **`~0.24 ms`** | `~0.72 ms` (`~0.22 ms` 4T) |

*(Note: `r = 256` INT8 fits **5.9x** inside the `< 32 MiB` RAM cap and runs in **`0.14 ms`** on XDNA2 NPU immediately after `DFlash2` without leaving NPU SRAM/L2, or `0.38 ms` on 1 Zen 5 CPU core.)*

### 2.3 Position-Weighted Cold-Union Scoring & Deduplication
To avoid wasting NVMe bandwidth on low-probability tail positions (`p = 10..15`) or experts already resident in `UnifiedExpertCache`:

1. **Path-weighted union probability** (exact independent-trial upper bound across draft positions `p = 0..B-1`):
   ```
   P_need(l, e) = 1.0 - prod_{p=0}^{B-1} (1.0 - w_p * q_{p, l, e})
   ```
   where `w_p = P_path(p)` is the cumulative acceptance probability of position/node `p` (for `DDTree`, `w_p` is the exact node path probability; for linear `DFlash2`, `w_p = prod_{j<=p} p_draft[j]`).
2. **Residency filter (zero-cost bitmap check):**
   - Skip `(l, e)` immediately if `UnifiedExpertCache::IsResident(l, e) == true` (`14,336`-bit = `1.75 KiB` bitmap in L1 cache).
3. **Confidence tiering & slab mode selection:**
   - `P_need(l, e) >= theta_full` (default `0.60`): enqueue **full slab** (`2.755 MiB` mean `v6` `HUF_PAIR`, 1 SQE).
   - `theta_w1 <= P_need(l, e) < theta_full` (default `0.35 .. 0.60`): enqueue **`w1`-only slab** (`1.39 MiB`, 1 SQE via `UringWeightProvider::PrepareW1Read`), halving wasted NVMe bytes on misses/rejections while still cutting `w2` demand latency by `50%` when hit (validated in `results/DECODE_SSD_OVERLAP.md` Sec. 2, `M4`).
   - `P_need(l, e) < theta_w1`: do not prefetch.
4. **Online calibration (zero extra target FLOPs):**
   - Distilled offline via BCE against exact target `top-10` masks on `decode_cot_code` + `prefill` trajectories.
   - Optional online bias adaptation updates `b_route[l]` from the exact GPU router outputs already computed during block `t` verification (`< 10 us/block`).

---

## 3. `io_uring` Priority Queue, Thermal Gating & Cancellation Protocol

Directly builds on `runtime/uring_provider.h` (`UringPriorityQueue`, `IoPriority::kPrefetchDraft = 4`, `StagedIoRequest::draft_epoch`, `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`, `IOSQE_FIXED_FILE`).

### 3.1 Strict 5-Tier Priority Ordering
| Tier | Enum (`runtime/uring_provider.h`) | Owner | Scheduling Rule |
|---:|---|---|---|
| 0 | `IoPriority::kDemand` | Block `t` active layer `L` misses | Always dispatched first; never starved |
| 1 | `IoPriority::kPrefetchL1` | Block `t` `L+1` real-gate lookahead | Backfills up to `QD = 4` |
| 2 | `IoPriority::kPrefetchL2` | Block `t` `L+2` lookahead | Backfills when Tier 0-1 empty |
| 3 | `IoPriority::kPrefetchL3` | Block `t` `L+3` / prologue | Backfills when Tier 0-2 empty |
| 4 | **`IoPriority::kPrefetchDraft`** | **Block `t+1` Crystal-Ball union** | **Layer-ordered (`M00 -> M27`), fills idle NVMe window up to `QD = 4`** |

Within `kPrefetchDraft`, candidates are sorted by `(layer_band, -P_need(l, e))` where `layer_band = l // 4` (`M00..M03` first, then `M04..M07`, ..., `M24..M27`). Fetching early layers first ensures that even if the idle window closes early, block `t+1`'s opening layers (`M00..M07`, which also have the largest Belady gap per `BELADY_CACHE_HACKS_REPORT.md`) start with `0 ms` NVMe stall.

### 3.2 Thermal-Gated Bandwidth Pacing (`<= 5.2 GB/s`)
`WD PC SN5000S` (1TB QLC) sustains `5.786 GB/s` in short bursts (`QD=4`, `2.89 MiB` slabs) but throttles if sustained > `5.2 GB/s` under continuous decode:
- **Token-bucket pacer** in `UringPriorityQueue::PopForSubmit()`:
  - Refill rate: `R_cap = 5.20 GB/s` (`5.20 MiB/ms` steady; drops to `4.20 GB/s` if NVMe composite temp `/sys/class/nvme/nvme0/hwmon*/temp1_input >= 70000` mC).
  - Burst capacity: `B_cap = 16 MiB` (`~5.8` slabs).
  - `kDemand` (Tier 0) always bypasses the Crystal-Ball token bucket (never delays critical-path misses), while `kPrefetchDraft` (Tier 4) only pops when `tokens >= slab_bytes`.
- **Per-block byte budget:** `B_draft_max = min(R_cap * T_idle_est_ms, max_staging_slots * slab_bytes)` where `staging_slots = 64` (reuses existing `AlignedSlabPool` ring or unpinned tail slots inside `16.00 GiB` cap, **0 extra RAM**).

### 3.3 Exact Cancellation & Zero-Pollution Commit on Partial Block-`t` Rejection
Every `kPrefetchDraft` request is tagged with `(draft_epoch = block_t_id + 1, assumed_prefix_hash)`. When GPU verification of block `t` finishes with `a` accepted tokens out of `K`:

1. **Full Acceptance (`a == K` and bonus token matches PEARL assumption):**
   - `draft_epoch` is **VALID**.
   - Completed staging slabs for `draft_epoch` are promoted into `UnifiedExpertCache` with `0` memcpy (pointer swap into slab pool) and pinned for block `t+1`.
   - Remaining queued `kPrefetchDraft` entries are promoted to `kPrefetchL1..L3` as block `t+1` begins.
2. **Partial Acceptance (`a < K`) or Bonus Mismatch:**
   - **Zero-I/O Userspace Cancellation:** All unsubmitted `UringPriorityQueue` entries with `draft_epoch == stale` are immediately purged (`cancelled_zero_io++`, `0` syscalls, `0` NVMe bytes).
   - **In-Flight Drain (`<= QD = 4` SQEs = `<= 11.0 MiB`):** Rather than issuing `IORING_OP_ASYNC_CANCEL` (which races with `~511 us` NVMe completions on `SN5000S`), the `<= 4` in-flight reads drain into scratch slots marked **`polluted = true` (H1c zero-admit from `BELADY_CACHE_HACKS_REPORT.md`)**.
   - **Zero Cache Pollution:** Stale slabs are NEVER admitted into `UnifiedExpertCache` (avoiding the `-1.98 pp` real-token hit-rate regression measured under 40% draft rejection), EXCEPT if a slab happens to be requested by the revised block `t+1` within its staging TTL (a "lucky topic hit", promoted on demand at `0` I/O cost!).
   - **Topic-Invariant Early-Layer Reuse:** Because MoE expert routing is strongly topic-correlated across adjacent tokens (as shown by `BELADY_CACHE_HACKS_REPORT.md` reuse-distance distributions), even on partial rejection a fraction `rho_reuse` (`~0.25 - 0.45`) of already-completed staging slabs are still hit by the revised block `t+1` and rescued before eviction.

---

## 4. Expected Performance & Simulator Calibration

`scripts/sim_crystalball_prefetch.py` simulates this exact pipeline across:
- Predictor top-K recall: `0.50 .. 0.95`
- Cache hit rate: `0.60 .. 0.95`
- Expected accepted length `E[accepted_len]`: `4 .. 16`
- Real `flowz13` `v7` timings: GPU verify `31.6 - 48.4 ms`, NVMe `5.2 - 6.0 GB/s`, `28` MoE layers, `512` experts/layer, `top-10`, `v6` mean slab `2.755 MiB`, NPU draft + `#1018` overhead `4.35 ms`.

See `scripts/sim_crystalball_prefetch.py` output for the full sweep tables.
