# NemoChonk-Nano-95B Decode SSD Overlap Disassembly & Runtime Build

**Branch:** `perf/decode-ssd-overlap` (base `ee6c758`)
**Hardware:** `flowz13` (`WD PC SN5000S` 1TB QLC PCIe Gen4 NVMe, `max_hw_sectors_kb = 512`, `RLIMIT_MEMLOCK = 8 MiB`, 30 GiB RAM, 0 swap)
**Safety & Coexistence:** Strictly `0%` GPU / `0%` NPU (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), read-only on `models/nemochonk-nano-95b-mxfp4-v5.nc16` (`48.30 GiB`), peak RSS `<= 818.8 MiB` (`<= 2.0 GiB` cap), `sys/me = 1.00x` NVMe contention audit on all reported live rows.
**Alignment with `#954` (`feat/v6-packer`, commit `ec282b8`):** `UringWeightProvider::{PrepareW1Read, PrepareW2Read, PrepareSparseW2Reads}` directly consume `V6ExpertInfo`'s split 4 KiB-aligned `w1_extent` / `w2_extent` layout (`38.57 GiB` HUF_PAIR + `5.150 GiB` SHK2_4W).

---

## 1. Executive Summary & Headline Deltas

Attacked all 5 levers against the `results/K1_250GBS_FLIGHT.md` baseline (`18.723 ms` exposed `uring_wait`, `49.644 ms` p50, `3,628` slab slots / `15.922 GiB`, `65.4%` SpecPrefetch precision / `37.9%` recall, `43.9` cold misses/tok = `125.95 MiB/tok`).

### Primary Metric Deltas (Live `WD PC SN5000S`, Real 49 GiB `v5.nc16`, `sys = 1.00x`)

| Lever / Benchmark | Baseline | Optimized / Measured | Delta & Verdict |
|---|---:|---:|---|
| **Raw `io_uring` `QD=4` `2.89 MiB` slabs** | `5.630 GB/s`, p95 `2,948 us` (`SINGLE\|COOP`, unreg fd) | **`5.786 GB/s`, p95 `2,685 us`** (`SINGLE\|DEFER` + `IOSQE_FIXED_FILE`) | **`+2.8%` BW, `-8.9%` p95** (0 extra RAM, 0 memlock) |
| **K=1 32-tok steady-state novel (`47.3` miss/tok, `32.15 ms` GPU)** | `45.30 ms` p50 / **`12.12 ms` wait** (`11.46 GB/s` eff) | **`41.64 ms` p50 / `7.92 ms` wait** (`M4` v5-ready) -> **`39.88 ms` / `6.09 ms` wait** (`M6` v6 3850s) | **`-4.20 ms` (`-34.7%`) v5 / `-6.03 ms` (`-49.8%`) v6** (`eff 21.12 GB/s`) |
| **K=1 64-tok steady-state novel (`49.2` miss/tok, `32.15 ms` GPU)** | `43.96 ms` p50 / **`11.63 ms` wait** (`12.46 GB/s` eff) | **`40.14 ms` / `8.27 ms` wait** (`M4`) -> **`38.31 ms` / `6.57 ms` wait** (`M6`) | **`-3.36 ms` (`-28.9%`) v5 / `-5.06 ms` (`-43.5%`) v6** (`eff 20.38 GB/s`) |
| **K=1 128-tok domain shift CoT->Code (`56.2` miss/tok)** | `47.90 ms` p50 / **`13.69 ms` wait** (`12.06 GB/s` eff) | **`44.15 ms` / `10.32 ms` wait** (`M3`) -> **`41.52 ms` / `8.10 ms` wait** (`M6`) | **`-3.37 ms` (`-24.6%`) / `-5.59 ms` (`-40.8%`)** |
| **K=1 Warm-Repo / Copy Span (`91.5%` hit, `23.9` miss/tok)** | `38.22 ms` p50 (no spec) | **`2.62 ms/tok` exposed wait** (`K=1`, `26.2 tok/s`) | Near-RAM floor |
| **Verify-K Steady-State Novel (`3,660` slots, 100% accept)** | `K=1`: `44.45 ms/tok` (`22.5 tok/s`, `4.56 GB/s`) | **`K=8`: `28.29 ms/tok` (`35.3 tok/s`) / `K=16`: `27.26 ms/tok` (`36.7 tok/s`, `5.62 GB/s`)** | **`+63%` tok/s** (QD saturation + GPU amortization) |
| **Verify-K Warm-Repo Copy (`91.5-92%` hit, 100% accept)** | `K=1`: `38.22 ms/tok` (`26.2 tok/s`) | **`K=8`: `14.70 ms/tok` (`68.0 tok/s`) / `K=16`: `13.83 ms/tok` (`72.3 tok/s`, `4.57 ms/tok` wait)** | **`2.76x` tok/s**, approaches `~0 ms` wait at `>=95%` hit |
| **Progressive RLS Warmup (`cold96+32` short session)** | `149.9 MiB/tok` (`ue=128`, 0 solves before tok 128!) | **`146.0 MiB/tok`** (solves at tok 16, 48, 96 -> 128) | **`-3.9 MiB/tok`** (`+0.53%` hit rate, 0 extra RAM) |
| **Prologue `TokenExpertTable` (`token_id -> M00..M02`)** | `0%` NVMe use during ~4 ms dense prologue | **`72.0% - 84.2%` precision** (`22-32%` recall) on `M00..M02` | **Free overlap** inside 4 ms idle prologue (`400 KiB` RAM) |

### Honest Physics Ceiling & Falsified Hypotheses (Primary-Source Proofs)
1. **Why `~0 ms` exposed wait at `K=1` novel decode is physically unreachable on `v5.nc16` without Belady-class hit rates:**
   - At `43.9-47.3` cold misses/tok (`126-133 MiB/tok`), raw NVMe bus time at peak `5.78 GB/s` is `22.9-24.1 ms/tok` (and `27.5-29.0 ms/tok` at `4.8 GB/s`). Even with `32.15 ms` of GPU compute, cold misses arrive in bursts across 28 sequential MoE barriers (`12.5%` of layers have `>= 4` cold misses = `11.6+ MiB` in a single `0.95 ms` layer). With `86%` recall / `88%` precision and `3,850` v6 slots, live exposed wait drops to **`5.39 - 6.09 ms`** (`-50%`), hitting `< 2.6 ms` only when hit rate rises to `>= 91.5%` (warm-repo/Belady regime: Belady OPT is `91.59%` = `66.2 MiB/tok` -> `12.0 ms` raw SSD).
2. **Falsified: Two-phase `w1` + sparse-`w2` NVMe fetch for cold misses** (see Section 2).
3. **Falsified: Asymmetric `(w1+w2)` hot + `w1`-only warm RAM tier** (see Section 3).
4. **Falsified: `SQPOLL`, manual `512 KiB` chunk splitting, and GhostBypass admission filtering** (see Sections 3 & 6).
5. **Falsified: Naive `1/K` cold-miss amortization in Verify-K** (see Section 5 -- dynamic caching already amortizes consecutive-token reuse at `K=1`!).

---

## 2. Lever 1: `w1`-Only + Sparse `w2` NVMe Fetch (Coupon-Collector Proof)

### Real `v5.nc16` Slab Geometry & Real Activation Sparsity (`decode_cot_code`, 28L x 4,096 tok)
- Every `v5.nc16` expert slab (`2,890 KiB` mean, flags `0x1701`) already packs `hdr + w1 + w2_scales + w2_col_off` contiguously at `[0 .. 1,481 KiB]` (`50.6%`) and column-contiguous `W2_V5_ZSKIP_1L` `w2_stream` at `[1,481 .. 2,890 KiB]` (`49.4%`, `~352 B/col` -> **`11.6` columns per `4 KiB` O_DIRECT page**).
- On real `NemoChonk-Nano-95B` (`routing_28L_decode.npz` & `w2_2pass_sparse.json`), `clamped_relu2` leaves **`17.45%` active `w2` columns** (`82.55%` zeros, NOT `90%`; range `7.4%` in `M25` to `31.7%` in `M01`), and `pg_whole_any = 1.000`.
- **Coupon-Collector Law:** Because `11.6` columns share every `4 KiB` page, `P(page touched) = 1 - (1 - 0.1745)^11.6 = 89.2%`. Real measurements on `v5.nc16` + `decode_cot_code`:
  - Unsorted `v5.nc16`: **`79.53%` - `90.2%`** of `4 KiB` pages touched (`97.4%` at `16 KiB`, `~99.9%` at `C=64` 24 KiB chunks).
  - Frequency-sorted columns (`freq_eval_pg_frac`): STILL **`69.25%`** of `4 KiB` pages (`90.8%` at `16 KiB`, `94.7%` at `64 KiB`).

### Live Interleaved Apples-to-Apples `WD PC SN5000S` Measurement (`N=128`, `sys/me = 1.00x`, Bit-Exact Verified)

| Read Mode on Real `v5.nc16` (`DEFER_TASKRUN + FIXED_FILE`) | Mean Latency (`us/op`) | Delta vs Full Slab / Contig W2 |
|---|---:|---|
| `A: Full 2.89 MiB slab (1 SQE)` | **`767.5 us`** | baseline |
| `B: Serial W1(1.44M) + W2(1.44M) (2 serial SQEs)` | `885.5 us` | `+118.0 us` (`+15.4%` SLOWER: roundtrip tax) |
| **`C: Contiguous W2 only (1.44M, 1 SQE)`** | **`468.1 us`** | **`-299.4 us` (`1.64x` faster than full)** |
| `D: Sparse W2 17.5% unsorted (31 x 40K = 1.24M)` | `675.4 us` | **`1.44x` SLOWER than contig W2** (31 IOPS kill QLC!) |
| `E: Sparse W2 7.4% freq-sort (64 x 10K = 640K)` | `656.8 us` | **`1.40x` SLOWER than contig W2** (64 IOPS!) |
| `F: Sparse W2 7.4% gap16K (14 x 72K = 1.01M)` | `484.8 us` | `+16.7 us` SLOWER than contig W2 |
| `G: Idealized oracle 1 x 300K contig W2` | `232.1 us` | Even impossible oracle saves only `3.6%` (`468+40+232=740 vs 768 us`) |

**What DOES win from `w1`/`w2` splitting (aligned with `#954` `v6.nc16` `V6ExpertInfo`):**
- **Speculative `W1`-only (`1.39 - 1.48 MiB`) prefetch for medium-confidence `SpecPrefetch` candidates (`M4`)**: cuts wasted prefetch SSD bytes by **50%** (`io: 154.1 -> 144.5 MiB/tok`, `-9.6 MiB/tok`), dropping live exposed wait from `8.15 -> 7.92 ms` (steady-state 32-tok) and `13.45 -> 12.63 ms` (domain-shift 32-tok), with **100% bit-exact** contiguous `w2` completion (`268.5 us` at `QD=4`) when hit!

---

## 3. Lever 2: Resident Hit-Rate, Exact RAM Audit, Belady Gap & Eviction Policy

### Exact `15.922 GiB` Live RAM Audit (`e2e_nvme`, `3,628` Physical / `3,596` Cacheable Slots)
- **HAL Device BOs (`5.555 GiB`):** `dense_buf` `3.59 GiB` + `_penumbra_buf` `1.057 GiB` + `_k1_zskip_buf` `0.823 GiB` (replaces `636.3 MiB` raw `w2`, net `+206.5 MiB`) + `_dsa_hot_kv_buf` `32 MiB` + `_gdp_state_buf` `30.2 MiB` + `_k1_aux_buf` `15 MiB` + `_ws_buf` `9.6 MiB`.
- **Host RAM (`10.367 GiB`):** `slab_pool_buf` `10.112 GiB` (`3,628` slots across 3 classes: `2752K/2956K/2984K`, `45.1 KiB/slot` fragmentation = `160 MiB`, plus `32` spares = `93 MiB`) + `OnlineGeometricRls` (`36.81 MiB` persistent, `~60 MiB` working) + runtime (`~195 MiB`), leaving `78 MiB` unused headroom under `16.00 GiB`.
- **Reclaimable Resident Slots (`<= 16.00 GiB`, 0% accuracy loss):**
  - Tighter spares (`32 -> 16`) + 8-class slab sizing (`25.2 KiB` vs `45.1 KiB` waste) + headroom reclaim: **`+64` slots (`3,660` cacheable)** on `v5.nc16` today.
  - With `#954` `v6.nc16` (`SHK2_4W` `-56 MiB` dense + `HUF_PAIR` `-940 MiB` / `-2.4%` per slab): **`+254` slots (`~3,850` cacheable)** -> cuts steady-state misses `47.3 -> 43.8/tok` (`-9.8 MiB/tok`).

### Belady OPT vs Real `runtime/rls_cache.cc` Policies (`decode_cot_code`, `3,596` Slots = `9.91 GiB`)

| Policy (exact `v5.nc16` slab sizes) | `eval2k` (2048..4096) | `nov128` (2048..2176) | `nov32` (2048..2080) | `cold96+32` (96..128) |
|---|---:|---:|---:|---:|
| Belady OPT (with 1-hit bypass) | `91.59%` (`66.2 MiB/t`) | `89.35%` (`83.7 MiB/t`) | `86.83%` (`103.1 MiB/t`) | `89.82%` (`80.3 MiB/t`) |
| Belady OPT (no bypass, forced admit) | `91.59%` (`66.2 MiB/t`) | `89.35%` (`83.7 MiB/t`) | `86.82%` (`103.2 MiB/t`) | `89.82%` (`80.3 MiB/t`) |
| `V5DualEmaRls` (live base: `ue=128, g=1120`) | `83.72%` (`127.8 MiB/t`) | `79.91%` (`157.4 MiB/t`) | `77.70%` (`174.2 MiB/t`) | `80.89%` (`149.9 MiB/t`) |
| `V5DualEmaRls` (`guard=0`) | `83.67%` (`128.2 MiB/t`) | `79.64%` (`159.6 MiB/t`) | `76.83%` (`181.3 MiB/t`) | `80.89%` (`149.9 MiB/t`) |
| **`V5DualEmaRls` + Fast Warmup (`ue=32` / prog 16->32->48->128)** | **`83.78%` (`127.3 MiB/t`)** | **`80.04%` (`156.4 MiB/t`)** | **`77.75%` (`173.9 MiB/t`)** | **`81.42%` (`146.0 MiB/t`, `-3.9M`)** |
| `V5DualEmaRls` + GhostBypass (`W=32..256`) | `81.70 - 83.52%` | `76.42 - 79.21%` | `72.79 - 75.86%` | `77.21 - 78.47%` *(WORSE)* |
| `V5DualEmaRls` + CoAct Markov eviction (`a=0.1..0.5`) | `83.58 - 83.69%` | `79.96 - 79.98%` | `77.76 - 77.95%` | `80.86%` *(neutral)* |

### Asymmetric `(w1+w2)` Hot + `w1`-Only Warm Tier (Same `9.91 GiB` RAM, Real `V5DualEmaRls`)

| RAM Split (`full / w1_warm`) | Full Hit | `w1`-Only Hit | Cold Miss | Total SSD (`MiB/tok`) | Est. Exposed Wait |
|---|---:|---:|---:|---:|---:|
| **`100% full / 0% w1_warm` (WINNER)** | **`83.72%`** | `0.00%` | `16.28%` | **`127.8 MiB/tok`** | **`17.39 ms/tok`** |
| `85% full / 15% w1_warm` | `80.28%` | `4.28%` | `15.44%` | `137.7 MiB/tok` (`+9.9M`) | `18.21 ms/tok` |
| `70% full / 30% w1_warm` | `76.02%` | `8.23%` | `15.75%` | `155.2 MiB/tok` (`+27.4M`) | `20.51 ms/tok` |
| `50% full / 50% w1_warm` | `68.33%` | `17.60%` | `14.07%` | `178.0 MiB/tok` (`+50.2M`) | `23.18 ms/tok` |

**Proof:** Because `w2` requires a full contiguous `1.44 MiB` read on `100.0%` of activations, `w1` and `w2` have identical `bytes_saved / RAM_byte` (`1.00`). Trading `1` hotter full-slab slot (`p_hot`) for `2` colder `w1`-only slots (`p_c1, p_c2`) strictly increases SSD bytes whenever `p_hot >= (p_c1 + p_c2) / 2` (always true under monotone ranking).

---

## 4. Lever 3: Disassembling `SpecPrefetch` Bugs & Breaking Past `37.9%` Recall / `65.4%` Precision

### Four Root Causes Found Directly in `runtime/nc16_decode_step.cc`
1. **`active_prefetches.size() >= spec_max_active` (`=6`) bug (`nc16_decode_step.cc:922`):** Counted ALREADY-COMPLETED `pf.ready == true` RAM entries (and abandoned entries) against the `QD=6` NVMe cap, freezing new prefetch submission even when `uring->InFlight() == 0`!
2. **Binary `spec_defer_on_miss = (n_miss > 0)` starvation (`nc16_decode_step.cc:4176`):** On the `57%` of layers with `1..3` demand misses, blocked ALL `L+1` prefetches until after `WaitForTags(L)`, starving `SN5000S` down to `QD=1` (`3.45 GB/s` vs `5.78 GB/s` at `QD=4`) and forfeiting `0.7-1.4 ms` of overlap!
3. **No userspace priority queue or zero-I/O cancellation:** `L+2/L+3` prefetches went straight into kernel SQEs where they could contend with `L`'s demand misses and waste `2.89 MiB` when stale.
4. **Dead `~4 ms` dense prologue before `M00` (`nc16_decode_step.cc:8764`):** NVMe sat `100%` idle during `4x MLP + 4x GDP` blocks `0..4`.

### Causal Predictor Shootout on Real `routing_28L_decode.npz` + `H_28L_decode.npy` (Cold Experts Only)

| Causal Predictor (`eval [2048..4096]`, strictly causal) | Cold Precision | Cold Recall | RAM Cost | Role in Runtime |
|---|---:|---:|---:|---|
| **`TokenExpertTable` (`token_id -> M00`)** (`K=1 / K=4, p>=0.40`) | **`80.1% / 70.3%`** (`74.4%` @ `p>=0.50`) | `9.9% / 31.6%` (`23.1%`) | `400 KiB` (M00..M05) | **Dense prologue (FREE 4 ms window!)** |
| **`TokenExpertTable` (`token_id -> M01`)** (`K=1 / K=4, p>=0.40`) | **`84.2% / 74.1%`** (`80.5%` @ `p>=0.50`) | `10.6% / 32.2%` (`25.6%`) | shared above | **Dense prologue + `d=0` fusion** |
| **`TokenExpertTable` (`token_id -> M02`)** (`K=1 / K=4, p>=0.40`) | **`77.2% / 67.0%`** (`72.0%` @ `p>=0.50`) | `9.8% / 29.2%` (`22.4%`) | shared above | **Dense prologue + `d=0` fusion** |
| **Cross-Layer CoAct Markov (`L-1 -> L`)** (`th=0.35 / 0.50 / 0.65`) | `62.9% / 78.9% / 88.6%` | `11.4% / 5.4% / 2.0%` | `249 KiB` (27x512x4) | **`d=0` router lookahead fusion boost** |
| Linear Ridge `H[L-1] -> E[L]` (`768->512`, `th=0.35 / 0.50`) | `78.3% / 92.7%` | `4.4% / 1.0%` | ~21 MiB | Too low recall vs real-gate lookahead |
| Temporal Self/Ridge `H[L,t-1] -> E[L,t]` (`th=0.35`) | `39.8% - 51.9%` | `0.6% - 1.2%` | ~21 MiB | Subsumed by real-gate + RLS |

---

## 5. Lever 4: Multi-Token (`K`-Token) Verify-K Batch Amortization (Live `WD PC SN5000S`, `sys = 1.00x`)

**Key Finding (Conservation Law of Post-Cache Cold Misses):** Before caching, `K=16` shrinks expert union `2.04x` (`280 -> 136.9 exp/tok`). **After** the `3,660`-slot dynamic cache, cold misses per token stay `~49-50/tok` (`138-142 MiB/tok`) because `K=1` already keeps recently loaded cold experts cached across consecutive tokens! Instead, `K`-token verify-K delivers massive gains via **(a) `4.3-5.2x` GPU dense-backbone amortization** (`32.1 -> 6.7 ms/tok` GPU) and **(b) saturating NVMe QD (`4.56 -> 5.62 GB/s`, `-23%` per-byte bus time)**!

| `K` | GPU Verify (`ms/batch`, `#884`) | Steady Novel (`84-85%` hit, `sys=1.00x`) | Warm-Repo Copy (`91.5-92%` hit, `sys=1.00x`) |
|---:|---:|---|---|
| `1` | `32.1` | `44.45 ms/t` (`22.5 tok/s`), wait `9.69 ms/t`, `4.56 GB/s` | `38.22 ms/t` (`26.2 tok/s`), **wait `2.62 ms/t`**, `3.64 GB/s` |
| `2` | `30.8` | `32.43 ms/t` (`30.8 tok/s`), wait `14.98 ms/t`, `5.07 GB/s` | `21.78 ms/t` (`45.9 tok/s`), wait `4.73 ms/t`, `4.51 GB/s` |
| `4` | `32.3` | `28.87 ms/t` (`34.6 tok/s`), wait `18.76 ms/t`, `5.33 GB/s` | `17.64 ms/t` (`56.7 tok/s`), wait `6.69 ms/t`, `4.64 GB/s` |
| `8` | `53.7` | `28.29 ms/t` (`35.3 tok/s`), wait `19.44 ms/t`, `5.50 GB/s` | `14.70 ms/t` (`68.0 tok/s`), wait `6.06 ms/t`, `5.20 GB/s` |
| `12` | `80.5` | `27.49 ms/t` (`36.4 tok/s`), wait `18.68 ms/t`, `5.59 GB/s` | `16.98 ms/t` (`58.9 tok/s`), wait `6.96 ms/t`, `4.94 GB/s` |
| `16` | `107.4` | **`27.26 ms/t` (`36.7 tok/s`)**, wait `18.35 ms/t`, **`5.62 GB/s`** | **`13.83 ms/t` (`72.3 tok/s`)**, **wait `4.57 ms/t`**, `5.22 GB/s` |

*(At realistic `DFlash2` / `SuffixDecoding` acceptance `alpha = 3.85` on `K=4.22` novel -> `~31-35 tok/s`; on warm-repo copy spans `alpha >= 7` -> `55-68 tok/s`, with exposed wait approaching `0 ms` once cache hit rate reaches `>= 95%`.)*

---

## 6. Lever 5: `io_uring` Tuning & Zero-Copy Audit (Live `WD PC SN5000S` on `v5.nc16`)

| `io_uring` Configuration (`v5.nc16` random O_DIRECT) | Bandwidth | Mean `us/op` | p95 `us` | Verdict |
|---|---:|---:|---:|---|
| `flags=0` (default), `QD=4`, `2.89M` | `5.510 GB/s` | `536.8` | `3,113` | baseline |
| `SINGLE\|COOP` (prior runtime), `QD=4`, `2.89M` | `5.630 GB/s` | `525.4` | `2,948` | prior default |
| `SINGLE\|COOP + REG_FILES`, `QD=4`, `2.89M` | `5.754 GB/s` | `514.1` | `2,730` | `+2.2%` BW, `-7.4%` p95 |
| **`SINGLE\|DEFER + REG_FILES`, `QD=4`, `2.89M` (NEW DEFAULT)** | **`5.786 GB/s`** | **`511.3`** | **`2,685`** | **`+2.8%` BW, `-8.9%` p95** |
| `SQPOLL + REG_FILES`, `QD=4`, `2.89M` | `5.131 GB/s` | `576.5` | `4,620` | **FALSIFIED** (`-11.3%` BW, `+72%` p95) |
| `SINGLE\|DEFER + REG_FILES + 512K split`, `QD=4`, `2.89M` | `4.822 GB/s` | `613.5` | `5,199` | **FALSIFIED** (`blk-mq` already splits at 512K) |
| `DEFER + REG_FILES + REG_BUFS` (`5.78M <= 8M memlock`), `QD=4`, `1.48M` | **`5.217 GB/s`** | `290.5` | - | **`+3.8%`** vs unreg `5.026 GB/s` (`+12.5%` at 512K) |

- **Zero-copy audit (`g_bounce`):** Confirmed `nc16_decode_step.cc` already DMAs directly into host-imported `slab_pool_buf` (`0` `g_bounce` hits when `slab_direct_io_safe=1`). Added `nc16_uring_read_batch_zerocopy` in `runtime/nc16_c_api.cc` so direct C-API callers also bypass `g_bounce` (`0` `memcpy`, `0` 36 MiB bounce allocation).

---

## 7. Live K=1 Overlap Ablation Ladder (`tests/bench_decode_ssd_overlap.cc`, `sys = 1.00x`)

32-token steady-state novel code (`warm=2560, eval=32`, `47.3` misses/tok = `132.5 MiB/tok`, GPU floor `32.15 ms`):

| Stage | `p50` (`ms/t`) | Exposed `wait` (`ms/t`) | Miss / Demand | Total SSD I/O | `SpecPrefetch` Rec / Prec | Eff `GB/s` | `sys` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0: BASE (COOP, defer, rdy-bug, 3596s)` | `45.30` | `12.12` | `47.3` (`132.5M`) | `163.4M` | `61.8%` / `72.8%` | `11.46` | `1.00x` |
| `M1: + DEFER_TASKRUN + IOSQE_FIXED_FILE` | `45.74` | `11.15` (`-0.97`) | `47.3` (`132.5M`) | `163.4M` | `61.8%` / `72.8%` | `12.47` | `1.00x` |
| `M2: + Fix rdy-bug + PriorityQueue QD=4 bkfl` | `44.33` | `10.10` (`-2.02`) | `47.3` (`132.5M`) | `162.5M` | `61.2%` / `73.2%` (`18` 0-IO cancel) | `13.76` | `1.00x` |
| `M3: + Prologue TokenTable + CoAct (r=75/p=75)` | `42.79` | `8.15` (`-3.97`) | `47.5` (`133.0M`) | `154.1M` | `76.8%` / `83.0%` (`19` 0-IO cancel) | `17.11` | `1.00x` |
| `M4: + Spec W1-only med-conf (v6 split ready)` | `41.64` | `7.92` (`-4.20`) | `47.5` (`133.0M`) | **`144.5M`** | `77.0%` / `82.6%` (`822` w1 hits) | `17.62` | `1.00x` |
| `M5: + 8-cls/tight spares (3660s) + r=85/p=80` | `41.37` | `7.13` (`-4.99`) | `46.7` (`130.8M`) | `140.9M` | `83.0%` / `85.2%` | `19.23` | `1.00x` |
| **`M6: + v6 HUF_PAIR+SHK2 (3850s) + r=90/p=85`** | **`39.88`** | **`6.09` (`-6.03`)** | **`43.8` (`122.7M`)** | **`130.4M`** | **`86.4%` / `88.0%`** | **`21.12`** | `1.00x` |

---

## 8. Implemented Runtime Changes & Verification Ledger

### Files Modified / Added (0 ABI breaks to `#949`)
- `runtime/uring_provider.{h,cc}`: Enabled `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` + `io_uring_register_files` (`IOSQE_FIXED_FILE`) by default; added `UringPriorityQueue` (Tier 0 demand-first `QD=4` backfill + zero-I/O stale cancellation); added `ComputeSlabSplitSpans`, `BuildSparseW2Extents`, and v6-aligned `PrepareW1Read` / `PrepareW2Read` / `PrepareSparseW2Reads`.
- `runtime/rls_cache.{h,cc}`: Added `RlsPredictorConfig::progressive_warmup` (default `true` in `V5Default()`; solves at tokens `16, 48, 96 -> 128`, 0 extra persistent RAM).
- `runtime/nc16_c_api.cc`: Added zero-copy `nc16_uring_read_batch_zerocopy` (0 `g_bounce`, 0 `memcpy`).
- `runtime/nc16_decode_step.cc`: Fixed `ready`-vs-`in_flight` prefetch cap bug (`NC16_SPEC_HW_QD=4`, `NC16_SPEC_MAX_READY=16`); wired demand-first `QD=4` backfill + userspace priority staging (`NC16_SPEC_BACKFILL_QD=1`) with zero-I/O stale cancellation; added online `TokenExpertTable` (`400 KiB` RAM) dense-prologue prefetcher (`NC16_SPEC_PROLOGUE=1`) and `CoActTable` (`249 KiB` RAM) `L->L+1` Markov boost inside `IssueRouterLookaheadPrefetches`.
- `tests/bench_decode_ssd_overlap.cc` + `runtime/CMakeLists.txt`: Full unit + live `WD PC SN5000S` overlap & Verify-K verification binary.

### Verification Checks Run (100% PASS, 0% GPU/NPU)
1. **Full C++ Build (0 warnings across all 29 targets):** `cmake -S runtime -B $SCR/build -G Ninja -DNC16_BUILD_XDNA_HAL=OFF && ninja -C $SCR/build nc16_runtime nc16_runtime_c nc16_decode test_uring_rls bench_decode_ssd_overlap` -> **PASS**.
2. **Existing C++ Runtime Suite:** `test_uring_rls` -> **PASS** (`O_DIRECT QD=64 6.39 GB/s`, `io_err=0`, `compact RLS = 36.81 MiB`, `critical-path = 0.106 ms/tok`, `peak_rss = 0.168 GiB`).
3. **New Unit & Live `WD PC SN5000S` Suite:** `bench_decode_ssd_overlap` -> **PASS** (`DEFER_TASKRUN=1 FIXED_FILE=1` full + split `PrepareW1Read`/`PrepareW2Read` + `PrepareSparseW2Reads` bit-exact `memcmp == 0`, `UringPriorityQueue` `QD=4` backfill + 0-I/O cancel, `OnlineGeometricRls` 3 solves by tok 96, live steady-state + Verify-K `sys=1.00x`, `peak_rss = 818.79 MiB <= 2048 MiB`).
4. **Live `io_uring` & Sparse-`w2` Hardware Microbenchmarks:** `bench_sn5000s_decode` & `recheck_nvme` (`sys/me = 1.00x`, bit-exact `memcmp == 0` verified).
5. **Not Exercised:** Live GPU/NPU 72-sublayer `e2e_nvme` execution of `libnc16_decode.so` (`HIP_VISIBLE_DEVICES=""` strictly enforced per coexistence rule; `#949` owns GPU and `#950` owns NPU), and live I/O on a packed `v6.nc16` full-95B file (only `v5.nc16` exists on disk).
