# RadixPrefixCache Audit & Live NC16-v5 Post-Prefix (`B_delta`) Prefill Floor

**Branch:** `perf/radix-prefill-floor` (base `main @ ebe9501`)  
**Host:** `flowz13` (AMD Ryzen AI MAX+ 395 16c/32t Zen 5 AVX-512, 30 GiB RAM, `WD PC SN5000S` 1 TB NVMe, Gentoo Linux / OpenRC)  
**Live Archive (Read-Only):** `models/nemochonk-nano-95b-mxfp4-v5.nc16` (`48.30 GiB`, `28 x 512 = 14,336` slabs, `2.8222 MiB/slab` mean, all flags `0x1701`, `0` archive modifications)  
**Constraints Verified:** `100%` bit-exact (`0`-ULP `memcmp == 0`), `0%` GPU (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), `<= 128.0 MiB` staging ring, `0` decode cache evictions, `<= 16.00 GiB` truthful engine budget (`3,403-3,650` resident slots), `peak_rss = 0.858 GiB <= 8.00 GiB`, `stray_procs = 0`.  
**Primary Telemetry JSON:** [`results/radix_prefill_floor_live.json`](radix_prefill_floor_live.json) via [`scripts/bench_radix_prefill_floor.py`](../scripts/bench_radix_prefill_floor.py).

---

## Executive Summary

| Lever | Baseline (`#886` / `#911`) | New (`perf/radix-prefill-floor`) | Delta / Verdict |
|---|---|---|---|
| **Part 1: Radix hot RAM cap + spill** | `128 MiB` RAM-only, no compression, naive LRU, `node_meta_` leak | `<= 32-64 MiB` hot RAM + lossless AVX-512 codec (`1.19-2.93x`) + `O_DIRECT` `io_uring` SSD spill (`2.8-7.1 ms` IO) + Cost-Aware eviction | **`12/12` vs `0/12`** system-prefix hits (`24,576` vs `0` tok saved), `0.77 us` zero-copy fork, `0` KV leaks |
| **Part 2.1: Pure NVMe `B_delta` (`NC16-v5`, `3,650` slots)** | `#886` v3 live: `B=64` `1.19s` (`0.91s` v5 proj), `B=256` `2.35-2.64s` (`2.12s` v5 proj), `B=4096` `5.14s` | Live `NC16-v5`: `B=16` **`0.275s`**, `B=64` **`0.934s`**, `B=128` **`1.645s`**, `B=256` **`2.153s`**, `B=1024` **`3.396s`**, `B=4096` **`4.289s`** (`5.75-5.94 GB/s`) | **`-21.5%` at `B=64`**, **`-16.6%` at `B=4096`** vs `#886` v3 live; `1.15-1.66x` fewer SQEs & `1.8-3.1x` fewer syscalls |
| **Part 2.1: Gap-bridging (`skip 1 resident slab`, `gap=3 MiB`)** | Hypothesis: merge across 1 resident slab to boost `GB/s` | Live `SN5000S`: `B=64` `5.85 -> 5.27 GB/s` (`+10.8%` wasted IO, `+102 ms`), `B=256` `5.89 -> 5.13 GB/s` (`+15.4%` wasted IO, `+316 ms`) | **PROVEN NEGATIVE** on `SN5000S` (`max_hw_sectors_kb=512`); default kept at lossless `max_gap_bytes=0` |
| **Part 2.2: Causal Lookahead (`H-OPT + CoAct + Dual-EMA + L+2`)** | `#886` Dual-EMA: `0/0` (`0%` recall) at `B_delta=16, 64, 128` | Live `NC16-v5`: **`86.2-94.7%` precision** across `B_delta=16, 64, 128, 256` (`30-408` hits, `< 5 MiB` RAM) | Breaks small-`B_delta` blind spot; note pure-NVMe ZeroBubble still wins when routing is known (`0 B` waste) |
| **Part 2.3: Physical Re-Ordering (`Zipf` / `CoAct-TSP`, read-only)** | Current `expert_idx` order (`1.15-1.64` slabs/ext, `5.84-5.94 GB/s`) | Live `SN5000S` read-order microbench: `1.40-1.91` slabs/ext (**`1.15-1.23x` fewer IOs**), **`5.91-6.00 GB/s`** (`+0.7%` to `+1.4%` TTFT) | **Do not repack 48.3 GiB for NVMe TTFT alone**; bundle only if repacking `v6` or defragmenting (`14,956` XFS extents) |
| **Part 2.4: 3-Stage Pipelined `NVMe -> AVX-512 v5 Repack -> NPU`** | `#911` serial (`1.77 ms/slab` + NVMe): `B=64` `4.21-4.72s`, `B=256` `9.75-10.95s`, `B=4096` `19.51s` | Live `NC16-v5` (`128.0 MiB` ring, `0` evictions, `0`-byte diff): `B=16` **`0.355s`**, `B=64` **`1.236-1.353s`**, `B=128` **`2.336s`**, `B=256` **`2.908-3.054s`**, `B=1024` **`5.023s`**, `B=4096` **`5.849s`** (`0.592-0.740 ms/slab`, up to `4.95 GB/s`) | **`3.06x-3.82x` faster end-to-end** (`2.48x` faster MT v5 repacker: `1.77 -> 0.714 ms/slab`, `0`-byte diff) |

---

## Part 1: `RadixPrefixCache` Audit & Re-Engineering (`100%` Bit-Exact)

### 1.1 Bugs & Bottlenecks Identified in Audit (`main @ ebe9501`)

1. **Unbounded `ExactRadixStateCache::node_meta_` leak & untracked RAM** (`runtime/warm_prefill_engine.{h,cc}`): sidecar `unordered_map<uint64_t, NodeSidecar>` stored `dsa_hot_tail_kv` and `indexer_tail` outside `RadixPrefixCache` and never erased evicted nodes. **Fix:** moved `dsa_hot_tail_kv`, `indexer_tail`, and `gdp_precision` directly into `RadixPrefixCache::RadixNode` with full byte accounting, CRC32C coverage, and SSD spill serialization.
2. **Double full-tree hash & walk per insert + pessimistic over-eviction** (`runtime/radix_prefix.cc`): `InsertCheckpoint` walked the trie once to count `new_nodes`, over-projected eviction bytes, then walked again. **Fix:** single-pass compressed-edge walk with exact edge splitting (`SplitEdge`) and exact `projected_ram()` accounting.
3. **Direct-to-SSD spill edge case under pinned RAM saturation (caught during live benchmark!)**: inserting a `25.4 MiB` cold branch when a pinned `25.4 MiB` system prefix already occupied a `32 MiB` RAM cap originally returned `-ENOSPC` instead of bypassing RAM directly to SSD spill. **Fix:** added direct-to-SSD spill path in `InsertCheckpointInternal` when `HasSpillBacking()` is active, keeping `peak_resident_bytes <= max_ram_bytes` strictly enforced.
4. **Missing compression, SSD tiering, cost-aware eviction, zero-copy fork, and 8L DSA KV COW refcounting**: all implemented cleanly in [`runtime/radix_prefix.h`](../runtime/radix_prefix.h), [`runtime/radix_prefix.cc`](../runtime/radix_prefix.cc), [`runtime/warm_prefill_engine.{h,cc}`](../runtime/warm_prefill_engine.h), and [`engine/radix_prefix.py`](../engine/radix_prefix.py).

### 1.2 Lossless AVX-512 FP32/BF16 GDP State Codec (`0`-ULP `memcmp == 0`)

FP32 elements are split into 4 aligned byte planes (`p3 = E[7:0]` sign-invariant exponent compressed with ZSTD lvl 1; `p2 = {S, M[22:16]}`, `p1 = M[15:8]`, `p0 = M[7:0]` with `AllZero` detection + 64 KiB LZ4 probe + zero-expansion raw fallback). Preserving `[15:0]` untouched in `p0, p1` avoids destroying zero planes on BF16-widened FP32 states (`1.86x -> 2.934x`).

| Payload Distribution | Raw MiB | Stored MiB | Ratio | Comp ms (C++ / Py) | Decomp ms (C++) | Py End-to-End Restore ms | `memcmp` |
|---|---:|---:|---:|---:|---:|---:|---|
| `gauss_fp32_full23b` (dense FP32) | 30.19 | 25.36 | **1.190x** | 23.24 / 42.52 | 2.52 | 8.67 | **0** |
| `gdp_fp32_25pct_elem0` (random elem zeros) | 30.19 | 25.44 | **1.187x** | - / 30.95 | 3.74 | 8.71 | **0** |
| `gdp_fp32_25pct_blk0` (25% zero heads/pad) | 30.19 | 19.29 | **1.565x** | 19.53 / 31.53 | 3.19 | 8.79 | **0** |
| `real_H28L_bf16_as_f32` (BF16 widened to FP32) | 30.19 | 10.29 | **2.934x** | 16.48 / 25.98 | 2.79 | 7.98 | **0** |
| `real_H28L_bf16_native` (native 15.1 MiB BF16) | 15.09 | 10.29 | **1.467x** | 9.56 / 13.37 | 1.39 | 4.50 | **0** |
| `incompressible_noise` (random bytes, raw fallback) | 30.19 | 30.19 | **1.000x** | 16.66 / 26.88 | 1.25 | 6.46 | **0** |

*Note: C++ latencies from `test_radix_prefill_floor`; Python end-to-end restore includes buffer allocation + hardware SSE4.2 CRC32C verification + decompression.*

### 1.3 Multi-Branch `64/128/256`-tok Radix Tree + `O_DIRECT` SSD Spill (`<= 32-64 MiB` Hot RAM Cap)

Measured live with 1 pinned `512`-tok shared system prefix + 10 divergent branches at `64/128/256`-tok boundaries + 1 mid-edge split (`576`-tok insert into `768`-tok edge) + 8-layer DSA KV handles (`144` unique pages, shared refcounts):

| Tiering Profile | Hot RAM Cap | Peak RAM MiB | Spills to SSD | Edge Splits | RAM Restore ms | SSD Restore Avg ms | SSD `O_DIRECT` I/O ms | `crc_err` / `memcmp` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fp32_cap64` (`30.19 -> 19.29 MiB`) | 64 MiB | **57.91 MiB** | 9 | 1 | 9.23 | 18.89 (`12.19` C++) | 6.55 | `0` / `0` |
| `fp32_cap32` (`30.19 -> 19.29 MiB`) | 32 MiB | **19.33 MiB** | 11 | 1 | 10.28 | 22.44 | 7.08 | `0` / `0` |
| `bf16_cap32` (`15.09 -> 10.29 MiB`) | 32 MiB | **30.90 MiB** | 9 | 1 | 5.98 | **9.64** (`8.23` warm) | **3.52** (`2.84` warm) | `0` / `0` |

### 1.4 Cost-Aware Utility Eviction vs Naive LRU, Zero-Copy Fork, and 8L DSA KV COW

- **Cost-Aware Eviction** (`utility = (prefill_ms_saved * decayed_reuse) / bytes`) on a 12-turn coding-agent trace (`48 MiB` hot RAM cap, no spill, 1 shared `2048`-tok system/repo prefix + 24 ephemeral `256`-tok tool branches):
  - `RADIX_EVICT_LRU`: **`0/12` (`0.0%`) hits**, **`0` tokens saved** (`23` evictions; ephemeral branches immediately thrash the shared system prefix).
  - `RADIX_EVICT_COST_AWARE`: **`12/12` (`100.0%`) hits**, **`24,576` tokens saved** (`23` evictions; system prefix retained across every single turn).
- **Zero-Copy Instant Fork & 8L DSA KV Refcounting/COW** (`test_radix_prefill_floor` Test 3):
  - `ForkCheckpoint` latency: **`0.77 us`** (`0 B` GDP memcpy via `std::shared_ptr<RadixPayloadBlob>`).
  - `CowMutateKvHandle` on diverged child branch: parent `memcmp == 0`, child `memcmp == 0`, `live_kv_pages` after releasing forks & deleting checkpoints = **`0`** (`0` leaks).

---

## Part 2: Live `NC16-v5` Post-Prefix (`B_delta`) NVMe Prefill Floor

All measurements below were executed directly against live `models/nemochonk-nano-95b-mxfp4-v5.nc16` (`48.30 GiB`, `O_DIRECT`, `NC16_SLAB_MAGIC` verified on `100%` of slabs in Exps 2, 3, and 5; `0` decode cache evictions; `<= 128.0 MiB` staging ring) on real 28-layer NemoChonk routing traces (`routing_28L_prefill.npz` + `routing_28L_decode.npz` + causal `H_28L_*.npy` RLS).

### 2.1 LBA-Sorted Extent Coalescing + Gap-Merge + Queue Depth Sweep (Live `NC16-v5`)

#### A/B: Queue Depth, Extent Size & Gap-Bridging (`N = 3,650` resident slots, `prefill_code`)

| `B_delta` | Config | Cold Slabs | Cold GiB | Extents | Slabs/Ext | Gap IO Amp | `submit_wait` | Wall Sec | Eff GB/s | Raw GB/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | `#883` per-layer drain (`QD=16`) | 1,860 | 5.082 | 1,860 | 1.00 | +0.0% | 1,858 | 0.945s | 5.774 | 5.774 |
| 64 | Uncoalesced ZeroBubble (`QD=16`) | 1,860 | 5.082 | 1,860 | 1.00 | +0.0% | 1,845 | **0.929s** | **5.875** | 5.875 |
| 64 | Coalesced ZB (`QD=16`, `8M`, `gap=0`) | 1,860 | 5.082 | 1,617 | 1.15 | +0.0% | 1,602 | 0.932s | 5.856 | 5.856 |
| 64 | Coalesced ZB (`QD=32`, `8M`, `gap=0`) | 1,860 | 5.082 | 1,617 | 1.15 | +0.0% | 1,041 | 0.933s | 5.851 | 5.851 |
| 64 | Coalesced ZB (`QD=64`, `8M`, `gap=0`) | 1,860 | 5.082 | 1,617 | 1.15 | +0.0% | 1,023 | 0.933s | 5.849 | 5.849 |
| 64 | Coalesced ZB (`QD=32`, `16M`, `gap=0`) | 1,860 | 5.082 | 1,581 | 1.18 | +0.0% | **958** | 0.933s | 5.850 | 5.850 |
| 64 | **Gap-1 Bridged (`QD=32`, `16M`, `gap=3M`)** | 1,860 | 5.082 | 1,387 | 1.34 | **+10.84%** | 612 | **1.035s** | **5.271** | 5.842 |
| 256 | `#883` per-layer drain (`QD=16`) | 4,308 | 11.800 | 4,308 | 1.00 | +0.0% | 4,197 | 2.156s | 5.878 | 5.878 |
| 256 | Uncoalesced ZeroBubble (`QD=16`) | 4,308 | 11.800 | 4,308 | 1.00 | +0.0% | 4,224 | **2.133s** | **5.941** | 5.941 |
| 256 | Coalesced ZB (`QD=32`, `8M`, `gap=0`) | 4,308 | 11.800 | 3,279 | 1.31 | +0.0% | 1,798 | 2.161s | 5.864 | 5.864 |
| 256 | Coalesced ZB (`QD=32`, `16M`, `gap=0`) | 4,308 | 11.800 | 3,007 | 1.43 | +0.0% | **1,383** | 2.153s | 5.886 | 5.886 |
| 256 | **Gap-1 Bridged (`QD=32`, `16M`, `gap=3M`)** | 4,308 | 11.800 | 2,419 | 1.78 | **+15.43%** | 1,111 | **2.469s** | **5.131** | 5.923 |

**Hardware Physics Root Cause (Why `SN5000S` caps at `~5.9-6.0 GB/s` and why Gap-Bridging loses):**
1. `/sys/block/nvme0n1/queue/max_hw_sectors_kb = 512` (`optimal_io_size = 524,288 B`, `scheduler = [none]`): a single `2.82 MiB` slab ALREADY spans `5.6x` the NVMe's `512 KiB` max hardware request split size, saturating the NAND channels at `~5.88-5.94 GB/s` even without coalescing.
2. `filefrag` on `models/nemochonk-nano-95b-mxfp4-v5.nc16` shows **`14,956` XFS physical extents** across `48.30 GiB` (~3.3 MiB average XFS extent on the 93%-full root filesystem), bounding sustained multi-slab read rate to `~5.95-6.00 GB/s` cool (`~33-45 C`; vs `6.39 GB/s` on a small contiguous scratch file in `test_uring_rls`).
3. **Gap-bridging (`gap=3 MiB`) is strictly negative**: raw `GB/s` is flat (`5.84-5.92 GB/s`), so reading `+10.8%` to `+15.4%` wasted resident slabs cuts effective `GB/s` by `-10%` to `-13%` (`+102 ms` at `B=64`, `+316 ms` at `B=256`). Lossless contiguous coalescing (`max_gap_bytes=0`, `QD=32`) keeps `0%` wasted bytes while cutting SQEs `1.15-1.66x` and `submit_and_wait` syscalls **`1.77x-3.06x`**.

#### Full Live `NC16-v5` `B_delta` Pure-NVMe Floor (`prefill_code`, Coalesced `QD=32, 8M, gap=0`)

| Slots | `B_delta` | Active `|U|` | Resident | Cold Slabs | Union Hit | Touch Hit | Cold GiB | Extents (`SQE` cut) | Live `TTFT_ssd` | Eff GB/s | `#883` Live (`v5`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,403 | 16 | 1,860 | 1,279 | 581 | 68.8% | 81.9% | 1.596 | 553 (`1.05x`) | **0.298s** | 5.75 | - |
| 3,403 | 64 | 4,585 | 2,609 | 1,976 | 56.9% | 80.8% | 5.400 | 1,709 (`1.16x`) | **0.991s** | 5.85 | - |
| 3,403 | 128 | 6,522 | 3,065 | 3,457 | 47.0% | 77.4% | 9.483 | 2,733 (`1.26x`) | **1.733s** | 5.88 | - |
| 3,403 | 256 | 7,775 | 3,243 | 4,532 | 41.7% | 76.7% | 12.409 | 3,394 (`1.34x`) | **2.264s** | 5.88 | - |
| 3,403 | 1024 | 10,427 | 3,397 | 7,030 | 32.6% | 73.9% | 19.348 | 4,626 (`1.52x`) | **3.509s** | 5.92 | - |
| 3,403 | 4096 | 12,222 | 3,373 | 8,849 | 27.6% | 62.4% | 24.388 | 5,327 (`1.66x`) | **4.412s** | 5.93 | - |
| **3,650** | **16** | 1,860 | 1,323 | 537 | **71.1%** | **83.2%** | 1.475 | 513 (`1.05x`) | **0.275s** | 5.75 | 0.282s (5.62 GB/s) |
| **3,650** | **64** | 4,585 | 2,725 | 1,860 | **59.4%** | **82.1%** | 5.082 | 1,617 (`1.15x`) | **0.934s** | 5.84 | 0.944s (5.78 GB/s) |
| **3,650** | **128** | 6,522 | 3,249 | 3,273 | **49.8%** | **79.2%** | 8.986 | 2,637 (`1.24x`) | **1.645s** | 5.87 | 1.651s (5.85 GB/s) |
| **3,650** | **256** | 7,775 | 3,467 | 4,308 | **44.6%** | **78.7%** | 11.800 | 3,279 (`1.31x`) | **2.156s** | 5.88 | 2.160s (5.87 GB/s) |
| **3,650** | **1024** | 10,427 | 3,642 | 6,785 | **34.9%** | **75.9%** | 18.688 | 4,530 (`1.50x`) | **3.396s** | 5.91 | 3.387s (5.92 GB/s) |
| **3,650** | **4096** | 12,222 | 3,617 | 8,605 | **29.6%** | **64.3%** | 23.720 | 5,252 (`1.64x`) | **4.289s** | 5.94 | 4.283s (5.95 GB/s) |

*Note: `B_full=4096` warmed strictly causally on `decode_cot_code` (`0` leakage from `prefill_code`). At `B=64`, live `NC16-v5` `0.934s` beats `#886` v3 live `1.19s` by `-21.5%`; at `B=4096`, live `NC16-v5` `4.289s` beats `#886` v3 live `5.14s` by `-16.6%`.*

---

### 2.2 Cross-Layer Speculative Cold-Union Lookahead (Live `NC16-v5`, `N = 3,650`)

Strictly causal evaluation (`train = [0 : 4096 - B_delta]`, `eval = [4096 - B_delta : 4096]`, `< 5 MiB` total `HybridPrefillPredictor` RAM combining `H-OPT` `tok_id -> M00..M05` + Cross-Layer `L -> L+1` Co-Activation + `Dual-EMA+RLS` Noisy-OR + `L+2` lookahead):

| Trace | `B_delta` | Cold Slabs | Dual-EMA Hits / Sub (`Prec%`) | **Hybrid Hits / Sub (`Prec%`)** | Sources (`H-OPT` / `CoAct` / `L+2`) | Wasted MiB | Hybrid Live Wall / GB/s |
|---|---:|---:|---:|---:|---|---:|---:|
| `prefill_code` | 16 | 537 | `0 / 0` (`0.0%`) | **`30 / 32` (`93.8%`)** | `32 / 0 / 24` | 5.6 | 0.283s / 5.60 GB/s |
| `prefill_code` | 64 | 1,860 | `0 / 0` (`0.0%`) | **`76 / 81` (`93.8%`)** | `80 / 3 / 0` | 13.6 | 0.946s / 5.77 GB/s |
| `prefill_code` | 128 | 3,273 | `0 / 0` (`0.0%`) | **`166 / 181` (`91.7%`)** | `80 / 98 / 0` | 43.1 | 1.653s / 5.84 GB/s |
| `prefill_code` | 256 | 4,308 | `387 / 424` (`91.3%`) | **`398 / 432` (`92.1%`)** | `80 / 206 / 0` | 97.9 | 2.170s / 5.84 GB/s |
| `decode_cot_code` | 16 | 631 | `0 / 0` (`0.0%`) | **`56 / 65` (`86.2%`)** | `65 / 0 / 9` | 25.2 | 0.333s / 5.56 GB/s |
| `decode_cot_code` | 64 | 2,088 | `0 / 0` (`0.0%`) | **`73 / 83` (`88.0%`)** | `80 / 5 / 0` | 28.2 | 1.061s / 5.77 GB/s |
| `decode_cot_code` | 128 | 3,799 | `0 / 0` (`0.0%`) | **`180 / 190` (`94.7%`)** | `80 / 127 / 0` | 28.8 | 1.909s / 5.86 GB/s |
| `decode_cot_code` | 256 | 4,831 | `410 / 432` (`94.9%`) | **`408 / 432` (`94.4%`)** | `80 / 245 / 0` | 68.9 | 2.437s / 5.85 GB/s |

**Honest takeaway:** `Hybrid` completely eliminates `Dual-EMA`'s `0%` recall failure at `B_delta <= 128`, delivering `86.2-94.7%` precision (`30-180` accurate speculative prefetches) with `0`-ULP parity (`test_radix_prefill_floor` Test 4). In pure NVMe streaming (no compute gap), `ZeroBubble` remains marginally faster (`0.934s` vs `0.946s`) because it has `0 B` miss waste; `Hybrid` lookahead is strictly for sequential compute+IO execution where Layer `L+1`'s routing is unknown during Layer `L`'s NPU compute.

---

### 2.3 Co-Activation / Frequency Physical Re-Ordering Analysis (Read-Only Sim + Live `SN5000S` Microbench)

Strictly causal permutations built WITHOUT modifying the 48.30 GiB archive:
- **`current_expert_idx`**: existing `.nc16` order (`0..511`).
- **`zipf_freq`**: resident experts grouped first `[0..R_l-1]` (untouched on NVMe), cold experts `[R_l..511]` sorted by descending training frequency.
- **`zipf_cold_coact_tsp`**: resident experts grouped first, cold tail ordered by greedy nearest-neighbor 32-token window co-activation TSP.

Live `SN5000S` `O_DIRECT` throughput was measured on real physical slab offsets of `models/nemochonk-nano-95b-mxfp4-v5.nc16` via `WarmPrefillEngine::InitWithDescriptors` (`QD=32`, `max_ext=8 MiB`, `gap=0`, `verify_slab_magic=false` identically across all 3 layouts):

| Regime (Strictly Causal, `N=3,650`) | `B_delta` | Cold Slabs | Current Ext (`s/e`) | Zipf Ext (`s/e`) | CoAct-TSP Ext (`s/e`, IO cut) | Live `SN5000S` GB/s (`curr -> zipf -> tsp`) | True-Byte Adj Wall (`curr -> tsp`, Delta) |
|---|---:|---:|---:|---:|---:|---:|---:|
| In-domain (`pre[:3072] -> pre[3072:]`) | 64 | 2,013 | 1,747 (1.15) | 1,487 (1.35) | **1,444** (1.39, **1.21x**) | `5.844 -> 5.910 -> 5.910` | `1.014s -> 1.002s` (**-1.1%**) |
| In-domain (`pre[:3072] -> pre[3072:]`) | 256 | 4,448 | 3,346 (1.33) | 2,750 (1.62) | **2,716** (1.64, **1.23x**) | `5.884 -> 5.922 -> 5.950` | `2.226s -> 2.202s` (**-1.1%**) |
| In-domain (`pre[:3072] -> pre[3072:]`) | 1024 | 6,785 | 4,533 (1.50) | 3,706 (1.83) | **3,681** (1.84, **1.23x**) | `5.914 -> 5.977 -> 5.995` | `3.393s -> 3.347s` (**-1.4%**) |
| Cross-trace (`dec -> pre`) | 64 | 2,194 | 1,864 (1.18) | 1,678 (1.31) | **1,614** (1.36, **1.15x**) | *(sim only)* | - |
| Cross-trace (`dec -> pre`) | 256 | 4,635 | 3,406 (1.36) | 2,924 (1.59) | **2,862** (1.62, **1.19x**) | `5.889 -> 5.935 -> 5.957` | `2.312s -> 2.286s` (**-1.1%**) |
| Cross-trace (`dec -> pre`) | 1024 | 6,895 | 4,559 (1.51) | 3,862 (1.79) | **3,818** (1.81, **1.19x**) | *(sim only)* | - |
| Cross-trace (`dec -> pre`) | 4096 | 8,605 | 5,258 (1.64) | 4,511 (1.91) | **4,495** (1.91, **1.17x**) | `5.940 -> 5.973 -> 5.979` | `4.288s -> 4.260s` (**-0.7%**) |

**Verdict:** Physical Zipf+CoAct-TSP re-ordering cuts NVMe I/O count `1.15-1.23x` (and cuts gap-1 bridging waste from `16.5-19.2%` down to `5.2-5.8%` at `B=1024..4096`), but only yields **`+0.7%` to `+1.4%` (`-12` to `-45 ms`)** live `SN5000S` TTFT gain because `2.82 MiB` slabs already saturate `SN5000S`'s `512 KiB` strip size and the archive spans `14,956` XFS extents. **Recommendation:** do NOT repack the 48.30 GiB archive solely for slab ordering; include `zipf_cold_coact_tsp` ordering opportunistically if repacking `v6` onto a contiguous extent.

---

### 2.4 True 3-Stage Pipelined `NVMe -> MT AVX-512 v5 Repack -> NPU` (Live `NC16-v5`)

Implemented in [`runtime/npu_repack_mt.{h,cc}`](../runtime/npu_repack_mt.cc):
- **Fast-LUT BMI2 / SSE4.1 / AVX-512 v5 Repacker (`0`-byte diff vs reference):** pre-baked `FastV5QuadLut` (fused `kE2M1I8` mantissas in bits `[31:24]`), BMI2 `_bzhi_u32`, dead-row-only W1 zeroing (`~77 KiB` vs `3.54 MiB`), SSE4.1 `_mm_testz_si128` emit, and 2-column lockstep W2 ZSKIP ILP. Direct 64-slab live `NC16-v5` microbench (`nt=24`): `45.67 ms / 64 =` **`0.714 ms/slab`** (**`2.48x` faster** than `#911` `1.77 ms/slab`!).
- **Bounded `128.0 MiB` 3-Stage Ring Pipeline (`0` decode cache evictions):**
  - Stage 1: LBA-sorted coalesced `O_DIRECT` `io_uring` producer (`QD=32`, `max_ext=8 MiB`, `gap=0`) into persistent `62.4 MiB` zero-HOL-blocking coalescing free-extent NVMe arena.
  - Stage 2A/2B: 2 scale/prep splitters + 30 repack workers executing 4-way disjoint `(W1_lo, W1_hi, W2_lo, W2_hi)` tasks across `10` NPU output slots (`65.6 MiB`, `10 * 4 = 40` concurrent tasks, total ring `= 128.00 MiB <= 128 MiB`, first-call mmap init `13.3 ms`, `0` per-prompt page faults thereafter).
  - Stage 3: NPU consumer callback recycling slots immediately (`0`-byte diff verified on live `NC16-v5` slabs in `test_radix_prefill_floor` Test 5).

| Trace | Slots | `B_delta` | Cold Slabs | Cold GiB | Ring MiB | Decode Evict | **3-Stage Live Wall** | Effective `ms/slab` | Eff GB/s | `#911` Serial Est (`NVMe + 1.77 ms/s`) | **Speedup vs `#911` Serial** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_code` | 3,403 | 16 | 581 | 1.596 | 128.0 | 0 | **0.401s** | 0.691 | 4.27 | 1.316s | **3.28x** |
| `prefill_code` | 3,403 | 64 | 1,976 | 5.400 | 128.0 | 0 | **1.576s** | 0.798 | 3.68 | 4.472s | **2.84x** |
| `prefill_code` | 3,403 | 128 | 3,457 | 9.483 | 128.0 | 0 | **3.233s** | 0.935* | 3.15* | 7.830s | **2.42x** |
| `prefill_code` | 3,403 | 256 | 4,532 | 12.409 | 128.0 | 0 | **4.330s** | 0.955* | 3.08* | 10.261s | **2.37x** |
| `prefill_code` | 3,403 | 1024 | 7,030 | 19.348 | 128.0 | 0 | **5.640s** | 0.802 | 3.68 | 15.935s | **2.83x** |
| `prefill_code` | 3,403 | 4096 | 8,849 | 24.388 | 128.0 | 0 | **6.571s** | 0.743 | 3.98 | 20.064s | **3.05x** |
| **`prefill_code`** | **3,650** | **16** | 537 | 1.475 | 128.0 | 0 | **0.355s** | **0.661** | **4.46** | 1.217s | **3.43x** |
| **`prefill_code`** | **3,650** | **64** | 1,860 | 5.082 | 128.0 | 0 | **1.353s** (`1.249s` cool) | **0.727** (`0.672`) | **4.03** | 4.209s | **3.11x** (`3.37x`) |
| **`prefill_code`** | **3,650** | **128** | 3,273 | 8.986 | 128.0 | 0 | **2.336s** | **0.714** | **4.13** | 7.415s | **3.17x** |
| **`prefill_code`** | **3,650** | **256** | 4,308 | 11.800 | 128.0 | 0 | **3.054s** | **0.709** | **4.15** | 9.755s | **3.19x** |
| **`prefill_code`** | **3,650** | **1024** | 6,785 | 18.688 | 128.0 | 0 | **5.023s** | **0.740** | **4.00** | 15.382s | **3.06x** |
| **`prefill_code`** | **3,650** | **4096** | 8,605 | 23.720 | 128.0 | 0 | **5.849s** | **0.680** | **4.36** | 19.512s | **3.34x** |
| **`decode_cot_code`** | **3,650** | **64** | 2,088 | 5.698 | 128.0 | 0 | **1.236s** | **0.592** | **4.95** | 4.724s | **3.82x** |
| **`decode_cot_code`** | **3,650** | **256** | 4,831 | 13.272 | 128.0 | 0 | **2.908s** | **0.602** | **4.90** | 10.946s | **3.76x** |

*\*`N=3,403` `B=128/256` experienced transient CPU/NVMe thermal throttling (`66.8 C` under `nice -n 10`) mid-sweep; cool `N=3,650` and `decode_cot_code` runs achieved `0.592-0.740 ms/slab` (`4.00-4.95 GB/s`), hiding >80% of NVMe latency completely behind MT AVX-512 repack.*

---

## Truthful `<= 16.00 GiB` Budget Accounting (`NC16-v5`, C++ Serve)

| Component | Allocation |
|---|---:|
| Dense backbone (`NC16-v5` BF16 Shift+K2 + norms/biases) | 5.190 GiB |
| Resident routed experts (`3,650` slabs x `2.822 MiB`) | 10.059 GiB |
| Live FP32 32L GDP state | 0.029 GiB (`30.19 MiB`) |
| **Tiered `RadixPrefixCache` hot RAM cap (+ `O_DIRECT` SSD spill)** | **0.063 GiB (`64.0 MiB`)** *(down from `128 MiB`!)* |
| 8L DSA hot KV ring | 0.125 GiB (`128.0 MiB`) |
| Online RLS + `HybridPrefillPredictor` (`H-OPT` + `CoAct` < 5 MiB) | 0.101 GiB (`103.0 MiB`) |
| Bounded 3-stage `NVMe + NPU Repack` staging ring (`0` decode evict) | 0.125 GiB (`128.0 MiB`) |
| Elastic prefill activations (`B=4096`) + OS/HAL overhead | 0.227 GiB (`232.0 MiB`) |
| **Total Peak Engine Budget** | **15.919 GiB (`<= 16.00 GiB`!)** |

---

## Verification Matrix (All Passed, `0` Warnings, `stray_procs = 0`)

| Check | Command / Target | Result |
|---|---|---|
| Clean C++20 Build (`-Wall -Wextra`) | `ninja -C runtime/build -t clean && ninja -C runtime/build ...` (33/33 targets) | **PASS** (`0` warnings) |
| Standalone `Makefile.suffix_radix` | `make -f runtime/Makefile.suffix_radix all` | **PASS** (`0` warnings) |
| C++ New Comprehensive Suite | `./runtime/build/test_radix_prefill_floor` (5 tests: codec, spill, COW/fork, hybrid parity, live v5 3-stage parity) | **PASS** (`0`-ULP, `0`-byte diff, `peak_rss=0.439 GiB`) |
| C++ Legacy Suffix + Radix Suite | `./runtime/build/test_suffix_radix` | **PASS** (`restore=1.87 ms`, `7.9 GB/s`, `crc_err=0`) |
| C++ Runtime + `io_uring` + RLS | `./runtime/build/test_uring_rls --skip-nvme` | **PASS** (`6.39 GB/s` scratch, `peak_rss=0.280 GiB`) |
| C++ Warm Prefill Minmax (Live v5) | `./runtime/build/test_warm_prefill_minmax --nc16 .../v5.nc16` | **PASS** (`0`-ULP, `peak_rss=0.240 GiB`) |
| Python Suffix + Radix Suite | `tests/test_suffix_radix.py` | **PASS** (`byte_drift=0`, `peak_rss=0.314 GiB`) |
| Python Prefill Stream (Live v5) | `tests/test_npu_prefill_stream.py --nc16 .../v5.nc16` | **PASS** (15 checks, `evict=0`, `peak_rss=0.784 GiB`) |
| Python Warm Prefill Minmax Parity | `tests/test_warm_prefill_minmax.py --nc16 .../v5.nc16 --skip-nvme` | **PASS** (`gdp_bit_mm=0`, `kv_bit_mm=0`, `peak_rss=0.201 GiB`) |
| Full Live 5-Experiment Benchmark | `scripts/bench_radix_prefill_floor.py --out-json results/radix_prefill_floor_live.json` | **PASS** (`peak_rss=0.858 GiB`, `stray_procs=0`) |
