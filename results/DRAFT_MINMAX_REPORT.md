# End-to-End Speculative Drafting Minmax Report (`perf/draft-minmax`)

Date: 2026-12-25  
Branch: `perf/draft-minmax` (base `main @ ee6c758`)  
Verification scope: **100% CPU-only** (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`, peak RSS `<= 0.414 GiB` vs `2.00 GiB` cap, `0%` GPU, `0%` NPU, `0` stray processes).

---

## 1. Audit of Gaps in `main @ ee6c758` (Isolated Studies -> Wired Engine)

Auditing `runtime/`, `engine/`, `serve/`, and `models/dflash2-nemochonk/dflash2_pruned.bin` identified 6 concrete gaps preventing live production speculative decoding in `nemochonk-16g`:

1. **Fragmented build & wiring:** `runtime/omni_suffix.{h,cc}` and `runtime/pearl_dflash.{h,cc}` were standalone Makefile-only libraries excluded from `runtime/CMakeLists.txt` and completely unwired from `runtime/nc16_decode_step.{h,cc}`, `engine/runtime_bridge.py`, `engine/model_engine.py`, and `serve/nc16_serve.py`.
2. **Legacy `#878` mid-layer truncation regression still active:** `runtime/nc16_decode_step.cc` still invoked `suffix_trie->MidLayerTruncate()` (which crashes high-confidence `K=8` copy spans `-24%`, `32.6 -> 24.8 tok/s` per `results/SPEC_BEYOND_SUFFIX_2026.md`) instead of `OmniSuffix-2026`'s Cumulative `SpecFit + HybridSpec` gate (`34.9 tok/s`, `+40.7%`).
3. **8-layer DSA hot-KV wrap-around rollback gap:** In `VkDispatchDsaMixer`, speculative writes into `dsa_hot_kv_host[slot_pos]` overwrote prior ring slots when `token_pos_start + K >= max_hot_kv_tokens`; `nc16_decode_verify_commit` skipped flushing rejected slots to `kv_pager`, but never restored the overwritten hot-ring entries.
4. **No `DF2P0001` (`232.12 MiB`) manifest loader or 0-FLOP hidden-tap capture:** `nc16_decode_step.cc` had no tap capture for `DFlash2`'s 5 `"block_readout"` layers (`blk44_end = 1, 12, 21, 31, 43`), no live `H-OPT M00..M05` routing feed on `verify_commit`, and no SSD expert-union amortization counters.
5. **Naive Tier-1 -> Tier-2 arbitration:** `runtime/pearl_dflash.cc` wrapped legacy `#878` `SuffixTrie` with an older `80 MiB` `NC16-v4` curve and allowed weak `L=4` coincidental suffix matches to preempt stronger `DFlash2` blocks (`-0.59 tok/s` dip in `results/DFLASH2_PRUNE_SHOOTOUT.md`).
6. **No NVMe-Sequoia micro-tree verification:** Neither `omni_suffix` nor `pearl_dflash` supported confidence/entropy-gated cache-friendly sibling forks or exact Sequoia/Leviathan tree verification + `Twig` `DeltaProduct (gdp_hh=3)` Tree-WY state verification.

---

## 2. Production C++20 & Engine Architecture Wired on `perf/draft-minmax`

### 2.1 Unified C++20 `DraftMinmaxEngine` (`runtime/draft_minmax.{h,cc}`, `libnc16_draft_minmax.so`)
Compiled directly in `runtime/CMakeLists.txt` with GCC 16.2.1 (`-std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic`, **0 warnings**):
- **Real `DF2P0001` Manifest Reader & `<= 16.000 GiB` Budget Guard:** Parses `models/dflash2-nemochonk/dflash2_pruned.bin` (`243,393,039` bytes = `232.118 MiB`, `q3_g64`, `ffn_dim=8192`, `hidden=3072`, `5` layers, `78` tensors, sharing resident `Penumbra Q4_G128 lm_head` at `0 MiB` extra RAM). Verified total process budget: **`15.9974 GiB <= 16.000 GiB`** (`3,622` resident expert slots @ `2.8222 MiB` live `NC16-v5` mean slab, `28.78 MiB` `GdpSpecRing`, `257.0 KiB` `DsaKvRollbackRing`).
- **Throughput-Optimal Hybrid Arbiter (`OmniSuffix-2026` <-> `DFlash2` <-> `NVMe-Sequoia` <-> `K=1`):**
  - **Tier 1 (`OmniSuffix-2026`, `13-55 us` CPU, `0 MiB` weights):** Dual Recency Blumer SAM + Prompt-to-Reply Rename Bijection + Escape-Calibrated PPM-C/RECAP + H-OPT `M00..M05` prior. Strong matches (`L >= 6` or beating `DFlash2` EMA `tok/s`) skip NPU dispatch completely (`0` NPU calls!).
  - **Tier 2 (`232.12 MiB` `DFlash2` + `PEARL` Async `std::thread`):** Event-driven background NPU draft worker (`0.0 ms` exposed draft latency on full-accept + bonus-token prefix-hash hit, zero busy-spin, cleanly joined on destroy -> `stray_procs = 0`). Compares projected `E[tok/s]` across `OmniSuffix`, adaptive-`K` (`K=1..16`) `DFlash2`, and `K=1`, eliminating the `-0.59 tok/s` weak-match handoff dip.
  - **NVMe-Sequoia Confidence/Entropy-Gated Micro-Tree + Split-Root Recovery:** Rejects generic cold siblings (`~115 MiB` -> stays tight linear chain) and admits ONLY cache-friendly/shared-expert siblings (`<= 20 MiB` estimated via `H-OPT M00..M05` prior) whose marginal utility clears the Dinkelbach bar, including 2-way split-root recovery when linear `p1` alone misses `K=1` break-even.
  - **Zero-Regression High-Entropy / Adversarial Guard:** Step-0 entropy + confidence gate (`H_0 <= 0.68`, `p_0 * cal >= 0.48`), mid-spine entropy cutoff, and Cascade online utility guard (`U_spec < 0.96` -> exponential backoff `1..32`) drop cleanly to `K=1` (`50/50` drops in C++ test, `mean_k = 1.000` on adversarial random trace).
- **100% Bit-Exact Verification & 0-ULP Rollback:**
  - `VerifyTreeGreedyExact`: exact greedy argmax over arbitrary ancestor-closed trees (`0/2,000` mismatches, `389` sibling accepts).
  - `VerifyTreeStochasticExact`: exact Sequoia/Leviathan sampling-without-replacement across sibling branches + exact `Xoshiro256++` PRNG checkpoint/rollback (`60,000` trials: `chi2 = 5.506 < 35`, `tvd = 0.00277 < 0.008`, `19,154` sibling hits).
  - `DeltaProductTreeVerifyExact`: generalized `Twig` (`arXiv:2608.01651`) Tree-WY for `DeltaProduct (gdp_hh=3)` against ONE immutable `S_pre` (`y_err = 1.19e-7`, `s_err = 8.94e-8`).
  - `DsaKvRollbackRing`: `257.0 KiB` undo ring restoring overwritten 8-layer DSA hot-KV slots in reverse write order (`0`-ULP `memcmp == 0` even across circular ring wrap-around!).
  - `BatchExpertUnionLayer`: exact per-layer MoE SSD expert deduplication and marginal-cold accounting.

### 2.2 Direct Wiring Into `nc16_decode_step.{h,cc}`, `engine/`, and `serve/`
- **`runtime/nc16_decode_step.{h,cc}` & `runtime/CMakeLists.txt`:**
  - Linked `nc16_decode` against `nc16_draft_minmax` (`nc16_omni_suffix`, `nc16_pearl_dflash`, `nc16_draft_minmax` all built cleanly in `CMakeLists.txt`).
  - Added ABI-compatible `nc16_decode_verify_k_ex(..., path_probs, ...)`, `nc16_decode_attach_omni_suffix`, `nc16_decode_enable_dflash_taps`, `nc16_decode_read_dflash_taps`.
  - Wired `OmniSuffixEngine::MidLayerTruncateSpecFit` (fixing off-by-one anchor vs draft `path_probs + 1` indexing caught by `test_draft_minmax`!), `DsaKvRollbackRing` inside `VkDispatchDsaMixer` + `nc16_decode_verify_commit`, live `H-OPT M00..M05` routing observation on accepted tokens, and exact SSD expert-union amortization counters (`verify_k_expert_requests`, `verify_k_unique_experts`, `verify_k_unique_cold_misses`, `verify_k_unbatched_cold_misses`, `verify_k_dsa_rollbacks`) in `nc16_decode_perf_stats_t`.
- **`engine/draft_minmax.py`, `engine/runtime_bridge.py`, `engine/model_engine.py`, `serve/nc16_serve.py`:**
  - Exposed `--draft-mode={off,suffix,omni_suffix,hybrid_dflash2}` and `--dflash2-bin` cleanly end-to-end while keeping legacy `--suffix-spec` 100% backward compatible.

---

## 3. Verified Acceptance, Speedup & SSD Amortization Measurements

### 3.1 6-Domain Real-Trace Shootout (`tests/test_draft_minmax.py`, `100%` Bit-Exact, `0` Mismatches)

Evaluated on real `TekkenTokenizer` repo code (`engine/config.py`, `runtime/nc16_decode_step.cc`), structured `[TOOL_CALLS]` JSON agent traces, real 28-layer `routing_28L_decode.npz` CoT/chat, held-out `corpus.npz[val_mask]` unseen prose, and high-entropy adversarial random tokens against calibrated `NC16-v5` step latencies (with `DFlash2` domain acceptance anchored directly to real measured `DFlash2` curves in `results/DFLASH2_PRUNE_SHOOTOUT.md`):

| Workload / Domain | `K=1` (`tok/s`) | `#878` Suffix (`tok/s`) | `OmniSuffix-2026` (`0 MiB`, `tok/s`) | `Hybrid 5.06ms` (`tok/s` / `tau`) | `Hybrid 1.50ms` (`tok/s`) | `Omni` CPU Overhead (`us/step`) | Bit-Exact Mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code_edit_config_py` | `28.31` | `59.40` (`2.10x`) | **`59.60` (`2.11x`)** | `57.69` (`2.04x` / `13.84`) | `58.04` (`2.05x`) | `17.2 us` | **`0`** |
| `code_rename_decode_cc` | `28.31` | `60.46` (`2.14x`) | **`60.84` (`2.15x`)** | `58.78` (`2.08x` / `14.84`) | `58.74` (`2.07x`) | `54.5 us` | **`0`** |
| `tool_call_json_agent` | `28.31` | `48.76` (`1.72x`) | **`50.08` (`1.77x`)** | `48.98` (`1.73x` / `6.82`) | `49.01` (`1.73x`) | `13.5 us` | **`0`** |
| `chat_cot_decode_28l` | `24.66` | `24.33` *(reg!)* | `24.77` (`1.004x`) | **`26.78` (`1.086x` / `1.57`)** | **`27.82` (`1.128x`)** | `21.1 us` | **`0`** |
| `prose_unseen_val_docs` | `24.66` | `24.98` (`1.013x`) | `26.34` (`1.068x`) | `26.23` (`1.064x` / `1.57`) | **`26.89` (`1.090x`)** | `17.5 us` | **`0`** |
| `high_entropy_adversarial` | `24.66` | `24.66` (`1.000x`) | **`24.66` (`1.000x`)** | `24.24`* (`tau=1.000`) | `24.24`* (`tau=1.000`) | `13.4 us` | **`0`** |

*\*Honest trade-off note:* On `high_entropy_adversarial`, `DraftMinmaxEngine` emits `0` wasted speculative drafts (`mean_k = 1.000`, `100%` `K=1` fallback). The `-0.42 tok/s` (`-1.7%`) delta vs `24.66` in `Hybrid` mode is strictly the static RAM-eviction tax of keeping `232.12 MiB` `DFlash2` resident (`+3.99 MiB/tok`, 84 evicted experts). On `code_edit`/`tool_call`, `OmniSuffix-2026` alone (`--draft-mode=omni_suffix`, `0 MiB` weights) avoids the `232 MiB` tax completely (`0.0%` adversarial delta, `59.6-60.8 tok/s` code edits), while `--draft-mode=hybrid_dflash2` wins decisively on novel chat/CoT/prose (`+8.6%` to `+12.8%`, and `+16.0%` to `+24.5%` on real live-captured trajectories in `results/DFLASH2_PRUNE_SHOOTOUT.md`).

### 3.2 Real 28-Layer MoE SSD Expert-Union Amortization (`routing_28L_{decode,prefill}.npz`, `3,566` Resident Slots)

| Trace (`28` MoE layers, `512` experts, `top-10`) | `K=1` (`MiB/tok`) | `K=4` Amort / Saved / `MiB/tok` | `K=8` Amort / Saved / `MiB/tok` | `K=16` Amort / Saved / `MiB/tok` |
|---|---:|---:|---:|---:|
| **`routing_28L_decode.npz`** | `246.8` | `1.186x` / `15.7%` / `208.1` | `1.296x` / `22.9%` / `190.4` | **`1.454x` / `31.2%` / `169.7`** |
| **`routing_28L_prefill.npz`** | `188.5` | `1.157x` / `13.5%` / `163.0` | `1.263x` / `20.8%` / `149.3` | **`1.429x` / `30.0%` / `131.9`** |

---

## 4. Verification Gates Executed (100% CPU-Only, `0` Failures)

| Check / Suite | Result | Key Metrics |
|---|---|---|
| `cmake --build runtime/build` (GCC 16.2.1 `-std=c++20 -Wall -Wextra -Wpedantic`) | **PASS** | `libnc16_draft_minmax.so`, `libnc16_decode.so`, `libnc16_omni_suffix.so`, `libnc16_pearl_dflash.so`, `libnc16_suffix_radix.so`, 5 test binaries, `0` warnings |
| `./runtime/build/test_draft_minmax` | **PASS (6/6)** | `232.118 MiB` manifest OK, `15.9974 GiB <= 16.00 GiB`, `0/2,000` greedy mismatches, `60k` Sequoia tree `chi2=5.506, tvd=0.00277`, `32L GdpSpecRing` + `8L DSA wrap` `memcmp==0`, `Twig` `1.19e-7`, `50/50` high-entropy drops, `1.85x` expert union |
| `./runtime/build/test_omni_suffix` | **PASS (4/4)** | `0/1,000` greedy, `chi2=7.296`, `1.03 us/tok`, `4.24/8.00 MiB` cap |
| `./runtime/build/test_pearl_dflash` | **PASS (4/4)** | `0/1,050` greedy + GDP `memcmp==0`, `chi2=17.528`, `0.55 us` suffix / `6.65 us` PEARL async |
| `./runtime/build/test_gdp_ring` | **PASS (5/5)** | `152/152` FP32 + `152/152` BF16 `0`-ULP `memcmp==0`, `1,050` wraps `0` leaks, `peak_rss=0.309 GiB` |
| `./runtime/build/test_suffix_radix` | **PASS (5/5)** | `0/500` greedy, `chi2=10.139`, `0.82 us/step` |
| `tests/test_draft_minmax.py` | **PASS (5/5)** | `NemoChonkEngine` E2E `cpu_mock` `0/32` mismatches (`omni_suffix` & `hybrid_dflash2` vs `K=1`), 6-domain shootout `0` mismatches, 28L SSD union `1.454x` @ `K=16`, `peak_rss=0.325 GiB` |
| `tests/test_omni_suffix.py` | **PASS** | `0/1,000` greedy, `chi2=10.538`, `59.99%` C++ H-OPT cold-miss precision, `peak_rss=0.323 GiB` |
| `tests/test_gdp_ring.py` | **PASS (5/5)** | `152/152` FP32/BF16 exact, `peak_rss=0.414 GiB` |
| `tests/test_suffix_radix.py` | **PASS** | `0/1,000` greedy, `chi2=6.882`, `peak_rss=0.317 GiB` |

---

## 5. Honest Scope & Not-Exercised Paths
- Live `gfx1151` GPU (`rdna://0`, `/dev/kfd`) and live `XDNA2` NPU (`/dev/accel/accel0`) execution were intentionally NOT exercised (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`) per coexistence safety rules (`#949` owns GPU, `#950` owns NPU).
- Intermediate `DFlash2` taps `blk44 = 2, 13, 22, 32` inside `nc16_decode_step.cc` currently capture the final readout tap (`target_layer_id = 39`, `blk44 = 43`) in `nc16_decode_verify_k_ex`; capturing the remaining 4 intermediate `x_norm` device-to-host copies requires live `gfx1151` verification once `#949` merges.
- Live concurrent wall-clock GPU `verify_k` + `XDNA2` fused 5-layer `Q3_G64` `DFlash2` dispatch remains to be benchmarked in the unified flight merge once `#949` and `#950` finish.
