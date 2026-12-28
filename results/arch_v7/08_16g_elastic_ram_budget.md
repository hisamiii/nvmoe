# Arch Research Track 08: Exact 16.00 GiB Unified RAM Budget & Elastic KV-vs-Expert Allocator (4K -> 128K Context)

Worker: `nemochonk-arch08-16g-ram` (summoned by seimei). Machine: `flowz13` (ROG Flow Z13, Strix Halo `gfx1151` + XDNA2, 30.52 GiB unified LPDDR5X-8000, 0 swap, Gentoo/OpenRC, niri).
Mode: CPU-only, read-only research. `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on every command, `nice -n 19`, `OMP/MKL/OPENBLAS_NUM_THREADS=1`, no builds, no `/dev/kfd`, no `/dev/accel/accel0`, no tracked repo file edited, no commits. Scratch in `/tmp/arch_v7/08/`.
Hard constraints applied: (1) 100% strictly lossless to `v6.nc16`: native DSA FP8 KV (512 B/tok/layer) and 32L GDP FP32 state kept exactly, zero lossy INT4/QJL KV compression, zero weight truncation; (2) the 16.00 GiB redline is a COMBINED budget over parent GPU process + FD-isolated NPU drafter child process; (3) no em dashes anywhere.
Markers: `[parsed]` = read from the actual binary files this session, `[source]` = read from pinned-commit source, `[comment]` = engine source comment (claim, not recomputed), `[model]` = arithmetic model built on the above, `[spec]` = dispatcher-provided spec not present in readable commits, `unverified` = could not be checked from here.

## Primary sources read (pinned commits, full text or targeted line ranges)

- `git show 071000c:runtime/nc16_decode_step.cc` (13,370 lines) and `runtime/nc16_decode_step.h` (720 lines), `runtime/loom_gpu_hal.cc` (1,363 lines)
- `git show f59f5a1:engine/npu_prefill_bridge.py` (567 lines)
- `git show 7a0feca:serve/server.py` (1,296 lines) + `serve/telemetry.py` (`HARD_RSS_CAP_GIB = 16.0`, `WARN_RSS_GIB = 14.0`)
- `git show 6bf3226:engine/tlwu_spec.py` (599 lines, includes the source-verified `V6_VERIFY_K_AUDIT`)
- `git show 071000c:engine/model_engine.py` (3,775 lines), `engine/config.py` (334 lines), `engine/archive.py` (923 lines), `engine/radix_prefix.py`, `runtime/gdp_ring.cc/.h`, `runtime/penumbra_lmhead.h`, `runtime/pearl_dflash.h/.cc` (working tree)
- Live binary parses (read-only `pread`, this session): `models/nemochonk-nano-95b-mxfp4-v6.nc16` global header + 146 v6 codec table records + 1,055-entry dense TOC + 14,336-entry expert TOC; `models/nemochonk-nano-95b-mxfp4.nc16.penumbra` 80 B file header; `models/dflash2-tlwu/dflash2_tlwu_q3.bin` size; `kernels/npu/nc16_npu_dflash_draft.loom` header comments
- Live process measurement: `import serve.server` at `7a0feca` in a scratch package, peak RSS via `getrusage`
- One read-only `explore` subagent scanned the 594 KB `nc16_decode_step.cc` exhaustively (allocation ledger, vk layout, k1 aux layout, CS/Penumbra derivations); all load-bearing numbers below were additionally re-derived in this session from the sources listed above.

Note on commit topology: `071000c` (2026-12-26 16:20, "perf(v6): 1-CB megakernel fast path...") is NOT an ancestor of `main` (`ee6c758`); it lives on the v6 side branches (`feat/serve-v6-prod`, `feat/v6-npu-bridge`, `feat/v6-tlwu-wire`, `perf/v6-grind-r1`, `perf/v6-neon-22ms`). The v6 runtime referenced by this track is that branch line; `main` working-tree `engine/archive.py` still rejects version 6.

## 0. Verified ground truth (parsed from the actual `v6.nc16` binary this session)

| Quantity | Exact value | Source |
|---|---|---|
| Archive version / flags | version 6, flags `0xee0000`, `LMHEAD_EXTERNAL` set, Penumbra NOT integrated | `[parsed]` header |
| Model geometry | 72 sublayers, 28 MoE layers x 512 experts = 14,336 experts, expert in 768 / hidden 4096, dim 3072, vocab 262,144, table_log 11, page_align 4096 | `[parsed]` header + `config.py` |
| Dense section on disk | `dense_data_bytes` = 4,581,289,984 B; dense HAL pool (with LUT slots, output.weight external marker = 0 B) = **4,581,212,160 B = 4.2656 GiB** | `[parsed]` TOC + `estimate_dense_pool_bytes` mirror |
| Dense pool composition | SHK2_4W (codec 5) 3,830,111,232 B = 3.652 GiB; DWZ-48 (codec 10) 744,757,504 B = 710.34 MiB; RAW (codec 0) 5,251,518 B; LUT slots 376,832 B (146 tables: 2 SHK2, 28 HUF_PAIR, 84 E8M0_SC8 in 28 triples, 32 BFK2_V5) | `[parsed]` |
| `output.weight` | codec 9 Penumbra marker, 0 B in dense pool, raw BF16 would be [262144, 3072] = 1.5 GiB; external sidecar named `nemochonk-nano-95b-mxfp4.nc16.penumbra` | `[parsed]` TOC + v6 ext block |
| Penumbra sidecar | file 1,134,699,032 B = 1,082.13 MiB (header-validated size match); HAL layout total = **1,135,763,456 B = 1,083.15 MiB = 1.0578 GiB** (q4_nib 384 MiB + q4_scale 12 MiB + rad 1 MiB + row_off 1,048,580 B + chunk_len 3 MiB + res_words 681.13 MiB + wrad 1 MiB + inv_d 12 KiB) | `[parsed]` header + `ComputePenumbraHalLayout` mirror |
| Expert slabs on NVMe | 14,336 slabs, total 42,537,459,712 B = 39.61 GiB; min 729,088 B, max 3,043,328 B, mean 2,967,177.7 B, median 3,026,944 B, p99 3,035,136 B, **283 distinct sizes**, all flags = 203 (0xCB: HUF_PAIR W1+W2Z+W2RM, SPLIT_W1W2, SCALES_TANS, W2_PAGED4K) | `[parsed]` expert TOC |
| Uniform slot (current scheme) | `align_up(max_slab, 4096)` = **3,043,328 B = 2.90234375 MiB** | `[parsed]` + `model_engine.py` |
| All slab_bytes 4K-multiple | yes (min 729,088 = 178 pages, max 3,043,328 = 743 pages; `w2_chunk_bytes`=4096, `w1_split_align`=4096) | `[parsed]` |
| DSA FP8 KV | 512 B/tok/layer (256 FP8 e4m3 K + 256 V) x 8 layers = **4,096 B/tok = 4 KiB/tok**; pager page = 64 tok = 32 KiB/layer | `[source]` `config.py`, `PackFp8E4M3Kv` |
| GDP state | per layer 247,296 elems (S 196,608 + cv 13,824 + ck 27,648 + cq 9,216); FP32 live = 32 x 247,296 x 4 = **31,653,888 B = 30.1875 MiB** (constant at all context lengths); BF16 checkpoint form = 15,826,944 B = 15.09375 MiB | `[source]` bridge wire format + `gdp_ring.cc` (identical elem counts) |
| tlwu drafter artifacts | `dflash2_tlwu_q3.bin` = 172,857,976 B = 164.85 MiB (78 tensors); NPU loom header: DFlash-Nano-5L, 136,445,952 params, INT4 = 74.93 MiB, bfp16ebs8 = 149.59 MiB, block B=16, 32 AIE2P cores | `[parsed]` file size + `[source]` loom header |
| RSS caps | `HARD_RSS_CAP_GIB = 16.0`, `WARN_RSS_GIB = 14.0` | `[source]` `telemetry.py` |

Discrepancy flag vs the track brief: the brief's "~3.83 GiB dense weights" matches the SHK2_4W codec subtotal in decimal GB (3,830,111,232 B), not the full dense pool. The parsed full dense HAL pool is **4.2656 GiB** (SHK2 3.652 GiB + DWZ-48 710 MiB + RAW 5 MiB + LUTs). All budget math below uses the parsed 4.2656 GiB.

## 1. Exact MiB-by-MiB ledger of the current 15.85 GiB peak (parent GPU process, v6 @071000c defaults)

Defaults at `071000c` (`model_engine.py` `__init__`): `enable_suffix_spec=False`, `draft_mode="off"` (so `vk_max_k=0`), `enable_gdp_ring=False`, `enable_warm_prefill=True` (radix 32 MiB + staging 64 MiB), `enable_k1_megakernels=True`, `enable_penumbra_lm_head=True`, `max_hot_kv_tokens=2048`.

| # | Buffer | Exact bytes | MiB | Source |
|---|---|---|---|---|
| 1 | `dense_buf` (HAL pool) | 4,581,212,160 | 4,368.98 | `[parsed]` |
| 2 | `penumbra_buf` (external lm_head) | 1,135,763,456 | 1,083.15 | `[parsed]` |
| 3 | `slab_pool_buf` (direct-io host import) | n_phys x 3,043,328 | ~10.1-10.4 GiB | `[model]` from task telemetry anchor (3,577-3,595 slots) |
| 4 | `ws_buf` (74 slices) | 14,532,608 | 13.86 | `[model]` computed from `_alloc_workspace` spec list (top slices: `k1_ks_partial` 3 MiB, `dsa_k_ctx` 2 MiB, `dsa_v_ctx` 2 MiB, `logits` 1 MiB, `slot_out`/`v5_w1_scales`/`v5_w2_scales`/`v6_w2_xpose` 0.94 MiB each) |
| 5 | `gdp_state_buf` (32L FP32) | 31,653,888 | 30.19 | `[model]` computed, matches bridge wire format exactly |
| 6 | `dsa_hot_kv_buf` f32 ring [8][2][2048][256] | 33,554,432 | 32.00 | `[source]` alloc formula (`.cc` default 4096 tokens would be 64 MiB; engine passes 2048) |
| 7 | `k1_aux_buf` charge | 18 MiB charged | 18.00 | `[comment]` engine `extra_res` charge; exact layout is block-dependent (`.cc` `ComputeK1AuxLayout`; fixed 1-CB tail = 903,168 B normal + 63,488 B tap capture, verified) |
| 8 | SsdKvPager hot RAM cap (FP8 KV window) | 25,165,824 | 24.00 | `[source]` `dsa_hot_ram_cap_bytes` (SSD ring 1 GiB is on-disk, not RAM) |
| 9 | warm radix cache cap | 33,554,432 | 32.00 | `[source]` default |
| 10 | warm staging ring (lazy, pre-charged) | 67,108,864 | 64.00 | `[source]` default; pre-charged because lazy alloc once breached 16.01 GiB `[comment]` |
| 11 | RLS working set | ~120,586,240 | ~115.00 | `[comment]` engine (~115 MiB incl. front_batch + bg_free + h_ring + scratch) |
| 12 | embed row cache (512 x 3072 BF16 + tags + scratch) | 3,153,920 | 3.01 | `[source]` `.cc` L849/L11807 (exact: 3,145,728 + 2,048 + 6,144) |
| 13 | OS/Python/ROCr/IREE/HSACO overhead | ~515,396,075 | ~491.52 | `[comment]` engine "~0.48 GiB"; the 0.56 GiB `os_rocm_state_gib` comment explicitly bundles rows 5+4+margin, so itemized rows overlap by ~0.45 GiB |
| 14 | safety margin charge | 78,643,430 | 75.00 | `[comment]` engine 0.075 GiB |
| 15 | host-side decode metadata (slot_hdrs ~640 B x slots, expert_toc 14,336 x 16 B, token_early_table 416 KiB, coact_table 243 KiB, expert_map/router_biases/pred_all 57,344 B each, blocks 44 x desc) | few MiB | ~5-8 | `[source]` `.cc` L9855-9890, L9892-9895, L9983-9988 (exact per-item sizes verified; total is sum) |
| 16 | `param_f32_buf` | small (f32 params table; probe instance is exactly 65,536 B) | <1 | `[source]` production size not stored in `.cc`; bounded by RAW dense subset |
| 17 | stdlib HTTP server (if in-process) | measured 23,497,164 B peak this session | 22.4 | `[measured]` `import serve.server` @7a0feca scratch (brief claimed 29.6 MiB; same order, exact deployment figure unverified) |

Not allocated at current defaults (verified conditions): `vk_ws_buf`, `gdp_state_backup` (30.19 MiB), `vk_rls_*` caches, `dsa_kv_rollback` (256 KiB), `dflash_tap_buf` (all gated on `vk_max_k > 0`, `.cc` L9810-9829); `GdpSpecRing`/`GdpEditRing` (gated on `enable_gdp_ring=False`); legacy CS index (397 MiB exact = 384 MiB nib + 12 MiB scales + 1 MiB rad, `.cc` L10079-10096 derivation verified; skipped because Penumbra is active); `k1_zskip_buf`/`k1_shk2_buf` (v5-only paths); fallback bounce pools (only when `slab_direct_io_safe=0`: decode `max(12,n_miss) x slot`, verify-K `max(16,n_miss) x slot`).

Calibration note: rows 1-17 itemized sum to ~6.20 GiB fixed + pool, but the task telemetry anchor (15.85 GiB peak, ~10.1 GiB pool) implies ~5.75 GiB fixed. The ~0.45 GiB gap is the overlap inside comment-based overhead rows (row 13 bundles rows 4/5/14). Forward modeling below therefore works on clean deltas from the calibrated 5.75 GiB fixed anchor, not on the raw itemized sum. The anchor itself (15.83-15.85 GiB peak, 3,577-3,595 slots) is task-provided telemetry, `unverified` live here because GPU use is forbidden in this session; note the anchor's own internal tension: 3,586 slots x 2.90234375 MiB = 10.41 GiB, not 10.1 GiB (the 10.1 GiB figure likely counts `cache_capacity_bytes` = (n_phys - spare) x slot).

## 2. Context-scaling math, 4K -> 128K (strictly lossless: FP8 KV + FP32 GDP)

Because only 8 of 40 mixer layers are DSA attention (32 are constant-memory GDP recurrences), the KV cache scales with 8 layers only, and the GDP state is a fixed-size recurrent state:

- DSA FP8 KV = 4,096 B/tok (8 layers x 512 B). GDP FP32 state = 30.1875 MiB at every context length. GDP BF16 prefix checkpoints (15.09 MiB each) live on disk via `PrefixCkptBridge` (O_DIRECT), stride 128 tokens.
- Memfd handoff size (bridge layout mirror, 256 B header, 256 B section alignment, 4 KiB total alignment, with last-token logits = 262,144 x 4 B = 1 MiB): streams 36,864 B + GDP 31,653,888 B + DSA KV + logits.

| Context | Tokens | FP8 KV MiB | KV cost in uniform slots (2.9023 MiB) | delta_slots vs 4K | GDP FP32 MiB | memfd handoff MiB |
|---|---|---|---|---|---|---|
| 4K | 4,096 | 16.0 | 5.5 | 0.0 | 30.19 (const) | 47.23 |
| 16K | 16,384 | 64.0 | 22.1 | +16.5 | 30.19 | 95.23 |
| 32K | 32,768 | 128.0 | 44.1 | +38.6 | 30.19 | 159.23 |
| 64K | 65,536 | 256.0 | 88.2 | +82.7 | 30.19 | 287.23 |
| 128K | 131,072 | 512.0 | 176.4 | +170.9 | 30.19 | 543.23 |

Answer to "how tiny is 128K KV really": **512 MiB, i.e. ~176 uniform expert slots (4.9% of a ~10.2 GiB pool), for the full 128K context.** 4K -> 128K costs only ~171 slots. This is the direct consequence of 8 FP8 attention layers vs 32 constant-state GDP layers. No lossy compression is needed or proposed anywhere in this track.

## 3. Elastic unified slab+KV arena (zero-copy, lossless, zero `hipMalloc` churn)

Design: ONE fixed-size pinned arena per parent process, allocated once at init, partitioned dynamically between MoE expert slabs, DSA FP8 KV blocks, warm-prefill staging, and (if native v6 verify-K kernels ever land) verify scratch.

- Allocation primitive (already proven in this codebase): exactly what `nc16_hal_alloc_direct_io_buffer` does today (`loom_gpu_hal.cc` L725-809): `posix_memalign` with 2 MiB alignment + `MADV_HUGEPAGE` for >= 2 MiB, imported into the IREE `direct_io_pool` as `IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER` with persistent mapping. Result: GPU-accessible unified LPDDR5X, host pointer stable for life, O_DIRECT/GUP-safe, pages already counted in VmRSS (no double count). One arena = one import = zero per-buffer `hipMalloc`-class churn forever.
- Granularity: 4 KiB pages (header `page_align=4096`; every v6 `slab_bytes` is a 4K multiple, verified across all 14,336 TOC entries). Buddy allocator over 4 KiB pages, max order 10 (1,024 pages = 4 MiB) which covers the largest slab (743 pages); segregated free lists per order; coalescing on free.
- Slab extents: `ceil(slab_bytes / 4096)` pages, placed at any 4K-aligned offset. This eliminates the uniform-slot padding entirely: current scheme wastes `3,043,328 - slab_bytes` per resident slot, mean 76,150 B = 74.4 KiB = 2.50% per slot (260.4 MiB at 3,586 resident slots; 1,041.1 MiB = 1.0167 GiB if all 14,336 experts were resident). A cheaper approximation if buddy metadata is unwanted: a 3-class scheme like the existing v5 multiclass pool (`model_engine.py` s0/s1/s2), with class boundaries chosen from the parsed histogram (top sizes: 3,031,040 B x 5,008 slabs = 34.9%, 3,026,944 x 2,097, 3,035,136 x 1,849, tail down to 729,088 B).
- KV blocks: per-layer page = 64 tok x 512 B = 32 KiB = 8 pages (order 3); all-layer 64-token group = 8 x 32 KiB = 256 KiB = 64 pages (order 6). KV grows by appending page runs; context reset frees the runs back to the buddy in O(pages) metadata time: zero memcpy, zero remap, zero TLB shootdown, instant shrink/grow. The GPU keeps one persistent mapping of the whole arena for its entire lifetime.
- Sharing rules: buddy guarantees slabs and KV never overlap; warm radix/staging rings and verify scratch allocate from the same arena (this retires the separate 96 MiB warm pre-charge, recovery R3 below); the NVMe `SsdKvPager` remains as an overflow tier for contexts beyond the arena's KV allowance, with its 24 MiB hot cap retired when KV is arena-resident.
- Fragmentation bound: buddy external fragmentation at 4K granularity with max extent 743 pages; KV frees at 64-page granularity coalesce frequently. Recommended: keep a small slab emergency reserve (e.g. 32 max-size extents = 93 MiB) usable only when no coalesced run satisfies a max-size slab, refilled by normal eviction. Direct I/O into arena extents keeps `slab_direct_io_safe=1`, so the fallback bounce pools (up to `max(16,n_miss) x 2.9 MiB` ≈ 46 MiB) stay at 0 bytes.
- Sizing: arena bytes = parent cap minus fixed non-arena budget (section 5), computed once at init from the same live-RSS measurement the engine already performs (`model_engine.py` step 5, "Live-measured slab pool sizing").

## 4. Budgeting the 100 tok/s verify-K + tlwu drafter stack inside 16.00 GiB COMBINED

Architecture per dispatcher correction `[spec]`: the tlwu DFlash2 drafter runs on the XDNA2 NPU (`kernels/npu/nc16_npu_dflash_draft.loom`) as a dedicated FD-isolated helper process (opens `accel0` only, never `/dev/kfd`; parent never opens `accel0`), child RSS cap <= 220 MiB, lock-free shm+futex IPC carrying 5x3072 f32 taps (61,440 B) one way and 16 draft IDs i32 (64 B) the other. The helper-process implementation is not present in the commits readable from this session, so its internals are `[spec]`/`unverified`; the weight-side numbers are verified from the loom header and the on-disk bin (section 0).

| Stack item | Bytes | MiB | Where | Source |
|---|---|---|---|---|
| NPU drafter child process (weights INT4 74.93 or bfp16ebs8 149.59 MiB + XDNA2 driver + draft KV context + IPC shm) | <= 230,686,720 | <= 220 | child RSS | `[spec]` cap; weight sizes `[source]` loom header |
| Parent IPC shm mapping (4 request slots x 61,568 B incl. futex words) | 246,272 | 0.24 | parent RSS | `[model]` from `[spec]` IPC geometry |
| v6 native multi-token verify-K kernels | 0 (all missing) | 0 | n/a | `[source]` `V6_VERIFY_K_AUDIT` in `tlwu_spec.py` @6bf3226: all 5 components (SHK2_4W dense, DWZ-48 w2, HUF_PAIR experts, E8M0_SC8 scales, Penumbra lm_head) flagged missing at 071000c |
| v6 verify mode today | sequential exact K=1 greedy | 0 scratch, 0 rollback | parent | `[source]` `resolve_verify_dispatch(6)` = "sequential", bit-exact by construction, rollback-free (rejected drafts are never stepped) |
| Avoided waste vs naively enabling suffix-spec on v6 at K=8 | 76,956,416 | 73.4 | parent | `[model]`: `vk_ws_buf` 44,605,440 B (K=8, exact from `ComputeVkWsLayout` mirror) + `gdp_state_backup` 31,653,888 B + `vk_rls_h_lat_cache` 688,128 B + `vk_rls_top10_cache` 8,960 B, all gated on `vk_max_k>0` (`.cc` L9810-9829, verified) and all useless on v6 today |
| Forward budget IF native v6 verify-K kernels land, K=8 | 77,710,080 | 74.1 | parent | `[model]`: vk_ws 42.54 + gdp backup 30.19 (ONE snapshot suffices: rollback always returns to the pre-step state, `.cc` L12644 comment "Snapshot FP32 GDP state (30.19 MiB)" + `verify_commit`) + vk_rls ~0.67 + `dflash_tap_buf` 491,520 B + `dsa_kv_rollback` 256 KiB (`.cc` L905 comment) |
| Alternative pearl-style FP32 snapshot ring (NOT needed) | state x (1+max_steps) | 271.7 at K=8 | parent | `[model]` from `GdpStateRollbackBuffer` (`pearl_dflash.cc` L185-190: `step_ring_.assign(state_bytes * max_steps)` + committed copy); listed only to show what the design avoids |
| BF16-anchor `GdpSpecRing` fast path | 15.09 + K x 0.855 | 21.9 at K=8 | parent | `[model]` from `gdp_ring.cc` (anchor 15,826,944 B + delta slot 897,024 B); BF16 anchor is NOT strict-lossless vs FP32, so it is excluded from the lossless budget; `enable_gdp_ring` default is False anyway |
| io_uring staging for slab/KV loads | 0 (direct into arena) | 0 | parent | `[source]` direct-io path; bounce pools only when not direct-io-safe |

Headline: on v6 today the entire verify-K stack costs **0 MiB of scratch and 0 MiB of rollback** because verification is the exact sequential K=1 path; the only new combined cost of adding the tlwu drafter is the **220 MiB child + 0.24 MiB parent IPC**, versus the +3.18 GiB Python/PyTorch spike recorded in issue #1022 when the drafter was loaded via torch (that path also dragged in the 1,067.6 MiB `model.safetensors` candidate selector and a ~413 MiB Penumbra Q4 screen copy, all verified present on disk this session). Native-NPU drafting is therefore worth ~2.96 GiB of combined budget vs the Python path.

## 5. Recovery levers (lossless only) and the combined budget at every context length

Recovery levers, all strictly lossless (no weight or KV format change):

| ID | Lever | MiB recovered | Basis |
|---|---|---|---|
| R1 | Do not allocate the verify-K stack on v6 (sequential path needs none) | 73.4 at K=8 (0 vs current default, which already has suffix off) | section 4, verified gating |
| R2 | Page-granular arena packing eliminates uniform-slot padding | 260.4 at 3,586 resident slots (scales linearly; 1,041.1 if all 14,336 resident) | `[parsed]` slab distribution + `[model]` |
| R3 | Serve warm radix (32) + staging (64) rings from the arena instead of separate pre-charged buffers | 96.0 | `[source]` defaults + arena design |
| R4 | Trim Python/ROCm/IREE process overhead toward a C++-only serve loop (stdlib server measured 22.4 MiB this session) | 150-300 `[model]` estimate | `[comment]` 0.48 GiB bucket; conservative 150 used below |
| R5 | Optional: halve `max_hot_kv_tokens` 2048 -> 1024 (f32 gather ring 32 -> 16 MiB) | 16.0 | `[source]` alloc formula; decode-exactness unchanged, only window size |
| R6 | Retire the 24 MiB SsdKvPager hot cap when KV is arena-resident | 24.0 | `[source]` config |

New costs: C1 child 220 MiB (combined), C2 parent IPC 0.24 MiB, C3 arena-resident KV = 4 KiB/tok (section 2), C4 native verify-K stack ~74.2 MiB at K=8 only if/when v6 kernels land (not today).

Budget model `[model]`: calibrated current parent peak 15.85 GiB = fixed 5.75 GiB (anchor-implied, section 1) + pool ~10.1 GiB. Forward fixed = 5.75 - R3 (0.094) - R4 (0.147 conservative) - R6 (0.023) + C2 (0.0002) = **5.487 GiB**. Parent cap for sizing = min(15.75 target, 16.00 - 0.2148 child) = 15.75 GiB. Pool = 15.75 - 5.487 - KV_arena. "Uniform slots" = pool / 2.90234375 MiB (today's scheme); "packed slots" = pool / 2.8297 MiB mean actual slab (arena scheme, R2 applied). Combined = parent + 0.2148 GiB child.

| Context | KV in arena MiB | Pool GiB | Uniform slots | Packed slots (arena) | Parent GiB | Combined GiB | vs caps |
|---|---|---|---|---|---|---|---|
| 4K | 16 | 10.25 | 3,616 | 3,708 | 15.75 | 15.96 | pass (parent at 15.75 target, combined 0.04 under 16.00) |
| 16K | 64 | 10.20 | 3,599 | 3,691 | 15.75 | 15.96 | pass |
| 32K | 128 | 10.14 | 3,577 | 3,669 | 15.75 | 15.96 | pass |
| 64K | 256 | 10.01 | 3,533 | 3,624 | 15.75 | 15.96 | pass |
| 128K | 512 | 9.76 | 3,445 | 3,533 | 15.75 | 15.96 | pass |

Target check: ">= 3,600-3,900 expert slots at 4K-32K with peak <= 15.75 GiB": packed slots land at **3,669-3,708 across 4K-32K**, inside the band, with combined peak 15.96 GiB <= 16.00 GiB and parent exactly at the 15.75 GiB target. With the aggressive end of R4 (300 MiB trim) packed slots rise to ~3,716-3,762. If more headroom is wanted, targeting parent 15.70 GiB costs only ~18 slots and buys 0.09 GiB combined headroom. Variant with KV left on the NVMe pager (C3 = 0, R6 not taken): pool stays ~10.24 GiB at every context (packed ~3,706 slots even at 128K) but pays NVMe latency per cold 32 KiB layer-page; the arena variant trades at most 176 slots (at 128K) for zero-latency KV. Both variants fit the cap; the arena variant is the one that satisfies "instant shrink/grow, zero churn".

Primary metric delta vs baseline: current 15.85 GiB peak at ~3,586 uniform slots (task telemetry anchor) -> modeled 15.75 GiB parent / 15.96 GiB combined peak at ~3,669-3,708 packed slots at 4K-32K **while adding the full tlwu NPU drafter (220 MiB child) and 4 KiB/tok arena-resident FP8 KV**, i.e. roughly +83-122 effective resident experts and +220 MiB of new capability inside a 0.10 GiB smaller parent envelope. All deltas are `[model]` arithmetic on `[parsed]`/`[source]` numbers; no live GPU run was permitted in this session.

## 6. NPU-prefill -> GPU-decode memfd handoff: proof the peak never doubles past 16.00 GiB

Verified mechanics (`npu_prefill_bridge.py` @f59f5a1): parent creates an inheritable memfd sized to `total_bytes`, spawns the NPU child with `pass_fds`, child writes the serialized handoff and exits, parent `wait()`s, then reads + CRC-validates + deserializes. FD isolation is enforced in code: `assert_fd_isolated()` before spawn and after wait, parent never opens `accel0`, child entry never opens `/dev/kfd`, and the parent only considers `/dev/kfd` after the child has exited. Handoff sizes per context: section 2 table (47.23 MiB at 4K up to 543.23 MiB at 128K, including 1 MiB logits).

The transient-doubling risk is real in the current code path and quantifiable: `run_isolated` does `f.read()` into a Python `bytes` (full handoff size in parent heap) and `deserialize_handoff` then `.copy()`s every section (streams, GDP, KV, logits), so the naive parent transient is ~2x handoff bytes: **94.5 MiB at 4K, 318.5 MiB at 32K, 1,086.5 MiB at 128K** `[model]` from the verified layout + copy semantics. If the parent already holds ~15.3 GiB of pools when this runs, a 128K handoff breaches 16.00 GiB (15.3 + 1.06 = 16.36 GiB). Memfd shmem pages themselves are page cache, not RSS, unless mapped; the RSS risk is entirely the read()+copy() duplicates.

Required design rules (all lossless, all verified compatible with existing code):
1. Ordering: complete the handoff and import BEFORE allocating `dense_buf`/`penumbra_buf`/`slab_pool_buf` (the engine already sizes the slab pool from a live RSS measurement taken after the other buffers, `model_engine.py` step 5, so importing first is naturally compatible), and keep the existing rule that the parent opens `/dev/kfd` only after `wait()` confirms child exit. Combined peak then equals max(child phase, parent steady state), never their sum.
2. Zero-copy import: `pread` the memfd regions directly into the final pinned destinations (`gdp_state_buf` host pointer and the KV arena extents), compute the payload CRC32 in place over those mapped regions, then `close()` the memfd immediately (frees the shmem pages). Parent transient = +0 MiB at every context length. This requires a small new import path in the bridge (the current `deserialize_handoff` copy semantics are the thing being replaced); bit-exactness is preserved because the bytes land in the same layouts the decode init already consumes.
3. Build-time warning (verified): if the Penumbra sidecar is missing, `nc16_penumbra_ensure_file_from_nc16` builds it with a ~1.5 GiB BF16 `output.weight` temporary (`w_bf16(V*K)` = 2 x 262,144 x 3,072 B, `.cc` L9646) and the header documents ~2.6 GiB peak for the CPU decode. `model_engine.py` already calls it BEFORE dense/slab allocation (verified, lines 445-560); keep that ordering or build off-process, otherwise init peak breaches the cap independent of the handoff.
4. The NPU prefill child's own RSS during prefill is `unverified` (no in-repo number found this session); the ordering argument in rule 1 is what keeps it out of the combined peak, but if the child phase itself ever approaches 16 GiB that is a separate budget item to measure on a live run.

## 7. Verified vs unverified register

Verified this session from primary sources: all of section 0 (binary parses); dense pool 4.2656 GiB and its codec split; Penumbra HAL 1,083.15 MiB; slab distribution (min/max/mean/median/283 distinct sizes/flags 203); uniform slot 2.90234375 MiB; ws_buf 13.86 MiB slice-by-slice; GDP FP32 30.1875 MiB and BF16 15.09375 MiB; FP8 KV 4 KiB/tok and 32 KiB layer-pages; vk_ws exact table (21.28/42.54/63.81/85.07 MiB at K=4/8/12/16); CS index 397 MiB exact derivation; k1_aux fixed tail 903,168 B + 63,488 B; embed cache 3.01 MiB exact; verify-K gating conditions (`.cc` L9810-9829); v6 verify-K kernel audit (all missing); `GdpSpecRing` and `GdpStateRollbackBuffer` sizing formulas; warm/radix/edit-ring defaults; RSS caps 16.0/14.0; stdlib server import RSS 22.4 MiB measured; memfd layout formula and the 2x naive transient; FD-isolation enforcement in the bridge; penumbra build temporary ~1.5 GiB and its pre-pool call ordering; direct-io allocation primitive (2 MiB THP + HOST_POINTER import); commit topology (071000c not on main).

Unverified / marked: the 15.83-15.85 GiB peak and 3,577-3,595 slot telemetry anchor (task-provided, GPU forbidden here); the ~0.48 GiB OS/Python/ROCm overhead and ~115 MiB RLS working set (engine comments, not recomputed); R4 trim potential 150-300 MiB `[model]` estimate; the NPU drafter helper process internals and its <= 220 MiB cap (`[spec]` from dispatcher; weight sizes verified, process RSS split not); NPU prefill child RSS during prefill; exact production `k1_aux_buf` total (block-dependent; engine charges 18 MiB); exact production `param_f32_buf` size; the brief's "29.6 MiB" server figure (my measurement: 22.4 MiB on this python 3.14); whether `AlgebraicReverseStep` (`gdp_ring.cc`) is bit-exact in FP32 (would allow O(1)-memory exact rollback; not tested, no GPU).

Process note: two of my scratch python runs showed transient first-execution RSS spikes (~0.95-1.3 GiB) that did not reproduce on immediate re-runs (steady state 11-22 MiB across all scripts, bare interpreter 11.4 MiB); cause not identified, flagged honestly rather than hidden. All steady-state measurements are far under the 0.8 GiB scratch cap.

## 8. Not exercised

No GPU or NPU device was opened (enforced): no live decode, no live RSS telemetry of the engine, no throughput measurement (MB/s, tok/s), no io_uring O_DIRECT read, no memfd handoff execution, no NPU draft, no verify-K run, no build of any sidecar, no test suite run. The 128K-context row is arithmetic only (no 128K sequence was ever run). The buddy-arena allocator, the zero-copy memfd import path, and the NPU helper process are designs, not implemented or tested code. BF16-anchor rollback rings were analyzed but excluded as non-lossless, not benchmarked. `AlgebraicReverseStep` exactness untested. Sibling-session modifications in the working tree (`STATUS.md`) were left untouched.
