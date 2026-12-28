# dissect_v6/03: forensic disassembly and IR hunt - DWZ48, GDP recurrence, DSA attention, Penumbra lm_head at 071000c

Worker: nemo chonk-dissect03-dwz-gdp-isa (shikigami). Pure forensics, CPU-only.
Commit under dissection: 071000c (`perf(v6): 1-CB megakernel fast path, zero-VMEM escape SHK2, async RLS replay`).

## 0. Method and safety compliance

- Sources extracted with `git show 071000c:kernels/gpu/<file>` into `/tmp/dissect_v6/03/` (scratch only; zero tracked repo files edited, zero commits).
- Files dissected (9): nc16_dense_w2_zskip, nc16_k1_dense, nc16_gdp_decode, nc16_dsa_decode, nc16_dsa_exact_prune, nc16_penumbra_lmhead, nc16_lm_head_cs, nc16_decode_ops, nc16_k1_moe_mix (added because the LIVE gdp step and dsa coop kernels live in it, see section 3).
- Toolchain: `/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile --target=amdgpu:gfx1151 --compile-report=details`, `llvm-objdump -d --mcpu=gfx1151` (llvm 23), `llvm-readelf --notes`, `loom_kernel_card.py` from commit 46adfee (`scripts/loom_kernel_card.py`, byte-identical to /tmp copy).
- All compiles sequential, one file at a time, `nice -n 19`, `OMP_NUM_THREADS=1`, `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""`. No `/dev/kfd`, no `/dev/accel/accel0` ever opened.
- Peak RSS: sampled via /proc VmHWM at 0.2 s intervals; max observed 40,000 KB (nc16_dense_w2_zskip). Cap was 0.6 GiB. Caveat: compiles were sub-second so sampling can miss instantaneous peaks; all observed values are far below cap.
- 45 kernels compiled OK, 0 failures, 0 spills in every entry (allocation_spill_count=0 across all 45).
- Toolchain drift warning: the repo-pinned compile evidence at 071000c (`results/dense_w2_zskip_compile_report.txt`) shows dwz48 at 120 VGPR / 4973 instr / 75% occupancy; the current loom-0.3 venv compiles the SAME source at 124 VGPR / 4109 instr / 62% occupancy. All fresh numbers below are from the current venv; repo-pinned numbers are quoted where they differ.

## 1. Master kernel table (fresh compile, gfx1151, current loom-0.3 venv)

wave = subgroup size; resident/maxw = waves per SIMD; occ = occupancy %; cliff_down = resource units to cut for the next better wave tier; cliff_up = units to add before dropping a tier.

| kernel | wave | vgpr (peak) | sgpr | lds B | resident/maxw | occ | limiting | instr | waits (full drain) | cliff_down | cliff_up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dwz48_w2_zskip | 32 | 124 (124) | 68 | 4096 | 10/16 | 62 | vgpr | 4109 | 99 (70) | 4 | 21 |
| k1_ksplit_combine | 32 | 15 (15) | 26 | 0 | 16/16 | 100 | max_waves | 485 | 27 (24) | - | - |
| k1_bf16_v5_w2_zskip (live production) | 32 | 59 (59) | 38 | 4096 | 16/16 | 100 | max_waves | 1765 | 59 (46) | - | - |
| k1_bf16_v5_multi (gdp in_proj) | 32 | 45 (45) | 42 | 4096 | 16/16 | 100 | max_waves | 1486 | 57 (37) | - | - |
| k1_bf16_v5_ksplit | 32 | 48 (47) | 54 | 4096 | 16/16 | 100 | max_waves | 2629 | 102 (69) | - | - |
| k1_gdp_step_fast | 32 | 124 (120) | 77 | 6960 | 10/16 | 62 | vgpr | 1636 | 142 (61) | 4 | 21 |
| k1_gdp_step_fast_gated | 32 | 124 (120) | 77 | 6960 | 10/16 | 62 | vgpr | 1639 | 141 (60) | 4 | 21 |
| gdp_decode_step (fused, NOT wired) | 32 | 60 (75) | 44 | 3088 | 16/16 | 100 | max_waves | 1230 | 78 (49) | - | - |
| gdp_step (decode_ops) | 32 | 92 (95) | 74 | 3888 | 16/16 | 100 | max_waves | 1333 | 90 (64) | - | - |
| hc_read_norm (gdp_decode) | 32 | 45 (46) | 20 | 32 | 16/16 | 100 | max_waves | 252 | 20 (10) | - | - |
| k1_hc_read_norm (moe_mix, live) | 32 | 44 (48) | 16 | 64 | 16/16 | 100 | max_waves | 594 | 37 (26) | - | - |
| dsa_fp8_indexer_score | 32 | 54 (83) | 24 | 1024 | 16/16 | 100 | max_waves | 711 | 39 (15) | - | - |
| dsa_decode_attn_fp8 | 32 | 72 (88) | 40 | 5312 | 16/16 | 100 | max_waves | 713 | 55 (32) | - | - |
| k1_dsa_decode_coop(_dyn) | 32 | 71 (67) | 24 | 8320 | 16/16 | 100 | max_waves | 651/654 | 39 (30) | - | - |
| dsa_canopy_prep/page_ub/filter/exact_score_pages | 64 | 18/18/3/19 | 18-26 | 0-40 | 16/16 | 100 | max_waves | 53-353 | 6-35 | - | - |
| dsa_kv_append_bf16(_dyn) | 32 | 5 (5) | 16 | 0 | 16/16 | 100 | max_waves | 30/38 | 4-6 | - | - |
| penumbra_screen / screen_w | 32 | 48 (48) | 60 | 776 | 16/16 | 100 | max_waves | 537/449 | 34/28 | - | - |
| penumbra_eval_tau | 32 | 46 (47) | 36 | 256 | 16/16 | 100 | max_waves | 547 | 14 (13) | - | - |
| penumbra_collect | 32 | 8 (11) | 36 | 32 | 16/16 | 100 | max_waves | 334 | 24 (24) | - | - |
| penumbra_eval_ids | 32 | 47 (48) | 50 | 256 | 16/16 | 100 | max_waves | 529 | 15 (14) | - | - |
| penumbra_fallback_scan | 32 | 54 (55) | 52 | 512 | 16/16 | 100 | max_waves | 558 | 17 (15) | - | - |
| penumbra_argmax | 32 | 7 (7) | 24 | 512 | 16/16 | 100 | max_waves | 139 | 12 (9) | - | - |
| penumbra_reconstruct_rows | 32 | 43 (44) | 32 | 0 | 16/16 | 100 | max_waves | 476 | 13 (13) | - | - |
| lm_head_cs_screen | 64 | 144 (111) | 38 | 776 | 5/16 | 31 | vgpr | 780 | 53 (20) | 24 | 1 |
| lm_head_cs_screen_q3 | 64 | 72 (63) | 46 | 776 | 10/16 | 62 | vgpr | 896 | 54 (21) | 12 | 1 |
| lm_head_cs_eval_tau | 64 | 60 (60) | 30 | 4104 | 7/16 | 43 | lds | 546 | 53 (16) | 8 B | 1017 B |
| lm_head_cs_tans_eval_ids | 64 | 60 (60) | 28 | 4096 | 8/16 | 50 | lds | 497 | 50 (14) | 1024 B | 1 B |
| lm_head_cs_prep/collect/shard_tau | 64 | 8-9 | 12-36 | 0-32 | 16/16 | 100 | max_waves | 97-263 | 7-16 | - | - |
| decode_ops elementwise (rmsnorm_f32, clamped_relu2, vec_add_f32, vec_add_write_streams, write_streams, read_streams_rmsnorm, tap_copy, dsa_decode) | 32 | 2-20 | 8-18 | 0-32 | 16/16 | 100 | max_waves | 15-240 | 3-20 | - | - |

Only 8 of 45 kernels are resource-limited below 100% occupancy: dwz48_w2_zskip, k1_gdp_step_fast, k1_gdp_step_fast_gated (all vgpr=124, 62%), lm_head_cs_screen (vgpr=144, 31%), lm_head_cs_screen_q3 (vgpr=72, 62%), lm_head_cs_eval_tau (lds=4104, 43%), lm_head_cs_tans_eval_ids (lds=4096, 50%), plus two out-of-scope MoE kernels (k1_e8m0_v5_batch lds 68%, k1_mxfp4_v5_w2_zskip_batch lds 56%) and k1_w2_combine_rmsnorm (workgroup_slots 93%).

## 2. Hunt item 1: nc16_dwz48_w2_zskip (32 dense/shared w2 layers)

### 2a. Partial-buffer DRAM round trip: the ~188 MB claim is CONFIRMED, with one nuance

- Runtime select: `Dwz48Ks()` (runtime/nc16_decode_step.cc:1850) returns 240 when `ws.k1_ks_partial.len >= 240*3072*4`, else 128. The workspace is allocated at `engine/model_engine.py:1529` as `("k1_ks_partial", 256 * 3072 * 4)` = 3,145,728 B >= 2,949,120 B, so **ks = 240** at 071000c.
- Partial layout (kernel source, nc16_dense_w2_zskip.loom:1745): `view<[%k_split]x12x4x64xf32>` = ks x 3072 f32. dwz48 writes all of it unconditionally per layer (the 48 view.store scalars sit outside the k loop, inside only the `ks_ok` guard); `nc16_k1_ksplit_combine` reads all of it back (48 WGs x 64 lanes, 4-at-a-time scalar loads over ks).
- Math: 32 layers x 2 (write+read) x 240 x 3072 x 4 B = **188,743,680 B = 188.7 MB decimal (180 MiB) per token**. At 250 GB/s that is 0.755 ms/tok; at ks=128 it would be 100.7 MB (0.403 ms); at the branch report's recommended ks=32 it would be 25.2 MB (0.101 ms). The repo's own DENSE_W2_ZSKIP_REPORT.md section 6 quotes ks=128: 100.7 MB/tok (0.438 ms @ 229.7 GB/s) and ks=32: 25.2 MB (0.110 ms) - consistent.
- Nuance (honest): whether those bytes reach DRAM or stay in L2/MALL between the two launches is not proven by static analysis. The 071000c K=1 profile shows `nc16_k1_ksplit_combine [12x1] n=100 avg=10.9 us`; at ks=240 a combine moves 2.95 MB, which would be 270 GB/s effective - above the 250 GB/s DRAM ceiling - implying cache residency for at least some combines. The 188.7 MB is real traffic; its DRAM fraction is unverified.
- Regression risk found: the live v5 path in the same profile runs `nc16_k1_bf16_v5_w2_zskip [64x3]` at ks=128 (100.7 MB partials). Wiring dwz48 with the runtime default ks=240 would nearly DOUBLE partial traffic (+88 MB/tok, +0.35 ms @ 250 GB/s) while saving only ~0.27 ms of w2 weight read (DENSE_W2_ZSKIP_REPORT: 379.71 -> 320.05 MiB read). Net worse unless ks is retuned downward. The branch report recommended ks=32; the runtime picks 240. This mismatch is the single most actionable dwz48 finding.
- Live-status caveat: no profile log in the 071000c tree shows `nc16_dwz48_w2_zskip` actually dispatched (the K=1 72L tally shows the old k1zskip-16 kernel; `results/GPU_22MS_V6_REPORT.md` says "DWZ-48 runtime wiring: not done" for its merge state, while the tree at 071000c DOES contain the dispatch path at runtime/nc16_decode_step.cc:3042-3080 and 1856-1875, and parent commit 05c31e9 already fixes dwz48 combine_mode). So: wiring exists in the tree, live exercise unverified.

### 2b. VGPR live-range cliff: measured 124, cliff structure exact; the mission's "120 vs 89" only half-reproduces

- Fresh compile: vgpr final = 124, scheduled peak live = 124 (pressure_rows: peak_live_units=124 at point 3555), sgpr = 68 (peak 69), lds = 4096 B, spills = 0, hazards = 0. readelf cross-check agrees (card: "readelf xcheck: vgpr=124, sgpr=68, lds=4096, wavefront_size=32 | all agree").
- Occupancy: 10/16 waves per SIMD = 62%, limiting resource amdgpu.vgpr. Compiler cliff data (unique_limiting_resource): cut 4 VGPRs (to 120) -> 12 waves/simd (+20% occupancy); add 21 (to 145) -> drops to 9 waves. Allocation granularity is 24 VGPRs, pool 1536 per SIMD: 120 rounds to 120 (5 slots, 12 waves), 124 rounds to 144 (6 slots, 10 waves), 96 would give 16 waves (100%).
- Repo-pinned older compile (results/dense_w2_zskip_compile_report.txt at 071000c): vector_final_registers=120, peak_live=119, resident 12/16 = 75%, next_worse cliff at 121 (+1 VGPR drops a tier), reduction to next better tier = 24 (to 96 for 16 waves). So "120" in the mission matches the repo-pinned compile and is exactly the fresh-compile cliff threshold.
- "89" NOT reproduced: no primary source at 071000c shows 89 VGPRs for any of these kernels (fresh: dwz48=124, production k1_bf16_v5_w2_zskip=59, gdp_step_fast=124; repo-pinned: dwz48=120). Marked unverified; the meaningful full-occupancy threshold is <=96 VGPRs (rounds to 96 = 4 slots = 16 waves).
- Live-range anatomy: 12 vector<4xf32> accumulators (48 VGPRs) are yielded through the per-column `scf.if %is_nz` every iteration; move_causes shows a branch_edge packet moving 48 units plus 81 constant_materialization packets (81 units). The accumulators plus tANS chain state are what pin the peak at 124.

### 2c. zskip wave divergence: vector load + full vmcnt(0) + v_cmp + saveexec, no vote.any anywhere

Disassembly of the k-loop head (fresh objdump, PC offsets from kernel base 0x1b00):

```
0x1d40  v_cmp_lt_i32_e64 s22, v6, v1        // k < k_e bound test (uniform value, vector cmp)
0x1d48  v_lshlrev_b32_e32 v58, 2, v6        // v58 = k*4 (same in all lanes)
0x1d50  s_and_saveexec_b64 s[22:23], s[22:23] // divergent-branch machinery on a uniform condition
0x1d54  s_cbranch_scc0 -> loop exit
0x1d58  global_load_b32 v58, v58, s[8:9]    // x[k]: VECTOR load, all 64 lanes same 4 B address
0x1d64  s_waitcnt vmcnt(0)                  // FULL drain of all vector memory counters
0x1d68  v_cmp_lg_f32_e64 s22, v58, 0        // x[k] != 0 test as vector compare -> mask in sgpr pair
0x1d74  s_and_saveexec_b64 s[24:25], s[22:23] // saveexec again
0x1d78  s_cbranch_scc0 -> skip decode body (+0x5cc0)
```

- The source writes `%is_nz = scalar.cmpf one, %xk, %z0_f` (uniform intent) but `%xk` comes from a per-lane `view.load`, so the compiler lowered it to a vector compare plus `s_and_saveexec_b64` instead of a uniform scalar compare. There are ZERO vote/ballot instructions in the kernel (grep count 0), so the mission's "vote.any" alternative is indeed absent.
- Cost per column test: one full-wavefront vector load for 4 useful bytes, one full `vmcnt(0)` drain (wait_counter_rows: vmem_load max_outstanding_before=9, so up to 9 outstanding stream loads are flushed per test), one v_cmp, one saveexec, one branch. Statically: 41 `vmcnt(0)` + 14 partial vmcnt waits + 27 `lgkmcnt(0)` + 1 `s_barrier` in 4109 instructions; wait_plan: 99 actions, 70 full drains. The single `s_barrier` is the 4 KiB tANS LUT staging (2x global_load_b128 + 2x ds_store_b128 per lane, then barrier) - once per workgroup, not a bottleneck.
- The decode body itself is integer-dominated: 2901 vector ALU vs only 48 `v_fma_f32` in the whole kernel (the 48 weights per lane per column), 60 global loads / 48 global stores static, 50 ds_* (LDS LUT reads). The tANS decode, not the FMA, is the instruction cost.

### 2d. Combine kernel

`nc16_k1_ksplit_combine`: 15 VGPR, 100% occupancy, 485 instr, 0 spills. Card leak flags: 100% of vector loads are scalar width (9/9 < b128, "UNVECTORIZED LOADS"), 3.0 s_waitcnt per vmem load ("WAIT-STATE HEAVY"), 40.8 s_delay_alu per 100 VALU. Loads are coalesced across lanes (lane = row index into [ks][3072]) but each lane issues ks scalar loads 4-at-a-time; per-layer read at ks=240 is 2.95 MB.

## 3. Hunt item 2: 32L GDP recurrence, short-conv, gating

### 3a. State size and floor: 30.19 MiB CONFIRMED exactly

32 layers x (S[24,64,128] f32 = 786,432 B + conv_hist[3,16896] f32 = 202,752 B) = 32 x 989,184 B = 31,653,888 B = **30.19 MiB** (matches engine/model_engine.py:738 "30.2 MiB" and the k1_gdp_step_fast header "30.2 MiB GDP state stays 100% resident in 32 MB MALL"). Floor: 30.19 MiB x 2 / 250 GB/s = 0.253 ms/tok (mission said 0.24 ms; same math, rounding).

### 3b. Which GDP kernels are live at 071000c: NOT the fused one

- `nc16_gdp_decode_step` (nc16_gdp_decode.loom, the single-dispatch fused 6-op kernel) has **zero references** in runtime/, engine/, serve/ at 071000c (grep over the whole tree: only its own .loom file and compile logs). It is compiled and gate-passing but not wired.
- The live recurrence kernels are `nc16_k1_gdp_step_fast` and `nc16_k1_gdp_step_fast_gated` in **nc16_k1_moe_mix.loom** (lines 2512, 2546; header: "1R + 1W VGPR-Resident GDP Step, replaces 7 global passes over S with 1 global READ + 1 WRITE, grid workgroups(24,1,1) wg=256"), plus `nc16_gdp_step` in decode_ops.loom as fallback (runtime dispatch at nc16_decode_step.cc:3269-3271, 7127).

### 3c. Measured ms vs floor (primary source: results/kill_build_ksplit_logs/dispatch_tally_k1.log at 071000c, 72L K=1 GPU-only, span 43.567 ms/tok, 747 dispatches/tok)

- `nc16_k1_gdp_step_fast_gated [24x1]`: n=29, **0.396 ms/tok**, avg 13.7 us, max 15.4 us.
- `nc16_k1_gdp_step_fast [24x1]`: n=3, **0.041 ms/tok**, avg 13.7 us.
- Total recurrence step = **0.437 ms/tok** (29 gated + 3 ungated = 32 GDP layers) vs the 0.253 ms state floor: 1.7x floor. Per-layer 13.7 us vs ~7.9 us floor (1.57 MB state round trip + 0.4 MB conv_hist + 0.15 MB intermediates at 250 GB/s).
- Why above floor (static evidence): (1) grid is only 24 workgroups (one per head) on 40 CUs - at most 60% of CUs can be busy, and each WG is 256 threads = 8 wave32s at 62% occupancy (vgpr=124 cliff, same as dwz48); (2) the kernel also reads the in_proj staging slices (below); (3) MALL residency means the floor itself may not bind - the gap is latency/occupancy, not DRAM bytes. Exact DRAM fraction unverified.
- The GDP subsystem total is dominated by something else entirely: `nc16_k1_bf16_v5_multi [291x1] n=32` = **13.082 ms/tok** (the 32L gdp in_proj 6-way, 2433.6 MB of BF16 weights at ~201 GB/s per results/K1_250GBS_FLIGHT.md which measures the same kernel at 12.102 ms) and gdp_wo ks=8 = 1.308 ms/tok (`nc16_k1_bf16_v5_ksplit [48x8] n=32`; K1_250GBS_FLIGHT: 1.289 ms). So GDP in_proj + wo + step = ~14.8 ms/tok of the 43.5 ms token; the recurrence itself is only 0.44 ms.

### 3d. Unfused kernel boundaries (the mission's "separate qkv/conv/recurrence/norm/o_proj launches writing intermediates")

Live chain per GDP layer at 071000c (runtime/nc16_decode_step.cc:434-441 allocates per-layer staging): in_proj 6-way writes gdp_q[3072] + gdp_k[9216] + gdp_v[4608] + gdp_gate[1536] + gdp_beta[72] + gdp_decay[24] f32 = 18,528 f32 = 74,112 B to DRAM; k1_gdp_step_fast(_gated) reads them back; then gdp_wo (ks=8) writes+reads 8x1536x4 = 49,152 B partials; then hc_read_norm / write_streams. Intermediates round trip = 2 x 74,112 B x 32 = **4.74 MB/tok** (~0.019 ms @ 250 GB/s - small in bytes) plus 2 extra launch boundaries per layer (~64 launches/tok) plus the wo partial round trip 2 x 49,152 x 32 = 3.1 MB/tok. The fused nc16_gdp_decode_step would collapse the 6 staging slices into one 18,528-wide buffer read inside the step and remove ~160 tiny launches/tok (its header claims "5-6 tiny launches/layer x 32 layers = ~160 launches + 4.3 MB/tok mixed_buf" - the 4.3 MB figure matches the 4.74 MB staging round trip within naming/rounding). Byte saving is minor; launch/latency saving is the real prize. Profile-wide context: 747 dispatches/tok, gaps/barriers 0.511 ms/tok (inflated by per-dispatch ProfSyncFlush in profile mode, see section 5).

## 4. Hunt item 3: 8L DSA attention, indexer, KV

- Live DSA kernels at 071000c are `nc16_k1_dsa_decode_coop` / `_coop_dyn` (nc16_k1_moe_mix.loom:3267/3290, grid (8,1,1) wg=256, n_ctx read from ctrl[5] in the dyn variant, n_ctx range 1..4096) plus `nc16_dsa_kv_append_bf16(_dyn)` (decode_ops.loom). The standalone `nc16_dsa_fp8_indexer_score` / `nc16_dsa_decode_attn_fp8` (nc16_dsa_decode.loom) and the wave64 canopy/prune kernels (nc16_dsa_exact_prune.loom) do NOT appear in the 071000c K=1 profile tally - they belong to other paths (prefill/exact-prune), not exercised live there.
- Measured (dispatch_tally_k1.log): `nc16_k1_dsa_decode_coop_dyn [8x1] n=8` = **0.092 ms/tok**, avg 11.5 us, max 13.6 us; `nc16_dsa_kv_append_bf16_dyn [1x1] n=8` = 0.014 ms/tok, avg 1.8 us. Total DSA decode+append = 0.106 ms/tok for 8 layers.
- Occupancy/ISA (fresh compile): all DSA kernels 100% occupancy, 0 spills, 0 hazards. coop: vgpr=71 (sched peak 67), sgpr=24, lds=8320 B, ~651 instr. attn_fp8: vgpr=72 but scheduled peak live 88 (repair iteration lowered it; spill_traffic_lowering_count=1, remat=0, live_split=0 - the allocator resolved the over-peak without spills). indexer: vgpr=54, peak 83, same repair pattern. canopy kernels (wave64): vgpr 3-19, all 100%.
- Waste found: grid starvation, not occupancy. coop grid is 8 workgroups on 40 CUs (max 20% CU usage) and gdp step is 24 WGs (max 60%). Both are latency-bound small-grid kernels; their measured ms (0.092 / 0.437) is consistent with under-filled GPU. Exact DSA DRAM bytes depend on n_ctx (live value not captured in the log) - unverified; the o view is [16,256] f32 per layer and K/V reads scale with n_ctx.
- LDS: coop uses 8320 B (rounds to 9216) - not limiting at 100% occupancy; attn_fp8 5312 B (rounds 6144) also fine.

## 5. Hunt item 4: Penumbra lm_head sub-dispatches

Dispatch chain mapped at runtime/nc16_decode_step.cc:5684-5835 (greedy CS mode; V = pen_vocab = 262,144 since engine model_engine.py:1510 sizes logits as vocab_size x 4 = "1 MiB exact FP32 logits (also CS ub)"; cs_n_shards=256 -> n_sh=200; cs_max_surv=16384):

1. `pen_screen_w` (or plain `pen_screen` when wrad not ready): grid 200x1, reads x_norm + q4_nib + q4_scale + wrad/inv_d (the compressed lm_head weight stream - the dominant inherent read), writes ub into ws.logits (1 MiB) + cs_shard_ids/q + surv_cnt + overflow. Then ProfSyncFlush.
2. `pen_eval_tau`: grid 64x1, 12-way chunk-parallel exact eval of the 64 shard winners -> cs_shard_logits. ProfSyncFlush.
3. `pen_collect`: grid 64x1, certifies survivors ub >= max(shard_logits)+margin -> cs_surv_ids (up to 16384) + cnt. Reads the 1 MiB ub back. ProfSyncFlush.
4. `pen_eval_ids`: grid min((max_s+3)/4, 1024), exact 12-chunk dots on survivors -> cs_surv_logits. ProfSyncFlush.
5. `pen_fallback_scan`: grid 200x1, reads overflow flag; instant no-op when 0, otherwise re-scans vocab rows with ub >= tau doing full per-chunk dot products (kernel source nc16_penumbra_lmhead.loom:1239+: scf.if %is_ovf wraps the entire scan; n_chunks up to 12, v_dim up to 262144). ProfSyncFlush.
6. `pen_argmax`: grid 1x1, deterministic lowest-ID argmax over survivors + fallback outputs. ProfSyncFlush.

- CPU/GPU sync semantics: `ProfSyncFlush` (nc16_decode_step.cc:955) is a no-op unless profiling is active; when active it does batch_submit_async + wait + batch_begin, i.e. a FULL host-side GPU sync per sub-dispatch. So the 6 sub-dispatches are 6 serialized host round trips in profile mode only; in production they stay in one command buffer. The profile's "gaps/barriers 0.511 ms/tok" is largely this instrumentation, not production cost.
- Measured (dispatch_tally_k1.log, all penumbra rows n=0.5, i.e. penumbra runs on half the tokens in that profile): `penumbra_fallback_scan [200x1]` = **4.537 ms/tok, avg 4537.1 us, max 36292.5 us** - the single worst penumbra number and the worst non-GEMV kernel in the whole tally; `penumbra_screen_w [200x1]` = 0.918 ms/tok (avg 917.7 us, max 2024.5); `penumbra_eval_ids [1024x1]` = 0.416 ms/tok (avg 416.1 us, max 2626.8); `penumbra_eval_tau [64x1]` = 0.052; `penumbra_collect` = 0.016; `penumbra_argmax` = 0.003. Penumbra total = ~5.94 ms/tok, of which fallback_scan is 76%.
- Why fallback_scan is expensive: it is gated on the overflow flag, so its average being 4.5 ms means overflow was nonzero in most profiled invocations; when it fires it re-dots up to the full vocab (262,144 rows x up to 12 chunks) - effectively an unplanned full lm_head GEMV on top of the screen. The runtime comment claims screen_w "cuts survivors 22x-58x and eliminates overflow spikes", yet the tally shows screen_w dispatched AND fallback_scan averaging 4.5 ms in the same profile - the claim is not borne out by this log (or the profiled config used the plain screen path for some invocations; the tally shows only screen_w). Honest flag: n=0.5 semantics (per-token vs per-sub) is ambiguous in the log; the ms/tok and avg/max columns are quoted verbatim.
- DRAM inefficiency (static): ub is written (1 MiB) by screen, read (1 MiB) by collect, read again (1 MiB) by fallback_scan on overflow, plus surv_ids/logits buffers up to 64 KiB each - about 2-3 MiB per invocation (~0.01 ms @ 250 GB/s), small next to the compute re-scan. All penumbra kernels are 100% occupancy, 0 spills; no ISA cliff. The inefficiency is algorithmic (overflow re-scan), not occupancy.
- lm_head_cs (the 7-kernel CS variant: prep, screen, eval_tau, tans_eval_ids, collect, shard_tau, screen_q3): does NOT appear in the 071000c K=1 profile tally (verify/CS path not exercised there). Static cliffs are the worst in the whole study: `lm_head_cs_screen` vgpr=144 wave64 -> 5/16 waves = 31% occupancy, knife-edge cliff (+1 VGPR at 145 drops to 4 waves; cut 24 to 120 gains a tier); `lm_head_cs_eval_tau` lds=4104 B -> 43% (+1017 B drops a tier, cut 8 B gains one); `lm_head_cs_tans_eval_ids` lds=4096 B -> 50% (+1 B drops a tier); `lm_head_cs_screen_q3` vgpr=72 -> 62% (+1 drops). These are launchable but fragile: one register or one LDS byte of drift costs a full wave tier.

## 6. Ranked neon strike list (top 10, by estimated ms/tok saved; estimates marked)

1. **gdp in_proj codec compression** (13.08 ms/tok measured, 2.43 GB BF16 at ~201 GB/s): integrate SHK2_4W or a dwz48-class codec into the 6-way in_proj. At 16->12 b/wt that is ~25% fewer bytes: est. 2.5-3.3 ms/tok. (K1_250GBS_FLIGHT.md itself names this as the top item.) Confidence: high on bytes, medium on achieved GB/s.
2. **penumbra fallback_scan overflow re-scan** (4.537 ms/tok avg, 36.3 ms max measured): make overflow structurally rare (verify screen_w/wrad is actually active in the profiled config), cap the re-scan to top-M per shard, or fuse the fallback into eval_ids. Est. up to ~4.5 ms/tok on spike tokens; workload-dependent. Confidence: high that the cost exists, medium on the fix.
3. **dwz48 ks retune 240 -> 32/64 before wiring** (runtime default ks=240 = 188.7 MB/tok partial traffic vs live ks=128 = 100.7 MB): picking ks=32 cuts partial traffic to 25.2 MB, est. 0.65 ms/tok vs the ks=240 default, and avoids a net regression vs the live path. Confidence: high on byte math; the occupancy/parallelism tradeoff at low ks needs a live A/B (not exercised).
4. **dwz48 zskip test ISA fix**: load x[k] with a scalar load (smem path) + `s_cmp` + uniform `s_cbranch_scc0` (or v_readfirstlane + scalar compare) instead of vector load + full `vmcnt(0)` + `v_cmp` + `s_and_saveexec_b64` per column. Removes one full pipeline drain per column test (up to 9 outstanding loads flushed each time; 52-384 tests per wave per layer depending on ks). Est. 0.1-0.3 ms/tok across 32 layers - UNVERIFIED estimate, needs live measurement. Confidence: high on the mechanism (disassembly-verified), low on the ms.
5. **vgpr cliff cut on dwz48 + k1_gdp_step_fast(_gated)** (all three at 124 VGPR, 62% occupancy): cut 4 VGPRs to reach 120 -> 12 waves (+20%); restructure the 12-accumulator scf.if yield (branch_edge moves 48 units per column) or move tANS chain state to LDS to approach the <=96 full-occupancy threshold. Est. latency-hiding gain on two latency-bound kernels; ms unverified. Confidence: high on the cliff (compiler + readelf agree), low on ms.
6. **gdp step / dsa coop grid starvation**: 24 WGs (gdp) and 8 WGs (dsa coop) on 40 CUs. Split heads across 2 WGs or fuse layers to fill the GPU. gdp step measured 0.437 ms vs 0.253 ms floor: est. up to ~0.18 ms/tok recoverable if CU-starved. Confidence: medium (MALL residency may already mask DRAM; the gap may be latency not bandwidth).
7. **fuse the wired-but-unused nc16_gdp_decode_step** (or equivalent) to kill the 6-slice in_proj staging round trip (4.74 MB/tok) and ~64-160 launches/tok. Byte saving small (~0.02 ms); launch/latency saving est. 0.05-0.15 ms/tok. Confidence: medium.
8. **ksplit_combine diet** (1.35 ms/tok across ~200 combines in the profile; card flags: 100% scalar-width loads, 3.0 waits per vmem load, 40.8 s_delay_alu/100 VALU): vectorize loads where layout allows, cut wait states, and extend combine_mode=2 style fusion (combine+write_streams) to all ~100 read_norm sites (hc_read_norm alone is n=100.5, 0.298 ms/tok at avg 3.0 us). Est. 0.1-0.25 ms/tok. Confidence: medium.
9. **lm_head_cs knife-edge cliffs** (screen 144 VGPR/31%, eval_tau 4104 B LDS/43%, tans_eval_ids 4096 B/50%, screen_q3 72 VGPR/62%): trim 24 VGPRs / 8-1024 LDS bytes to gain wave tiers; +1 unit of drift currently costs a full tier. Not live-exercised in the 071000c K=1 profile, so ms unquantified. Confidence: high on cliffs, none on ms.
10. **penumbra ub/logits 1 MiB round trips** (screen writes ub, collect reads it, fallback re-reads on overflow; ~2-3 MiB/invocation): keep ub in L2-resident workspace or fuse collect into screen_w's exit. Est. ~0.01 ms/tok - listed for completeness, low priority. Confidence: high on bytes, low value.

## 7. Verification log (what was run, with results)

- `git ls-tree -r --name-only 071000c kernels/gpu/`: 19 files listed; 9 extracted and dissected (7 mission-listed + nc16_k1_dense + nc16_k1_moe_mix).
- Sequential compiles (nice 19, cpu-only env, 1 at a time): 9/9 files rc=0, 45 kernel entries, 0 compile failures. Peak sampled RSS 40,000 KB <= 0.6 GiB cap.
- `llvm-objdump -d --mcpu=gfx1151` on all 9 artifacts: OK (dwz48 = 4110 disassembly lines; counts cited in section 2c verified by grep: 41 vmcnt(0), 27 lgkmcnt(0), 1 s_barrier, 3 saveexec, 60 global_load, 48 global_store, 50 ds_*, 48 v_fma_f32, 0 vote/ballot).
- `llvm-readelf --notes` on all artifacts: OK; card readelf cross-checks agree with report VGPR/SGPR/LDS for every entry.
- `loom_kernel_card.py` (46adfee) text+json on all 9 files: rc=0; cliff cross-check vs compiler data agrees ("cliff xcheck vs compiler: cut agrees, add agrees").
- Runtime/provenance greps at 071000c (primary sources quoted): Dwz48Ks (nc16_decode_step.cc:1850), k1_ks_partial workspace (model_engine.py:1529), DWZ48 dispatch path (nc16_decode_step.cc:3042-3080), gdp staging slices (nc16_decode_step.cc:434-441), penumbra chain (nc16_decode_step.cc:5684-5835), ProfSyncFlush (nc16_decode_step.cc:955), zero runtime references to nc16_gdp_decode_step (whole-tree grep).
- Profile numbers quoted verbatim from results/kill_build_ksplit_logs/dispatch_tally_k1.log and results/K1_250GBS_FLIGHT.md at 071000c (not re-measured live; GPU use was forbidden for this task).
- Stray processes: all 4 background processes of this session verified completed via process list; `ps` shows no dissect_v6/03 processes remaining (the dissect_v6/05 processes visible in `ps` belong to a different worker session and were left untouched). Stray procs (this session) = 0.

## 8. Not exercised / unverified (honest list)

- No live GPU measurement of any kind (forbidden): all ms/tok numbers are quoted from repo profile logs at 071000c, not re-measured; achieved GB/s and DRAM-vs-MALL fractions are unverified.
- dwz48 live dispatch: wiring exists in the tree but no 071000c profile log shows it running; whether the packed model uses codec NC16_CODEC_BF16_DWZ48 live is unverified.
- The mission's "89 VGPRs" figure: not found in any primary source; marked unverified (see 2b).
- Peak RSS sampling at 0.2 s can miss sub-second compile spikes; observed max 40 MB is far under cap but not a guaranteed peak.
- DSA exact DRAM bytes vs n_ctx: n_ctx live value not captured; coop grid-starvation ms estimate is static inference.
- lm_head_cs kernels: not present in the K=1 profile tally; their ms impact unquantified.
- penumbra n=0.5 row semantics ambiguous in the tally log; ms/tok and avg/max quoted verbatim.
- MoE/SHK2/tans/abliterate/verify_k kernels: out of scope per mission (except moe_mix file compiled for its live gdp/dsa kernels; its MoE entries tabulated but not analyzed).
- The 188.7 MB partial traffic reaching DRAM (vs L2/MALL) between dwz48 and combine: unverified (see 2a nuance).
- Strike-list ms estimates (items 4-8): static-analysis estimates, not live-measured.
