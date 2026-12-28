# Dissect v6 hunt 12: Penumbra lm_head (8 exports), DSA decode (3 exports), nc16_decode_ops (11 exports) ISA autopsy

Commit dissected: b33e25d (kernels via `git show b33e25d:kernels/gpu/*.loom`; host wiring via `git grep` at b33e25d). Target: amdgpu:gfx1151, wave32. All compiles CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), `nice -n 19`, `OMP_NUM_THREADS=1`, one file at a time, `ulimit -v 614400` (0.6 GiB address-space cap). No GPU was touched.

## 0. Headline findings (read this first)

1. **All 22 exports compile clean at gfx1151: 100% occupancy (16/16 resident subgroups per SIMD), 0 spills, 0 hazard gaps, 0 private memory, limiting factor `max_waves` everywhere, 0 MFMA in all 22.** There is no occupancy or register cliff in this set. Every problem found below is algorithmic or grid-level, not an ISA cliff.
2. **Wiring autopsy: 5 of the 22 exports are not live at b33e25d.** All 3 exports of `nc16_dsa_decode.loom` (`nc16_dsa_fp8_indexer_score`, `nc16_dsa_decode_attn_fp8`, `nc16_moe_route_top10`) have **zero host references** (verified by `git grep` over runtime/ and engine/ at b33e25d; `model_engine.py` at b33e25d never even loads `nc16_dsa_decode.hsaco`; they appear only in tests and compile logs). `nc16_penumbra_reconstruct_rows` is a test-only GPU export (bit-exactness checked in `tests/test_penumbra_lmhead.py`; the live reconstruction path is the CPU C API of the same name in `runtime/penumbra_lmhead.cc`, which contains no HAL dispatch). `nc16_tap_copy` is dispatched only under `NC16_TAP_CAPTURE=1` (`nc16_decode_step.cc:3144` at b33e25d). So the mission premise that these 22 exports jointly eat 4.3-5.9 ms/tok is **not borne out at this commit**: measured live cost is concentrated in the 7 wired penumbra exports (~5.94 ms/tok in the b33e25d tally, n=0.5 normalization ambiguity flagged below; ~2.29 ms on a normal token from the trailing-chain instance), plus ~0.08 ms/tok of live direct decode_ops exports; the 3 dsa_decode.loom exports contribute 0 ms.
3. **fallback_scan 36.3 ms root cause (PC-exact, see section 3):** when the collect overflow flag fires (>= cs_max_surv=16384 rows had ub >= tau), fallback_scan re-dots *every* row with ub >= tau using only n_sh=200 workgroups x 64 threads = 12,800 threads with a fully serial per-lane 12-chunk decode loop, versus eval_ids' 4-rows-per-WG 12-of-16-lane-parallel layout at up to 1024 WGs = 65,536 threads. That is roughly 5x fewer threads and roughly 12x less intra-row parallelism for the same per-row dot work (~60x less parallel overall), which is why the max is 36,292.5 us while eval_ids max is 2,626.8 us.
4. **workgroups(1,1,1) hunt result:** 4 hardcoded single-workgroup grids exist in decode_ops (`read_streams_rmsnorm` L:87, `rmsnorm_f32` L:245, `dsa_kv_append_bf16` L:1202, `dsa_kv_append_bf16_dyn` L:1237) plus host-dispatched `pen_argmax` at grid (1,1,1). Of these, the two rmsnorm kernels are single-WG **by construction** (workgroup reduce then a dependent second pass; no grid sync exists; atomic add would break FP32 bit-exactness), the two kv_append kernels are elementwise (single-WG is not a correctness requirement but widening one 512-element append is pointless; batch appends instead), and argmax is a real single-CU underfill (but measured only 0.003 ms/tok).
5. **Hardcoded grids confirmed:** `eval_tau` 64 WGs and `collect` 64 WGs (DSL launch.config and host), `gdp_step` 24 WGs (= 24 GDP heads, max 60% of 40 CUs), `dsa_decode` 16 WGs (= 16 Q heads, max 40% of 40 CUs, plus 2 static barriers inside the n_ctx loop = 2*n_ctx dynamic barriers per WG), `eval_ids` host-capped at 1024 WGs at b33e25d, screen/fallback at n_sh=200, attention (dsa_decode.loom) fixed at 32 splits.

## 1. Complete 22-export ISA and occupancy census (fresh compile at b33e25d)

Source: `entries.rows` of the three `--compile-report=details` JSON reports (authoritative compiler data), cross-checked against `llvm-objdump -d` output. `fdrain`/`pwait` are planned wait actions (full counter drains / partial waits) from `wait_plan`. All rows: occupancy 100%, waves 16/16, limiting `max_waves`, launchable, spills 0, hazard gaps 0, private mem 0, MFMA 0.

| export | instr | code B | VGPR | SGPR | LDS B | fdrain | pwait | max out | DSL grid (wg size) | barriers | branches | gld/gst | atomics | valu/salu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| penumbra_screen | 537 | 2804 | 48 | 60 | 776 | 24 | 10 | 8 | (n_shards,T,1) 64 | 4 | 21 | 14/5 | 0 | 253/85 |
| penumbra_screen_w | 449 | 2400 | 48 | 60 | 776 | 24 | 4 | 6 | (n_shards,T,1) 64 | 4 | 21 | 8/5 | 0 | 201/83 |
| penumbra_eval_tau | 547 | 2716 | 46 | 36 | 256 | 13 | 1 | 5 | (64,T,1) 32 | 0 | 64 | 6/3 | 0 | 222/94 |
| penumbra_collect | 334 | 1640 | 8 | 36 | 32 | 24 | 0 | 1 | (64,T,1) 256 | 2 | 45 | 3/11 | 5 | 71/135 |
| penumbra_eval_ids | 529 | 2628 | 47 | 50 | 256 | 14 | 1 | 7 | (n_wgs,T,1) 64 | 2 | 56 | 7/1 | 0 | 215/93 |
| penumbra_fallback_scan | 558 | 2812 | 54 | 52 | 512 | 15 | 2 | 7 | (n_shards,T,1) 64 | 1 | 57 | 7/2 | 0 | 227/94 |
| penumbra_argmax | 139 | 712 | 7 | 24 | 512 | 9 | 3 | 4 | (T,1,1) 64 | 1 | 11 | 4/2 | 0 | 35/43 |
| penumbra_reconstruct_rows | 476 | 2356 | 43 | 32 | 0 | 13 | 0 | 5 | (n_rows,1,1) 32 | 0 | 55 | 4/1 | 0 | 201/67 |
| dsa_fp8_indexer_score | 711 | 3948 | 54 | 24 | 1024 | 15 | 24 | 4 | (ceil(S/64),T,1) 256 | 1 | 26 | 16/4 | 0 | 480/57 |
| dsa_decode_attn_fp8 | 713 | 3672 | 72 | 40 | 5312 | 32 | 23 | 8 | (32,T,1) 256 | 5 | 30 | 17/13 | 1 | 289/119 |
| moe_route_top10 | 634 | 4004 | 57 | 40 | 2048 | 23 | 7 | 17 | (T,1,1) 32 | 0 | 5 | 8/2 | 0 | 425/30 |
| read_streams_rmsnorm | 232 | 1296 | 11 | 16 | 32 | 17 | 3 | 3 | (1,1,1) 256 | 2 | 6 | 5/2 | 0 | 124/11 |
| write_streams | 219 | 1248 | 17 | 18 | 0 | 12 | 3 | 5 | (ceil(D/256),1,1) 256 | 0 | 2 | 4/3 | 0 | 129/12 |
| rmsnorm_f32 | 142 | 788 | 9 | 14 | 32 | 11 | 1 | 4 | (1,1,1) 256 | 2 | 6 | 3/1 | 0 | 68/11 |
| clamped_relu2 | 103 | 572 | 11 | 14 | 0 | 7 | 0 | 2 | (ceil(N/256),1,1) 256 | 0 | 8 | 1/1 | 0 | 54/7 |
| vec_add_f32 | 42 | 224 | 5 | 12 | 0 | 3 | 1 | 3 | (ceil(N/256),1,1) 256 | 0 | 2 | 2/1 | 0 | 19/2 |
| vec_add_write_streams | 240 | 1352 | 18 | 18 | 0 | 12 | 4 | 5 | (ceil(D/256),1,1) 256 | 0 | 2 | 5/3 | 0 | 140/12 |
| gdp_step | 1333 | 7372 | 92 | 74 | 3888 | 64 | 26 | 15 | (24,1,1) 256 | 9 | 30 | 65/48 | 0 | 579/241 |
| dsa_decode (decode_ops) | 205 | 1116 | 20 | 16 | 8 | 11 | 9 | 4 | (16,1,1) 64 | 2 | 3 | 12/4 | 0 | 105/7 |
| dsa_kv_append_bf16 | 30 | 164 | 5 | 16 | 0 | 3 | 1 | 2 | (1,1,1) 256 | 0 | 1 | 2/2 | 0 | 14/0 |
| dsa_kv_append_bf16_dyn | 38 | 204 | 5 | 16 | 0 | 5 | 1 | 2 | (1,1,1) 256 | 0 | 2 | 2/2 | 0 | 14/2 |
| tap_copy | 15 | 84 | 2 | 8 | 0 | 3 | 0 | 2 | (ceil(n/256),1,1) 256 | 0 | 2 | 1/1 | 0 | 3/2 |

Notes:
- `gdp_step` is the largest kernel of the 22 (1333 instr, 92 VGPR, 74 SGPR, 3888 B LDS which rounds to 4096 B residency, 64 full drains + 26 partial waits = 90 planned wait actions with max 15 outstanding, 156 emitted `s_delay_alu`, 9 static barriers of which 2 sit inside the 3-trip Householder loop = 13 dynamic barriers per WG, 58 LDS ops). `loom-compile-report suggest` flags `amdgpu.lds_ssa_use_serialization` on it (LDS results consumed after full counter drains; one wait-reason summary row shows 32 actions, 17 full drains, 15 partial) and a rejected loop-vector-bank projection.
- `read_streams_rmsnorm`'s `kernel.workgroup.reduce` lowers to up to 31 low ops via `amdgpu.workgroup_reduce.publication.redundant_subgroup` (suggest finding, 146 matches report-wide) - the single-WG 256-thread norm pays a redundant-subgroup reduction expansion.
- `penumbra` report suggest: `vector.dotf`/`reduce` expansions up to 48 low ops per source op in `nc16_penumbra_screen` (125 matches). `dsa` report suggest: `vector.fmaf` up to 33 low ops in `nc16_dsa_decode_attn_fp8` (87 matches).
- Emitted-vs-planned wait counts differ (e.g. gdp_step: 90 planned actions vs 88 emitted wait-class opcodes = 64 `s_waitcnt` + 20 `s_waitcnt_depctr` + 4 `s_waitcnt_vscnt`); both are quoted where used.
- Comment drift found: dsa_decode.loom attention header claims 5248 B LDS but allocates/reports 5312 B; moe_route_top10 header claims "Register-Only" despite a 2048 B LDS allocation and 5 artifact LDS instructions; eval_tau header comment says workgroup_size(64,1,1) but launch.config says 32; decode_ops headers say "wave64" while the target is subgroup_size=32 everywhere.

## 2. Wiring census at b33e25d (which of the 22 are actually live)

| export | live at b33e25d? | evidence |
|---|---|---|
| penumbra_screen | yes (fallback when wrad not ready) | host dispatch `nc16_decode_step.cc:5738` (b33e25d numbering) |
| penumbra_screen_w | yes, preferred | host dispatch `:5722`; tally `screen_w [200x1]` |
| penumbra_eval_tau | yes | `:5759`; tally `[64x1]` |
| penumbra_collect | yes | `:5775`; tally `[64x1]` |
| penumbra_eval_ids | yes (also full-logits path `:5667`) | `:5797`; tally `[1024x1]` |
| penumbra_fallback_scan | yes (greedy-CS mode only) | `:5821`; tally `[200x1]` |
| penumbra_argmax | yes | `:5843`; tally `[1x1]` |
| penumbra_reconstruct_rows | **no (test-only GPU export)** | not in `model_engine.py` load list (b33e25d `:1046-1056` lists 7 penumbra exports); live reconstruction is CPU C API `runtime/penumbra_lmhead.cc:973` (no HAL dispatch in that file); GPU export exercised by `tests/test_penumbra_lmhead.py:206,323,338` |
| dsa_fp8_indexer_score | **no (zero host references)** | `git grep` at b33e25d over runtime/, engine/: only tests + compile logs; hsaco never loaded |
| dsa_decode_attn_fp8 | **no (zero host references)** | same |
| moe_route_top10 | **no (zero host references)** | same; live routing is `nc16_k1_gpu_route_top10` (tally n=28, 0.834 ms/tok) or CPU `std::partial_sort` / `np.argsort` |
| read_streams_rmsnorm | yes, but K1-substituted when megakernels on | host `:3111-3127` dispatches grid (1,1,1), substitutes `k1_hc_read_norm`; tally shows `k1_hc_read_norm [1x1] n=100.5 0.298 ms/tok`, no direct row |
| write_streams | yes (direct path; K1 combine modes bypass) | host `:3169`, `:7033` |
| rmsnorm_f32 | yes (direct path; fused combine+rmsnorm bypasses) | host `:5573`, `:8422` grid (1,1,1); tally shows `k1_w2_combine_rmsnorm n=28 0.177 ms/tok` instead |
| clamped_relu2 | yes (direct path; activation fusion bypasses) | host `:5185`, `:5487`, `:7518`, `:7630` |
| vec_add_f32 | yes (direct path) | host `:5611`, `:8446` |
| vec_add_write_streams | **yes, live in K1 profile** | tally `[12x1] n=28 0.069 ms/tok avg 2.5 us` |
| gdp_step | fallback only (K1 substitutes `k1_gdp_step_fast`) | host `:3276`, `:7132` grid (24,1,1); tally shows k1 variants 0.437 ms/tok |
| dsa_decode (decode_ops) | fallback only (K1 substitutes `k1_dsa_decode_coop`, grid 8) | host `:3404`, `:7366`, `:7464` grid (16,1,1); tally shows coop_dyn `[8x1] n=8 0.092 ms/tok` |
| dsa_kv_append_bf16 | yes | host `:3487` grid (1,1,1); host tally ord=8 count 73 |
| dsa_kv_append_bf16_dyn | **yes, live in K1 profile** | host `:12064` grid (1,1,1); tally `[1x1] n=8 0.014 ms/tok avg 1.8 us` |
| tap_copy | only under `NC16_TAP_CAPTURE=1` | host `:3144` (`MaybeCaptureTap`); zero dispatches by default |

Live measured cost at b33e25d (primary source: `results/kill_build_ksplit_logs/dispatch_tally_k1.log` at b33e25d, 72L K=1 GPU-only, k1=True, spec_prefetch=True, 8 steady 1-CB subs, 747 dispatches/tok, span 43.567 ms/tok):

- penumbra rows (all n=0.5, i.e. penumbra ran on half the tokens in this profile; the log's ms/tok column equals avg_us/1000 exactly, so whether the 0.5 factor is already applied is **ambiguous in the log** - quoted verbatim, flagged): fallback_scan 4.537 ms/tok avg 4537.1 us **max 36292.5 us**; screen_w 0.918 avg 917.7 max 2024.5; eval_ids 0.416 avg 416.1 max 2626.8; eval_tau 0.052 avg 52.0 max 106.2; collect 0.016 avg 15.9 max 114.0; argmax 0.003 avg 3.3 max 7.5. Penumbra total ~5.94 ms/tok as printed, fallback_scan = 76% of it.
- Concrete normal-token chain (trailing 15 dispatches of the same log): screen_w dur=1925.1 us, eval_tau 103.7, collect 4.4, eval_ids 250.1, fallback_scan 1.4 (no-op that token), argmax 7.5 -> **~2.29 ms on a normal token**, matching the mission's "~2.0 ms normal".
- Live direct decode_ops exports in this K1 profile: vec_add_write_streams 0.069 ms/tok (n=28), dsa_kv_append_bf16_dyn 0.014 ms/tok (n=8). Everything else direct is substituted by K1 megakernels (k1_hc_read_norm 0.298, k1_w2_combine_rmsnorm 0.177, k1_gdp_step_fast(_gated) 0.437, k1_dsa_decode_coop(_dyn) 0.092, k1_gpu_route_top10 0.834 ms/tok - those are nc16_k1_moe_mix kernels, outside this hunt's 22).
- The 3 dsa_decode.loom exports: **0 ms/tok, not dispatched at all**.

## 3. nc16_penumbra_lmhead.loom deep dive (8 exports)

Model geometry at b33e25d (`engine/config.py`): dim=K=3072, vocab V=262144 (logits buffer = 1 MiB FP32, also aliased as the ub buffer), cs_n_shards=256 -> host uses n_sh=200, cs_max_surv=16384. Phase A weight stream size (from `runtime/penumbra_lmhead.h` layouts): q4_nib [n_grp=4096, n_blk=24, 4, 64, 4] int32 packing 8 nibbles each = 100,663,296 int32 = **402.65 MB**; q4_scale [4096, 24, 64] uint16 = 12.58 MB; rad/wrad [V] f32 = 1.05 MB. **Phase A total ~416.3 MB read per screen invocation** (every weight must be touched once to produce ub[V]).

Launch chain (b33e25d `nc16_decode_step.cc:5690-5846`, greedy-CS mode): screen/screen_w [200x1] -> eval_tau [64x1] -> collect [64x1] -> eval_ids [min((max_s+3)/4, 1024) = 1024x1] -> fallback_scan [200x1] -> argmax [1x1]. Each dispatch is followed by `ProfSyncFlush`, which is a **no-op unless profiling is active** (then it is submit_async + wait + batch_begin, a full host-side GPU sync per sub-dispatch). In production all 6 stay in one command buffer.

### 3a. screen vs screen_w vs the rest

- `screen` (537 instr): computes ||x|| per block with a 1.0002 safety factor + 1-ULP bump, zeroes surv_cnt/overflow (wg0/tid0 per token), then `nc16_pen_screen_sweep` (inlined; no `s_swappc` anywhere in the artifact) writes ub[tok,row] into the aliased 1 MiB logits buffer plus per-shard winners. Reads Phase A (~416 MB) + x_norm.
- `screen_w` (449 instr): same shape but the Weighted-Cauchy-Schwarz bound using wrad + inv_d (d = |final_norm_w|, zero extra RAM); header claims 22x-58x tighter bounds on outlier-dominated x_norm. **The b33e25d tally shows screen_w dispatched AND fallback_scan averaging 4.537 ms/tok in the same profile - the "eliminates overflow spikes" claim is not borne out by this log** (or the profiled config used the plain screen for some invocations; only screen_w rows appear). Honest flag, same as hunt 03.
- Bandwidth sanity: 416.3 MB / 1925.1 us (trailing instance) = **216 GB/s**; / 917.7 us (printed avg) = 453 GB/s which exceeds Strix Halo DRAM peak (~256 GB/s), so the printed average either benefits from cross-sub cache reuse (unverified; MALL is 32 MB, far smaller than the 416 MB stream) or the n=0.5 normalization halves the true per-invocation cost in the ms/tok column. The mission's 239 GB/s figure corresponds to 416.3 MB / 1.74 ms, consistent with the trailing instance. Resolved achieved bandwidth: **unverified**.
- eval_tau (547 instr, grid 64x32): each WG picks the best shard winner among s = wg, wg+64, ... (covers all 200 shards in 64 groups), then 12-way chunk-parallel exact dot (only tid < n_chunks <= 12 of 32 lanes active), LDS stash, barrier, **tid0 serially sums up to 12 chunk dots**, writes shard_logits[tok, wg]. Measured 0.052 ms/tok.
- collect (334 instr, grid 64x256): **every one of the 64 WGs redundantly re-derives tau** (workgroup max-reduce over the 64 shard_logits + margin; only wg0/tid0 stores tau), then grid-strides the ub buffer in float4 vectors (stride 16384 = 64*256) and does **one device-scope relaxed atomic add on the single counter address surv_cnt[tok] per kept row** (5 static atomic RMW sites; dynamic count = number of kept rows, up to and past 16384 - the counter keeps incrementing even after overflow is flagged). Measured 0.016 ms/tok, so the atomic serialization is currently minor but scales with survivor count.
- eval_ids (529 instr, grid up to 1024x64 at b33e25d): 4 rows per WG x 16 lanes, lanes 0..11 of each 16 decode the 12 chunks (75% lane activity), 2 barriers per grid-stride iteration, deterministic chunk-order FP32 summation. Measured 0.416 ms/tok avg, max 2626.8 us.
- argmax (139 instr, host grid (1,1,1)): one 64-thread WG per token; overflow path grid-strides the n_sh=200 fb entries, normal path grid-strides up to cnt=16384 survivors (256 iterations per lane), then LDS stash + barrier + **tid0 serial 64-entry reduce**. Single CU, all other 39 idle. Measured 0.003 ms/tok - small, but structurally the worst underfill in the set.
- reconstruct_rows (476 instr, grid (n_rows,1,1) wg 32): 12-way parallel bit-exact BF16 row reconstruction, 0 LDS, 0 spills. Test-only at b33e25d (see wiring census).

### 3b. fallback_scan 36.3 ms root cause (PC-exact)

Source: `nc16_penumbra_lmhead.loom:1239-1373` (b33e25d). Artifact label `0x6200` (penumbra_dis.txt:2418), 559 emitted instructions.

1. **Gate:** the entire scan body sits inside `scf.if %is_ovf` (overflow[tok] != 0). Overflow is set by collect when a survivor slot >= max_surv (16384) is requested - so when fallback fires, **at least 16384 rows had ub >= tau**, and fallback re-dots *all* of them (plus any more above tau), not just the first 16384.
2. **Parallelism starvation:** grid is (n_sh=200, T, 1) x 64 threads = 12,800 threads. Work is a grid-stride loop over n_grp = ceil(V/64) = 4096 groups; each lane handles one row per group iteration (row = g*64 + tid) and, for kept rows, loops **n_chunks (up to 12) serially** calling the inlined `@nc16_pen_dot_chunk` (chunk start pos from row_off/chunk_len, then Q4 nibble + f16 scale + BF16 residual word decode and dot). Compare eval_ids: same per-row dot with 4 rows/WG, 12-of-16 lanes parallel per row, up to 1024 WGs = 65,536 threads. Fallback has ~5x fewer threads and ~12x less intra-row parallelism (~60x less parallel overall) for identical per-row work. eval_ids max = 2626.8 us; fallback max = 36292.5 us. Ratio ~13.8x on max, consistent with the parallelism gap plus worse cache behavior (serial dependent loads).
3. **ISA confirmation (static mix of the 559 instr):** index/decode-bound, not FLOP-bound - 71 `v_mov_b32`, 44 `v_cndmask_b32`, 33 `s_branch`, 31 `v_add_nc_u32`, 23 `v_lshlrev_b32`, 18 `v_and_b32`, 10 `s_and_saveexec_b64` (divergent kept-row branches), 88 `s_delay_alu`, 15 `s_waitcnt` (including `lgkmcnt(0)` full drains on the dependent load chain at the top of the kernel, e.g. PCs 0x623C, 0x6258), and only 1 static `v_fma_f32` because the FP dot work lives inside the dynamic per-word loop (static global loads: 3 `global_load_b32`, 2 `global_load_b128`, 1 `global_load_u8` (chunk_len), 1 `global_load_d16_b16` (f16 scale)).
4. **Extra DRAM:** on overflow tokens it re-reads the full 1 MiB ub buffer (ws.logits) on top of the Phase B residual stream for every kept row (~2.5-3 B per weight x 3072 weights x kept rows).
5. **Tail:** per-WG LDS reduce with tid0 serially looping 64 entries (minor).

### 3c. Can eval_tau + collect + argmax fuse into 1 persistent kernel?

Verdict: **possible but not the big prize, and not a plain fusion.** The dependencies are real: collect needs max over all 64 shard_logits before scanning ub (it currently re-derives tau redundantly inside every WG), and argmax needs all surv_logits (and fb entries on overflow) complete. A single persistent kernel needs either 2 grid-wide syncs (cooperative launch) between the phases, or deterministic atomic reductions (packed order-preserving float atomicMax with lowest-ID tie-break for argmax; per-WG partials + fixed-order cross-WG reduce for tau). Byte savings are small (shard_logits 256 B, tau 4 B, surv_ids/surv_logits up to 64 KiB each, fb 800 B each - ~130 KiB total per token, ~0.001 ms at 250 GB/s). The real saving is 3 kernel launches plus, in profile mode only, 3 full host-side syncs; in production the 6 dispatches already share one command buffer, so the production win is launch latency only (estimated 10-30 us total, **unverified**). The big prize in this file is fallback_scan parallelism (3b), not fusion.

### 3d. n_tokens > 1 (verify-K) safety audit, all 8 exports

- **Kernel side: structurally token-safe.** Every token-varying buffer view is declared `[%n_tokens]x...` and indexed by `%tok` = `kernel.workgroup.id<y>` (screen, screen_w, eval_tau, collect, eval_ids, fallback_scan) or `id<x>` (argmax, whose grid x is n_tokens). screen/screen_w zero surv_cnt/overflow only in wg0/tid0 **of each token row**, so with grid (n_sh, K, 1) each token's counters are zeroed by its own row-0 WG; no cross-token race (the barrier is workgroup-scope but no other WG writes those counters within the kernel). collect's atomics target `cnt_v[tok]` per token. eval_tau/collect hardcode grid x=64 in the DSL; with n_sh=200 > 64, eval_tau's s = wg, wg+64, ... loop correctly folds all 200 shards into 64 group winners and collect's max64 over those 64 is the global max - consistent. reconstruct_rows has no token dimension (per-row, token-independent).
- **Host side: not verify-K ready at b33e25d.** Every workspace buffer is sized for exactly 1 token (cs_surv_cnt/cs_overflow/cs_tau = 4 B; cs_surv_ids/cs_surv_logits = max_s*4 = 64 KiB; pen_fb_ids/pen_fb_logits = n_sh*4 = 800 B; ub aliases the single-token 1 MiB ws.logits; x_norm single-token) and every Dispatch passes gy=1 (gx=1 for argmax). Verify-K must multiply all of these by K and pass gy=K (gx=K for argmax). The existing suffix verify-K path (`VkDispatch*` at b33e25d `:6995+`) instead **re-dispatches the same 1-token grids in a loop over t < k_cur** - correct but K separate launches per op, no grid widening.
- One layout observation (unverified as a bug): screen declares its x view as `[n_tokens][n_blk][4][32]f32` while screen_w declares `[n_tokens][n_blk][32][4]f32` (and pairs it with inv_d `[n_blk][32][4]`). The prologue norm sums are permutation-invariant for screen but not for screen_w; the dot-product views live in the inlined helpers and were not fully audited. Flagged for the verify-K owner, not confirmed.

## 4. nc16_dsa_decode.loom deep dive (3 exports) - the dead-code autopsy

**All three exports have zero host references at b33e25d** (section 2). They are compiled, gate-passing, and exercised by tests (`tests/test_dsa_live_wire.py`, `tests/test_hyper_decode_kernels.py`, `tests/bench_decode_72l.py`, `tests/bench_verify_k_72l.py` mention them), but no runtime or engine code loads or launches them. The live DSA path at b33e25d is: legacy F32 `nc16_dsa_decode` (decode_ops) or `k1_dsa_decode_coop(_dyn)` (grid 8) for attention, `nc16_dsa_kv_append_bf16(_dyn)` for KV append, and CPU/pager top-k selection (`SsdKvPager.select_topk` in the Python path; a sliding window `n_ctx = min(S, 2048)` in the C++ path, `nc16_decode_step.cc:2218-2269` at b33e25d). Live MoE routing is `nc16_k1_gpu_route_top10` or CPU sort. **Measured live cost of these 3 exports: 0 ms/tok.**

What they are, for when someone wires them (all facts from source + fresh compile):

- `nc16_dsa_fp8_indexer_score` (711 instr, 54 VGPR, 1024 B LDS, 39 wait-like instr = 5.5%): full-S indexer. Grid (ceil(S/64), T, 1) wg 256; S assume range 1..1,048,576. Computes 4 Q.K dot products per position (w_scale = 1/sqrt(128)), ReLU, weighted contributions, writes scores[T,S] f32 = **4*T*S bytes written (2 MiB/token at S=512K)**. Logical read traffic R = 2064 + 132*S bytes/token (unique-byte estimate; issued traffic is higher because every x-WG re-reads Q: 32,768*ceil(S/64) B). **Layout fact:** all four query heads dot the *same* unpacked 128-byte key (source `:244-251`); if four independent 128-dim FP8 key heads were intended, the declared 128 B/token layout is 4x too small (would need 512 B/token). Flagged, unverified which was intended. At S=4096: ~0.54 MB read + 16 KB write; at S=524288: ~69.2 MB read + 2.1 MB write per token (unique-byte estimates, ideal caching).
- `nc16_dsa_decode_attn_fp8` (713 instr, 72 VGPR, 5312 B LDS, 53 wait-like = 7.4%, 1 atomic): fixed **32 splits x up to 64 supplied top-k indices = 2048 keys maximum**, grid (32, T, 1) wg 256; N assume 1..2048, C (kv capacity) 1..1,048,576. Online softmax per split over tiled FP8 K/V; split 31 wins an atomic ticket on `done_cnt[tok]` (32 atomic RMWs on one 4-byte word + GL1/GL0 invalidate at dsa_dis.txt:1170-1173) and does the final reduce, writing out and resetting done_cnt. Scratch po[T,32,16,256] f32 = **512 KiB/token written and re-read**. Attention traffic is **S-independent** (fixed <= 2048 keys): ~1.62 MB read / 0.54 MB write per token (unique-byte estimate). Requires exactly 32 x-WGs (ticket 31 must be last) and zero-initialized done_cnt[T].
- `nc16_moe_route_top10` (634 instr, 57 VGPR, 2048 B LDS despite the "Register-Only" comment, 29 wait-like): grid (T,1,1) wg 32; fixed **512 experts** (logits stride assume 512..16384; config n_experts=512, topk=10, route_scale=3.16 all match), 10 iterative max selections with lower-ID tie-break via LDS-resident probabilities and DPP/permlane reductions; weights normalize the **un-biased** sigmoid probabilities scaled by 3.16. ~4.2 KB/token logical traffic. Per token: 512 sigmoid evaluations + 4800 lane-local compare/select steps + 20 wave reductions.
- **4K -> 512K scaling answer:** the new DSL design is full-S indexer -> **[top-k selection MISSING - no kernel in the set performs it]** -> fixed-32-split attention over <= 2048 indices. Indexer cost scales linearly in S (section above); attention cost is flat in S. The live path does not do GPU content top-k at all: C++ attends only the last min(S,2048) positions (sliding window), Python asks the SSD KV pager for topk=2048 (pager internals not audited). Host context is capped at 2048 (`config.py` dsa_topk=2048; C++ `n_ctx` cap; the decode_ops `nc16_dsa_decode` DSL assume allows up to 4096). **Nothing in the live path scales to 512K context on GPU at b33e25d.**
- n_tokens>1: indexer needs grid y = allocation T; attention needs grid exactly (32, T, 1) with done_cnt[T] zeroed; MoE needs grid x = T. All per-token buffers are token-indexed; K/V/scale/bias buffers are intentionally shared across tokens.

## 5. nc16_decode_ops.loom deep dive (11 exports)

Model geometry (config.py at b33e25d): D=dim=3072, 3 residual streams, 72 sublayers in 44 blocks = 12 standalone GDP + 4 dense MLP + 20 (GDP+MoE) + 8 (DSA+MoE); 32 GDP layers (24 heads, K=128, V=64, HH=3, conv_k=4), 8 DSA layers (16 Q heads, 1 KV head, head_dim 256, topk 2048), 28 MoE layers (512 experts, top-10, expert_latent_dim=768), 4 dense MLP (ffn 12288), shared_hidden 4096.

### 5a. Launches per token across the 72 sublayers (unfused direct-export path)

Derived from the host block structure (b33e25d `nc16_decode_step.cc` Record* functions + `engine/model_engine.py` per-block reference); K1 megakernels substitute several of these when active (section 2), so these are the direct-export counts:

| export | launches/tok (unfused) | live in b33e25d K1 tally? |
|---|---|---|
| read_streams_rmsnorm | 100 (+1 final readout when logits on) | substituted by k1_hc_read_norm (n=100.5) |
| write_streams | 72 (44 when vec_add_write_streams fusion is active) | partially bypassed by K1 combine modes |
| rmsnorm_f32 | 28 (0 when combine+rmsnorm fusion covers all 28) | substituted by k1_w2_combine_rmsnorm (n=28) |
| clamped_relu2 | 32 (0 when activation fusion covers all) | fused/bypassed in K1 path |
| vec_add_f32 | 28 (0 with vec_add_write_streams) | 0 direct rows in tally |
| vec_add_write_streams | 28 when active | **live: n=28, 0.069 ms/tok** |
| gdp_step | 32 | substituted by k1_gdp_step_fast(_gated) (0.437 ms/tok) |
| dsa_decode | 8 | substituted by k1_dsa_decode_coop(_dyn) (0.092 ms/tok) |
| dsa_kv_append_bf16 | 8 (short-context C++ path) | host tally ord=8 count 73 |
| dsa_kv_append_bf16_dyn | path-dependent (0-8) | **live: n=8, 0.014 ms/tok** |
| tap_copy | 0 (flag-gated) | 0 |

The suffix verify-K path does not widen these grids; it re-dispatches the same grid per token in a loop (b33e25d `:4789-4799`, `:4853-4897`, `:5087-5113`, `:6159-6193`).

### 5b. Exact DRAM round-trip bytes per call (logical global-buffer accesses, K=1, f32=4 B, bf16=2 B; physical cache-filtered DRAM is not recoverable from static ISA)

| export | read B | written B | R+W per call |
|---|---|---|---|
| read_streams_rmsnorm (D=3072) | 55,308 | 24,576 | **79,884** |
| write_streams (D=3072) | 49,176 | 36,864 | **86,040** |
| rmsnorm_f32 (actual D=768) | 7,680 | 3,072 | **10,752** (43,008 at D=3072) |
| clamped_relu2 (dense N=12288) | 49,152 | 49,152 | **98,304** (32,768 at shared N=4096) |
| vec_add_f32 (N=3072) | 24,576 | 12,288 | **36,864** |
| vec_add_write_streams (D=3072) | 61,464 | 36,864 | **98,328** |
| gdp_step (17 buffers) | 1,201,728 | 995,328 | **2,197,056** (S state 786,432 B read+write dominates) |
| dsa_decode (decode_ops) | 16,384 + 2,048*C unique (issued: 16,384 + 32,768*C, all 16 head-WGs re-read K/V) | 16,384 | **32,768 + 2,048*C** unique (at C=2048: 4.23 MB unique, 67.1 MB issued) |
| dsa_kv_append_bf16 | 2,048 | 2,048 | **4,096** |
| dsa_kv_append_bf16_dyn (active) | 2,056 | 2,048 | **4,104** (4 B if ctrl[0] aborts) |
| tap_copy (n=3072) | 12,288 | 12,288 | **24,576** |

Per-token totals, unfused direct path: read_streams_rmsnorm 100 x 79,884 = **7.99 MB**; write_streams 72 x 86,040 = **6.19 MB**; vec_add_f32 28 x 36,864 = **1.03 MB**; rmsnorm_f32 28 x 10,752 = **0.30 MB**; clamped_relu2 ~32 calls, mix of 98,304/32,768 (exact mix unverified) = **~2-3 MB**; gdp_step 32 x 2.10 MiB = **67.1 MiB if the direct kernel ran all 32** (live: K1 substitute); dsa_decode 8 x 4.23 MB = **33.8 MB unique at C=2048** (537 MB issued); kv_append 8 x 4 KB = 32 KB. The fused vec_add_write_streams pair saves 24,576 B + 1 dispatch per replaced pair (28 pairs = 0.69 MB + 28 launches/tok).

**ms recoverable by fusing adjacent ops:** the intermediate byte traffic above totals ~17-18 MB/tok for the small ops = ~0.07 ms/tok at 250 GB/s - **small in bytes; the recoverable cost is launch/latency, not bandwidth**. Fusing the remaining adjacent pairs (combine+rmsnorm already exists as k1_w2_combine_rmsnorm; activation into linear; read+norm already fused as read_streams_rmsnorm) removes ~60-88 of the ~228 small-op launches/tok. At an estimated 2-5 us per latency-bound small-grid launch that is **~0.1-0.4 ms/tok estimated, unverified** (no live A/B was run; CPU-only rule).

**ms recoverable by widening grids to 40 CUs:** honestly, mostly not applicable as stated. A single D=3072 norm has a natural grid of 12 WGs (256 items/WG), not 40 - 40 WGs would oversubscribe. read_streams_rmsnorm and rmsnorm_f32 are single-WG because of the workgroup-reduce-then-dependent-second-pass structure; widening requires per-WG partials + a deterministic cross-WG reduction + grid sync (cooperative launch) or a second kernel - atomic add alone would break FP32 bit-exactness. The practical 40-CU strategy is **batching independent norms into one launch** (4 x D=3072 norms = 48 natural WGs; 14 x D=768 norms = 42). gdp_step's 24 WGs = 24 independent GDP heads (max 60% CU coverage; splitting a head needs cross-WG Householder reductions + deterministic sync). dsa_decode's 16 WGs = 16 Q heads (max 40% coverage; splitting context needs fixed-order online-softmax (m,l,accumulator) merges; its 2 static barriers sit inside the n_ctx loop = **2*n_ctx dynamic barriers per WG, 4096 at C=2048**). kv_append single-WG is elementwise with only 512 elements - widening one append is pointless; batch appends.

### 5c. Stream semantics (exact, from source)

- read_streams_rmsnorm (L:84-150): r[i] = sigmoid(read_logit[i]); m[d] = BF(s0[d]*r[0] + s1[d]*r[1] + s2[d]*r[2]); inv = 1/sqrt(mean(m^2)+eps); out[d] = BF(m[d]*inv*float(norm_w_bf16[d])). Streams are read, not modified; out is written, re-read, re-written (W->R->W).
- write_streams (L:155-236): u = BF(upd[d]); w[i] = 2*sigmoid(write_logit[i]); ret[i] = 1 - 0.1*sigmoid(-ret_logit[i]); streams[i,d] = BF(u*w[i] + streams[i,d]*ret[i]).
- vec_add_write_streams (L:378-470): u = BF(BF(a[d]) + BF(b[d])), then exactly the write_streams update. This is the already-shipped fusion of vec_add_f32 + write_streams.
- gdp_step (L:476-1087): width-4 conv1d + SiLU, q/k normalization, decay, 3 Householder updates, gated group-RMSNorm over the 24 heads; 17 buffers (exact per-buffer accounting in section 5b); LDS 3856 B explicit + 32 B reduction scratch = 3888 B reported (rounds to 4096 B residency).
- dsa_decode (L:1093-1190): 16-head GQA 16:1 online-softmax attention, scale 1/sqrt(256) = 1/16, BF16-rounded f32 output; K/V views [C,256] f32 read by all 16 head-WGs.
- kv_append (L:1199-1273): BF16-round k[256], v[256] and write one hot-ring slot (still stored as f32); the _dyn variant reads ctrl[8]xi32 (ctrl[0] abort, ctrl[4] slot). Hot K/V bindings are max_slots*256 f32 each (Python default max_slots=2048 = 2 MiB per K/V binding; C++ member default 4096 = 4 MiB) but only one 256-f32 slot (1 KiB per K/V) is written per call.

## 6. Ranked neon strike list (top 10, by estimated ms/tok saved; measured numbers quoted from the b33e25d tally, estimates marked)

1. **fallback_scan parallelism restructure** - measured 4.537 ms/tok avg, **36.29 ms max** (b33e25d tally), 76% of the penumbra total. Rewrite with the eval_ids layout (4 rows/WG, 12-of-16 lanes chunk-parallel) and a grid sized to the kept-row count (two-pass count-then-evaluate, or a persistent kernel with atomic slot allocation into a larger ring), or cap the re-scan to top-M per shard with exact lowest-ID tie-break. Est. up to ~4.5 ms/tok on overflow tokens. Confidence: high on mechanism (source + ISA + host + tally all agree), medium on achieved ms.
2. **Make overflow structurally rare** - verify screen_w/wrad is actually active in the profiled config (the b33e25d tally shows screen_w dispatched AND fallback averaging 4.5 ms/tok in the same profile; the "eliminates overflow spikes" header claim is not borne out), tighten the ub bound, or raise cs_max_surv above the observed kept-row count. Same order of saving as #1 on spike tokens; workload-dependent. Confidence: high that the cost exists, medium on the fix.
3. **Wire or delete the 3 dead dsa_decode.loom exports** - 0 ms live today, but the full-S indexer + fixed-32-split attention design cannot replace the CPU/pager top-k path until the **missing top-k selection kernel** exists (no kernel in the set performs it), the indexer 4-heads-one-key layout question is resolved, and 32-split scratch (po 512 KiB/token) is allocated (existing K1 scratch is 4x too small). Roadmap/correctness item, no ms claim.
4. **collect per-survivor device-scope atomic on one counter address** - up to 16384+ serialized relaxed atomics per token on surv_cnt[tok] (5 static RMW sites, dynamic count = kept rows; counter keeps incrementing past overflow). Measured collect 0.016 ms/tok so currently minor, but it scales with survivor count; per-WG counting + deterministic prefix sum removes the serialization. Est. < 0.05 ms/tok. Confidence: high on mechanism, low on ms.
5. **gdp_step direct-path grid starvation + LDS wait serialization** - 24 WGs (60% CU max), 64 full drains + 26 partial waits, 156 s_delay_alu, 13 dynamic barriers/WG; suggest flags lds_ssa_use_serialization. Only matters if the direct kernel is used (K1 substitute is live and measured 0.437 ms/tok vs 0.253 ms state floor per hunt 03). Est. up to ~0.18 ms/tok if CU-starved (hunt 03 estimate for the fast variant; direct kernel unmeasured live). Confidence: medium.
6. **dsa_decode (decode_ops) 16-WG grid + 2*n_ctx dynamic barriers** - 40% CU max, 4096 barriers/WG at C=2048; K1 coop variant (grid 8, 0.092 ms/tok) is live instead. Restructure = context split with fixed-order online-softmax merge. Est. unquantified. Confidence: high on structure, none on ms.
7. **Batch the single-WG norms** - read_streams_rmsnorm (100 launches/tok) and rmsnorm_f32 (28/tok) each run one 256-thread WG on one CU; batch independent norms into multi-WG launches with deterministic two-stage reduction (4 x D=3072 = 48 WGs fills 40 CUs). Bytes are small (~8.3 MB/tok combined) so the win is launch + latency. Est. 0.05-0.15 ms/tok, unverified. Confidence: medium.
8. **Complete the vec_add/write_streams and combine/rmsnorm/activation fusions** - vec_add_write_streams already saves 0.69 MB + 28 launches/tok (live, 0.069 ms/tok); extending combine+rmsnorm to all 28 MoE blocks and activation fusion to all 32 dense/shared sites zeroes another ~60 launches/tok. Est. 0.02-0.06 ms/tok. Confidence: medium.
9. **argmax single-WG underfill** - grid (1,1,1) scans up to 16384 survivors + 200 fb entries on one CU with a serial tid0 64-entry LDS reduce; measured 0.003 ms/tok. Fix (multi-WG tree reduce or packed order-preserving atomicMax with lowest-ID tie-break) is cheap but the saving is < 0.01 ms/tok. Listed for completeness. Confidence: high on structure, negligible value.
10. **penumbra ub 1 MiB round trips** - screen writes ub (1 MiB), collect reads it, fallback re-reads it on overflow; ~2-3 MiB/invocation ~ 0.01 ms/tok at 250 GB/s. Keep ub L2-resident or fuse collect into the screen exit. Low value, listed for completeness. Confidence: high on bytes, low value.

## 7. Verification log (what was run, with results)

- Extracted `nc16_penumbra_lmhead.loom` (1644 lines), `nc16_dsa_decode.loom` (863), `nc16_decode_ops.loom` (1305) via `git show b33e25d:...` into /tmp/dissect_v6/12/. All clean.
- Compiled all three sequentially, CPU-only env, nice 19, OMP_NUM_THREADS=1, ulimit -v 614400, one at a time: `loom-compile <file> --target=amdgpu:gfx1151 --compile-report=details --compile-report-output=<name>.json --output=<name>_artifact`. All rc=0. Artifacts: ELF64 AMD GPU shared objects (34464 / 17592 / 30584 B).
- `llvm-objdump -d` (/usr/lib/llvm/23/bin) on all three artifacts: 3597 / 2071 / 2636 lines. No `s_swappc` (all helper calls inlined). Spot PC-level checks: fallback_scan label 0x6200 with lgkmcnt(0) full drains at PCs 0x623C/0x6258; s_barrier sites in penumbra artifact at PCs 0x3378, 0x33A0, 0x34BC, 0x39E4, 0x3CE0, 0x3D08, 0x3E24, 0x4350, 0x5104, 0x5124; dsa attention `buffer_atomic_add_u32` + GL1/GL0 invalidate at dsa_dis.txt:1170-1173; gdp_step 88 emitted wait-class opcodes + 156 s_delay_alu.
- `loom-compile-report suggest` on all three reports: penumbra 1 investigation / 125 matches (reduce_expansion, dotf up to 48 low ops in screen); dsa 1 / 87 (fmaf up to 33 low ops in attn_fp8); decops 3 / 155 (compare_componentwise_bank_state rejected projection in gdp_step; lds_ssa_use_serialization in gdp_step with entries.rows[6].wait_plan.full_drain_count=64; reduce_expansion 146 matches, workgroup_reduce up to 31 low ops via redundant_subgroup in read_streams_rmsnorm).
- Census table (section 1) extracted programmatically from `entries.rows` of the three report JSONs.
- Host wiring verified by `git grep` at b33e25d over runtime/, engine/, tests/, packer/ (section 2 table); b33e25d host file extracted to /tmp/dissect_v6/12/nc16_decode_step_b33e25d.cc (13377 lines) because the working tree has drifted ~4800 lines from b33e25d.
- Measured numbers quoted from the primary source `results/kill_build_ksplit_logs/dispatch_tally_k1.log` at b33e25d (extracted to /tmp/dissect_v6/12/dispatch_tally_k1_b33e25d.log), not from search snippets. The n=0.5 penumbra normalization ambiguity is flagged in section 2 and was not resolvable from the log alone.
- Model geometry verified from `engine/config.py` at b33e25d (dim=3072, vocab=262144, 72 sublayers / 44 blocks, 24 GDP heads, 16 DSA heads, head_dim 256, topk 2048, 512 experts, top-10, route_scale 3.16, expert_latent_dim 768, dense_ffn 12288).
- Two read-only research subagents were used for the large file scans (dsa_decode.loom + host launch sites; decode_ops.loom + per-sublayer launch counts); their findings were spot-verified against the b33e25d host file and config before inclusion (grid values, dispatch sites, block structure all confirmed; their host line references were against the working tree and were re-anchored to b33e25d where quoted).
- Stray process check: see final report message (0 stray procs verified after all compiles; all compiles ran synchronously in the foreground).

## 8. Not exercised / unverified (honest list)

- No GPU execution of any kernel (strict CPU-only rule); no live ms measurement at b33e25d beyond the quoted tally log; no hardware performance counters.
- Physical cache-filtered DRAM traffic: all byte counts are logical global-buffer accesses from source views; L2/MALL filtering is not modeled. The screen_w achieved-GB/s ambiguity (216 vs 453 GB/s readings) is unresolved.
- The n=0.5 penumbra normalization in the tally log (whether ms/tok already includes the half-token factor) is ambiguous in the log; numbers quoted verbatim.
- `SsdKvPager.select_topk` internals (Python 512K-context path) not audited.
- K1 substitute kernels (k1_hc_read_norm, k1_gdp_step_fast(_gated), k1_dsa_decode_coop(_dyn), k1_gpu_route_top10, k1_w2_combine_rmsnorm) were not dissected in this hunt; they are nc16_k1_moe_mix exports.
- The verify-K multi-token host path was audited statically only (buffer sizing + grid args); no end-to-end multi-token run.
- The exact clamped_relu2 dense/shared call mix per token (affects the ~2-3 MB estimate) not counted precisely.
- The screen vs screen_w x-layout difference (section 3d) flagged but not confirmed as a bug; helper-function dot views not fully audited.
- dsa_kv_append_bf16_dyn live dispatch context (b33e25d `:12064`) identified but its surrounding path semantics not fully read.
- ms estimates in the strike list are estimates; only the tally-quoted numbers are measured.
