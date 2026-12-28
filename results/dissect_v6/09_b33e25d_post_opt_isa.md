# dissect v6 / hunt 09: `b33e25d` post-opt isa diff vs `071000c`

mission: pure forensics. compile + disassemble all 4 modified .loom files at `b33e25d`
(`nc16_sfc_bf16.loom`, `nc16_sfc_mxfp4.loom`, `nc16_dense_w2_zskip.loom`,
`nc16_k1_moe_mix.loom`) vs parent `071000c`, cross-reference `results/dissect_v6/01..03.md`,
produce the exact surviving bug/stall list still live on `b33e25d`.

method: `git show <commit>:kernels/gpu/<f>` extracted to `/tmp/dissect_v6/09/`;
sequential cpu-only compiles with
`/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile --target=amdgpu:gfx1151 --compile-report=details`
+ `llvm-objdump -d --mcpu=gfx1151` (llvm 23) + `llvm-readelf --notes`;
kernel card script from `git show 46adfee:scripts/loom_kernel_card.py`.
all 8 compiles rc=0, one file at a time, `nice -n 19`,
`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1`,
peak sampled rss 47,132 kb (cap 614,400 kb). no `/dev/kfd`, no `/dev/accel/*` touched.

toolchain drift caveat (carried from doc 03): the current loom-0.3 venv compiles the
`071000c` dwz48 source at 124 vgpr where the repo-pinned report says 120. every number
below is from the same fresh venv for both commits, so all deltas are apples-to-apples;
absolute values may differ from docs 01..03 by that drift.

census methodology validated: fresh `071000c` counts reproduce doc 01 exactly
(multi: 183 `v_cndmask_b32_e64`, 16 `vmcnt(0)`, 50 `v_readfirstlane`) and doc 02 exactly
(w1_batch: 28 readfirstlane + 14 `s_addc_u32`; w2_zskip_batch: 182 `s_delay_alu` +
38 readfirstlane; e8m0: 5x `s_waitcnt_vscnt null, 0x0`).

## 1. master isa diff table (fresh compile, gfx1151, both commits same venv)

tiers are the compiler's own `independent_tier` = waves per simd out of 16 max
(tier/16 = occupancy fraction). `lim` = resource is the limiting one.
waits shown as total (vmcnt(0) / lgkmcnt(0) / vscnt full drains).

| kernel | commit | insns | vgpr (round, tier) | sgpr | lds b (tier) | cndmask (all e64) | readfirstlane | waits (vm0/lgkm0/vscnt) | barrier | delay_alu | gload | gstore |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nc16_v6_shk2_multi | 071000c | 1330 | 47 (48, t16) | 36 | 8192 (t16) | 183 | 50 | 43 (16/10/1) | 1 | 144 | 43 | 1 |
| nc16_v6_shk2_multi | b33e25d | 1330 | 47 (48, t16) | 36 | 8192 (t16) | 183 | 50 | 43 (16/10/1) | 1 | 144 | 43 | 1 |
| nc16_v6_shk2_ksplit | 071000c | 2481 | 54 (72, t16) | 38 | 8192 (t16) | 367 | 73 | 68 (31/17/1) | 1 | 252 | 60 | 1 |
| nc16_v6_shk2_ksplit | b33e25d | 2481 | 54 (72, t16) | 38 | 8192 (t16) | 367 | 73 | 68 (31/17/1) | 1 | 252 | 60 | 1 |
| nc16_k1_huf_pair_w1_batch | 071000c | 651 | 24 (24, t16) | 48 | 16384 (t16) | 19 | 28 | 28 (14/7/1) | 1 | 97 | 19 | 1 |
| nc16_k1_huf_pair_w1_batch | b33e25d | 539 | 30 (48, t16) | 40 | 16384 (t16) | 19 | 14 | 21 (7/7/1) | 1 | 53 | 12 | 1 |
| nc16_k1_huf_pair_w2_zskip_batch | 071000c | 1420 | 56 (72, t16) | 46 | 20480 (t12 lim) | 78 | 38 | 74 (18/39/2) | 13 | 182 | 29 | 4 |
| nc16_k1_huf_pair_w2_zskip_batch | b33e25d | 1383 | 70 (72, t16) | 52 | 18432 (t14 lim) | 97 | 24 | 61 (15/33/2) | 6 | 177 | 16 | 4 |
| nc16_dwz48_w2_zskip | 071000c | 4109 | 124 (144, t10 lim) | 68 | 4096 (t16) | 848 | 7 | 99 (41/27/1) | 1 | 396 | 60 | 48 |
| nc16_dwz48_w2_zskip | b33e25d | 4733 | 89 (96, t16) | 42 | 12288 (t16) | 848 | 7 | 199 (43/33/1) | 7 | 420 | 59 | 48 |
| nc16_k1_e8m0_v5_batch | 071000c | 708 | 32 (48, t16) | 30 | 6144 (t11 lim) | 25 | 18 | 45 (7/22/5) | 3 | 106 | 15 | 9 |
| nc16_k1_e8m0_v5_batch | b33e25d | 1028 | 36 (48, t16) | 38 | 10240 (t6 lim) | 44 | 24 | 65 (10/32/7) | 2 | 144 | 21 | 13 |
| nc16_k1_gpu_route_top10 | 071000c | 650 | 40 (48, t16) | 49 | 6272 (t16) | 31 | 0 | 55 (11/17/7) | 3 | 95 | 25 | 30 |
| nc16_k1_gpu_route_top10 | b33e25d | 1387 | 40 (48, t16) | 47 | 6288 (t16) | 175 | 0 | 53 (12/22/6) | 3 | 261 | 23 | 28 |
| nc16_k1_w2_combine_rmsnorm | 071000c | 230 | 24 (24, t16) | 16 | 24 (t16) | 5 | 0 | 17 (3/9/1) | 2 | 47 | 6 | 1 |
| nc16_k1_w2_combine_rmsnorm | b33e25d | 230 | 24 (24, t16) | 16 | 24 (t16) | 5 | 0 | 17 (3/9/1) | 2 | 47 | 6 | 1 |

also scanned (same files, not mission targets):
`nc16_k1_gdp_step_fast` and `nc16_k1_gdp_step_fast_gated` are byte-identical source at
both commits and still sit at vgpr=124 (rounded 144, tier 10, limiting,
reduction_to_next_better=4), sgpr=77, lds=6960 (t16).
`nc16_v6_transpose_w2_scales`: lds 16896 b (rounded 17408, tier 14, limiting) at BOTH
commits despite +146 source lines. `nc16_k1_mxfp4_v5_w2_zskip_batch`: lds 13312 (tier 9,
limiting) unchanged. `nc16_k1_ksplit_combine`: comment-only source diff.
combine_rmsnorm also has `amdgpu.workgroup_slots` tier 15 limiting (93.75%) at both commits.

multi/ksplit/combine instruction streams are identical between commits except:
- multi: 12 cache-hint bit sites (6 loads dropped `dlc`, 6 loads gained `slc`)
- ksplit: 20 cache-hint bit sites (9 dropped `dlc`, 11 gained `slc`)
- combine: identical modulo pc shift (e8m0 growth moved its base)

## 2. what `b33e25d` changed, per kernel (source-level, verified by diff)

### nc16_sfc_bf16.loom (22 diff lines, all cache hints)
- lines 2914-2916 (`sfc_shk2_ld_sm6_1_raw` region): `global_load_b32_saddr` dropped
  `dlc = 1` (kept `slc = 1`) on the 3-plane sm6 loads.
- lines 4204-4205 and 4219-4221: gained `slc = 1` on 2+3 stream loads.
- lines 4235-4237 (`ld_sm6_hoisted_raw` region): dropped `dlc = 1` on the 3-plane loads.
- isa effect in multi (pcs): dlc cleared at 0x1A844/0x1A84C/0x1A854 and
  0x1B4A4/0x1B4AC/0x1B4B4 (encoding DC52A000 -> DC528000); slc set at 0x1A888/0x1A890,
  0x1A91C/0x1A924, 0x1B468/0x1B470 (DC520000 -> DC528000).
- isa effect in ksplit (pcs): dlc cleared at 0x1C678/0x1C680/0x1C688,
  0x1D450/0x1D458/0x1D460, 0x1EC28/0x1EC30/0x1EC38; slc set at 0x1C6D0/0x1C6D8/0x1C6E0,
  0x1C824/0x1C82C, 0x1D414/0x1D41C, 0x1E0A0/0x1E0A8, 0x1EBEC/0x1EBF4.
- `nc16_v6_shk2_multi` and `nc16_v6_shk2_ksplit` kernel bodies are byte-identical source;
  no instruction count, register, or wait changed. performance semantics of the hint
  flip (l2 bypass vs allocate) are UNVERIFIED (cpu-only, no hardware a/b).

### nc16_sfc_mxfp4.loom (huf_v3)
- new file-scope helpers before w1_batch: `m32_ld_b128_base_raw` (line 4823),
  `m32_ld_c2_b32_base_raw` (4837), `m32_reduce_add_w32_dpp_quad_raw` (4851, dpp quad
  reduction, ~76 lines).
- `m32_expand_lut_b64_w256_base`: 8-iteration u16 load loop replaced by one b128 load
  (`m32_ld_b128_base_raw`) + unrolled extracts.
- the clamp+load helper now calls `m32_ld_c2_b32_base_raw` (1x b32 load) instead of
  `m32_ld_c2_u16_base_raw` (2x u16 loads + shl + or). this halves the per-load
  readfirstlane/addc tax in every kernel that inlines it.
- w1_batch kernel body byte-identical, but its inlined helpers changed:
  insns 651->539, readfirstlane 28->14, addc 14->7, gload 19->12, vmcnt(0) 14->7,
  delay_alu 97->53. vgpr 24->30 (rounded 24->48, tier 16 both), sgpr 48->40.
- w2_zskip_batch body rewritten (227 diff lines): lds alloc 20480 -> 18432
  (`lds_scan`/`lds_wcnt` removed, new `lds_wscan` 8x2xi32, `lds_sum` 4x8x32xf32 ->
  2x8x32xf32); `m32_scan64_4g` replaced by `m32_excl_scan32` + per-wave totals in LDS +
  an 8-way wave-base select chain (`w_is1..w_is7`); all 4 lp scale pairs hoisted to 2x
  b128 loads per group, replaced per-lp loads by `lp_is1/2/3` select chains; 8x
  `kernel.subgroup.reduce<addf>` replaced by 2x `m32_reduce_add_w32_dpp_quad`;
  col-b fused select chain removed. net: lds tier 12->14, barriers 13->6, gload 29->16,
  waits 74->61, readfirstlane 38->24, but cndmask 78->97 (+19, the new select chains)
  and vgpr 56->70 (rounded 72 both, tier 16 both).
- transpose kernel grew +146 lines but lds/vgpr/sgpr identical (16896 b, tier 14 lim).

### nc16_dense_w2_zskip.loom (dwz48 4-split)
- launch config rewritten: was `workgroups((k_split+1)/2,1,1) workgroup_size(128)`
  (2 k-partials per wg, one per w64 wave); now `workgroups((k_split+3)/4,1,1)
  workgroup_size(256)` (spw=4, 4 k-partials per wg, `ks_raw = wg_x*4 + wave`).
- lds alloc 4096 -> 12288 b (4 kib tANS LUT + 8 kib reduction staging).
- zero-skip test: per-lane `scalar.cmpf one` + divergent `scf.if` replaced by
  `kernel.subgroup.vote.any` (isa: second `s_and_saveexec_b64` gone, replaced by
  `s_and_b64` mask fold + `s_cmp_lg_i32` + uniform `s_cbranch_scc0` at 0x1D70).
  BUT the x[k] load is still a vector `global_load_b32` (0x1D48) followed by a full
  `s_waitcnt vmcnt(0)` (0x1D54) per column test; vmcnt(0) count went 41->43.
- body rewritten 109 -> 528 lines: 4-wave in-wg LDS reduction of the 12x vec4f32
  accumulators. isa cost: ds_load_b32 48->192, ds_store_b32 0->48, ds_store_b128 2->1,
  barriers 1->7, `s_and_saveexec_b64` 3->8, waits 99->199 (a new ~106-entry partial
  `lgkmcnt(N)` ladder: lgkmcnt(2..23) waits that did not exist before), insns +624.
- win: vgpr 124 -> 89 (rounded 144 -> 96), tier 10 -> 16. the doc 03 vgpr cliff is
  FIXED for dwz48 (limiting resource gone; was 62% occupancy, now 100%).
- runtime side (nc16_decode_step.cc): `Dwz48Ks()` max ks 240 -> 320 with workspace
  threshold 240*3072*4 -> 80*3072*4; `gx = (ks+3)/4` (was `(ks+1)/2`);
  `p_len = gx*3072*4` (was `ks*3072*4`); `DispatchK1Combine(3072, gx, ...)` (was ks).
  net effect: partial-buffer traffic per layer drops from 2*ks*3072*4 to
  2*gx*3072*4 = 4x less (at max ks: 5.9 mb -> 1.97 mb per layer, 188.7 mb -> 62.9 mb
  per token across 32 layers, write+read). this directly addresses doc 03 strike 3
  (the 188.7 mb/tok partial round trip), though the dram fraction is still unverified
  (l2/mall residency nuance from doc 03 applies).
- ksplit_combine kernel: comment-only diff; it now receives gx (80) partials instead
  of ks (240) from the runtime.

### nc16_k1_moe_mix.loom (e8m0_v5 + 20-wg route)
- new helpers (lines 454-553): `mx32_e8_step_o0_i32`, `mx32_e8_step_o1_fast`
  (prebaked-ctx order-1 step: lds_lut bit 8 pre-adds (sym > base_e8m0) ? 256 : 0,
  mask (lidx & 255) only once per 24 steps at bp==0 reset), 
  `mx32_ld_u16_pair_cached_unpacked` (paired clamped u16 load, "l1+l2 cached"),
  `mx32_prebake_v4_ctx`.
- e8m0 body: whole body wrapped in a `wg_run` early-exit guard (npl>0 && slen>0);
  lds alloc 6144 -> 10240 b (lut still [0..2048), output staging grew from 4 kib
  (64x64b) to 8 kib double-buffered `lds_xp32` view<2x128x8xi32> at [2048..10240));
  new `use_o1_fast` path when nbr==24 (prebaked ctx + 5-op step + cached loads +
  per-24-step-block ctx reset `st_reset = st_e & 255`); generic order-1 fallback
  (nbr != 24) kept with per-step direct global stores to ws_v8; order-0 xpose path
  rewritten to pack 8 decode steps into even/odd i32 words (`ev_w`/`od_w`) straight
  into the double-buffered xp32 staging with one barrier per b64 block (old path
  stored i8 per step into lds_out8[64,64] then ran a separate transpose pass).
  static cost: insns 708->1028 (+45%), cndmask 25->44, readfirstlane 18->24,
  addc 24->35, vscnt drains 5->7, lgkmcnt(0) 22->32, vmcnt(0) 7->10,
  ds_load_b128 6->10, gstore 9->13, lds tier 11->6 (limiting both).
- route body: reads `kernel.workgroup.id<x>`; workgroups 0..2*topk-1 each zero
  1/(2*topk) of h_act (2 vec4 stores per thread, z_slot = wg_x/2, z_half = wg_x%2),
  then only wg 0 runs steps 2..7 (`is_wg0` guard, wgs 1..19 early-return);
  lds 6272 -> 6288 b (new flags[4] at [6272..6288)); top-k selection rewritten as
  "deterministic lowest-id top-k, register-resident wave32 subgroup reduce" with
  lane/wave select chains. static cost: insns 650->1387 (+113%), cndmask 31->175
  (+144), delay_alu 95->261.
- runtime side: route dispatch grid is now `gx = topk*2` (nc16_decode_step.cc,
  `Dispatch(kernels.k1_gpu_route_top10, gx, 1, 1, ...)`), overriding the loom static
  launch config which still reads `workgroups(%c1,%c1,%c1) workgroup_size(%c256,...)`
  at mix line 2833 (b33e25d). latent hazard: any launch path that honors the static
  config would run only wg 0 and zero only 1/(2*topk) of h_act.
- combine_rmsnorm, gdp_step_fast, gdp_step_fast_gated: byte-identical source,
  combine isa identical modulo pc shift. runtime still dispatches combine_rmsnorm
  with grid (1,1,1) at nc16_decode_step.cc:5518, 12121, 12139.
- k_split retunes in runtime: gdp_wo 8->5 (v6), dsa m_ks 4->5, dsa_wo 4->5 (v6),
  shared_w1 4->? (v6 mokka) in ComputeK1AuxLayout.

## 3. surviving #1039/#1040/#1041 hits still live on `b33e25d` (verified)

1. e8m0 1-byte lds cliff: SURVIVES, moved and worsened. lds 6144 b (tier 11, lim) ->
   10240 b (tier 6, lim). both values sit exactly on the 1024 b allocation granularity,
   so +1 byte (10241 b) rounds to 11264 and drops another tier (6->5).
   compiler row: reduction_units_to_next_better_tier=1024 at both commits.
   doc 02 strike 3 (cut to <=5120 b) was not taken; lds went the other way (+4096 b).
2. e8m0 full `s_waitcnt_vscnt null, 0x0` drains: SURVIVES, 5 -> 7.
   071000c pcs: 0x4314, 0x472C, 0x48F0, 0x4D50, 0x4DD0.
   b33e25d pcs: 0x4468, 0x4788, 0x48DC, 0x4AD0, 0x50AC, 0x53DC, 0x5454.
   the new generic order-1 fallback (nbr != 24) stores one byte per decode step
   directly to global (ws_v8), which is what forces the extra store drains.
3. combine `workgroups(1,1,1)`: SURVIVES. mix line 1906 (b33e25d)
   `workgroups(%c1,%c1,%c1) workgroup_size(%c192,...)`; runtime dispatch hardcoded
   (1,1,1) at nc16_decode_step.cc:5518/12121/12139; workgroup_slots tier 15 limiting
   (6 waves on one cu of 40). doc 02 strike 8 not taken. the divf+sqrtf rmsnorm chain
   also unchanged (isa identical modulo pcs).
4. shk2_multi readfirstlane cse failure: SURVIVES, exact pcs reproduced.
   `v18` readfirstlaned 3x: 0x1A8F0 -> s7, 0x1AC6C -> s24, 0x1AD1C -> s7 again.
   also `v5` readfirstlaned 4x at 0x1A388/0x1A3A4/0x1A3C0/0x1A3DC.
   50 readfirstlane total (26 in main loop per doc 01), 25 `s_addc_u32`.
   ksplit: 73 readfirstlane, 38 addc, unchanged.
5. dead last-iteration sm6 prefetch: SURVIVES. multi b33e25d lines 5346-5351
   (`%has_nx` select only clamps `%voff_nx`; the 3-plane
   `sfc_shk2_ld_sm6_hoisted` call at 5351 still issues every iteration, result yielded
   to a nonexistent next iteration); ksplit lines 5715-5721 and 5770-5776 same pattern.
   isa sites: multi 0x1A844/0x1A84C/0x1A854, ksplit 0x1C678/0x1C680/0x1C688 (the
   dlc-dropped loads from section 2).
6. cndmask bloat on shk2/dwz48: SURVIVES unchanged. multi 183 (all e64), ksplit 367
   (all e64), dwz48 848 (all e64). doc 01 strikes 4/5 (helper select diet, e32
   encoding) not taken; doc 01's 931-cndmask census across gemv/multi/ksplit still
   stands (gemv not re-counted here, out of target list).
7. multi/ksplit full drains: SURVIVES unchanged. multi 16 vmcnt(0) + 10 lgkmcnt(0);
   ksplit 31 vmcnt(0) + 17 lgkmcnt(0). doc 01 strike 6 (loop-entry full drains
   blocking the sm6 prefetch overlap) not taken.
8. vgpr=124 cliff: dwz48 FIXED (89 vgpr, tier 16). gdp_step_fast and
   gdp_step_fast_gated SURVIVE at 124 (rounded 144, tier 10, limiting, cut 4 vgprs ->
   tier 12). doc 03 measured gdp_step_fast_gated at 0.396 ms/tok (071000c profile) --
   this is the hottest surviving cliff. source identical at b33e25d (mix lines
   2703/2737).
9. w1 serial u16 bitstream loads: SURVIVES. `m32_refill96_u16_base` still present
   (sfc_mxfp4 b33e25d line 5060, called at 5345); doc 02 strike 5 (widen to
   b64/b128 refill) not taken. `m32_ld_u16_2_base_nt_raw` (line 4808) untouched;
   doc 02 strike 6 (slc/dlc on the nt load) not taken.
10. transpose lds cliff: SURVIVES. 16896 b (rounded 17408, tier 14, limiting) at both
    commits; +1 byte at 16897 rounds to 18432 and drops a tier. doc 02 strike 10
    (32-u32 rows + xor-swizzle) not taken.
11. route store drains/staircase: MOSTLY SURVIVES. vscnt 7 -> 6 (doc 02 strike 9
    wanted 1); pcs 0xCC4C, 0xD058, 0xE3BC, 0xE50C, 0xE5EC, 0xE62C; vmcnt staircase
    still present (e.g. vmcnt(1) at 0xCC60, vmcnt(0) at 0xCDB0 in the old
    0xccb4-0xcd14 region). the grid half of strike 9 WAS taken runtime-side
    (topk*2 wgs).
12. dwz48 per-column zero-skip drain: HALF-FIXED. the divergent second saveexec is
    gone (vote.any fold + uniform branch at 0x1D70), but the vector x[k] load +
    full vmcnt(0) at 0x1D48/0x1D54 survives; vmcnt(0) 41 -> 43. doc 03 strike 4
    (scalar load + s_cmp + uniform branch) only half taken.
13. e8m0 ds b128 lds load sites (doc 02 strike 2 bank conflicts): site count GREW
    6 -> 10 (`ds_load_b128`; doc 02 called them ds_read_b128, same class). the vendor
    bank-conflict model was not re-run (no silicon model access cpu-only); the new
    xp32 double-buffered staging adds 4 more b128 lds read sites.

## 4. new regressions / cliffs introduced by `b33e25d` (static, verified)

1. e8m0 lds occupancy regression: tier 11 -> 6 (-45% waves/simd), limiting resource,
   exactly on the 1024 b granularity edge (+1 b cliff at 10241). static insns +45%,
   cndmask +19, readfirstlane +6, addc +11, vscnt drains +2, lgkmcnt(0) +10,
   vmcnt(0) +3. mitigation that may win dynamically (UNVERIFIED cpu-only): the
   nbr==24 fast path (5-op prebaked step, cached loads, ctx reset per 24-step block)
   and the wg_run early-exit guard; the commit claims -1.0..-1.3 ms overall.
2. route static bloat: insns +113% (650 -> 1387), cndmask 31 -> 175 (+144, all e64),
   delay_alu 95 -> 261. mitigation: the 20-wg parallel h_act zero removes the serial
   zero loop dynamically (runtime grid topk*2). latent correctness hazard: static
   loom launch config still (1,1,1) at mix line 2833 while the kernel body now
   branches on wg_x expecting 2*topk workgroups.
3. dwz48 wait/barrier growth from the 4-split reduction: waits 99 -> 199 (new
   ~106-entry partial lgkmcnt(2..23) ladder), barriers 1 -> 7, ds_load_b32 48 -> 192,
   ds_store_b32 0 -> 48, saveexec 3 -> 8, insns +15%, vmcnt(0) 41 -> 43.
   mitigation: vgpr 124 -> 89 (tier 10 -> 16, +60% occupancy), vote.any uniform
   zero-skip, runtime partial traffic 4x smaller (section 2).
4. w2_zskip cndmask +19 (78 -> 97, all e64) from the new wave-base select chain
   (w_is1..w_is7) and lp scale select chains (lp_is1/2/3); vgpr 56 -> 70.
   mitigation: lds tier 12 -> 14, barriers 13 -> 6, gload 29 -> 16, waits 74 -> 61.
5. multi/ksplit cache-hint flips (dlc dropped on 15 sm6 plane-load sites, slc added
   on 17 stream-load sites across the two kernels): no count change, semantics
   UNVERIFIED (needs hardware a/b; if dlc was buying l2 allocation for the sm6
   planes, dropping it could cost latency on the serial decode chain).
6. new vmcnt(0) drains vs baseline: dwz48 +2, e8m0 +3, route +1. (improvements:
   w1 -7, w2_zskip -3.)

## 5. ranked pass-2 strike list for `b33e25d` (exact file:line, b33e25d numbering)

ranked by surviving static evidence x measured heat where docs 01..03 provide it.
ms estimates are not re-derived here (cpu-only); carry doc estimates where cited.

1. gdp_step_fast/_gated vgpr cliff (hottest surviving item): cut 4 vgprs 124 -> 120
   (tier 10 -> 12, +20% waves) or restructure toward <=96 (tier 16). source identical
   at b33e25d: nc16_k1_moe_mix.loom lines 2703 (`nc16_k1_gdp_step_fast`) and 2737
   (`_gated`); doc 03 measured 0.396 ms/tok for the gated variant at 071000c.
   mechanism per doc 03 2b: 12x vec4f32 accumulators yielded through a per-column
   scf.if (branch_edge moves 48 units) pin the peak; move chain state to lds or
   restructure the yield.
2. e8m0 lds diet: cut 10240 -> <=8192 b (tier 6 -> 8) or <=6144 b (tier 6 -> 11,
   restores baseline occupancy) and removes the +1 b cliff at 10241.
   edit points: nc16_k1_moe_mix.loom line 730 (`%o10240 = index.constant 10240`),
   the alloca at line 758 and the `lds_xp32`/`lds_xp16` views at lines 763-764 (drop
   the double-buffer
   dimension view<2x128x8xi32> -> view<128x8xi32>, losing the overlap, or halve the
   plane count). compiler row confirms reduction_to_next_better_tier=1024.
3. e8m0 vscnt drains 7 -> 1..2: pcs 0x4468, 0x4788, 0x48DC, 0x4AD0, 0x50AC, 0x53DC,
   0x5454. root cause: the generic order-1 fallback (nbr != 24, mix lines ~922-951
   region, "Generic Order-1 fallback" comment) does one global store per decode step;
   buffer it in lds like the fast path, or scope counter waits around the flush
   loops instead of full `vscnt null, 0x0` drains. doc 02 strike 1, still open, now
   worse (5 -> 7).
4. shk2_multi/ksplit: re-issue doc 01 strikes 1/2/6, all verified surviving:
   (a) guard the last-iteration sm6 prefetch with `has_nx` (multi lines 5346-5351,
   ksplit 5715-5721 and 5770-5776; 3 code sites, kills 3 global loads + 2
   readfirstlane + 2 scalar adds + 1 wait per k-loop last iteration);
   (b) hoist the loop-invariant sm6/stream 64-bit base out of the raw load helpers
   (kills the v18-3x readfirstlane cse at 0x1A8F0/0x1AC6C/0x1AD1C, up to ~20 of the
   26 main-loop readfirstlane + ~20 add_co/addc pairs per iteration in multi);
   (c) fix loop-entry full drains so the next-tile sm6 prefetch overlaps (multi 16
   vmcnt(0), ksplit 31 vmcnt(0) unchanged).
5. shk2 cndmask diet (doc 01 strikes 4/5, surviving): 183 e64 in multi, 367 in
   ksplit, 848 in dwz48; helper select cascades in `sfc_shk2_tile16_v3`,
   `sfc_shk2_cold_q_novmem`, `sfc_shk2_tile16_exact_loop`, `pair96_base`,
   `pair96_hi8_base`; plus emit select conditions as vector compares so cndmask can
   use the 4-byte e32 encoding (all 183/367/848 are 8-byte e64 today).
6. combine_rmsnorm grid fix (doc 02 strike 8, surviving): mix line 1906
   `workgroups(%c1,%c1,%c1)` -> per-item grid, and the three hardcoded runtime
   dispatches nc16_decode_step.cc:5518/12121/12139 (grid 1,1,1). workgroup_slots
   tier 15 limiting; 6 waves on one cu of 40. second target in the same kernel: the
   divf+sqrtf rmsnorm chain (2x v_rcp_f32 + 1x v_sqrt_f32, isa unchanged).
7. route cleanups: (a) remove the static-config hazard -- mix line 2833 still
   declares `workgroups(%c1,%c1,%c1)` while the body requires 2*topk workgroups and
   the runtime overrides the grid; make the static config match or document the
   override; (b) cndmask diet on the new top-k select chains (175 e64, +144 vs
   baseline; the wave/lane select cascades in the "deterministic lowest-id top-k"
   block, mix lines ~2978-3062); (c) collapse the 6 vscnt drains (pcs 0xCC4C, 0xD058,
   0xE3BC, 0xE50C, 0xE5EC, 0xE62C) and the vmcnt staircase.
8. dwz48 reduction wait diet: the ~106-entry partial lgkmcnt(2..23) ladder + 6 new
   barriers come from the 4-wave lds reduction (192 ds_load_b32 + 48 ds_store_b32);
   widen to fewer ds_load_b128/ds_store_b128, or replace the lds reduction with a
   dpp/vote-based 4-wave sum. also finish doc 03 strike 4: the per-column x[k] test
   is still vector load (0x1D48) + full vmcnt(0) (0x1D54); scalar load + s_cmp +
   uniform branch removes one full drain per column test.
9. w2_zskip cndmask give-back: the +19 new e64 cndmask are the wave-base select chain
   (w_is1..w_is7, sfc_mxfp4 lines ~5521-5555) and the lp scale selects
   (lp_is1/2/3, lines ~5679-5705); replace with mask+or arithmetic or one-hot
   accumulation. keep the lds 18432 b win (tier 14) -- note it also sits exactly on
   the 1024 b edge (+1 b at 18433 drops a tier).
10. transpose lds cliff (doc 02 strike 10, surviving): 16896 b rounded 17408, tier 14
    limiting, +1 b cliff at 16897; 33-u32 padded row -> 32-u32 rows + xor-swizzle
    (16384 b) restores tier 16. kernel at sfc_mxfp4 line 4652.
11. w1 serial loads (doc 02 strikes 5/6, surviving): `m32_refill96_u16_base`
    (sfc_mxfp4 line 5060, call at 5345) still issues u16-pair serial loads; widen to
    a b64/b128 refill variant. `m32_ld_u16_2_base_nt_raw` (line 4808) still carries
    its slc/dlc hints on every bitstream load.
12. hardware a/b for the bf16 cache-hint flip (section 2): 15 sm6 plane-load sites
    dropped dlc, 17 stream-load sites gained slc across multi/ksplit; semantics
    unverified cpu-only. if the sm6 planes regressed, revert lines 2914-2916 and
    4235-4237 of nc16_sfc_bf16.loom.

## 6. verification log

- 8/8 sequential compiles rc=0 (4 files x 2 commits), nice 19, cpu-only env vars set,
  peak sampled rss 47,132 kb <= 614,400 kb cap; objdump + readelf on all 8 artifacts.
- census script `/tmp/dissect_v6/09/analyze.py` + `census.json`; per-kernel isa
  extracts in `/tmp/dissect_v6/09/*.isa`; source diffs `moe_full.diff`,
  `mxfp4_full.diff`, `dwz48.diff`, `src/`.
- methodology cross-validated against docs 01/02 headline counts at 071000c (exact
  matches listed in the header).
- every surviving-hit pc in section 3 was re-grepped in the fresh b33e25d objdump,
  not copied from docs.
- runtime claims verified against `git show b33e25d:runtime/nc16_decode_step.cc` and
  `git diff 071000c b33e25d -- runtime/nc16_decode_step.cc engine/model_engine.py`.
- no repo tracked files modified; all scratch in /tmp/dissect_v6/09/; no commits.

## 7. not exercised / unverified

- no gpu runtime (cpu-only mandate): all dynamic claims (actual ms delta of b33e25d,
  whether the e8m0 nbr==24 fast path wins despite tier 6 occupancy, whether the
  route 20-wg zero wins despite +113% static insns, cache-hint flip semantics,
  lds bank conflicts) are UNVERIFIED.
- doc 02's silicon-calibrated lds bank-conflict model (rev AMD:CK-LDS-2025-07-25) not
  re-run; only the ds_load_b128 site count delta (6 -> 10 on e8m0) is reported.
- kernels in the 4 files outside the mission target list were not full-censused
  (residency rows scanned for gdp_step_fast/_gated, transpose, mxfp4_v5_w2_zskip_batch,
  ksplit_combine only).
- route grid hazard (static (1,1,1) vs runtime topk*2) identified statically, not
  triggered at runtime.
- topk values other than 10 (grid = topk*2) not exercised.
- the w64 helper layer and non-target runtime paths (dsa coop, penumbra, lm_head)
  not touched this hunt.
