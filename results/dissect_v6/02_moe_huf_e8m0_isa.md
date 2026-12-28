# forensic disassembly and ir hunt 02: moe `huf_pair` + `e8m0` + combine

mission: pure forensics on commit `071000c`, kernels `nc16_k1_huf_pair_w1_batch`,
`nc16_k1_huf_pair_w2_zskip_batch`, `nc16_v6_transpose_w2_scales` (from
`kernels/gpu/nc16_sfc_mxfp4.loom`) and `nc16_k1_e8m0_v5_batch`,
`nc16_k1_w2_combine_rmsnorm`, `nc16_k1_gpu_route_top10` (from
`kernels/gpu/nc16_k1_moe_mix.loom`).

all runtime throughput numbers quoted in the mission brief (w1 at ~125-150 GB/s
vs 220+ GB/s, e8m0 3.4 MB in ~2.5 ms ~ 1.4 GB/s) are mission-given telemetry.
they were NOT re-measured here: this run is cpu-only by hard rule, no /dev/kfd,
no /dev/accel/accel0 was touched. every claim below is either (a) read directly
from the compiled isa, (b) from the compiler's own `--compile-report=details`
model, or (c) marked unverified.

## 0. environment and compliance

- scratch: `/tmp/dissect_v6/02/` only. no tracked repo file was edited, no
  `git commit`/`git checkout` was run.
- sources extracted with `git show 071000c:...`:
  `nc16_sfc_mxfp4.loom` (5,728 lines), `nc16_k1_moe_mix.loom` (3,315 lines);
  `scripts/loom_kernel_card.py` from `46adfee` (2,456 lines).
- compiles: sequential, one file at a time, env
  `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1`,
  `nice -n 19`, tool
  `/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile
  --target=amdgpu:gfx1151 --compile-report=details`.
  - `nc16_sfc_mxfp4.loom`: rc=0, empty log, peak rss 57,184 kb (~56 mib),
    artifact 84,184 B (ELF64 AMD GPU shared object), report json 19,786,602 B.
  - `nc16_k1_moe_mix.loom`: rc=0, empty log, peak rss 11,692 kb (~11 mib),
    artifact 63,368 B, report json 14,539,872 B.
  - both peaks far under the 0.6 GiB cap. rss sampled from /proc VmHWM every
    0.2 s on the compiler process.
- disassembly: `/usr/lib/llvm/23/bin/llvm-objdump -d` on both artifacts,
  rc=0 (sfc 10,108 lines, mix 8,008 lines). all six target symbols present.
- analysis tools run, all rc=0:
  - `loom-compile-report show` + `suggest` on both report jsons
    (sfc suggest: 5 investigations / 361 matches; mix suggest: 7 / 456).
  - `loom_kernel_card.py` on both report jsons (sfc card 316 lines, mix card
    236 lines). its lds cliff numbers cross-check against the compiler's own
    `residency` rows ("cliff xcheck vs compiler: cut agrees, add agrees" for
    transpose, w2_zskip_batch, e8m0).

## 1. per-kernel static summary (all from the compile reports + isa)

| kernel | insns | code B | lds B | vgpr | sgpr | waves/simd | limiting | wait actions | full drains | max outst. | static s_barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nc16_v6_transpose_w2_scales | 131 | 664 | 16,896 | 13 | 14 | 14/16 (87%) | lds | 9 | 6 | 4 | 2 |
| nc16_k1_huf_pair_w1_batch | 650 | 3,364 | 16,384 | 24 | 48 | 16/16 (100%) | max_waves | 28 | 24 | 9 | 1 |
| nc16_k1_huf_pair_w2_zskip_batch | 1,420 | 7,664 | 20,480 | 56 | 46 | 12/16 (75%) | lds | 75 | 60 | 7 | 13 |
| nc16_k1_e8m0_v5_batch | 707 | 3,544 | 6,144 | 32 | 30 | 11/16 (68%) | lds | 51 | 42 | 8 | 3 |
| nc16_k1_w2_combine_rmsnorm | 229 | 1,252 | 24 | 24 | 16 | 15/16 (93%) | workgroup_slots | 17 | 16 | 4 | 2 |
| nc16_k1_gpu_route_top10 | 649 | 3,656 | 6,272 | 40 | 49 | 16/16 (100%) | max_waves | 55 | 38 | 9 | 3 |

spills = 0, private memory = 0, schedule hazard_gap_count = 0 for all six.
all six are wave32 (subgroup_size 32). note: the non-batch `sfc_mx4_*`
siblings in the same sfc module compile wave64 while the gfx1151 default is
wave32 (`suggest` finding `amdgpu.nondefault_wave_size`, 8 matches); the
batch `nc16_k1_*` kernels fixed that.

lds occupancy cliffs (card, cross-checked vs compiler residency rows):

- transpose: 16,896 B -> 14 waves; cut 512 B -> 16 waves; +1,537 B -> 12.
- w1: 16,384 B -> 16 waves; **+1 byte (16,385 B) -> drops to 14 waves**.
- w2_zskip_batch: 20,480 B -> 12 waves; cut 2,048 B -> 14; +1,025 B -> 10.
- e8m0: 6,144 B -> 11 waves (card calc says tier 10, report says 11,
  mismatch warning logged); cut 1,024 B -> 12 (report: next better 13);
  **+1 byte (6,145 B) -> drops to 9 waves**.
- combine: 24 B lds, 15/16 waves, limited by workgroup_slots (192-thread wg).
- route: 6,272 B -> 16 waves; +10,113 B -> 14.

module-level byte amplification (kernel card, lower bound, most packets have
unknown dynamic counts): sfc module 1.20x unique (577 B dynamic issued vs
480 B unique), mix module 2.16x (1,312 B vs 608 B). both trip the card's
RE-FETCH / COALESCING LEAK flag. overall card verdict for both modules:
PROVEN_HEADROOM (gate b fails, gates a/c unknown without profile logs).

## 2. `nc16_k1_huf_pair_w1_batch` (sfc loom lines 5035-5225)

grid (16, n_items, 1), wg 256, 16 KiB LDS holding the 2048x2xi32 b64 LUT.

### the serial load chain (root cause candidate for 125-150 GB/s)

- 17 static `global_load_u16` at PCs 0x10ef4, 0x11000, 0x110a8, 0x11150,
  0x111f8, 0x112a0, 0x11348, 0x113f0, 0x114e8, 0x11548, 0x11550, 0x1159c,
  0x115a4, 0x116a4, 0x116ac, 0x11964, 0x1196c.
- 8 of the 17 carry `slc dlc` (PCs 0x11548 through 0x1196c): they come from
  `@m32_ld_u16_2_base_nt_raw` (sfc loom lines 4833-4834, `{slc = 1, dlc = 1}`
  on both loads of the pair), invoked by `@m32_ld_u16_base` (line 4884), which
  is THE bitstream word loader used for i0, i1, wp and the refill path. so
  every bitstream load in the decode loop bypasses L2 (slc) and L1 (dlc) and
  goes DRAM-direct.
- every load or pair is followed by its own full drain before use:
  `s_waitcnt vmcnt(0)` at 0x10f68, 0x1100c, 0x110b4, 0x1115c, 0x11204,
  0x112ac, 0x11354, 0x11444, 0x11518, 0x11620, 0x118d8, 0x11994, and
  `vmcnt(1)` + `vmcnt(0)` pairs at 0x11564/0x1156c, 0x115b0/0x115b8,
  0x118d0/0x118d8, 0x1198c/0x11994. the compiler wait model agrees: 16 of the
  28 wait actions are `vmem_load amdgpu.ssa_use` on `global_load_u16_saddr`
  consumers (8x `v_and_b32.lit`, 4x `v_lshlrev_b32.src0_inline`, 4x
  `v_or_b32`); 23 of 28 actions are full drains.
- the decode is a data-dependent state machine: `@m32_dec2_b64_96` consumes
  the (b0,b1,b2,ba) reservoir and `@m32_refill96_u16_base` (line 4914) only
  issues the next word load when `ba < 32`, gated by
  `kernel.subgroup.vote.any` (line 4921). each link of the chain costs one
  DRAM-direct round trip plus a full vmcnt drain; only 1 pair (2 loads) is in
  flight per thread. this is a latency-bound serial chain, not a coalescing
  problem: lanes read consecutive u16s (pos0 = rel_gb + lane), so each wave
  load touches 64 B = 2 full 32 B sectors, no sector waste.
- prologue drain: the 9 descriptor `s_load_b32` (PCs 0x10e30-0x10e70) are
  drained 9-deep by `s_waitcnt lgkmcnt(0)` at 0x10e78 (wait model: drain 9
  smem at ordinal 23).

### per-load helper overhead (hoistable)

28x `v_readfirstlane_b32`, 14x `s_addc_u32`, 4x `s_lshl_b64`: every raw load
helper (`@m32_ld_u16_base_raw` lines 4790-4803 and siblings) scalarizes the
lo/hi offset through lane 0 and rebuilds the 64-bit base with
`s_add_co_u32`/`s_addc_u32` before the load can issue. the offsets
(st_lo/st_hi, oc_lo/oc_hi, gb_lo/gb_hi) are workgroup-uniform and
loop-invariant, so this whole chain is hoistable into the prologue. each
`v_readfirstlane` also forces wave convergence. 97x `s_delay_alu`
(VALU->SALU hazard delay slots) sit between these scalar chains and the VALU
decode.

### other mapped items

- 1x `s_barrier` at PC 0x114e4: the LUT preload barrier (source line 5104,
  after `@m32_expand_lut_b64_w256_base`). 8x `ds_store_b64` + 4x
  `ds_load_b64` implement the LUT expand and the decode reads; wait model
  shows 3x `ds_read_b64 -> v_bfe_u32` lds ssa_use waits plus 1 barrier wait.
- 1x `v_exp_f32_e32` + 1x `v_rcp_f32_e32` with 2 `alu trans_result_use`
  waits (MUFU ops on the path; exact source line not traced, unverified).
- 1x `s_waitcnt_vscnt` at 0x11afc (exit store drain), 1x
  `global_store_b32` (the h_out epilogue store, source line 5218).
- occupancy 16/16 waves but sitting exactly on the LDS cliff edge: +1 byte
  of LDS drops it to 14 waves. vgpr 24, sgpr 48 (12x `s_mov_b32` base-register
  copies at PCs 0x10f0c-0x10f58 exist purely to preserve base pairs across
  the first drain).
- dynamic structure: outer b loop 24 iterations x inner q loop 4 iterations
  (source lines 5163-5212); per q iteration: 1 wp u16 pair load, 2 lat_v
  vector loads (uniform address, scalarized by the compiler into the 13
  scalar loads), 4x `@m32_dec2_b64_96` LDS decodes, 2x 4-wide dotf, and the
  conditional refill. static 17 u16 loads undercount the dynamic count
  because the loops are not fully unrolled.

## 3. `nc16_k1_huf_pair_w2_zskip_batch` (sfc loom lines 5227-5728)

grid (8, n_items, 1), wg 256. LDS alloca is 20,480 B (line 5282); the header
comment at line 4763 still says "21.5 KiB packed LDS" -- stale comment,
actual is 20 KiB.

### barriers

13 static `s_barrier` at PCs 0x11de0, 0x11e6c, 0x11f0c, 0x11f44, 0x11f5c,
0x11fe8, 0x12078, 0x120b4, 0x120d4, 0x1218c, 0x1285c, 0x138c0, 0x13958.
source barriers: lines 5370 and 5397 (inside the 2-iteration compaction pass
loop -> 4 dynamic), 5435 (LUT expand + preload sync -> 1), 5700 and 5715
(inside the 6-iteration bg loop -> 12 dynamic). structural dynamic total
~17 per workgroup. the comment at line 5226 claims "12 barriers total (vs
48-96!)"; the aliasing trick (lds_sum[4][8][32] aliased over dead
lds_val/lds_osb at [16384..20480), lines 5278-5287) is real and visible in
the ISA, but the static count is 13 and the dynamic count is higher than 12.

### waits and LDS hazards

72x `s_waitcnt` + 2x `s_waitcnt_vscnt`; wait model: 75 actions, 60 full
drains, max 7 outstanding. highlights:

- 10x `lds amdgpu.barrier` waits (one per barrier).
- 24x `vmem_load ssa_use` on `global_load_u16_saddr` (24 static u16 loads at
  PCs 0x1220c..0x13378).
- LDS read-after-write hazards forcing lgkmcnt drains between LDS ops:
  4x `ds_read_b32 -> ds_write_b32`, 4x `? -> ds_read_b32`,
  2x `ds_write_b32 -> ds_read_b32`, 1x `? -> ds_read_b64`,
  1x `? -> ds_write_b32` (`amdgpu.memory_effect` reasons).
- 1x `vmem_store memory_effect -> global_load_u16_saddr`: a store followed
  by a u16 load, i.e. a DRAM read-after-write round trip inside the kernel.
- 8x `ds_read_b64 -> v_bfe_u32` lds ssa_use waits.

### zskip divergence and dead-lane waste

- per-lane predicates: `%actA = tid < wg_tot`, `%actB = tid+256 < wg_tot`
  (lines 5408-5411). the `scf.if %actA` / `scf.if %actB` preload blocks
  (lines 5412-5433) lower to predicated selects: the ISA carries 78x
  `v_cndmask_b32_e64`. when wg_tot is not a multiple of 64, lanes inside an
  active wave still execute the preload VALU under predicate = dead-lane
  waste proportional to the ragged tail.
- wave-uniform guards: `%wave_hasA` / `%wave_hasB` wrap the phase-3 decode
  (line 5506) as `scf.if`, lowering to `s_cbranch_scc0`/`s_branch` (25x +
  23x static, 51 control ops total). whole-wave skip is correct (no
  divergence), but not-taken waves still pay the branch plus the PHI merges
  of the 11-value loop state. when wg_tot <= 256, Col B (tid+256) is skipped
  entirely, which is the intended "ZERO 2nd chunk" behavior.
- 182x `s_delay_alu`, 38x `v_readfirstlane_b32` (same per-load helper
  overhead as w1), 800 VALU vs 142 SALU static.

### occupancy

12/16 waves (75%), LDS-limited at 20,480 B. cut 2,048 B -> 14 waves;
+1,025 B (21,505 B) -> 10 waves. vgpr 56 with peak live 56 (hotspot origin
`sbA` block argument, 14 units, at schedule point 1108). for comparison the
non-batch sibling `sfc_mx4_huf_pair_w2_zskip` sits at 29,696 B LDS and 8
waves/SIMD with a 4,096 B cut to reach 10 (`suggest` residency_cliff): the
batch variant already improved that, but 4 more waves/SIMD are still on the
table.

## 4. `nc16_k1_e8m0_v5_batch` (mix loom lines 594-1707)

grid (n_items, 1, 1), wg **64** (2 waves per workgroup), 6,144 B LDS:
[0..2048) = 512xi32 LUT, [2048..6144) = 64x64 B output burst staging
(lines 640-644).

### why 3.4 MB takes ~2.5 ms (static root cause chain)

1. grid starvation: workgroups = n_items, each only 64 threads = 2 waves.
   if n_items is on the order of the 28 moe layers, the whole dispatch is
   ~56 waves on a 160-SIMD gpu. runtime n_items unknown here (unverified),
   but the launch config hardcodes wg 64 (line 596-599).
2. every slab bitstream load is DRAM-direct: all u8/u16/b32 slab helpers
   carry `{slc = 1, dlc = 1}` (lines 57, 71, 86-87, 101; invoked at lines
   306, 322, 352, 374). the 12 static `global_load_u16` (PCs 0x4190, 0x4198,
   0x41d8, 0x41e0, 0x4318, 0x4320, 0x4730, 0x4738, 0x48f4, 0x48fc, 0x4d54,
   0x4d5c) all bypass L2 and L1.
3. ctx_off serial chains: 15x `s_lshl_b64` + 24x `s_addc_u32` + 18x
   `v_readfirstlane_b32`. every load helper rebuilds the 64-bit base per load
   (2 readfirstlane + s_add_co + s_addc before issue). the wait model shows
   the extreme case: a drain-8 smem at ordinal 33 where
   `s_load_dword -> s_lshl_b64.rhs_inline` -- a scalar load feeding the
   64-bit shift chain, drained 8 deep before the chain can continue.
4. store drains: **5x `s_waitcnt_vscnt null, 0x0`** (full store-counter
   drains) at PCs 0x4314, 0x472c, 0x48f0, 0x4d50, 0x4dd0, plus 40x
   `s_waitcnt` (mixed vmcnt/lgkmcnt), 24 full-drain actions, max 8
   outstanding. in a kernel whose stated job is "LDS-Buffered Burst-Store",
   five full vscnt drains serialize the store pipeline against itself.
5. store-then-load DRAM round trips: 4x `vmem_store memory_effect ->
   global_load_u16_saddr` waits (a store, then a u16 load that must wait for
   it), plus 6x `vmem_load read_result_reuse` on u16 loads and 4x
   `loop_entry_conservative_ssa_use` on u16 loads at loop entry.
6. proven LDS bank conflicts on the staging buffer: compiler bank-service
   model (silicon-calibrated vendor model, rev AMD:CK-LDS-2025-07-25) for
   `vector.load` on `lds_buf` -> `amdgpu.ds_read_b128`: 6 exact packets,
   **5 conflicted, 44 required rounds vs 24 uncontended (1.83x, 20 extra
   rounds, max multiplicity 2, 16 B packets)**. these are the
   `ds_read_b128 -> global_store_b128_saddr` burst-store reads (6x ssa_use
   waits, each read individually drained). additionally 10 `ds_read_b32`
   sites are unknown (address-varying-term-unproven), 8 `ds_write_b8` and
   4 `ds_read_u8` sites are unmodeled -- not proven either way.
7. byte-granular traffic: 8x `ds_store_b8`, 4x `ds_load_u8`, 2x
   `global_store_b8` -- byte-wide LDS and DRAM ops on the decode path.
8. occupancy 11/16 waves (68%), LDS-limited at 6,144 B, with a 1-byte cliff:
   6,145 B drops to 9 waves/SIMD. 3x `s_barrier` at PCs 0x415c, 0x4a78,
   0x4b70 (LUT preload sync + staging flush syncs).

### 32-bit offset wrap audit on the slab pool

- descriptor offsets (io64, so64, lo64, base_e8m0, ...) are i32 fields
  interpreted in 64-byte units by `@mx_sh64` (lines 495-504: zero-extend
  i32->i64, shift left 6, split into lo/hi i32). max representable byte
  offset = (2^32-1) * 64 ~ 256 GiB, which covers the 10 GiB pool and the
  assumed slab cap range 64..17,179,869,184 (16 GiB, line 647). no wrap on
  this path.
- per-lane byte offsets go into a 32-bit VGPR voff added to the 64-bit
  scalar base: safe while any single item's span stays under 4 GiB.
- **latent wrap risk**: `%bo = scalar.shli %pc, %c1 : i32` (pos * 2 computed
  in i32) at lines 171, 348, 371-372, and `%pos1 = scalar.addi %pos,
  %stride : i32` at line 367. if a single item's scale stream ever exceeds
  2^30 u16 elements (2 GiB of u16 scale data, slen > 2^30), pos*2 overflows
  i32, the wrapped negative value zero-extends into the voff VGPR, and the
  load addresses up to base + 4 GiB out of bounds. the index-typed variant
  at line 315 is 64-bit and safe. whether runtime slen can approach this is
  unverified (no runtime data); flagged as latent, not triggered.

## 5. `nc16_v6_transpose_w2_scales` (sfc loom lines 4652-4760)

grid (6, n_slots, 1), wg 256. transposes w2 raw scales [768,128] i8 into
T[sb*768+row] = raw[row*128+sb], 98,304 B per slot, replacing the old
submit_and_wait + cpu transpose + pipeline flush (comment lines 4572-4582).

- ISA: 131 insns, 664 B. static memory ops: 1x `global_load_b32`, 4x
  `global_store_b32`, 4x `ds_load_b32`, 1x `ds_store_b32` (the row/column
  loops are dynamic, so static counts undercount). 2x `s_barrier` at PCs
  0x10bb8, 0x10d8c; 8x `s_waitcnt` + 1x `s_waitcnt_vscnt` at 0x10d90.
- wasted drains: an `lgkmcnt(3),(2),(1),(0)` staircase at PCs
  0x10c5c-0x10c80 drains the 4 LDS column reads one at a time; the wait
  model shows 4x `ds_read_b32 -> v_and_b32.lit` each individually drained,
  plus 1x `global_load_b32_saddr -> ds_write_b32` (pass-1 load drained
  before the LDS store). 13x `s_delay_alu`.
- LDS tile is 16,896 B = 128 rows x 33 u32; the +1 u32 pad per row exists to
  kill pass-1 store bank conflicts (comment line 4577). that pad costs
  exactly 128 x 4 = 512 B, which is precisely the cut needed to reach the
  16-wave tier (14 -> 16 waves/SIMD). a 32-u32 row (16,384 B) with an
  xor-swizzle would keep the conflicts away and restore full occupancy.
- `@xpose_w2_compose4` (lines 4585-4650) is pure VALU byte gathering: 16
  ands, 14 shifts, 12 ors, 4 multiplies per call (the comment at line 4587
  notes muli stands in for a missing slli). ISA matches: v_lshlrev x16,
  v_lshrrev x14, v_and x14, v_or x12, v_mad_u32_u24 x3, v_lshl_add_u32 x3.
- fusion potential: the output feeds `w2_zskip`'s `sc8_v` reads
  (w2_scales_t). candidates: fuse the transpose into the raw-scale producer
  kernel (deletes the 98,304 B read + 98,304 B write round trip per slot),
  or have w2_zskip read the raw layout directly with an index remap
  (trades coalesced reads for strided gathers). not exercised.

## 6. `nc16_k1_w2_combine_rmsnorm` (mix loom lines 1712-1790+)

launch config is hardcoded `workgroups(1,1,1) workgroup_size(192,1,1)`
(lines 1713-1717): **one workgroup = 6 waves on one CU of 40**. grid
starvation by construction, regardless of how much data n_slots carries.

- reads slot_out [n_s,192,4] f32, which w2_zskip just wrote: a full DRAM
  write-then-read round trip between the two kernels. 4x-unrolled
  `global_load_b128` loop plus a tail loop (5x b128 + 1x b64 static loads).
- the cross-thread sum uses `kernel.workgroup.reduce<addf>` over 192
  threads, lowered via 5x `ds_bpermute_b32` plus LDS; `suggest` flags the
  lowering: up to 49 low ops per source op via
  `amdgpu.workgroup_reduce.publication.redundant_subgroup` (a redundant
  subgroup reduction publication). 2x `s_barrier` at PCs 0x68fc, 0x692c.
- rmsnorm chain: `%rq = sqrtf(mse)`, `%inv = 1/rq` lower to 1x
  `v_sqrt_f32_e32` + 2x `v_rcp_f32_e32` with 3 `alu trans_result_use` waits:
  a serial MUFU chain on the critical path. 17 wait actions, 16 full drains.
- occupancy 15/16 (93%) limited by workgroup_slots; LDS only 24 B.
- the header comment (line 1709) claims the 4x-unrolled b128 loop
  "saturates L2/MALL". static assessment: 6 waves x 4 loads x 16 B x 32
  lanes ~ 12 KB in flight cannot saturate a 250 GB/s DRAM; the claim is
  unverified and structurally dubious for any n_slots that matters.
- fusion potential: w2_zskip already reduces per-row sums in lds_sum before
  writing slot_out; cross-slot accumulation could move into w2_zskip's
  epilogue via atomics into a per-item buffer (then combine degenerates to a
  scale+store), or combine keeps its shape but gets a real grid
  (n_items,1,1). not exercised.

## 7. `nc16_k1_gpu_route_top10` (mix loom lines 2639-2900+)

launch config hardcoded `workgroups(1,1,1) workgroup_size(256,1,1)`
(lines 2640-2644): **one workgroup = 8 waves on one CU of 40**.

- job list (comment lines 2630-2636): zero h_act[topk,4096] f32 (topk x
  16 KB of stores; topk=10 -> 160 KB from a single workgroup), BF16-round
  h_lat[768] in place plus a log copy, exact sigmoid(clamp +-60) top-10 over
  up to 512 experts, item_to_slot lookup with an abort path (on miss:
  abort[0]=1, abort[1]=moe_idx, snapshot streams[9216] ->
  abort_streams[9216], emit dummy descriptors), and copy 44-i32 slot_descs
  into e8_desc[20,10] + w1_desc[10,12] + w2_desc[10,12] + top_w[10].
- ISA: 649 insns; 16x `global_load_b32` + 9x `global_load_b128`; 17x
  `global_store_b32` + 13x `global_store_b128`; 7x `s_waitcnt_vscnt`.
- the descriptor copy is fully serialized: a `vmcnt(8),(7),...,(0)`
  staircase at PCs 0xccb4-0xcd14 with one `global_store_b128` between each
  wait -- 9 stores, each waiting for one more load to drain. the wait model
  agrees: 9x `global_load_b128_saddr -> global_store_b128_saddr` ssa_use
  pairs, plus 6x `vmem_store memory_effect -> global_load_b32_saddr`
  (store-then-load DRAM round trips).
- sigmoid: 3x `v_rcp_f32_e32` (divf lowering) with trans_result_use waits,
  and 14x `v_fmaak_f32` for the polynomial exp inside
  `@mx_exact_expf_clamped60`. 3x `s_barrier` at PCs 0xc870, 0xc9a8, 0xcb74;
  95x `s_delay_alu`; 55 wait actions, 38 full drains, max 9 outstanding.
- LDS 6,272 B layout: scores[512] at [0..2048), wk[2][8] at [4096..4160),
  wi[2][8] at [5120..5184), top_ids[16] at [6144..6208), top_slots[16] at
  [6208..6272) (lines 2725-2736). bank model: ds_write_b32 4 exact
  conflict-free + 2 unknown; ds_read_b32 7 unknown. no proven conflicts.
- occupancy 16/16 waves, but irrelevant: a single workgroup lands on one CU.
- the "ZERO spin-waits! Bounded ~5 us" claim (lines 2631-2632): no
  spin-loop structure found statically (no self-branch on the abort flag),
  but the ~5 us bound is unverified without runtime data. the abort-path
  streams[9216] snapshot (9,216 B copy) only runs on a miss; not exercised.

## 8. ranked neon strike list (top 10 ir targets)

ranked by static evidence strength and recoverable work per dynamic
iteration. ms recovery is NOT estimated (no runtime measurement possible
cpu-only); cycle/byte evidence is quoted per item. "dynamic" counts depend
on runtime trip counts (n_items, slen, wg_tot, topk) that are unknown here.

1. e8m0: remove the 5x full `s_waitcnt_vscnt` drains (PCs 0x4314, 0x472c,
   0x48f0, 0x4d50, 0x4dd0). keep one exit drain plus scoped counter waits
   around the staging flush loops (mix loom, order-1/order-2 paths after
   line 700). evidence: 5 full store-counter drains against 6x b128 burst
   stores + 2x global_store_b8; each drain stalls the whole store pipeline.
2. e8m0: fix the proven `ds_read_b128` bank conflicts on lds_buf (5/6
   sites, 44 vs 24 rounds, 1.83x, 20 extra rounds per flush). pad or
   xor-swizzle the 64x64 B staging buffer (views at mix lines 642-644).
   evidence: silicon-calibrated vendor model, rev AMD:CK-LDS-2025-07-25.
3. e8m0: cut LDS from 6,144 B to <= 5,120 B (shrink the 2 KiB LUT or the
   4 KiB staging): compiler model says 11 -> 13 waves/SIMD, and it removes
   the 1-byte cliff at 6,145 B (which drops to 9). evidence: residency rows
   + card cliff xcheck.
4. all six kernels: hoist the per-load 64-bit base rebuild out of the load
   helpers. every raw helper does 2x `v_readfirstlane` + `s_add_co_u32` +
   `s_addc_u32` per load (mix lines 36-44, 67-74, 82-88; sfc lines
   4767-4803 and siblings) even though the offsets are workgroup-uniform and
   loop-invariant. static cost: 18-38 readfirstlane + 14-24 addc per kernel,
   plus wave-convergence stalls and the 97-182x `s_delay_alu` hazard slots
   that accompany them.
5. w1: widen the bitstream loads from u16 pairs to b64/b128. the reservoir
   logic (`@m32_refill96_u16_base`, sfc line 4914) already tracks (b0,b1,
   b2,ba,pos); a refill256 variant cuts the number of serial DRAM-direct
   links per decoded symbol by 4-8x. each removed link removes one full
   vmcnt drain plus one DRAM round trip from the dependent chain.
6. w1: drop or make selectable the `slc`/`dlc` on
   `@m32_ld_u16_2_base_nt_raw` (sfc lines 4833-4834). today every bitstream
   load bypasses L2 and L1; on the serial chain each link pays
   system-path latency. the +128 B prefetch word is consumed from registers,
   so reuse is limited, but the latency tax per link is real.
7. w2_zskip: cut LDS from 20,480 B to <= 18,432 B (narrow lds_val/lds_osb
   from 512 to 384 entries, or alias lds_scan more aggressively): card says
   12 -> 14 waves/SIMD. watch the +1,025 B cliff at 21,505 B (drops to 10).
8. combine: change the launch from `workgroups(1,1,1)` to `(n_items,1,1)`
   (mix line 1715). today 6 waves on one CU of 40. second target in the same
   kernel: replace the divf+sqrtf rmsnorm chain (2x v_rcp_f32 + 1x
   v_sqrt_f32, serial MUFU with 3 trans waits) with an rsq-based form if
   exactness allows.
9. route: same grid fix at mix line 2642 (`workgroups(1,1,1)` -> per-item
   or per-chunk grid), and break the vmcnt(8..0) store staircase at PCs
   0xccb4-0xcd14: issue all descriptor loads first, one drain, then all 9
   b128 stores; collapse the 7x vscnt drains to 1.
10. transpose: replace the 33-u32 padded row (16,896 B) with 32-u32 rows +
    xor-swizzle (16,384 B): 14 -> 16 waves/SIMD, since the pad costs exactly
    the 512 B that separates the tiers. alternative with bigger byte
    recovery: fuse the transpose into the raw-scale producer and delete the
    98,304 B read + 98,304 B write per slot.

honorable mentions: fuse combine's cross-slot reduction into w2_zskip's
epilogue via atomics (deletes the slot_out DRAM round trip); the abort-path
streams[9216] snapshot in route (9,216 B on miss only); the stale "21.5 KiB"
comment at sfc line 4763 vs the actual 20,480 B alloca.

## 9. checks run and their results

- `git show 071000c:` extractions of both .loom files and
  `git show 46adfee:scripts/loom_kernel_card.py`: rc=0, line counts
  5,728 / 3,315 / 2,456 verified.
- 2 sequential `loom-compile --target=amdgpu:gfx1151
  --compile-report=details`: rc=0 both, empty logs, peak rss 57,184 kb and
  11,692 kb (cap 0.6 GiB), artifacts are ELF64 AMD GPU shared objects.
- `llvm-objdump -d` on both artifacts: rc=0, all six target symbols found
  and split into per-kernel .s files with pc-annotated event maps.
- `loom-compile-report show` and `suggest` on both reports: rc=0; suggest
  findings quoted above (lds residency cliffs, lds bank service, lds ssa
  serialization, nondefault wave size, reduce expansion).
- `loom_kernel_card.py` on both reports: rc=0; occupancy/cliff numbers
  cross-checked against the compiler residency rows (agree for transpose,
  w2_zskip_batch, e8m0; e8m0 has a logged tier mismatch 10 vs 11).
- per-kernel instruction histograms, wait-action tables (producer ->
  consumer pairs with counters and drain depths), and LDS bank-service
  groups extracted from the report jsons and cross-checked against the isa
  pc maps.
- cpu-only rule held: `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on
  every compile; no /dev/kfd or /dev/accel/accel0 access attempted.
- stray processes: verified 0 before this report was written (see final
  verification below).

## 10. not exercised / unverified

- no gpu runtime measurement of any kind (hard cpu-only rule): every
  GB/s, ms, us figure is mission-given telemetry or a static model output,
  not measured here. the w1 125-150 GB/s and e8m0 ~1.4 GB/s numbers were
  not reproduced.
- dynamic trip counts (n_items, n_slots, topk, slen, wg_tot, n_alive) are
  runtime values; all dynamic wait/barrier/load counts above are structural
  estimates from the loop nests, not measured.
- LDS bank-service groups with unknown or unmodeled sites were not proven
  either way: e8m0 has 10 unknown ds_read_b32 + 8 unmodeled ds_write_b8 +
  4 unmodeled ds_read_u8 sites; route has 7 unknown ds_read_b32 + 2 unknown
  ds_write_b32; several sfc kernel groups are only partially modeled.
- the source line behind w1's static `v_exp_f32`/`v_rcp_f32` was not traced.
- the latent i32 pos*2 wrap (mix lines 171, 348, 367, 371-372) was not
  triggered or tested; it needs slen > 2^30 in one item.
- route's abort path (streams[9216] snapshot, dummy descriptors) not
  exercised.
- the wave64 non-batch `sfc_mx4_*` sibling kernels were counted and
  cliff-checked but not dissected instruction by instruction.
- transpose/combine/route fusion candidates are analysis only; no
  recompile-or-benchmark loop was run on any proposed change.
