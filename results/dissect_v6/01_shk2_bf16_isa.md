# forensic disassembly and ir hunt 01: `nc16_sfc_bf16.loom` (shk2_4w dense kernels)

mission: pure forensics on commit `071000c`, file `kernels/gpu/nc16_sfc_bf16.loom`
(5,807 lines). targets: `sfc_bf16_shk2_decode` (.loom line 3587),
`sfc_bf16_shk2_gemv` (3890), `nc16_v6_shk2_multi` (5060),
`nc16_v6_shk2_ksplit` (5382), plus the helper layer they inline.

all runtime throughput numbers are NOT re-measured here: cpu-only by hard rule,
no /dev/kfd, no /dev/accel/accel0 touched, `HIP_VISIBLE_DEVICES=""`
`ROCR_VISIBLE_DEVICES=""`. every claim below is (a) read directly from the
compiled isa, (b) from the compiler's own `--compile-report=details` model,
(c) from the .loom source, or (d) marked unverified. ms estimates in the strike
list are static estimates under stated assumptions, not measurements.

## 0. environment and compliance

- scratch: `/tmp/dissect_v6/01/` only. no tracked repo file edited, no
  `git commit`/`git checkout` run. the only repo write is this report.
- source extracted with `git show 071000c:kernels/gpu/nc16_sfc_bf16.loom`
  (5,807 lines, 298,458 B); `scripts/loom_kernel_card.py` from `46adfee`
  (2,456 lines).
- compile (3 runs total, sequential, one file at a time, `nice -n 19`,
  `OMP_NUM_THREADS=1`, cpu-only env):
  `/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile
  --target=amdgpu:gfx1151 --compile-report=details`. rc=0 every run, empty
  stderr. artifact `bf16.hsaco` 132,904 B (ELF64 amdgpu, 10 kernel symbols),
  report json 36,380,847 B. peak rss 48,340 kB (~47 mib, VmHWM sampled every
  0.2 s across the compiler tree) -- far under the 0.6 GiB cap.
- determinism check: second compile produced a byte-different hsaco but
  `llvm-objdump -d` instruction streams are identical (diff lives in .note
  metadata only). all isa numbers below are from the deterministic .text.
- disassembly: `/usr/lib/llvm/23/bin/llvm-objdump -d bf16.hsaco` rc=0,
  19,064 lines, 537 `s_waitcnt` module-wide. no source line info in the
  artifact (no debug sections), so isa-to-source mapping was done via the
  compile report's semantic tags/sample values grepped back into the .loom.
- analysis tools, all rc=0:
  - `loom-compile-report show` (2,970 lines) and `suggest` (68 lines:
    5 investigations / 853 matches) on the report json.
  - `loom_kernel_card.py report_details.json --notes-text bf16_notes.txt
    --suggest` (308-line card). its lds cliff numbers cross-check against the
    compiler's own residency rows (cut/add agree for all four target kernels).
  - custom census scripts (in /tmp/dissect_v6/01/): per-kernel instruction
    histograms, backward-branch loop detection via `<kernel+0xoff>` branch
    target comments, full waitcnt map with next-instruction consumer,
    in-loop memory op forensics, report-json evidence extraction
    (wait_action_rows, pressure_origin_rows, schedule_band_summary_rows,
    source_low, math_legalization).
  - one read-only explore subagent for the .loom source census (loop nests,
    select census, LDS layout, readfirstlane sites, clamp call sites,
    hoisting opportunities); its line numbers were spot-checked against the
    file.

## 1. kernel inventory and occupancy autopsy (gfx1151, all wave32, bundle `sfc_bf16_w32`)

| kernel | insns | code B | vgpr | sgpr | lds B | waves/simd | limiting |
|---|---|---|---|---|---|---|---|
| sfc_bf16_shk2_decode | 433 | 2,464 | 44 | 32 | 8,192 | 16/16 (100%) | max_waves |
| sfc_bf16_shk2_gemv | 1,711 | 10,052 | 52 | 56 | 8,192 | 8/16 (50%) | **amdgpu.lds** |
| nc16_v6_shk2_multi | 1,329 | 7,436 | 47 | 36 | 8,192 | 16/16 (100%) | max_waves |
| nc16_v6_shk2_ksplit | 2,481 | 13,984 | 54 | 38 | 8,192 | 16/16 (100%) | max_waves |

- all four stage the same exact 8 KiB tlog=11 LUT (2,048 x i32) into LDS at
  kernel head (decode .loom 3616-3628, gemv 3922-3935, multi 5097-5141,
  ksplit 5420-5466), then barrier. lookups: 4 `ds_load_b32` per
  `sfc_shk2_adv_q96_step` (.loom 3074-3077), 16 LDS lookups per K16 tile.
- **gemv is the only occupancy-limited kernel**: wg=64 (launch config .loom
  3896-3898: `workgroup_size(%c64,...)`, grid `(ceil(n_out/64), n_tokens, 1)`).
  8,192 B/wg against the 131,072 B LDS pool gives 16 wg/CU x 2 waves = 8
  waves/SIMD. compiler model: cut 1,024 B -> 9 waves/simd; the card
  cross-check agrees. multi/ksplit use wg=128 at the same 8 KiB and reach
  16/16 (16 wg x 4 waves = 64 waves/CU). the gemv source comment at .loom
  3924 even states the intent ("64 threads x 8 b128 -> 8 WGs/CU").
- vgpr cliffs are far away for all four (wave32 pool 1,536, gran 24): gemv
  +45 vgpr (at 97) before dropping to 12 waves; multi +50; ksplit +43;
  decode +53. **register pressure is not the occupancy problem; LDS is (gemv
  only)**. spills = 0 and hazards = 0 in all four (report allocation rows).
- sgpr note: gemv scheduler-model peak is 74 live units at point 210 vs 56
  allocated (spills still 0, so the model counts ranges that get
  rematerialized). multi/ksplit sgpr peaks 40/42 include a `cmp.i32.slt`
  value (`es`, the escape-lane sign flag from .loom 3131) attributed 10 live
  units -- cmp results are being kept in SGPR pairs as cndmask masks (see §3).

## 2. hot loops (backward-branch identified, pc ranges in bf16.hsaco .text)

| kernel | loop pc range | body insns | waits (full-drain) | cndmask | readfirstlane | delay_alu |
|---|---|---|---|---|---|---|
| decode | 0x17340..0x17a90 | 328 | 13 (5) | 39 | 2 | 39 |
| gemv | 0x184c4..0x1a020 (7,008 B) | 1,147 | 15 (11) | **282** | 2 | 53 |
| gemv | 0x17dbc..0x18488 | 311 | 7 (6) | 54 | 2 | 26 |
| gemv | 0x17eb0..0x18480 | 259 | 4 (4) | 54 | 0 | 23 |
| multi | 0x1a8c4..0x1bfdc (5,916 B) | 1,037 | 19 (**16**) | **179** | **26** | **108** |
| ksplit | 0x1c7b8..0x1e024 (6,256 B) | 1,093 | 20 (**16**) | **179** | **28** | 102 |
| ksplit | 0x1e048..0x1f754 (5,904 B) | 1,034 | 19 (**16**) | **179** | 26 | 107 |

multi and ksplit also contain 6 identical 43-insn epilogue loops each
(8 cndmask, 2 readfirstlane, 1 full-drain wait apiece) -- unrolled per-tensor
tails. ksplit has 107 branches total (54 `s_cbranch_scc0` + 53 `s_branch`),
the branch-iest kernel; gemv 61, multi 53, decode 16.

## 3. waitcnt / stall map (every full drain, with the .loom op that emitted it)

census per kernel (static, whole kernel):

| kernel | s_waitcnt total | full-drain cnt=0 | lgkmcnt(0) | vmcnt(0) | max outstanding |
|---|---|---|---|---|---|
| decode | 19 (+5 vscnt) | 10 | 4 | 6 | 6 |
| gemv | 39 | 26 | 16 | 10 | 8 |
| multi | 42 | 24 | 8 | 16 | 11 |
| ksplit | 67 | **46** | 15 | **31** | 11 |

the mission intel ("183 v_cndmask and 15+ vmcnt(0)") matches
`nc16_v6_shk2_multi` exactly: 183 `v_cndmask_b32_e64`, 16 `vmcnt(0)`. all
numbers below verified against this artifact.

dominant wait clusters, attributed via report `wait_action_rows`
(producer/consumer semantic tags) and isa next-instruction consumers:

1. **`global_load_b32` -> `v_lshrrev_b32` (packed-field extract after a
   dependent stream load)** -- the #1 cluster in every kernel: decode 2x,
   gemv 6x, multi 12x, ksplit 24x wait actions. in the isa these are the
   pointer-chase loads (vaddr reg == dest reg, e.g. multi 0x1ac90
   `global_load_b32 v28, v28, s[24:25]`) each followed by `s_waitcnt vmcnt(0)`
   then `v_lshrrev_b32_e32`. source: the shk2 stream refill chain
   (`sfc_shk2_ld_u32*` .loom 2959-2999, base variants 4291-4330, raw loads at
   2882/4190/4204-4205) -- load word at pos, extract fields, compute next pos,
   load again. inherently data-dependent, but see strike 7.
2. **`s_load_dwordx4` -> `v_fma_f32` with `lgkmcnt(0)` full drain** -- scalar
   weight load serializing the fma: multi 2x (isa 0x1b318, 0x1bea8
   `v_fma_f32 v7, v11, s20, v7`), ksplit 4x (0x1d2b0, 0x1dee0, 0x1ea9c,
   0x1f62c). source: pair96 weight words (.loom 4838/4960 region) consumed
   immediately by the dot fma.
3. **`ds_read_b32` -> `v_bfe_u32` with `lgkmcnt(0)`** -- LDS LUT lookup then
   extract: gemv 4x, multi 2x, ksplit 4x wait actions (isa e.g. multi 0x1ad50,
   0x1b8e0; ksplit 0x1ccbc, 0x1d8ec, 0x1e4d4, 0x1f064). source:
   `sfc_shk2_adv_q96_step` .loom 3074-3077 + field extracts 3031-3055.
4. **loop-entry full drains** (`loop_entry_derived_ssa_use` /
   `loop_entry_conservative_ssa_use` reasons in the report): decode block 1
   node 101 (vmem 3/3 + lds 4/4 drained), multi block 3 node 265 (vmem 5/5 +
   lds 4/4), ksplit block 5 node 316 (2 vmem + 2 lds, conservative). these
   drain ALL outstanding loads at every loop-iteration boundary -- they are
   what kills the cross-iteration overlap that the next-tile sm6 prefetch
   (.loom multi 5351, ksplit 5720/5775) tries to create.
5. **vmcnt cascade at loop heads**: multi 0x1a57c-0x1a5fc emits 8 separate
   waits (vmcnt(10),(9),(8),(6),(5),(4),(3),(2)) one per consumer in program
   order; ksplit 0x1c360-0x1c548 emits 10. each wait is 4 B + an issue slot;
   mergeable in principle.
6. **`v_exp_f32`/`v_rcp_f32` -> add/mul `trans_result_use`** (gemv only, 4
   actions): from `math_legalization` rows -- `scalar.tanhf` ->
   tanh-logistic-f32 (6 ops created) and `scalar.logisticf` ->
   logistic-exp2-f32 (6 ops), twice each in gemv.
7. lesser but real: `global_load_b128` -> `ds_write_b128` LUT-fill waits at
   kernel head are partial (vmcnt(3..0) cascade, good); `vmem_store
   memory_effect` and `program_exit` drains are once-per-kernel, fine.
   `lds read_result_reuse` full drains: gemv 5x, decode 1x (ds_read result
   consumed after full drain -- the suggest tool flags this pattern
   module-wide as `amdgpu.lds_ssa_use_serialization`).

## 4. valu / branch bloat

**v_cndmask census (the headline bloat):**

| kernel | v_cndmask (all e64) | bytes @8 B | % of kernel code | source selects (static inline-expanded) |
|---|---|---|---|---|
| decode | 41 | 328 | 13.3% | 44 |
| gemv | 340 | 2,720 | 27.1% | 329 |
| multi | 183 | 1,464 | 19.7% | 197 |
| ksplit | 367 | 2,936 | 21.0% | 395 |

- every one is `v_cndmask_b32_e64` (8-byte VOP3) because the mask operand is
  an SGPR (s34/s24/s12/s6... in the isa). the mask SGPRs are produced by
  `v_cmp_*_e64` with SGPR destinations -- counted per kernel: decode 18, gemv
  80, multi 56, ksplit 108. a vcc-masked `v_cndmask_b32_e32` would be 4 B;
  the e64 choice costs 4 B x 931 = 3.7 KB of code module-wide plus SGPR
  pressure.
- source attribution (subagent census, static inline expansion without loop
  trip multiplication; matches isa counts within backend CSE noise): kernel
  bodies carry only 5/2/6/14 selects (decode/gemv/multi/ksplit) -- **~860 of
  the 931 cndmasks come from inlined helpers multiplied by unroll**:
  - `sfc_shk2_tile16_v3` .loom 3452: 10 selects, 278 static expansions in
    gemv alone (the q0_w0/q0_w1... refill-carry muxes at 3474-3534).
  - `sfc_shk2_cold_q_novmem` .loom 3301: 21 selects in three 7-select
    cascades (3325-3331, 3348-3354, 3361-3367).
  - `sfc_shk2_tile16_exact_loop` .loom 3211: 9 selects (the quad muxes
    3241-3246, 3253-3255), 47 expansions.
  - `pair96_base` 4816 / `pair96_hi8_base` 4938: 1 select each (4838, 4960)
    but 94 static expansions each.
  - `push_word_cond` 4771 (5), `ensure56_1shot_base` 4788 (5),
    `ensure64_direct_base` 4343 (5), `esc_lane` 3123 (5),
    `refill_slim` 3083 (3), `push_word` 3105 (3).
  - bounds clamps: one `scf.select` per stream load in `ld_u32` 2961,
    `ld_u32_pair` 2973, `ld_st3` 2987 and base variants 4294/4310/4327 --
    paid at every call site inside the K loops (multi 5330/5349, ksplit
    5695/5718/5754/5773 etc.).
  - unroll multipliers in source: `scf.for ... unroll schedule(linear)` at
    .loom 3622 (decode x4), 3929 (gemv x8), 5156/5321 region (multi), 5487+
    (ksplit); the isa shows the x2-unrolled duplicate wait pairs
    (multi 0x1afe0/0x1b250 identical `v_lshrrev v27, v8, v22`; 0x1bb70/0x1bde0
    identical `v_lshrrev v33, v15, v31`; ksplit 0x1cf6c/0x1d1dc, 0x1db9c/0x1de0c,
    0x1e764/0x1e9d4, 0x1f2f4/0x1f564) -- unrolled copies each pay their own
    full drain instead of overlapping.
- **v_readfirstlane bloat**: multi 50 total (26 in the main loop), ksplit 73
  (28 + 26 in the two big loops), gemv 2, decode 2. every raw load helper
  re-scalarizes `%of_lo`/`%of_hi` per call (.loom 2907-2908, 4141-4142,
  4155-4156, 4169-4170, 4183-4184, 4197-4198, 4212-4213, 4228-4229) to build
  the SGPR 64-bit base (`s_add_co_u32`/`s_addc_u32`/`concat`). visible CSE
  failure in multi isa: `v18` readfirstlaned three times (0x1a8f0 -> s7,
  0x1ac6c -> s24, 0x1ad1c -> s7 again). report band data agrees:
  `lane.readfirst.b32` sample `slo` = 16 valu ops across 8 bands in multi
  block 3.
- **s_delay_alu density** (VALU dependency stall hints, real stalls on
  gfx1151 when deps unmet): decode 46 (39 in loop), gemv 101 (53), multi 144
  (108 in main loop), ksplit 252 (102 + 107 in the two big loops). symptom of
  the serial shift/extract/select chains; improves automatically with
  strikes 4/5/7.
- **64-bit address arithmetic**: multi loop head 5x `v_lshlrev_b64`
  (0x1a5a0-0x1a5e8, each with its own vmcnt wait), gemv loop 4x `s_lshl_b64`
  (0x1856c-0x18604, shift by 6), ksplit head 3x `v_lshlrev_b64` (0x1c438,
  0x1c4b4, 0x1c4d8), decode 4x `v_lshlrev_b64` before the output stores
  (0x17990-0x179ac). source: i64 `base_off64` splitting (.loom 2999-3005) and
  `sh64` offset<<6 (4280-4288). each b64 shift lowers to multiple
  instructions; the plane loads already use 12-bit immediate offsets
  (offset:256/512), so most of this is avoidable.
- redundant address recalculation inside loops (subagent §7): sm6 base
  recomputed per call in multi (5299-5307 computed once, then 4228-4234
  repeated per 5351 call), ksplit (5628-5637, 5666-5667 vs 4141-4147 per
  5691 call), decode/gemv `grp_k16+j` 64-bit cast + *768 recomputed per tile
  (3734-3736, 4042-4044, 4077-4079).

## 5. memory / cache-policy forensics

- **slc+dlc streaming plane loads**: source-confirmed `slc=1, dlc=1` at
  .loom 2915-2917 (`sfc_shk2_ld_sm6_1_raw`) and 4235-4237
  (`ld_sm6_hoisted_raw`); isa shows the `slc dlc` suffix. 3 planes
  (offsets 0/256/512) per site. hot-loop sites: decode 0x1739c-0x173ac,
  gemv 0x18520-0x1854c (6 loads, 2 bases), multi 0x1b4a4-0x1b4b4, ksplit
  0x1d450-0x1d460. slc+dlc = no allocation in any cache level: fine for
  genuinely read-once planes, but any re-read (overflow replay path gemv
  .loom 3563 re-enters the exact-tile helper; ksplit COL and ROW paths both
  walk the same tiles) goes back to DRAM/L2. re-read frequency unverified
  statically.
- **4x `global_load_u8` at consecutive offsets 0/1/2/3** (decode loop
  0x1743c-0x17454; source: COL base bytes .loom 3770-3773 from
  `view<[...]xi8>`): four separate byte loads where one `global_load_b32` +
  3 `v_bfe_u32` would do -- 3 extra load instructions, 3 extra wait points,
  and 4x the sector traffic if lanes are contiguous.
- **dependent pointer-chase loads** (vaddr == dest reg) inside hot loops:
  multi ~12 (0x1a924, 0x1ac90, 0x1ad30, 0x1afc8, 0x1b238, 0x1b398, 0x1b470,
  0x1b820, 0x1b8c0, 0x1bb58, 0x1bdc8, 0x1bf28), ksplit ~10 per big loop,
  gemv 3 + 2, decode 2. each forces a `vmcnt(0)` full drain before its
  extract shift. this is the rans/shk2 stream refill chain -- serial by
  data dependency, but the next load's address is known immediately after
  the current extract, so one level of overlap is available (strike 7).
- **ds_load_b32 (LDS LUT reads)**: decode 8 total (4 in loop), gemv 28 (20 in
  main loop), multi 20 (16 in loop), ksplit 40 (16 + 16). all use in-place
  addr==dest registers. 16 lookups per K16 tile, data-dependent indices.
  bank conflicts: not statically provable (indices are runtime data) --
  unverified, needs a hardware counter run.
- **s_load_b128 inside loop pc ranges**: gemv 4x (0x186b0-0x186c8), multi 4x
  (0x1a8d8, 0x1a8e0 at loop head; 0x1b430, 0x1b440 mid-loop with SGPR offset
  from a readfirstlane), ksplit 9 total. subagent source check says the
  descriptor loads live outside the j loops, so these are most likely
  cold-path (escape/refill) blocks inside the loop body pc range -- execution
  frequency unverified.
- **LDS fill at kernel head is well pipelined**: 4x `ds_store_b128` per
  thread at offsets 0/2048/4096/6144 with partial vmcnt(3..0) waits (multi
  0x1a428-0x1a44c, ksplit 0x1c224-0x1c248). no complaint here.
- **module byte amplification: 2.13x unique** (card: 1,775 B low-dynamic
  issued vs 834 B unique, lower bound -- only 160/418 packets have exact
  dynamic counts). card verdict PROVEN_HEADROOM with gate b (byte-amp) FAIL
  and a RE-FETCH/COALESCING LEAK flag. identified static contributors: the
  last-iteration redundant sm6 prefetch (strike 1), the u8 byte loads
  (strike 3), slc+dlc no-allocate on any re-read plane. spills = 0, hazards
  = 0 module-wide (gate d PASS).
- coalescing/alignment across lanes: plane loads use per-lane `voff` with
  SGPR base + immediate offsets (256 B plane stride = 64 lanes x 4 B, exactly
  cache-line aligned per the source comments at .loom 84/171) -- coalescing
  looks intentional and correct; no misaligned vector load found. the one
  `global_load_b128` in ksplit COL (0x1c7f4) is 16 B aligned per source
  (4148). not fully verified for all sites.

## 6. vgpr/sgpr/lds cliff autopsy (exact peaks and the variables causing them)

from report `pressure_rows` / `pressure_origin_rows` (scheduler model,
peak_point = schedule point):

- **decode**: vgpr peak 44 @ point 276 -- top live origins: block-arg `j`
  (11 units), const `vs` (6), `integer.shl` `rb_sh23` (5, .loom 818/1028),
  `select.mask` `vq` (5), `alignbit` `r` (4), LDS load `ne0` (4), add
  `d_esc` (4, .loom 3134). sgpr peak 32 @ 374. no cliff (16/16 waves).
- **gemv**: vgpr peak 52 @ 929 -- block-arg `acc` **18 units** (the dominant
  single value; the f32 accumulator vector kept live across the tile loop),
  load `orig_row` (5), const `vl` (5), add `rb_adj` (4), LDS `v` (4), bfe
  `r` (4). sgpr model peak 74 @ 210 (slice `n_dim` 18, load.u256 16,
  load.u128 `x0v` 16, const `c0` 7, cmp `is0` 6) vs 56 allocated. **LDS
  8,192 B is the binding constraint: 8 waves/simd; cut 1,024 B -> 9**
  (compiler model, card cross-check agrees).
- **multi**: vgpr peak 47 @ 1030 -- load `yo_i` (5, .loom 5170), add
  `slen_m1` (5), const `vl` (5), block-arg `vh` (5), LDS `v` (4), bfe `r`
  (4), shr `k0` (4). sgpr peak 40 @ 398 -- cmp `es` **10 units**, load.u256
  (8), load.u128 `x0v` (8, .loom 1063/1174 pattern), slice `x_v` (4).
- **ksplit**: vgpr peak 56 @ 586 -- block-arg `acc` (9), shl `b3` (8), bfe
  `r` (6), add `slen_m1` (5), const `vl` (5), slice `vba_lo` (4), load.u128
  `r` (4), LDS `v` (4). sgpr peak 42 @ 483 -- cmp `es` 10, load.u256 8,
  load.u128 `x0v` 8.
- wave32 vgpr pool is 1,536 with gran 24, so all four sit far from the vgpr
  cliff (nearest: ksplit at 54 used, cliff at 97). the `acc` block-argument
  living 9-18 units across the tile loop is the main vgpr consumer to attack
  if register pressure ever becomes binding after other edits.

## 7. ranked neon strike list (top 12, exact .loom lines -> expected cut)

ms estimates: static only, under the assumption set {k_dim = 4,096 -> 256
K16 tiles/layer, 72 layers, ~1.5 GHz, issue-bound at ~1 val/cycle/SIMD with
occupancy hiding memory latency}. treat as order-of-magnitude, unverified
until measured on hardware. instruction/byte/wait deltas are exact statics
from this artifact.

1. **kill the last-iteration redundant sm6 prefetch in multi and ksplit**
   (.loom multi 5346-5351; ksplit 5715-5721 and 5770-5776). `voff_nx` only
   clamps the address on the last iteration but the 3-plane slc+dlc load at
   5351/5720/5775 still executes and its result is yielded only for a
   nonexistent next iteration (subagent-verified dead work). guard the load
   with `has_nx`. cut per K-loop last iteration: 3 global loads + 2
   readfirstlane + 2 scalar adds + 1 wait + base recompute, in 3 code sites
   (multi 1, ksplit 2). also removes a byte-amp contributor.
2. **hoist the loop-invariant stream/sm6 base pointer out of the j loops**
   (multi: computed 5188, 5299-5307 but re-paid per call via raw helpers
   4197-4203/4228-4234 at call sites 5330/5349/5351; ksplit: 5551, 5628-5637,
   5666-5667 re-paid at 5691/5695/5718/5720/5754/5773/5775 via 4141-4147/
   4183-4189/4197-4203/4228-4234). change helper signatures to take the
   precomputed `reg<sgpr x2>` base. cut in multi main loop: up to ~20 of the
   26 readfirstlane + ~20 s_add_co/s_addc pairs per iteration (isa-verified
   CSE failure: same v18 readfirstlaned 3x). est: 40-60 valu/scalar ops per
   K16 tile in multi, similar in ksplit; ~1-3% of loop issue slots.
3. **merge the 4x global_load_u8 into 1x global_load_b32 + 3x v_bfe_u32**
   (decode COL base bytes .loom 3770-3773; isa 0x1743c-0x17454). cut: 3 load
   instructions, 3 wait points, ~4x sector traffic on that stream per
   iteration. small but free.
4. **halves the select count in the hot shk2 helpers** -- the single biggest
   lever against the 931 cndmask:
   - `sfc_shk2_tile16_v3` .loom 3474-3534 (10 selects, 278 static expansions
     in gemv): restructure the refill-carry muxes (q0_w0/n0-style) so the
     carry word is produced branchlessly instead of selected per quad.
   - `sfc_shk2_cold_q_novmem` .loom 3325-3331, 3348-3354, 3361-3367 (21
     selects in three 7-select cascades): blend with mask+or arithmetic or
     restructure the three-way need_pre/need_a/need_b cascade.
   - `sfc_shk2_tile16_exact_loop` .loom 3241-3246, 3253-3255 (9 selects of
     quad muxes): replace the qi-mux with per-quad parallel lanes or a
     shuffle.
   - `pair96_base` 4838 / `pair96_hi8_base` 4960 (1 select x 94 expansions
     each): hoist the usedA mux out of the unrolled copies.
   each select removed = 1 `v_cndmask_b32_e64` (8 B + 1 valu issue + 1 SGPR
   mask read). catching half the helper selects saves roughly 150-170
   cndmask in gemv, ~90 in multi, ~190 in ksplit per static body. est:
   largest single valu-side win, ~5-15% of hot-loop issue slots in
   multi/ksplit.
5. **emit select conditions as vector compares so cndmask can use the
   4-byte e32 encoding with vcc mask** (compiler-level, but the IR can hint
   it: write the condition as `vector<1xi32>` compare instead of scalar
   cmpi + select). currently 80/56/108 cmp-to-SGPR in gemv/multi/ksplit
   force 8-byte e64 cndmask and pin SGPR pairs. cut: 4 B x up to 931 =
   ~3.7 KB code, plus SGPR relief (gemv model peak 74 vs 56 allocated).
6. **fix the loop-entry full drains** (report reasons
   `loop_entry_derived_ssa_use` / `loop_entry_conservative_ssa_use`: decode
   block 1 node 101, multi block 3 node 265, ksplit block 5 node 316).
   restructure loop-carried values as explicit phis consumed with partial
   waits so the next-tile sm6 prefetch (multi 5351, ksplit 5720/5775)
   actually overlaps the current tile's tail. est: removes 2-4 full drains
   per loop iteration in multi/ksplit; unblocks strike 7.
7. **software-pipeline the dependent stream refill chain one level**
   (multi ~12, ksplit ~10 pointer-chase loads per loop iteration, each with
   vmcnt(0) -> v_lshrrev). the next load address is known right after the
   current extract; split refill into address-compute and load-issue phases
   (the `ri` refill loop at .loom 3186/4351 already does 2 -- extend the
   overlap across the quad structure). needs strike 6 first. est: converts
   up to half the vmcnt(0) full drains into partial waits; on a
   memory-latency-bound decode chain this is the difference between serial
   and 2x-overlapped refill.
8. **gemv occupancy: raise workgroup_size 64 -> 128** (.loom 3896-3898,
   grid.x halves; mirror multi's LUT fill at 5129-5141 which already does
   wg=128 with 4 fill iterations instead of gemv's 8 at 3929-3934). same
   8 KiB LDS then yields 16 waves/simd instead of 8 (compiler model:
   16 wg/CU x 4 waves). alternative: shrink the LUT to <= 4,096 B, but
   indices are assumed 0..2047 (.loom 3983-4006) so that needs a re-encoding
   -- not a drop-in. est: up to 2x gemv occupancy; the single biggest
   throughput lever for gemv specifically. **verify the row-mapping math
   before shipping** (each wg would cover 128 output rows).
9. **merge the loop-head vmcnt cascades** (multi 0x1a57c-0x1a5fc: 8 waits;
   ksplit 0x1c360-0x1c548: 10 waits) into fewer waits with higher counts.
   compiler-level; IR can help by grouping consumers. cut: ~6-8 issue slots
   + 24-32 B per loop head.
10. **replace 64-bit address arithmetic with 32-bit + immediate offsets**
    (isa: multi 5x v_lshlrev_b64 at 0x1a5a0-0x1a5e8, gemv 4x s_lshl_b64 at
    0x1856c-0x18604, ksplit 3x at 0x1c438-0x1c4d8, decode 4x at
    0x17990-0x179ac; source: i64 base_off64 at .loom 2999-3005, sh64 at
    4280-4288, *768 recompute at 3734-3736/4042-4044/4077-4079). plane
    offsets already fit in 12-bit immediates; keep the base in 32 bits with
    a carry fold. cut: ~2-3 instructions per b64 shift site.
11. **strength-reduce the per-tile sm6 address math to an induction
    offset** (decode 3734-3736, gemv 4042-4044/4077-4079: `grp_k16+j`
    64-bit cast + *768 per tile) -- a 768 B induction variable replaces the
    multiply; pairs with strike 2.
12. **gemv tanh/logistic legalization** (report math_legalization:
    `scalar.tanhf` -> 6 ops, `scalar.logisticf` -> 6 ops, twice each): if
    the activation is per-output-element, ~24 extra ops per element; check
    whether a cheaper recipe or fusing into the existing exp2 path wins.
    smallest item; verify where the activation actually runs first.

## 8. verification log

- compile rc=0 x3 (one determinism re-run), empty stderr, peak rss 48,340 kB.
- `llvm-objdump -d` rc=0, 19,064 lines; second artifact's instruction stream
  diff-clean vs first.
- `llvm-readelf --notes` rc=0 (902 lines): wavefront_size=32 confirmed for
  all four targets; sgpr/vgpr counts match the report residency rows.
- `loom-compile-report show` rc=0; `suggest` rc=0 (5 investigations / 853
  matches; top: lds_ssa_use_serialization, residency_cliff lds x6,
  nondefault_wave_size x6, reduce_expansion source_to_low 827 matches,
  math_legalization 12).
- `loom_kernel_card.py` rc=0 on report+notes (308 lines); lds cliff
  cross-check vs compiler residency rows: agree for all four targets.
- census scripts rc=0; loop detection resolved 100% of branch targets
  (0 unresolved in all four kernels after fix).
- subagent source census spot-checked: gemv launch config (3896-3898), LUT
  fill loops (3929-3934), sm6 raw helper (2904-2917), clamp selects
  (2961/2973/2987) all verified line-exact against the file.
- stray processes: verified 0 at end of run (see final check below).

## 9. not exercised / unverified

- no hardware run: every ms/throughput estimate is static; no GPU counters
  (bank conflicts, actual stall cycles, achieved GB/s) were measured --
  cpu-only hard rule.
- LDS bank-conflict behavior of the 16-per-tile ds_load_b32 lookups:
  data-dependent indices, not statically provable.
- execution frequency of the s_load_b128 sites inside loop pc ranges
  (assumed cold-path; not proven).
- whether any slc+dlc plane is actually re-read at runtime (replay paths
  exist in source; frequency unknown).
- gemv wg=128 row-mapping correctness (strike 8) -- math not re-derived here.
- the 258/418 report packets with unknown dynamic byte counts (byte-amp
  2.13x is a lower bound).
- runtime paths not compiled here: the w64 helper layer (sfc_ld_sm6_*_raw at
  .loom 85-210 has zero call paths into the four w32 targets), the other six
  kernels in the artifact (rans11/zld64/huf2x/bpl_k3) were censused but not
  deep-dived.
