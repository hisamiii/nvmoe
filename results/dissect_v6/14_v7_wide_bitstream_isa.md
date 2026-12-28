# forensic disassembly hunt 14: why `penumbra_screen_w` hits 239 gb/s while `shk2_multi` stalls at 200.7 gb/s and `huf_w1` at ~150 gb/s (v7 bitstream isa spec)

mission: pure forensics on commit `b33e25d`, real `llvm-objdump -d` side-by-side of
`nc16_penumbra_screen_w` (`nc16_penumbra_lmhead.loom`), `nc16_v6_shk2_multi`
(`nc16_sfc_bf16.loom`), `nc16_k1_huf_pair_w1_batch` (`nc16_sfc_mxfp4.loom`) at the
exact amdgpu instruction level, plus the v7 lossless bitstream layout spec derived
from the isa evidence.

all runtime throughput numbers (239 / 200.7 / 207.9 / ~150 gb/s, 11.89 ms,
2,425 mb, 2.39 ms, 2.48 ms, k=1 28.89 ms) are from the #1019 mission brief on live
gfx1151 silicon at `b33e25d`. they are NOT re-measured here: cpu-only by hard rule,
no /dev/kfd, no /dev/accel/accel0 touched, `HIP_VISIBLE_DEVICES=""`,
`ROCR_VISIBLE_DEVICES=""`. every isa claim below is read directly from the compiled
artifacts; everything modeled is marked as model; everything unchecked is marked
unverified.

## 0. environment and compliance

- scratch: `/tmp/dissect_v6/14/` only. no tracked repo file edited, no
  `git commit`/`git checkout` run. the only repo write is this report.
- sources extracted with `git show b33e25d:kernels/gpu/<file>.loom`:
  `nc16_penumbra_lmhead.loom` 1,644 lines / 80,153 b; `nc16_sfc_bf16.loom`
  5,807 lines / 298,449 b; `nc16_sfc_mxfp4.loom` 5,919 lines / 299,989 b.
  `loom_kernel_card.py` (2,456 lines) extracted from `46adfee` as in hunt 01.
- compiles (3 runs, strictly sequential, one file at a time, `nice -n 19`,
  `OMP_NUM_THREADS=1`, cpu-only env), all rc=0, empty stderr:
  `/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile <file>
  --target=amdgpu:gfx1151 --compile-report=details --output=<name>.hsaco`.
  artifacts: `penumbra.hsaco` 34,464 b; `bf16.hsaco` 132,904 b (byte-size
  identical to hunt 01's `071000c` build, and `nc16_v6_shk2_multi` disassembles
  to the same 1,329 insns / 7,436 code b as hunt 01 table 1, so the multi kernel
  did not change between `071000c` and `b33e25d`); `mxfp4.hsaco` 84,184 b.
  reports: 8,511,502 / 36,380,847 / 19,547,622 b json.
- peak rss spot checks (0.2 s tree-walk sampling of the compiler process tree;
  may miss short-lived grandchildren): penumbra compile 20,676 kb; bf16 compile
  (largest input) 36,744 kb. both far under the 0.6 gib cap. hunt 01 measured
  47 mib on the identical bf16 source with finer sampling.
- disassembly: `/usr/lib/llvm/23/bin/llvm-objdump -d`, rc=0 all three:
  3,597 / 19,064 / 9,959 lines. no debug sections, so isa-to-source mapping was
  done via address computation tracing plus the `.loom` source.
- analysis scripts (all in `/tmp/dissect_v6/14/`, all rc=0): `census.py`
  (per-kernel instruction/width/waitcnt census), `loops.py` (backward-branch loop
  detection via signed instruction-relative branch immediates),
  `mlp.py` (waitcnt-segmented load-in-flight analysis), `card_extract.py`
  (occupancy/resources from `loom_kernel_card.py --json` on the detail reports).

## 1. kernel inventory and occupancy (gfx1151, all wave32, from compile report model)

| kernel | code b | insns | wg | grid | vgpr | sgpr | lds b | waves/simd | limiting |
|---|---|---|---|---|---|---|---|---|---|
| `nc16_penumbra_screen_w` | 2,400 | 449 | 64 | (n_shards, n_tokens, 1) | 48 | 60 | 776 | 16/16 (100%) | max_waves |
| `nc16_v6_shk2_multi` | 7,436 | 1,329 | 128 | (n_wg_x, 1, 1) | 47 | 36 | 8,192 | 16/16 (100%) | max_waves |
| `nc16_k1_huf_pair_w1_batch` | 2,860 | 538 | 256 | (16, n_items, 1) | 30 | 40 | 16,384 | 16/16 (100%) | max_waves |

**occupancy is identical (100%) across all three. it is not the cause of the
40-90 gb/s gap.** the wave32 vgpr pool cliff is 48 vgpr/lane (1,536 pool / 32
lanes at 16 waves): `shk2_multi` sits at 47/48, one register from the cliff.

compiler byte_amp model (module-wide, lower bound, coverage caveat from the
card): bf16 module flagged `RE-FETCH / COALESCING LEAK (2.13x unique bytes)`;
mxfp4 module flagged `(1.20x)`; penumbra module ratio 0.10 not flagged but with
only 2.4% dynamic coverage (weak evidence either way).

## 2. side-by-side vmem anatomy (the core table)

bytes per vmem instruction per wave32 at full coalescing = width x 32 lanes:

| width | bytes/lane | bytes/wave32/insn | vs penumbra b128 |
|---|---|---|---|
| `global_load_b128` | 16 | 512 | 1x (reference) |
| `global_load_b64` | 8 | 256 | 2x narrower |
| `global_load_b32` | 4 | 128 | 4x narrower |
| `global_load_u16` / `d16_b16` | 2 | 64 | 8x narrower |
| `global_load_u8` | 1 | 32 | 16x narrower |

| factor | `penumbra_screen_w` (239 gb/s) | `shk2_multi` (200.7 gb/s) | `huf_w1_batch` (~150 gb/s) |
|---|---|---|---|
| dominant stream load | 4x `b128` per iteration | 7x `b32` per j-iter (4x s1 + 3x sm6) | 2x `u16` per 32-bit refill word |
| bytes/wave32/insn (coalesced) | 512 | 128 | 64 |
| lane address pattern | fixed stride 16 b (`tid<<4`) | s1: per-lane data-dependent `pos<<2` (gather); sm6: fixed stride 4 b | per-lane data-dependent `pos<<1` (gather) |
| coalescing | perfect 512 b contiguous per insn, every iteration | sm6 perfect 128 b; s1 divergent gather, up to 32 distinct 32 b sectors per insn | 64 b contiguous only at refill-round granularity; diverges over time |
| MLP (loads in flight before drain) | 5 (4x b128 + 1x d16_b16) = 2,112 b | mostly 1 (16x `vmcnt(0)` full drains in hot loop); one 5-load sw-prefetch burst ending `vmcnt(4)` | 2 (u16 pair) = 128 b |
| cache bits on stream loads | `slc=1 dlc=1` | `slc=1` only | `slc=1 dlc=1` |
| static global load census | 6x b128, 1x d16_b16, 1x b32 | 35x b32, 4x b128, 3x u16, 1x u8 | 9x u16, 1x b128, 1x b32, 1x u8 |
| waitcnts (whole kernel) | 25 (7x `vmcnt(0)`) | 43 (**16x `vmcnt(0)`**) | 21 (7x `vmcnt(0)`) |
| x/activation path | SMEM `s_load_b128` broadcast (9x static) | SMEM `s_load_b128` broadcast | SMEM broadcast (wave-uniform indices) |
| LUT staging (kernel head) | none (776 b LDS only) | 4x b128/thread, 8 kib, no cache bits (l2 absorbs cross-wg dup) | 1x b128/thread, 4 kib packed -> 16 kib LDS, no cache bits |

## 3. `nc16_penumbra_screen_w` isa autopsy (the 239 gb/s reference)

kernel base 0x3b00, size 0x960. hot loop at +0x33c (230 insns, outer) with the
weight burst inside. per (group g, block b) iteration, per workgroup (64 threads
= 2 waves):

- weight stream (q4 nibbles, 4 kib contiguous per (g,b) block = 64 rows x 64 b):
  at +0x390 `v_lshlrev_b32_e32 v14, 4, v0` builds `v14 = tid<<4` (fixed 16 b lane
  stride), then four back-to-back loads at +0x3c8/+0x3d0/+0x3d8/+0x3e0:
  ```
  +0x3c8  DC5EA000 1014000E  global_load_b128 v[16:19], v14, s[20:21] slc dlc
  +0x3d0  DC5EA400 1414000E  global_load_b128 v[20:23], v14, s[20:21] offset:1024 slc dlc
  +0x3d8  DC5EA800 1814000E  global_load_b128 v[24:27], v14, s[20:21] offset:2048 slc dlc
  +0x3e0  DC5EAC00 0C14000E  global_load_b128 v[12:15], v14, s[20:21] offset:3072 slc dlc
  ```
  source: `nc16_pen_ld_q4_4x_slc_raw` (.loom 43-58), block layout
  `[quarter q][row r][16 b]` with `addr = blk_base + q*1024 + r*16`. each wave32
  instruction moves 512 b fully contiguous; the 4 instructions cover 2 kib per
  wave / 4 kib per workgroup, all issued before any waitcnt.
- scale stream (f16, `[g][b][64]`): +0x3a8 `global_load_d16_b16 v10, v10,
  s[12:13]` with lane stride 2 b (addr = base + (g*n_blk+b)*128 + tid*2), 64 b
  per wave32, coalesced.
- MLP proof: `mlp.py` segment analysis shows all 5 loads (1x d16_b16 + 4x b128)
  in one segment ending at a single `s_waitcnt vmcnt(0)`: **2,112 b in flight per
  wave32 per iteration**, then full drain. the x activations never appear as
  vmem: they are wave-uniform and lowered to SMEM `s_load_b128` (9x static),
  one broadcast request per wave instead of 32.
- cache bits: `slc=1 dlc=1` on the weight burst (streaming, read-once, no cache
  pollution). the two kernel-head b128 loads (+0x3b8/+0x3c0, x and inv_d) carry
  no cache bits.
- grid (n_shards, n_tokens): each workgroup streams large contiguous 4 kib runs;
  with the usual 256 b channel interleave (unverified, bios-dependent) a 4 kib
  run spans 16 interleave units = 2 full sweeps across 8 lpddr5x channels,
  perfectly balanceable.

## 4. `nc16_v6_shk2_multi` isa autopsy (the 200.7 gb/s stall)

kernel base 0x1a300, size 0x1d0c. hot loop at +0x5c4 (1,037 insns; contains
nested 43-insn epilogue loops). per j (k16 tile) iteration, per wave32:

- s1 bitstream (main shannon code, per-row sequential): loaded as **b32 pairs**
  via `sfc_shk2_ld_u32_pair_base_raw` (.loom 4194-4212): word A at `pos*4 + 0`,
  word B at `pos*4 + 256` (2-plane 256 b stagger), `slc=1`. called 2x per j
  (wA/wB at pos, wC/wD at npos) = 4x b32 per j. address proof from disassembly:
  +0x1110 `v_min_u32_e32 v8, v4, v5` (per-lane clamped pos), +0x113c
  `v_lshlrev_b32_e32 v8, 2, v8` (v8 = pos<<2, per-lane), +0x1154/+0x1158
  `v_readfirstlane_b32` (wave-uniform base), +0x1160/+0x1164 scalar base add,
  then:
  ```
  +0x1168  DC528000 0B120008  global_load_b32 v11, v8, s[18:19] slc
  +0x1170  DC528100 08120008  global_load_b32 v8, v8, s[18:19] offset:256 slc
  ```
  **per-lane vaddr + scalar base = divergent gather.** pos starts coalesced
  (`init_pos = gb_i + lane_i`) but advances by each lane's own decoded symbol
  lengths, so lanes diverge over time; each b32 gather can touch up to 32
  distinct 32 b sectors = up to 1,024 b of dram traffic for 128 b useful (8x
  sector amplification, model; exact spread is runtime-data-dependent).
- sm6 stream (6-bit scale/min, 96 bit per row per k16 = 12 b): loaded as
  **3x b32** via `sfc_shk2_ld_sm6_hoisted_raw` (.loom 4225-4239) at
  `voff = lane*4 + j*768` with offsets 0/256/512, `slc=1`:
  ```
  +0x11a4  DC528000 1C10000C  global_load_b32 v28, v12, s[16:17] slc
  +0x11ac  DC528100 1D10000C  global_load_b32 v29, v12, s[16:17] offset:256 slc
  +0x11b4  DC528200 1E10000C  global_load_b32 v30, v12, s[16:17] offset:512 slc
  ```
  lane stride is a fixed 4 b, so each instruction is fully coalesced (128 b per
  wave32); the 256 b word-plane stagger spreads consecutive words across dram
  banks. together the 2 waves of a half-workgroup cover the full 768 b tile per
  j. **sm6 is already coalesced; its gap vs penumbra is width (128 vs 512 b per
  insn) and MLP, not sector waste.**
- one-time init loads (per kernel, divergent): 3x u16 init_st at `row*6+{0,2,4}`,
  1x u32 orig at `row*4`, 1x u32 gb at `loc_grp*4` (uniform per half-wg), 1x u8
  rbu at `row` (.loom 5233-5278; dis +0x16c..+0x428 region).
- MLP proof: `mlp.py` on the hot loop: 19 waitcnts, **16 of them `vmcnt(0)` full
  drains**, and the load segments are almost all exactly 1 load followed by a
  full drain (segments at +0x990, +0xa30, +0xcc8, +0xf38, +0x1098, +0x1520,
  +0x15c0, +0x1858, +0x1ac8, +0x1c28). the single exception is the sw-pipelined
  prefetch burst at +0x1168..+0x11b4 (2x s1 pair + 3x sm6 triple for tile j+1,
  5 loads back-to-back) ending at `vmcnt(4)` (4 allowed outstanding). so the
  steady-state consumption path runs at **MLP 1**: one 128 b load in flight per
  wave, then wait for dram.
- x activations: wave-uniform (j in sgpr), lowered to SMEM `s_load_b128`
  (visible at +0x1130/+0x1140), same broadcast path as penumbra. not a
  differentiator.
- LUT staging: 4x b128 per thread at kernel head (8 kib into LDS), no cache
  bits, so the per-tensor LUT shared by all wgs is l2-absorbed. one-time.

## 5. `nc16_k1_huf_pair_w1_batch` isa autopsy (the ~150 gb/s stall)

kernel base 0x10e00, size 0xb2c. hot loop at +0x5dc (204 insns; the %b x %q
decode nest). grid (16, n_items), wg=256 = 8 waves = 4 sub-groups of 64 lanes.

- huffman bitstream: each 32-bit refill word is assembled from **2 separate u16
  loads 128 b apart** via `m32_ld_u16_2_base_nt_raw` (.loom 4810-4824):
  `w = u16[pos*2] | u16[pos*2 + 128] << 16`, `slc=1 dlc=1`. address proof:
  +0x688 `v_lshlrev_b32_e32 v17, 1, v17` (v17 = pos<<1, per-lane), readfirstlane
  base, then:
  ```
  +0x6ac  DC4AA080 130A0011  global_load_u16 v19, v17, s[10:11] offset:128 slc dlc
  +0x6b4  DC4AA000 110A0011  global_load_u16 v17, v17, s[10:11] slc dlc
  ```
  so one 32-bit word per lane costs **2 vmem instructions moving 64 b each per
  wave32** (2 b/lane). per useful byte that is 8x the instruction count of
  penumbra's b128 (the mission's "8x transaction amplification", confirmed at
  the isa level). pos is per-lane data-dependent (`pos0 = rel_gb_i + lane_i`,
  advancing by 128 u16 units = 256 b per refill per lane), so the pair
  degenerates from coalesced (2 b lane stride at round start) to a scattered
  gather as lanes' decode rates diverge.
- refill cadence: `m32_refill96_u16_base` (.loom 5060-5110) gates the refill on
  `kernel.subgroup.vote.any(ba < 32)`: when any lane in the wave needs bits,
  **all 32 lanes issue the u16 pair load**, each at its own clamped `rp`
  (needing lanes at pos+128, others re-reading their old pos). with `slc=1
  dlc=1` (full cache bypass per amd isa reference semantics, not measured here)
  those duplicate re-reads go to dram again: pure waste traffic proportional to
  the lane-rate spread.
- scale stream: 1x `global_load_u8` per b iteration at
  `sc_v[slot, grp, b, lane]` (lane stride 1 b, 32 b per wave32, coalesced but
  minimal width); 24 b iterations per row-group.
- MLP proof: hot loop waitcnts are 7x `vmcnt(0)` + 2x `vmcnt(1)`; load segments
  hold at most 2 loads (the u16 pair) = **128 b in flight per wave32** before
  drain. vs penumbra's 2,112 b: 16.5x less bytes in flight per wave.
- LUT staging: 1x b128 per thread at head (`m32_expand_lut_b64_w256_base`, .loom
  4953+), 4 kib packed expanded to 16 kib LDS (2048x2xi32), no cache bits, l2
  absorbs the 16x cross-wg duplication per item. one-time.

## 6. exact cache-bit encoding (empirical decode from the b33e25d artifacts)

isolated by xoring same-width loads with and without cache bits (all values are
the first printed dword of the 64-bit instruction; second dword carries
vdata[31:24], saddr[23:16], vaddr[7:0]):

| pair | without bits | with bits | xor | conclusion |
|---|---|---|---|---|
| b32 | `DC520000` | `DC528000` (slc) | 0x8000 | **slc = dword0 bit 15** |
| b128 | `DC5E0000` | `DC5EA000` (slc dlc) | 0xA000 | **dlc = dword0 bit 13** (bit 15 = slc) |
| u16 | `DC4A0000` | `DC4AA000` (slc dlc) | 0xA000 | confirms bits 15 + 13 |

full dword0 decode (all samples): [31:26] = 0b110111 major; [25:18] = op
(u8 = 0x10, u16 = 0x12, b32 = 0x14, b128 = 0x17, d16_b16 = 0x20); [17] = 1 and
[16] = 0 in every saddr global sample (fixed flag, meaning unverified); [15] =
slc; [14] = 0 in all samples (candidate glc, **not exercised**); [13] = dlc;
[12] = 0 in all samples (not exercised); [11:0] = byte offset (verified against
offsets 128/256/512/1024/2048/3072 across b32/b128/u16 forms). cache-bit
semantics (slc = bypass l2 allocate, dlc = bypass l1) are per the amd isa
reference, **not measured on silicon here**.

## 7. root cause ranking (why 239 vs 200.7 vs ~150, and why zero alu does not help)

1. **load width** (isa-provable): 512 vs 128 vs 64 b per vmem instruction per
   wave32. per useful byte, shk2 issues 4x and huf 8x the vmem instructions of
   penumbra. the vmem issue path and the l1 request queue see 4-8x more
   requests for the same bytes.
2. **address divergence** (isa-provable address computation; sector counts
   modeled): penumbra's weight stream is fixed-stride dense (q4, fixed 128
   weights per row per block), so every iteration is perfectly coalesced. shk2's
   s1 and huf's stream are per-row variable-length bitstreams: per-lane
   data-dependent `pos` turns each narrow load into a gather touching up to 32
   distinct 32 b sectors (up to 8x dram amplification for b32, 16x for u16 vs
   useful bytes; model, runtime-dependent spread).
3. **MLP** (isa-provable waitcnt map): penumbra keeps 5 loads / 2,112 b in
   flight per wave per iteration; shk2 steady-state runs MLP 1 (16 full
   `vmcnt(0)` drains in the hot loop) with one 5-load prefetch burst; huf runs
   MLP 2 / 128 b. at ~300-500 ns dram+fabric round trip (typical lpddr5x value,
   unverified), bytes-in-flight per wave is the per-wave bandwidth ceiling:
   penumbra's is ~16x shk2's and ~16x huf's.
4. **cache bits** (isa-provable bits, reference semantics): penumbra and huf use
   `slc+dlc` full bypass on read-once streams (no pollution, but huf's
   vote-any duplicate re-reads are then uncached waste); shk2 uses `slc` only,
   so l1 can still absorb some gather re-reads. second-order vs items 1-3.
5. **occupancy: not a cause** (compile report): all three at 16/16 waves/simd.
6. **grid fill** (parametric, exact #1019 k=1 grids unverified): #613 used 192
   wgs for the shk2 benchmark = 768 waves against 2,560 wave slots (40 cus x 4
   simd x 16 waves), ~30% fill; combined with MLP 1 that starves latency hiding.
   penumbra's grid (n_shards x tokens) with MLP 5 keeps ~5x more requests in
   flight per wave at similar fill.

**why the #1019 zero-alu ablations did not move the needle** (200.7 -> 207.9 gb/s
with bank stagger for shk2; 2.39 -> 2.48 ms zero-alu for huf, i.e. slightly
worse): the critical path is the vmem request stream (width x divergence x MLP),
not valu. removing alu removes nothing from the memory critical path; for huf it
even removed address/prefetch alu that was overlapping memory, hence the small
regression. this is fully consistent with the isa evidence above and is the
strongest proof that the gap is memory-anatomy, not compute.

## 8. v7 lossless bitstream layout spec (zero extra information bits)

the unifying principle, proven by the penumbra reference: **a stream hits near
peak dram only when every vmem instruction is (a) b128-wide, (b) fully
coalesced across the wave, and (c) issued in bursts of >= 4 before any drain.
variable-length per-row codes violate (b) because lanes' read cursors diverge;
the fix is to make refill a sub-group-synchronous round over a transposed
row-major record layout, with per-lane register buffering absorbing the rate
spread.** the bit sequence of every row is unchanged: zero extra information
bits per weight, bit-exact decode. the only physical overhead is <= 15 b of
zero tail padding per row per stream (information content unchanged; avoidable
with a scalar tail path if desired).

### 8.1 shk2 s1 stream: b128 4-word refill (replaces 2x b32 divergent pairs)

- physical layout: row-major 16 b records, transposed word groups, exactly the
  penumbra q4 block pattern: record k of row r at
  `s1_base + k*1024 + r*16` (64 rows per 1 kib group; record = row r's words
  4k..4k+3 contiguous). the packer transposes each row's existing u32 word
  sequence into `[word-group k][row r][word j]` order; per-row bit sequence
  identical.
- refill: one `global_load_b128` per lane per round at
  `s1_base + k*1024 + r*16`, `slc=1` (keep l1 for clamp re-reads) -> 512 b
  coalesced per wave32, 1 kib per 64-lane sub-group per round. replaces the
  current 2x b32 at `pos*4 + {0,256}` per pair-step: 4x fewer instructions per
  byte and no gather (all lanes read the same record index k).
- cadence: sub-group lockstep rounds. extend the existing vote mechanism from
  wave-level (`kernel.subgroup.vote.any`, used by huf today) to sub-group level
  (64 lanes, via lds ballot + barrier or workgroup vote): all 64 lanes advance
  the record cursor k together each round; per-lane bit accumulator extended to
  hold the 128 refill bits plus residual (today: 96-bit accumulator b0/b1/b2 +
  ba). lanes that consume slower buffer more; lanes that finish early clamp
  (existing `slen_m65`-style clamp) and idle.
- vgpr cost and the cliff (first-order constraint): +4 vgpr/lane for the
  128-bit refill group. `shk2_multi` is at 47/48 vgpr (wave32 16-wave cliff at
  48), so it cannot absorb +4 without dropping to 12 waves/simd (75%). options,
  in order of preference: (a) lds-backed refill buffer (ds_load_b128 from a
  per-lane lds slot; the 8 kib lut allocation can share), (b) shrink the
  accumulator (128 refill + 64 residual = 6 vgpr total vs today's ~4, net +2,
  still over), (c) accept 12 waves/simd with MLP 4 (12 waves x 4 in flight may
  still beat 16 waves x 1). must be resolved in implementation; not exercised
  here.

### 8.2 shk2 sm6 stream: keep bank-staggered word-planes, fix MLP by unrolling

- sm6 is already fully coalesced (3x b32 at `lane*4 + {0,256,512}`, 128 b per
  insn, 256 b plane stagger spreads words across dram banks). its content is
  96 bit per row per k16; 12 b does not divide 16 b, so **no zero-extra-bits
  b128 widening exists**: a 4-tile 48 b row-major record read as 3x b128 at
  48 b lane stride was evaluated and rejected by address arithmetic (32 lanes x
  16 b at 48 b stride spans 49 x 32 b sectors = 1,568 b dram per 512 b useful,
  3.06x amplification). do not do this.
- v7 win for sm6: unroll the j loop by 4 tiles and issue all 12 sm6 b32 loads
  (4 tiles x 3 planes) back-to-back before consuming tile 0, paired with the s1
  b128 refill burst: total MLP 4-8 per iteration instead of 1. zero layout
  change, zero extra bits.

### 8.3 huf_pair w1 stream: b128 (or b64) widened packing (eliminates the u16 8x amplification)

- current: 32-bit refill word = 2x `global_load_u16` at `pos*2` and `pos*2+128`
  (64 b per wave32 per insn, `slc=1 dlc=1`, divergent pos, vote-any duplicate
  re-reads uncached).
- v7 layout: same row-major 16 b record transposition as 8.1: record k of row r
  at `st_base + k*1024 + r*16`; refill = **one `global_load_b128` per lane per
  sub-group lockstep round** (512 b per wave32 per insn). instructions per
  useful byte drop 8x vs the u16 pair (1 insn per 512 b vs 2 insns per 128 b),
  exactly eliminating the mission's 8x transaction amplification. per-row
  huffman bit sequence unchanged: zero extra information bits; <= 15 b tail pad
  per row.
- lower-vgpr variant: 8 b records (2 words) with 2x `global_load_b64` per round
  (256 b per wave32 per insn, 4x reduction, +2 vgpr). spec both; b128 preferred
  for w1 since `huf_w1_batch` sits at 30/48 vgpr (+4 -> 34, safely under the
  cliff).
- cadence: extend today's wave-level `vote.any` refill to sub-group-level
  lockstep (64 lanes) so all lanes read the same record index (coalescing
  holds); non-needing lanes buffer in registers instead of re-reading, which
  also deletes the current duplicate uncached dram traffic.
- w2_rm / w2_zskip: same transposition pattern applies to their stream loads
  (they use the `m32_ld_c2_*` / u16 helpers); **not disassembled in this run**
  (out of the 3-file scope), marked not exercised.

### 8.4 expected request anatomy after v7 (target state)

| factor | penumbra today | shk2 v7 | huf v7 |
|---|---|---|---|
| stream load width | b128 | b128 (s1) + b32 (sm6) | b128 (or b64) |
| bytes/wave32/insn | 512 | 512 (s1) / 128 (sm6) | 512 (or 256) |
| coalescing | perfect | perfect at lockstep rounds | perfect at lockstep rounds |
| MLP | 5 | 4-8 (unrolled bursts) | 4+ (burst refill) |
| residual loss vs penumbra | none | lockstep sync + tail read-ahead + vgpr tradeoff | lockstep sync + tail read-ahead |

## 9. projected k=1 ms/tok at 235 gb/s

given (from #1019 brief, not re-measured): k=1 total 28.89 ms; `shk2_multi`
11.89 ms / 2,425 mb at 200.7 gb/s; `huf_w1` 2.39 ms at ~150 gb/s (~358 mb
implied). note: 2,425 mb / 11.89 ms = 204.0 gb/s arithmetically, so the brief's
200.7 gb/s and its ms/mb pair do not perfectly reconcile (p50 vs min mix,
unverified); both projection methods are shown.

| stage | today | at 235 gb/s (ratio method) | at 235 gb/s (bytes method) | saved |
|---|---|---|---|---|
| `shk2_multi` | 11.89 ms | 11.89 x 200.7/235 = 10.16 ms | 2,425/235 = 10.32 ms | 1.57-1.74 ms |
| `huf_w1` | 2.39 ms | 2.39 x 150/235 = 1.53 ms | 358/235 = 1.52 ms | 0.86-0.87 ms |
| subtotal | 14.28 ms | 11.69-11.85 ms | | 2.43-2.61 ms |

- k=1 projection from these two stages alone: **28.89 -> ~26.3-26.5 ms**.
- the mission's ~23.5 ms target needs a further ~2.8-3.0 ms from `ksplit` +
  `huf_w2/w2_rm` + other stages; their per-stage ms were not in the brief and
  not in the repo, so they are **not exercised** here. formula per memory-bound
  stage: `new_ms = old_ms x old_gbps / 235`.
- feasibility anchor: 235 gb/s = 94% of the 250 gb/s peak; `penumbra_screen_w`
  sustains 239 gb/s (95.6%) on the same silicon with exactly the request
  anatomy section 8 targets (coalesced b128, slc+dlc, MLP >= 4, 100% occupancy),
  so 235 is physically credible for v7 if the lockstep/buffering overheads stay
  small. residual risks: sub-group sync cost, tail read-ahead waste, and the
  shk2 vgpr cliff tradeoff (8.1).

## 10. verification checklist (all run, all rc=0)

- [x] 3 sources extracted from `b33e25d` (line/byte counts in section 0)
- [x] 3 sequential cpu-only compiles, `nice -n 19`, `OMP_NUM_THREADS=1`,
  `HIP_VISIBLE_DEVICES=""` `ROCR_VISIBLE_DEVICES=""`, rc=0, empty stderr
- [x] peak rss spot checks 20,676 kb (penumbra) / 36,744 kb (bf16) <= 0.6 gib
- [x] 3 `llvm-objdump -d` disassemblies rc=0 (3,597 / 19,064 / 9,959 lines)
- [x] per-kernel census, loop detection, MLP segmentation scripts rc=0
  (outputs in `/tmp/dissect_v6/14/census.json`, `loops.json`)
- [x] `loom_kernel_card.py --json` on all 3 detail reports rc=0 (occupancy,
  byte_amp, hotspot rows extracted)
- [x] cache-bit encoding isolated by xor (section 6)
- [x] address-computation tracing for every hot-loop load (sections 3-5)
- [x] no tracked repo file modified; no git commit/checkout; scratch only in
  `/tmp/dissect_v6/14/`
- [ ] live silicon re-measurement: not possible under the cpu-only hard rule
- [ ] 0 stray processes: verified at report time (see final report line)

## 11. not exercised

live gpu runs of any kind; `#1019` throughput numbers (taken from the brief,
not re-measured); exact dram sector counts per gather (runtime-data-dependent,
modeled only); cache-bit semantics on silicon (amd reference only); dword0 bit
14 and bit 12 identity; sm6 b128 widening (evaluated and rejected by address
arithmetic, not built); the v7 layouts themselves (spec only, no code written,
no compile, no benchmark); `nc16_v6_shk2_ksplit`, `nc16_k1_huf_pair_w2_zskip_batch`
and all w2 variants (outside the 3-file scope); ksplit/w2 per-stage ms for the
23.5 ms target; exact #1019 k=1 grid sizes and dram channel interleave
granularity; w2_rm/w2_zskip stream load anatomy.
