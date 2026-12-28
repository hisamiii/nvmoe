# forensic disassembly and ir hunt 05: xdna2 npu aie2p vliw schedule, memtile dma, and the unwired `gen_4k_w2_hcwr_fuse.py`

mission: pure forensics on the xdna2 npu (aie2p, strix halo) kernels, generators, and
`runtime/npu_zero_cpu_ring.cc` at `f59f5a1`, plus the leak documents at `d651acc`.
five hunt items: (1) exact wiring forensics for `gen_4k_w2_hcwr_fuse.py`,
(2) line-by-line dissection of the router top-10 in `gen_4k_aux_fused.py:484-508`
and a bit-exact fix design, (3) aie2p vliw + memtile dma autopsy across dense gemm,
moe gemm, `fused_hcwr`, and `hc_aux` (16 of 32 tiles), (4) ring submission / host-npu
sync overhead audit, (5) a ranked strike list with predicted ms and bit-exact gates.

all runtime throughput numbers are NOT re-measured here: cpu-only by hard rule,
no `/dev/kfd`, no `/dev/accel/accel0` touched (both exist on this box),
`HIP_VISIBLE_DEVICES=""` `ROCR_VISIBLE_DEVICES=""` on every command. every claim
below is (a) read directly from source at the cited commit, (b) from the compiler's
own `--compile-report` model (loom-main toolchain), (c) from dumped telemetry jsons,
or (d) marked unverified. ms estimates are document claims or static estimates under
stated assumptions, not measurements.

## 0. environment and compliance

- commits: `f59f5a1` = 2026-12-26 17:51:35 +0100 "feat(v6): port npu_zero_cpu_ring to
  v6.nc16 + fd-isolated pure-npu prefill -> gpu v6 decode bridge" (parent `071000c`);
  `d651acc` = 2026-12-26 16:08:28 +0100 "research(npu): dissect the 2,182 ms solo-npu
  prefill leak on 5050fd4". the two are on divergent branches (neither is ancestor of
  the other); no git remotes. worktree head is `ee6c758` on main with untracked
  `results/` etc. ring sizes: `f59f5a1` `runtime/npu_zero_cpu_ring.cc` 2,113 lines /
  84,551 B, `.h` 250 lines; `d651acc` ring 1,827 lines / 72,090 B; blueprint 616 lines.
- scratch: `/tmp/dissect_v6/05/` only. no tracked repo file edited, no
  `git commit`/`git checkout` run. the only repo write is this report
  (`results/` is untracked).
- toolchain: working compiler is loom-main
  `/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile`
  (the one the repo tests use, `tests/test_npu_100tf_mxfp4.py:32-33`), target
  `--target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11` (bare `amd.xdna.aie2p` is
  rejected: "must use family:selector syntax"). docs confirm compilation needs no
  attached npu. the loom-0.3 build was tried and rejected: it fails checked-in kernels
  with inline-policy conflicts and produces different codegen (mxfp4_unpack 4,864 instr
  / 24,608 deps on loom-0.3 vs 4,576 / 10,720 on loom-main). all conclusions below use
  loom-main only.
- resource discipline: every command `nice -n 19`, `OMP_NUM_THREADS=1`, compiles
  sequential (1 file at a time), peak rss capped at 614,400 KiB via a /proc VmHWM
  sampler-killer (a `ulimit -v` cap was tried first and rejected: it causes spurious
  `RESOURCE_EXHAUSTED; libc allocator failed` on big kernels because it caps address
  space, not rss). generation peak rss <= 4.9 MiB; compile peaks listed in section 6.
- subagents: `ringaudit` (ring audit) delivered and was spot-verified against source;
  `docscan` (document mining) delivered late (~1h50m) and its citations were
  re-verified first-hand with line-level `sed`/`grep` where used below.

## 1. wiring forensics for `gen_4k_w2_hcwr_fuse.py`

### 1.1 is the generator complete?

yes as a generator, no as a wired kernel. `kernels/npu/gen_4k_w2_hcwr_fuse.py` at
`f59f5a1` is 1,054 lines and self-contained: packers `pack_w2_hcwr_qex`,
`pack_w2_hcwr_b`, `pack_w2_hcwr_sin_and_hdr`, unpacker `unpack_w2_hcwr_out`,
`generate_4k_w2_hcwr_fuse` (:559), and `main()` (:1041-1049) emitting 6 variants
`(M, dual, k_p2)` = (4096, 16384, 32768) x (false, true) with k_p2=256. constants:
M_BLK=2, K_BLK=512, N_DIM=768, N_STRIPS=6, K_STEPS=32, A_STRIP_BYTES=5632,
A_PKT_BYTES=11264, B_REC_BYTES=8704, C_BF16_BYTES=6144, EP_CHUNKS=6; sin_pkt 3072
(single) / 4096 (dual) B; out_pkt 3776 / 4480 B; aux_bytes 3904 / 7488 B. architecture:
8 cols x rows 2..5 = 32 compute tiles + memtile row 1 per col; pair-split ev (even
rows: holds B, GEMM + epilogue + hcw_copy_out) / od (odd rows: holds S, GEMM +
epilogue); B retained-replay (`p_b_replay_dist2` acquires all 48 B records once,
broadcasts n_mo times); A ingress only on memtile cols 2..5 (`ing_c = 2+r`) then
`p_a_dist8` fans to all 8 cols; B/S ingress on cols 0,1,6,7 as two strands, on cols
2..5 serialized via `p_bs_ing_seq`; 0-ERT sync via 1xi32 token channels named after
producer tid. header claims elimination of all 32 standalone hc aux layers =
-24.4 us/tok (:24).

stale docstring numbers found (computed vs claimed): aux_bytes docstring "Aux(6,464)"
vs computed 3904/7488; ev_core 57,552/58,064 B vs docstring 57,040; od_core
42,528/48,848 vs 47,824; mt_tot dual 508,928 B <= 524,288 matches the docstring.

### 1.2 compile outcomes (loom-main, sequential, rss-capped)

| variant | mode | rc | peak rss KiB | notes |
|---|---|---|---|---|
| fuse_hcwr_m1024 | noreport | 0 | 127,056 | artifact `fuse_hcwr_m1024.xdna` 255,524 B |
| fuse_hcwr_m1024 | summary | 0 | 153,860 | report 768,319 B, full placement/packet data |
| fuse_hcwr_m1024 | details | killed | 618,488 | over the 614,400 KiB cap |
| fuse m4096 / hcw2r_m1024 details | details | killed | 625,444 / 628,280 | over cap |
| fuse_hcwr_m16384, fuse_hcwr_m32768, fuse_hcw2r_m32768 | any | 1 | -- | `error [XDNA/051] ... requires an independently assigned compute tile for each instruction-executing strand` at generated `.loom` line 3762 / 3814: `pipeline.strand workers([0, 2], ...) { func.call @p_o_pair_egress(...) }` |

the XDNA/051 failure reproduces on BOTH loom-0.3 and loom-main, so it is a
generator-side, m-dependent strand-placement defect (many DMA strands are placed on
compute tiles `workers([col,2])`; the compiler merges them into one worker for m1024
but errors for larger M), not a toolchain bug. consequences for wiring: either
dispatch m1024-chunked (32 dispatches at b=32768) or fix the generator to move DMA
strands off compute tiles. the details-report kills are a forensics limitation of the
0.6 GiB cap, not a kernel defect; summary mode was used for the fuse instead.

so: the generator is NOT broken at m1024 (compiles clean, rc=0, twice), and IS broken
for m>=16384 as emitted by `main()`.

### 1.3 unwired proof and the exact ring hooks needed

unwired at `f59f5a1`: no import or call of `gen_4k_w2_hcwr_fuse` /
`generate_4k_w2_hcwr_fuse` / `nc16_4k_w2_hcwr*` anywhere in `runtime/`, `engine/`,
`tests/`, or `scripts/` (full-tree grep plus subagent import audit). the only
references are the generator itself, `results/NPU_100TF_MXFP4_REPORT.md:18,81`, and
`tests/test_npu_100tf_mxfp4.py:40,208-224`. the ring loads `k_w2`
(`nc16_4k_w2_2pass_m...`) at CC:1514-1517, `k_hcwr_gdp`/`k_hcwr_dsa` at CC:1529-1541,
submits phase c `k_w2` at CC:1946-1963, phase f1 `k_aux_wr`/`k_aux_w2r` at
CC:2002-2015, phase f2 `k_rt` at CC:2022-2030 (CC = `f59f5a1`
`runtime/npu_zero_cpu_ring.cc` line numbers).

kernel ABI (generator :780-782): `pipeline.def<kernel> public retain
target(@array_8col) @name() run(%a_in, %b_in, %s_in, %fused_out: buffer)` with
`buffer.assume.noalias` on all four and `minimum_alignment = 64`; binding_count 4
confirmed in the compile plan. buffer layouts the ring must produce: `a_in` QEX-packed
via `pack_w2_hcwr_qex`; `b_in` via `pack_w2_hcwr_b` (EY flat + dq host-side); `s_in`
per-column flat with header via `pack_w2_hcwr_sin_and_hdr`; `fused_out` size
`16*(M/128)*EP_CHUNKS*2*out_pkt_bytes` (dual 4480 / single 3776) per
`tests/test_npu_100tf_mxfp4.py:208-224`, consumed via `unpack_w2_hcwr_out`.

ring hooks (exact lines, `f59f5a1` ring): `LoadKernel` CC:66-85 (load_elf CC:68,
lookup_kernel CC:74, kernel_info CC:83); hardcoded `.xdna` path tables CC:973-1005
(legacy) and CC:1477-1568 (4k); `kernel_dir` = "Path to compiled .xdna ELFs" H:71 --
there is NO `.loom` loader, so the fuse must be compiled offline to `.xdna` and its
path added to the 4k table; `nc16_zcpu_open` CC:326-393 (xdna:// URI, ring_slots in
[2,8], `ring_slots*AlignUp4K(slot_bytes) <= 8 MiB` CC:328-340, ubuf ring alloc
CC:375-391); submission `submit_pipelined` CC:1797-1822 and `drain_pipelined`
CC:1823-1835; phase c submit site CC:1946-1963 and phase f1 site CC:2002-2015 are
where the fused dispatch stream replaces the separate `k_w2` + 32 aux dispatches.

missing pieces to wire it live WITH bit-exact verification (all absent today):
- output readback path: ABSENT. no memcpy/memmove/readback/verify/crc anywhere in
  CC/H; `memcmp` appears only for the 8-byte file magic CC:226,269;
  `cpu_weight_bytes_touched` is hardcoded 0 at CC:683,941,1371,2064. a bit-exact
  verification path must be ADDED.
- `n_bindings` is queried at CC:83 but never checked against the dispatch's nb.
- the existing test oracle is cosine, not bitwise: `tests/test_npu_100tf_mxfp4.py:208-224`
  asserts COSINE >= 0.9999/0.99999; `results/arch_v7/01_npu_4k_prefill.md:215` states
  cos >= 0.9999 "is not sufficient under the strict constraint" and the
  `tests/test_npu_4k_fuse.py` numpy oracle harness must be extended to bitwise.
- the m>=16384 XDNA/051 placement defect (section 1.2).
- several `submit_pipelined` return values are ignored (CC:1312-1335, 1994-2030).

### 1.4 the historical conflict (open user decision, not buried)

three primary sources disagree about this exact kernel and cannot all be true:
- `results/NPU_100TF_MXFP4_REPORT.md:18,83-93`: built, parity-verified
  (cos 0.999951-0.999952), and honestly NOT shipped in runtime because standalone
  0-ERT `aux_2048` runs at 70-72 GB/s full-duplex vs 38-45 GB/s serialized fused
  phase-1/phase-2; ablation table :87-91 shows fused `w2_hcwr_v2_m8192_p256` at
  1.449 us/tok @ 38.3 GB/s = -26.7% SLOWER than unfused (41.2/72.2 GB/s), fused
  `w2_hcw2r` -24.2% / -15.9% slower.
- `results/NPU_SPARSE_CLEAN_REPORT.md:66-91`: the compacted pass-2 kernel "does not
  exist in this repo" and w2 gemm + hcwr epilogue fusion is "not built (blocked on
  2-pass sparse accumulation in one kernel)".
- `results/arch_v7/01_npu_4k_prefill.md:25,138` (lever l11): wiring it is worth
  -580..-843 ms by exact byte math (c+f1 125.9 GB -> fused 97.3 GB -> floor 1,363 ms
  vs measured 2,205 ms), gated on bitwise == of `fused_out` vs the current c+f1
  composition.

the measured ablation data (NPU_100TF report) directly contradicts the l11 floor
assumption that the fused kernel can run at record rate; the "not built" report
contradicts "built and verified". attribution note: the mission cites "#1028" for the
-580..-843 ms figure; no literal `#1028` citation exists in any dumped source -- the
number traces to `arch_v7:25,138`, which frames it as "vs #1011". which reference is
authoritative (ship the fuse, keep unfused, or re-derive) is a user decision; it is
flagged here and in the strike list, and it does not block the forensics above.

## 2. router `generate_fast_router_top10` dissection (245.1 ms @ 8.15 GB/s)

### 2.1 the algorithm, line by line (`gen_4k_aux_fused.py` at `f59f5a1`)

- keys: `sigmoid(logit) + bias + 256.0` stored f32, compared as s32 bits. precondition:
  keys >= 0 (the +256 offset guarantees it for finite logits); zeroing a winner to 0.0
  makes it the minimum, which is how selection proceeds.
- `argmax512_vec16` (:125-158): a 31-iteration serial dependent chain
  (`%rem0 = mova.i32 31` at :140) of `vlda.512.i32x16` -> `vmax_lt.s32x16` ->
  `vsel.32`, producing 16 lane winners (%bv values, %bg groups) in %tmp_i.
- `rt_tile_step` (:483-511, the mission's 484-508 window maps exactly): `scf.for %k =
  [%c0 to %c10 step %c1]` (:484) calls `low.invoke @argmax512_vec16(...)` (:485) which
  RESCANS ALL 512 keys for each of the 10 experts; then a 16-lane scalar finish
  (:490-503) loads %bv0/%bg0 and iterates j=1..15 with the tie-break
  `gt OR (eq AND cand_i < ci)` = key descending, index ascending, expert index =
  group*16+lane (`cand_i = vg*16 + j`); the winner is zeroed at :508
  (`view.store %z0i, %ky_i[%win_idx]`), its score loaded and stored.
- per token that is 10 x 32 = 320 serial vector iterations + 10 x 16 = 160 serial
  scalar iterations, every one on a `%bv -> %bg` dependency chain. the blueprint
  (`d651acc:results/NPU_4K_LEAK_BLUEPRINT.md:293-304`) extrapolates ~15.4K
  cycles/token at 1.8 GHz and 256 tokens/tile.
- final normalize: ONE `scalar.divf<arcp>` (3.16/denom) -- the generator header claims
  "0 scalar divf", which is inaccurate -- plus clamp 6.103515625e-5 and the bf16 hi/lo
  weight multiply `wh*fh + wh*fl + wl*fh` (no `wl*fl`). output 128 B/token (idx i32
  bytes 0..40, weights f32 bytes 64..104).

### 2.2 measured cost and compile forensics

measured (document + telemetry, not re-measured here): 112 dispatches =
n_rt_chunks(4) x 28 layers, rt_seq=8192; 112 x 17.83 MB = 2.00 GB / 245.1 ms =
8.15 GB/s = 11.4% of the 71.38 GB/s machine record; DMA floor 28.0 ms, so 217.1 ms is
pure serialization (blueprint:25,286-287). live telemetry agrees: router_ms 245.28
(`docs/npu_100tf_mxfp4_live.json` b=32768 warm), 257.57
(`docs/npu_4k_fuse_live.json` warm), 244.22 cold.

compile (loom-main details, router_2048 and router_8192 nearly identical):
program_count 32 (all tiles), binding_count 3, memory_count 40; 33,200 / 33,248 instr;
coiss 4,512 = 13.6% coissue; bands 24,048 covering 29,424 band nodes (1.22 nodes/band);
band histogram {1:5728, 2:832, 3:128, 4:352, 5:32, 8:32} = 5,728 single-node band
groups (serial chains); top origins scalar-alu 1,872, register-move 1,488, control 912,
local-memory 864, vector-alu 672; lock_tags 160; deps 53,888; peaklive 31 (highest of
all kernels compiled); code 133,088 B; hazard_gap_count 0; spills 0; bank storage
38,912/65,536 B; max tile local memory 42,048 B with 23,488 B headroom; reserved
storage 1,630,464 B. the static schedule confirms the document's root cause: the
kernel is scalar/control/serial-chain dominated, not MMA dominated (matrix only 1,024).

### 2.3 the #1011 p1 hoist is falsified; the bit-exact fix

p1 (blueprint:338-344) proposed hoisting the 512->16 candidate reduction out of the
%k loop. falsified by counterexample (`arch_v7:201`, re-derived independently here
from the loop structure): the 16 lane winners are re-derived after each winner is
zeroed because zeroing one expert changes its own lane's winner; a hoisted stale set
is only valid if the zeroed expert was not a lane winner, which is not guaranteed.
counterexample: experts 0 and 16 share lane 0 with keys 100/99, expert 1 has 98 in
another lane; after removing expert 0 the true second winner is expert 16, but a stale
16-candidate tournament can only pick expert 1. do not implement p1 as written.

corrected fix (l1, `arch_v7:133`), designed bit-exact against the current algorithm:
per-expert 512->16 TREE refresh (5 levels instead of the 31-deep serial chain) plus a
16-lane vector tournament finish implementing the identical total comparator (key desc,
index asc), same `vsigmoid_64_simd_hp` key, same fp32 tree sum, same clamp
6.103515625e-5, same bf16 hi/lo multiply; companion `rt_seq` 8192 -> 32768 drops
dispatches 112 -> 28 (input 32,768 x 2,048 = 67.1 MB fits `b_a` 192 MiB,
blueprint:315-317, ~-17 ms of dispatch ramps). worth -100..-165 ms (NOT -200+; the
-165..-217 p1 number was falsified). gate: bitwise == on `top_ids` and `top_w` vs a
numpy oracle at b=4096/32768 plus all-equal and strictly-decreasing tie cases. the ISA
tie semantics of `vmax_lt`+`vsel` on equality are UNCONFIRMED (`arch_v7:133,249`) and
must be settled before the tree version can claim bit-exactness.

alternative design (this worker, per-lane top-10): lane l holds experts
{l, l+16, ..., l+496} (32 experts); per-lane top-10 via 10 extraction passes x 2 vec16
(20 vec ops/lane vs the current 320); 16x10 (key,idx) candidates (~1,280 B scratch);
single merge over 160 candidates (key desc, idx asc). bit-exact vs re-derive under the
kernel's own keys>0 precondition. edge cases to gate: keys<=0 (violates the s32-order
precondition anyway), NaN bits (same behavior both), duplicate keys (idx asc both),
<10 positive keys (re-derive re-picks zeroed experts -- must replicate or exclude).
a reference top-k already exists at `gen_aux_prefill.py:913`
(`_emit_router_top10_kernel`, "cached 8-group max") per blueprint:319-320.

## 3. aie2p vliw + memtile dma autopsy

### 3.1 compile-report table (loom-main; details mode unless noted)

columns: tiles = plan program_count; instr/coiss = emission instruction count and
coissued count; bands = issue bands / band nodes; s1 = single-node band groups (serial
chains); lock = synchronization.lock.acquire band groups; deps = schedule dependency
count; peak = peak live registers; codeB = code bytes; bank = bank storage used /
capacity; tmem = max tile local memory / min headroom; rsv = reserved storage bytes.
hazard_gap_count = 0 and spills = 0 for EVERY kernel below.

| kernel | tiles | instr | coiss | bands/nodes | s1 | lock | deps | peak | codeB | bank | tmem | rsv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aux_prefill (hc_aux baseline) | 16 | 106,560 | 16,752 (16%) | 92,448/109,712 | 12,720 | 512 | 351,664 | 30 | 449,376 | 65,536/65,536 FULL | 159,808/6,848 | 2,168,320 |
| dense_bfp16 | 32 | 52,736 | 49,056 (93%) | 79,040/108,032 | 544 | 64 | 1,480,640 | 18 | 418,496 | 22,528/65,536 | 25,600/39,936 | 999,424 |
| gemm_bfp16 | 32 | 41,600 | 32,384 (78%) | 54,560/76,352 | 1,728 | 384 | 1,065,632 | 24 | 300,096 | 44,032/65,536 | 44,032/43,008 | 1,073,152 |
| gdp_prefill | 32 | 90,968 | 14,128 (16%) | 67,120/76,608 | 27,048 | 256 | 157,752 | 24 | 384,624 | 16,896/65,536 | 62,912/2,624 | 1,717,248 |
| moe_2pass | 32 | 97,824 | 20,608 (21%) | 82,592/110,688 | 16,288 | 128 | 596,640 | 25 | 427,200 | 65,536/65,536 FULL | 86,528/22,528 | 2,019,328 |
| mxfp4_unpack | 32 | 4,576 | 1,536 (34%) | 4,320/5,280 | 608 | 64 | 10,720 | 29 | 20,992 | 65,536/65,536 FULL | 108,544/30,720 | 1,982,464 |
| router_2048 | 32 | 33,200 | 4,512 (14%) | 24,048/29,424 | 5,728 | 160 | 53,888 | 31 | 133,088 | 38,912/65,536 | 42,048/23,488 | 1,630,464 |
| router_8192 | 32 | 33,248 | 4,512 (14%) | ~same | ~5,728 | 160 | 53,888 | 32 | ~133k | 38,912/65,536 | 42,048/23,488 | 1,630,464 |
| w2_2pass_compact | 32 | 10,177 | 4,832 (47%) | 13,313/17,217 | 1,633 | 224 | 191,329 | 17 | 59,712 | 65,536/65,536 FULL | 160,768/9,728 | 3,072,000 |
| fuse_hcwr_m1024 (summary mode) | 32 | 57,092 | 26,032 | n/a (summary) | see 3.3 | n/a | 819,344 | 22 | 338,688 | 65,536/65,536 FULL | 495,104/7,808 | 5,471,744 |

top instruction origins (band-group counts): aux_prefill scalar-alu 4,688,
register-move 3,632, control 1,888, local-memory 1,872, vector-alu 1,280, matrix 816;
gdp_prefill register-move 8,424, scalar-alu 8,144, control 5,056, local-memory 3,056;
router_2048 scalar-alu 1,872, register-move 1,488, control 912; dense_bfp16 only
scalar-alu 256, local-memory 192, register-move 160, control 160 (its volume is matrix
49,152 + vector-alu 49,152).

### 3.2 what the table proves

- dense gemm is well packed and compute bound: 93% coissue, only 544 serial groups,
  bands up to 15 nodes wide, deps 1,480,640 (highest), matrix+vec dominate. matches
  the measured 43.00 TF = 72.9% of the 58.98 TF peak (blueprint:21; `arch_v7:98`;
  live telemetry dense_tflops 42.13-42.18 warm). the gap to peak is NOT a vliw packing
  problem; per `arch_v7:140` the legacy config already derives 63,488/64,000 B core
  (512 B headroom) and 512,000/524,288 B memtile, and the honest expectation is
  43 -> 47-50 TF (l6d, -300..-725 ms, a-cond). the 76-78% utilization claims in
  `gen_4k_dense_sparse.py:5-15` are at k_blk=256, which is class b (changes rounding
  boundaries) and forbidden under the strict constraint.
- hc_aux (aux_prefill) is serial-chain dominated (12,720 single-node groups, 77% of its
  16,544 band-summary rows; scalar-alu/register-move/control origins) with the HIGHEST
  lock_tag count (512) and full bank storage, yet it holds the machine DRAM record
  71.38 GB/s (blueprint:248-262; live hc_aux_ms 803.2-803.7). conclusion: its vliw
  underfill is real but hidden because the kernel is DRAM-bound, not issue-bound.
  "fixing" the packing would not move ms; only bytes would.
- gdp_prefill has the WORST serial-chain profile (27,048 single-node groups,
  register-move 8,424 + scalar-alu 8,144 origins) and the TIGHTEST tile memory headroom
  (2,624 B), consistent with the gdp crush report's double-buffer overflow (needs
  +6,400 B, only 3,712 B free, 2,688 B overflow; serialized shim DMA waits with
  immediate `kernel.async.wait {newer_groups = 0}` per packet,
  `docs/NPU_GDP_CRUSH_REPORT.md:88-99`). its limiter is UNCONFIRMED (`arch_v7:249`).
- moe_2pass and w2_2pass_compact also run serial-chain heavy (16,288 / 1,633 groups)
  with full bank storage; mxfp4_unpack is small (4,576 instr) with matrix 0.
- lock_tags (channel lock acquire/release band groups) rank: aux 512, gemm 384, gdp
  256, w2_2pass 224, router 160, moe 128, mxfp4 64, dense 64. these are the static
  lock-stall candidates; the reports contain no measured stall cycles per lock.
- literal "bank conflict" counters DO NOT EXIST in any dumped source or compile
  report (subagent absence result, confirmed by grep). related but distinct evidence:
  bank-aligned/bank-disjoint layouts (`gen_4k_dense_sparse.py:657`,
  `gen_4k_mxfp4_sparse.py:542`), "dma descriptor bank" compile failures
  (`docs/NPU_SPARSE_CLEAN_REPORT.md:53,55,59`), and a document claim of "~13% dynamic
  hardware stalls (SRAM bank/DMA arbitration)" (`docs/NPU_1800_VLIW_REPORT.md:10`).
  bank conflicts as a measured quantity: UNVERIFIED.
- hazard_gap_count = 0 and spills = 0 everywhere: the static schedules are clean; the
  ~13% dynamic stalls above are invisible to the static reports.

### 3.3 fuse_hcwr_m1024 packet-level bubbles (summary mode)

plans: realization "resident-configuration", memory_count 40, binding_count 4,
program_count 32, placed_count 208, bank_storage 65,536 = maximum 65,536 (FULL), max
tile local memory 495,104 B with only 7,808 B minimum headroom, max worker code 10,782
B (worker_code total 339,072 B), reserved_storage 5,471,744 B = 87.7% of the entire
array SRAM (32 x 64,000 + 8 x 524,288 = 6,242,304 B = 5.95 MiB, `arch_v7:54`).
per-function stored_packet_count: helper 323 (ev) / 299 (od), v3_uk_mmul 338,
v3_uk_acc_p256 214, v3_uk_acc 350, pack_8blks_bf16_to_bfp8 191, hcwr_epilogue_chunk
363 (ev) / 359 (od), hcw_copy_out 36 (ev tiles y=2,4 only). explicit vliw bubbles via
packet_loops empty_packet_count: helper loops {pc:14, tc:25, empty:9} and {pc:14,
tc:4, empty:3}; hcwr_epilogue_chunk loops {pc:203, tc:8, empty:54} and {pc:201, tc:8,
empty:54} = 26.6% empty packets inside the epilogue loop. local_mem traffic:
local_read 2,449,920 B / local_write 169,472 B. instruction mix: matrix 21,152, vec
26,368, scalar 9,872, local_mem 42,176, branch 912, conversion 3,392, reg_move 8,888,
descriptor 78,416; deps 819,344, resuses 370,368; hazard 0. the epilogue empty-packet
fraction is the fuse kernel's own vliw bubble catalog entry; the details-mode report
that would give per-band data for it exceeded the rss cap (section 1.2).

### 3.4 memtile dma autopsy (primary sources)

- hcwr pair kernels sit exactly on the 48-BD memtile ceiling (blueprint:113-126;
  `n_b_recs = n_k*n_strips` asserted <= 48; derived request 331,776 B < 524,288 B
  budget, `arch_v7:121`). the a-read-once lever (-8.13 GB) is gated on the unconfirmed
  origin of that <=48 cap.
- A ingress runs on only 4 shim MM2S ports (cols 2..5, `ing_c = 2+r`,
  `gen_4k_hcwr_pair.py:661-669`) then `p_a_dist8` fans out to 8 cols, while 16 egress
  pairs handle 3.5x more bytes (blueprint:356-362); moving to 8 A ingress ports needs
  the memtile `%mt_ach` fan-out re-derived.
- `p_bs_ing_seq` chains the 70.85 MB S_old stream behind the 1.77 MB W stream on the
  same MM2S_1 for cols 2..5 (`gen_4k_hcwr_pair.py:678-684`; blueprint:356-362);
  `mt_s_cap = 8`, `mt_o_cap = 4` (:602-603).
- OUT_PKT_BYTES = 5760 vs true payload 5664 (96 B unconsumed tail; repack to
  4608+576+480 = 5664 saves 1.51 GB over 375 dispatches, blueprint:383-386;
  `gen_4k_hcwr_pair.py:143-160` per `arch_v7:121`).
- `hcw_copy_5760` full-SRAM copy = 180 vector ops x 8 chunks x 60 n_mo = 129,600
  vector instruction slots per dispatch, ~72 us/dispatch = -27 ms over 375
  (blueprint:194-198, 423-425); pair channels can stall at n_mo=60, so a deadlock
  watchdog test at n_mo=1 and n_mo=60 is required (blueprint:408-414).
- hcwr dispatch math (blueprint:168-178): 5.664e8 MACs = 1.133 GFLOP; at 1.843 TF/core
  (58.98/32) that is 0.614 ms of MMA vs 3.030 ms per dispatch; DRAM floor
  181.0/71.38 = 2.535 ms; "there is no VLIW problem" -- the only non-DRAM stall is the
  0.495 ms/dispatch gap to the DRAM floor.
- dense packet data (`docs/NPU_1800_VLIW_REPORT.md:12-15,38-43`): dense 591 -> 587
  packets (1.1543 -> 1.1465 cyc/MMA), sparse 525 -> 521 (1.367 -> 1.357), fused 2-pass
  829 -> 715 (1.4392 -> 1.2413, -13.8%); theoretical 1.0000 cyc/MMA dense = 104.86 TF
  and the VLDA port limit 1.0625 = 98.69 TF (`docs/NPU_100TF_MXFP4_REPORT.md:27-33`);
  only 4 `mbms x4` accumulators exist (8-acc sharing spills 32-86 KiB); a=2,b=2 inside
  64 KiB core SRAM caps k_blk=512, and k_blk=1024 with a=1 deadlocks the 2-slot ki=0
  acquire.
- 16-vs-32 tile underutilization, confirmed three independent ways: (a) source
  `gen_aux_prefill.py:1349-1350` `for col in range(8): for r in range(2):` = 16
  compute workers in kernels named `..._32core`; (b) blueprint:271-274 states it and
  warns NOT to widen to 32 tiles because HCR_OUT_GRP=4 / HCW_OUT_GRP=2 (:63-64) are
  calibrated for 16 tiles; (c) this worker's compile plan: aux_prefill program_count
  = 16 while every other kernel compiled = 32. the fused `gen_4k_aux_fused.py` header
  claims "all 32/32 cores active vs 16/32 in baseline" for the different fused
  hc-read kernel. since hc_aux already hits the DRAM record on 16 tiles, the idle half
  array costs 0 ms today.

## 4. ring submission / host-npu sync audit (`f59f5a1` `runtime/npu_zero_cpu_ring.cc`)

delivered by subagent `ringaudit`, spot-verified against the source dump (CC:1795-1835
and CC:1631-1680 match its citations exactly).

- no `sync_bo`, fence, event, semaphore, or command-list anywhere in CC/H. submission
  is `nc16_xdna_dispatch_async` + `nc16_xdna_wait_signal` only.
- QD = 8 (`kMaxInflight`, CC:1173 legacy, CC:1792 4k). `submit_pipelined` CC:1797-1822
  waits the oldest signal when inflight >= 8 (CC:1801-1808) then dispatches (CC:1811),
  counter at CC:1820. `drain_pipelined` CC:1823-1835 waits ONLY `last_sig` then
  `memset(inflight_sigs)` (CC:1832) -- it relies on an external HAL in-order completion
  guarantee; if the HAL ever completes out of order this under-waits (risk, not
  observed).
- drains at CC:1899,1922,1942,1966,1982,1998,2018,2033 (4k) and CC:1235,1259,1281,
  1300,1316,1338 (legacy): every phase boundary is a full drain, so cross-phase
  overlap is ZERO by construction.
- dispatch counts are derived, not literal: CC:1631 `total_dense_flops_needed =
  7.5246e9*B`; CC:1632 `sparse_flops_needed = 2.7682e9*B*(w2_is_4bind?1.0:1.025)`;
  n_hcwr_gdp = llround(96*B/11520) = 273, n_hcwr_dsa = llround(48*B/15360) = 102
  (CC:1634-1649); n_dense = llround(rem_dense/(2*49152*1024*3072)) = 749 (CC:1655-1674;
  cascade dense_M = 64*256 = 16384 gives 2,248); n_sparse =
  llround(sparse/(2*61440*768*4096)) = 235 (CC:1666-1677, requires the w2_is_4bind
  multiplier 1.0); n_seq_chunks = 16, n_rt_chunks = 4. full b=32768 breakdown: A1 749,
  A2 375, C 235, D 512 = 32*16, E 256 = 8*2*16, F1 512 = (4+28)*16, F2 112 = 28*4,
  total 2,751 + U cold slabs -- matches live telemetry (2,751 in
  `npu_100tf_mxfp4_live.json`, 2,757 in `npu_4k_fuse_live.json`). the warmup dispatch
  at CC:1697-1728 runs before counter init CC:1785 and is NOT counted.
- waits: 2,695 pre-dispatch + 7 drains = 2,702 timed `wait_signal` calls. host cpu
  132.2 ms / 2,751 = 48 us/dispatch = 1.19% of wall, hidden under npu work
  (blueprint:95; live `cpu_overhead_pct` 0.97-1.79%). host submission overhead is NOT
  the leak.
- hygiene issues found (no ms claim, correctness/robustness): output readback absent
  (section 1.3); `n_bindings` never checked (CC:83); ignored `submit_pipelined`
  returns CC:1312-1335, 1994-2030; drain last_sig-only HAL reliance (CC:1823-1835);
  legacy scratch 540 MiB requested CC:1030-1040 vs the "~240 MiB" comment CC:1025
  (mismatch; the 4k scratch 376 MiB CC:1589-1593 matches its comment); warmup
  excluded from counters; dispatch loops reuse invariant binding arrays CC:1229-1230,
  1887-1897; memtile DMA/BD setup is absent from the ring cc entirely (it lives in the
  external `loom_npu_hal.h` / ELF), so no BD-level audit is possible from this file.

## 5. ranked neon strike list

ordered by predicted ms, each with its bit-exact verification rule. all ms figures are
document claims (`arch_v7` lever table :133-139 and blueprint P-items), NOT measured
here. class a = no rounding-boundary change; a-cond = class a conditional on the stated
gate; class b = changes rounding boundaries, forbidden under the strict constraint
(user decision q2, `arch_v7:166`).

1. l11 wire `gen_4k_w2_hcwr_fuse.py`: -580..-843 ms, a-cond. BLOCKED on three things:
   the historical conflict (section 1.4, user decision), the m>=16384 XDNA/051
   placement defect (section 1.2), and the absent readback/bitwise hooks (section
   1.3). gate: bitwise == of `fused_out` vs the current c+f1 composition at b=2048 and
   b=32768; the epilogue must reproduce bf16(c) rounding before the hc algebra, the
   6-term mix order, trunc-before-square, the `rsqrtf<afn>` + bf16 hi/lo rmsnorm
   (var = ss + 0.03072, inv_rms = ir_hi*55.5 + ir_hi*(-0.07437416) + ir_lo*55.5), and
   the rne ebs8 pack (`vst.push.bfp16ebs8.from.fp32`, `set.rounding 12`).
2. l1 corrected router top-10 (tree refresh + tournament, NOT the falsified p1 hoist):
   -100..-165 ms, a-cond; companion rt_seq 8192 -> 32768 (112 -> 28 dispatches,
   ~-17 ms). gate: bitwise == on `top_ids`/`top_w` vs numpy oracle at b=4096/32768
   plus all-equal and strictly-decreasing tie cases; ISA tie semantics of
   `vmax_lt`+`vsel` on equality must be confirmed first (unconfirmed).
3. l2+l3+l4 hcwr memtile dma: -242..-349 ms, class a. 8 A-ingress ports with the
   mt_ach fan-out re-derived, S on its own port (kill `p_bs_ing_seq`), repack
   5760 -> 5664 (-1.51 GB, -14..-19 ms), od direct egress (-27 ms, subsumed).
   gates: bitwise == of every affected output buffer vs current kernels; deadlock
   watchdog at n_mo=1 and n_mo=60; l3 (a-read-once, -8.13 GB) additionally gated on
   confirming the `n_b_recs <= 48` origin.
4. l6d dense gemm: -300..-725 ms, a-cond; honest expectation 43 -> 47-50 TF under
   identical rounding boundaries (k_blk=512 legacy), against 512 B of core SRAM
   headroom. gate: bitwise == of C.
5. l12 gdp: -450..-911 ms, a-cond, but the limiter is UNCONFIRMED and tile headroom is
   only 2,624 B (double-buffering overflows by 2,688 B today). establish the limiter
   first; gate bitwise == of gdp outputs.
6. l5 drop mix planes from hc outputs: -100..-169 ms write side (+169 more read side
   aggressive), a-cond. gate: bitwise == on mix_gam for all 32 layers reproducing the
   exact trunc/rsqrtf/pack sequence (blueprint:248-262 specifies the rounding order).
7. cold path: l13 unpack overlap up to -2,016 ms exposed (75.6 GB @ 37.52 GB/s) and
   l14 qd-tuned nvme stream 7,884 -> 5,206-5,589 ms (`arch_v7:174-176`).
8. ring hygiene (robustness, no ms claim): add output readback + bitwise verify hooks;
   check `n_bindings` vs nb at CC:83; handle ignored submit returns CC:1312-1335,
   1994-2030; remove the drain last_sig-only HAL reliance or document the guarantee;
   reconcile legacy scratch 540 MiB vs the ~240 MiB comment; count the warmup dispatch.

explicitly excluded / class b (need a user decision, `arch_v7:166` q2): k_blk=256
retiling and any microkernel reassociation in dense, gdp scan reassociation, dsa
pruning, cascade<->legacy mixing (l15 is NOT bit-exact across modes), fp8/int8 hc
compression, 2:4 dense, chunk-major residency (falsified: net loss 8x-270x,
`arch_v7:122,198`).

open correctness question that outranks several levers: f12/q4 (`arch_v7:207,245,258`)
-- the sparse w2 generator computes `p2_outside_max`/`cold_max` but never asserts them
zero, default k_p2=256 covers only the first 256 k-columns of overflow, and the
ablation json shows the overflow pass shifts kl by -0.00015 (small, nonzero). whether
real routing data gives p2_outside_max == 0 is UNCONFIRMED; if not, the current
baseline is already lossy vs its own ebs8 activations and the bit-exact reference
itself needs redefining (user decision q4).

## 6. verification log (what was actually run, with results)

- repo survey: `git ls-tree -r --name-only f59f5a1` (414 files) dumped to scratch;
  all primary sources extracted with `git show` (ring cc/h at both commits, blueprint,
  arch_v7 doc, 7 generators, full `kernels/npu/` archive: 24 .py + 18 .loom, report
  docs, live jsons, test/bench files).
- generator runs (cpu-only, nice 19, OMP_NUM_THREADS=1): 6 fuse variants from
  `main()` + m1024/m16384 hcwr/hcw2r one-liners + router 512/2048/8192, all rc=0,
  peak rss <= 4.9 MiB, outputs in `/tmp/dissect_v6/05/gen/`.
- compiles (loom-main, `--target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11`,
  sequential, nice 19, rss-capped at 614,400 KiB): aux_prefill rc=0 peak 594,116 KiB
  (just under cap) with details report; dense_bfp16, gemm_bfp16, gdp_prefill,
  moe_2pass, mxfp4_unpack, router_2048, router_8192, w2_2pass_compact all rc=0 with
  details reports in `/tmp/dissect_v6/05/out2/`; fuse_hcwr_m1024 noreport rc=0 peak
  127,056 KiB and summary rc=0 peak 153,860 KiB (artifact 255,524 B) in
  `/tmp/dissect_v6/05/out3/`; fuse m16384/m32768/hcw2r_m32768 rc=1 XDNA/051 (logs
  kept); details-mode compiles of fuse m1024/m4096/hcw2r_m1024, sparse_w2, moe_prefill
  killed by the rss cap (peaks 617,472-628,280 KiB) -- skipped with reason, summary
  mode used for the fuse.
- report extraction: `jq --stream` with `extract4.jq` over all reports ->
  `summ2_*.json` per-kernel VLIW summaries (extract2.log ends ALLDONE); an earlier
  regex-based extractor (extract2/3.jq) was buggy (stream paths join with dots) and
  was discarded.
- primary-source verification (line-level `sed`/`grep` first-hand): blueprint table
  and root-cause sections (:19-25, 82-95, 113-198, 234-330, 338-344, 352-429);
  arch_v7 levers and falsifications (:25, 133-139, 159, 166-168, 201, 207, 215-217,
  245, 249, 258); `gen_aux_prefill.py:1345-1356` + `:63-64`; `gen_4k_aux_fused.py:480-512`;
  live telemetry `npu_4k_fuse_live.json` b=32768 block (2,757 dispatches, wall
  11,496.56 ms, 2,850.24 tok/s, dense 5,491.72 ms @ 42.176 TF, sparse 1,446.37 ms @
  64.408 TF, gdp 1,807.35, dsa 563.23, fused_hcwr 1,126.63, router 257.57, hc_aux
  803.69, ring_slots 3, ring_pinned 6,291,456 B, cpu_overhead 0.97%) and
  `npu_100tf_mxfp4_live.json` b=32768 block (2,751 dispatches, wall 12,919.33 ms,
  2,536.35 tok/s, dense @ 42.131 TF, sparse @ 54.509 TF, gdp 3,015.34, fused_hcwr
  1,127.86, router 245.28, hc_aux 803.21, cpu_overhead 1.79%); note aux_ms equals
  hc_aux_ms + router_ms exactly in both files.
- ring audit: subagent `ringaudit` full report, spot-verified at CC:1795-1835 and
  CC:1631-1680.
- process hygiene: `tools.process.list` shows all 5 background processes terminal
  (3 compile queues completed, 1 stopped extractor, 1 completed extractor); `ps`
  shows no loom-compile / compile_queue / jq --stream / extract processes belonging to
  this session. stray procs from this session = 0. (unrelated user processes exist --
  pid 3566 adaptive-daemon, pid 3964 touch-mode.py, pid 1807898 seeding.py at nice 19
  -- none started by this session; left untouched.)
- NOT run: any live npu dispatch, any repo test (they open the device via hal),
  `/dev/kfd`, `/dev/accel/accel0`. no MB/s or tracks/s were measured live by this
  session; all throughput figures are document/telemetry claims verified against
  primary sources.

## 7. unverified, skipped, or lossy

- every ms saving projection and every TF/GB/s target is a document claim, not
  measured here (no device access, by constraint; `arch_v7:249` says the same).
- details-mode VLIW reports for fuse (only summary mode obtained), sparse_w2, and
  moe_prefill: skipped, rss cap (section 1.2).
- fuse m>=16384 variants: do not compile (XDNA/051) on either toolchain.
- ISA tie semantics of `vmax_lt`+`vsel` on equality: unconfirmed; blocks a
  bit-exactness claim for any tree/tournament router rewrite until settled.
- bank conflicts as a measured quantity: no counters exist in any source or report;
  only the "~13% dynamic stalls" document claim and static bank-storage occupancy.
- dsa phase exact DRAM bytes: unmeasured in the arch_v7 ledger; gdp limiter:
  unconfirmed; phase-b unpack redundancy in the 4-bind cold config: unconfirmed (q3);
  p2_outside_max on real routing data: unconfirmed (q4/f12).
- the "#1028" attribution for -580..-843 ms: literal citation not found in any dumped
  source; the figure traces to `arch_v7:25,138` (framed "vs #1011").
- the fuse wiring value conflict (section 1.4): unresolved, user decision.
- loom-0.3 toolchain results were discarded (different codegen, inline-policy
  failures); all compile conclusions are loom-main only.
- subagent `docscan` returned after ~1h50m; every citation used from it was
  re-verified first-hand with line-level reads.

not exercised: live npu dispatch of any kernel; any bitwise parity gate; ISA tie
semantics; fuse m16384/m32768/hcw2r variants; details reports for fuse/sparse_w2/
moe_prefill; the dsa phase; the cold path; board start/ship (no board id was provided
to this worker); mcp ask (no user decision was requested -- the fuse conflict is
presented as an open decision in section 1.4 and strike item 1 instead).
