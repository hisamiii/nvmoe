# arch track 02: batched verify-k (k=2..12) gpu .loom kernels + 1-cb architecture for 100+ tok/s sustained on gfx1151

worker: nemochonk-16g-arch02-verifyk-gpu (seimei dispatch). written 2026-12-26t17:57z.
method: cpu-only read-only research. no gpu, no /dev/kfd, no /dev/dri, no builds, no tracked-file edits.
all scratch: /tmp/arch_v7/02/ (scripts + extracted sources + json results).

## 0. headline

- modeled sustained throughput at the drafter readme's measured pooled greedy acceptance
  (al=3.481 at k=15, implied iid alpha=0.714): 33.1 tok/s baseline -> ~117 tok/s at k=6,
  ~123 at k=8, ~128 at k=12, provided the drafter moves from cpu to gpu (~6 ms modeled
  vs ~30 ms modeled on cpu) and the v6 batched verify kernels land.
- 140+ tok/s burst is reached at k=6 with alpha>=0.80, or k=8 with alpha>=0.80,
  or gsm8k-like acceptance (alpha=0.779) at k=8 (~149 tok/s modeled).
- with the current cpu drafter the same kernels only reach ~45-52 tok/s modeled at pooled
  acceptance: the drafter, not verify, becomes the bottleneck. this is the single most
  important non-kernel finding.
- the verify call itself floors at ~21 ms (240 gb/s) to ~29 ms (176.5 gb/s measured
  effective) per call for every k in 2..12, because the ~3.83 gb dense weight pool is read
  once per call regardless of k. all gains come from amortizing that one read over k tokens.
- trace measurement contradicts the track hypothesis: k=6 consecutive tokens touch 39.5
  unique experts per layer on average (per-layer range 28.9-54.0), not 28-35. moe bytes/tok
  drop 1.52x at k=6 (ratio 0.659), 1.86x at k=12 (0.538), not 2x at k=6.
- every number in sections 5, 9 is model-based. no gpu was touched. see section 12.

## 1. primary sources read (all via git show, read-only) and verification status

| source | status |
|---|---|
| 071000c:kernels/gpu/nc16_sfc_bf16.loom (5807 lines) | read via subagent + direct header read; key lines quoted below |
| 071000c:kernels/gpu/nc16_dense_w2_zskip.loom (1855 lines) | read via subagent + direct header read |
| 071000c:kernels/gpu/nc16_sfc_mxfp4.loom (5728 lines) | read via subagent |
| 071000c:kernels/gpu/nc16_k1_moe_mix.loom (3315 lines) | read via subagent |
| 071000c:runtime/nc16_decode_step.cc (13370 lines) | read via subagent, targeted line quotes |
| 6bf3226:engine/tlwu_spec.py (599 lines) | read directly in full |
| 6bf3226:tests/bench_verify_k_72l.py (1338 lines) | read directly (header + main) + subagent |
| 46adfee:scripts/loom_kernel_card.py (2456 lines) | read via subagent + direct greps |
| 6bf3226:engine/model_engine.py generate_speculative (S:3848+) | read directly (extracted copy) |
| models/dflash2-tlwu/{config.json, README.md, dflash2_tlwu_q3.bin header, pack.json} | read directly; bin header parsed for exact param count |
| /home/q/Development/Scratch/mxfp4-entropy-probe/routing_28L_decode.npz | analyzed directly (scripts in /tmp/arch_v7/02/) |
| .../mxfp4-entropy-probe/{probe_decode_28layers.py, analyze_decode_28layers.py, bx_common.py, nemochonk_ref.py} | read directly for trace field semantics and byte constants |

subagent note: the explore subagent config denies shell by approval policy, so all four
subagents were redirected to read-only copies extracted to /tmp/arch_v7/02/src/ by the
main agent. their reports are quoted below with file:line refs into those copies, which
are byte-identical git show output of the commits named above.

## 2. baseline anchor (k=1, v6.nc16 @071000c, task-provided ground truth)

- 30.20 ms/tok, 33.1 tok/s, 5.33 gb/tok = 3.83 gb dense shk2_4w + ~1.20 gb moe huf_pair/e8m0
  (280 expert-calls = 28 layers x top-10) + ~0.30 gb kv/act/router. gpu_submits=1.0,
  12/12 golden, rss <= 16.00 gib, 0 swap.
- implied effective dram bandwidth: 5.33 gb / 30.20 ms = 176.5 gb/s. proven live peak
  250 gb/s, recoverable target 240 gb/s (loom_kernel_card.py L:56-63 constants:
  GFX1151_DRAM_FLOOR_GBPS_DEFAULT=250.0, NOMINAL=256.0; 40 cus x 4 simds L:60-61).
- the 30.20 ms / 5.33 gb figures were NOT found in source comments (runtime subagent
  could not verify them inside nc16_decode_step.cc); they are taken as task-provided.
  per-stage comment timings that ARE in the source: ~4 ms prologue (S:11852-11853),
  gdp_in_proj 12.1 ms including e8m0_batch 3.11 ms (S:11968-11988), gdp_step_fast_gated
  24 wg ~0.28 ms (S:12000), w1_batch 320 wg (S:12007), ~5-6 ms trailing + lm_head window
  (S:12433), gdp state snapshot 30.19 mib -> 0.15 ms (S:12644), gdp replay 0 weight reads
  <0.5 ms (S:356-357), reusable cb eliminates ~1.0 ms/tok recording (S:772).

## 3. trace-measured moe facts (routing_28L_decode.npz, exact routed-expert forward trace)

trace: 28 moe sublayers x 4096 consecutive decode tokens (decode_cot_code: 2048 cot
reasoning + 2048 python code), top-10 of 512 experts, exact clamped_relu2 w2 activity,
page/bucket touch counts at 4k/16k/64k granularity and 256-col buckets. field semantics
verified against probe_decode_28layers.py (writer) and analyze_decode_28layers.py.
scripts: /tmp/arch_v7/02/trace_verifyk.py, trace_colunion.py; results in
trace_verifyk.json, trace_verifyk_colunion.json.

### 3.1 unique experts per layer across k consecutive tokens (exact measurement)

windows = every start position, stride 1, union of the k tokens' top-10 id sets per layer:

| k | uniq mean/layer | sequential k*10 | uniq ratio (w1 byte ratio) | p90 | max | cot half | code half |
|---|---|---|---|---|---|---|---|
| 1 | 10.00 | 10 | 1.000 | 10 | 10 | 10.00 | 10.00 |
| 2 | 17.23 | 20 | 0.861 | 20 | 20 | 17.23 | 17.23 |
| 4 | 29.26 | 40 | 0.731 | 37 | 40 | 29.27 | 29.25 |
| 6 | 39.51 | 60 | 0.659 | 52 | 60 | 39.54 | 39.49 |
| 8 | 48.63 | 80 | 0.608 | 66 | 79 | 48.65 | 48.62 |
| 12 | 64.54 | 120 | 0.538 | 91 | 113 | 64.53 | 64.55 |

- k=6 per-layer mean range: 28.9 to 54.0 (some layers do hit the hypothesized 28-35,
  the average does not).
- cross-check: bench_verify_k_72l.py B:9-14 uses real-trace unique unions U=10/29/48/78
  for k=1/4/8/16 from this same trace; our k=4=29.26 and k=8=48.63 match its 29/48.
- cot vs code halves are nearly identical: the ratio is regime-stable, safe to use as a
  stationary planning number.

### 3.2 w2 zskip behavior under batching (the negative result)

the huf_pair w2 zskip kernel skips at single-original-column granularity
(nc16_sfc_mxfp4.loom S:5364-5368: skip when activation==0 OR compressed length==0;
compaction scans are 64 columns, each wg processes 512). the dwz48 kernel likewise skips
one whole input column (nc16_dense_w2_zskip.loom DWZ:1661-1676).

- per-token w2 active-column fraction: mean 17.4% (per-layer range 11.9%-31.7%).
- because active column sets are sparse and near-disjoint across tokens, the union of
  active columns across k tokens is nearly the sum: modeled column-granular w2 byte ratio
  (batched vs sequential) = 0.977 (k=2), 0.941 (k=4), 0.914 (k=6), 0.890 (k=8), 0.851 (k=12).
  modeled because the trace stores per-token fractions and page/bucket counts, not
  per-column masks; each slot assumed p_t*4096 uniform-random active columns.
- exact 256-col-bucket ratio (bucket-active mask = bkt_pg_4k>0, exact from trace):
  0.862 / 0.731 / 0.657 / 0.606 / 0.536 for k=2/4/6/8/12. this granularity is NOT what the
  kernel uses; it is reported only to show that coarser skip units would look better on
  paper while reading far more absolute bytes (~15.2 of 16 buckets active per slot).
- conclusion: batching saves almost nothing on zskip-read w2 bytes. the moe win is
  concentrated in full-read components: expert w1 (read in full per expert-call, input is
  the dense 768-dim latent) and the e8m0 scale arrays (98,304 b per matrix per slot,
  nc16_decode_step.cc S:514-527), both of which dedup by the uniq ratio in 3.1.

### 3.3 expert hotness (for cache/prefetch planning)

- 12.0% of the 512 experts per layer are never used in 4096 tokens.
- top-64 experts cover 53.0% of token-expert calls; top-109 cover 68.0%; max 2771 tokens
  on one expert. router weights: min 6.0e-4, no near-zero pruning, top-10 always distinct.

## 4. what already exists at 071000c (do not rebuild)

the runtime verify-k scaffolding is largely present (nc16_decode_step.cc):

- k threading: k_init=min(k_tokens, vk_max_k) S:12624, k_cur S:12694, passed as &k_cur
  into the pipelined body S:12724-12727, mid-layer truncation write-back S:8728-8729.
- per-layer cross-token unique-expert dedup already built: S:8775-8797
  (VkUniqueExpert unique_exps[NC16_VERIFY_MAX_K*10], retains tok_ids/slot_ids/weights;
  at most k*10 unique experts per layer fetched/dispatched once).
- rollback infra: dsa_kv_rollback.CommitOrRollback (hot-ring restore in reverse write
  order) S:12848-12850; gdp_state_backup + VkDispatchGpuReplaySteps(n_accepted)
  S:9023-9029 (replay <0.5 ms, 0 weight reads); verify commit flushes only
  tok_idx < n_accepted_inputs S:12824-12844; gdp_spec_ring->CommitOrRollback S:12856.
- batched lm_head screen already amortized: VkRecordFinalReadoutAndLmHead S:8481-8494
  comment states the batched screen reads 397 mib q4_nib once across all k_cur tokens;
  selects vk_lmh_screen_k4/k8/k16 (these are v5 q4_g128 cs screen kernels, not penumbra).
- 1-cb reusable submit: nc16_decode_step_token S:11767; warm hit ->
  nc16_hal_reusable_submit_async(c->cached_1cb) -> one submit, one wait, gpu_submits++
  (S:11917-11923); miss -> record 72 sublayers + lm_head -> nc16_hal_batch_finalize_reusable
  (S:12239); cache key currently (mode, abliterate, cs_margin) S:11896-11902; comment
  S:11841-11842: one cb drops gpu_waits 29 -> 1.
- v5 has a native batched unique-expert branch in VkDispatchUniqueExpertsW1W2 (S:7654-8221,
  chunks of 10 experts, vk_mxfp4_v5_w1[_batch]/w2_zskip[_batch]); the v3 fallback
  (S:8223-8229) errors with "missing nc16_mxfp4_w1_verify_k / w2_raw_verify_k kernels".
- moe fetch path: resident hits via cache->Access/slab pool (S:6141-6225); misses via
  nvme o_direct demand + specprefetch (is_prefetch=true, qd default 4, S:6289-6322);
  verify-k drains prefetches first (S:12627).

the v6 gaps (what this track specifies): no IsV6Slab/HUF_PAIR branch in
VkDispatchUniqueExpertsW1W2 (S:7640-8362); DWZ-48 hard-rejects n_tokens!=1 (S:3050-3053);
the shk2_4w multi-token dispatch re-reads weights per token (grid.y=n_tokens, S:3026-3027);
no v6 e8m0 scale verify kernel; no multi-token penumbra lm_head export
(tlwu_spec.py V6_VERIFY_K_AUDIT lists all five as missing); the Vk* recording functions
never call MaybeCaptureTap, so a batched path would starve the tap-fed drafter context
unless tap capture is added (model_engine.py generate_speculative docstring).

## 5. verify-k roofline table (model; anchors in section 2, ratios in section 3)

model: weight-stationary batched verify. every full-read weight matrix is read once per
call and applied to all k tokens (register-fma, bit-exact accumulation order preserved).
zskip-read matrices (dwz48 w2, moe w2) read the union of active columns. sub-splits are
assumptions (section 12): dense full-read fraction 0.976 of the 3.83 gb (w2-zskip part
~2.4%, bottom-up from dwz48 per-column issued bytes ~5381 b x ~17% activity); moe w1+scale
fraction 0.847 of the 1.20 gb (probe bottom-up: w1 1.52 mib + w2 zskip 0.262 mib + scales
0.013 mib per expert-call, bx_common.py W1_B/W2_COL_B); kv/act/router optimistic =
0.30 gb once + 0.02 gb/k (fused gdp chunk + query-batched dsa), pessimistic = 0.30 gb x k
(current per-token sequential path).

| k | dense gb | moe gb | kv gb (opt) | total gb | ms @176.5 | ms @240 | ms/tok @240 | all-accepted tok/s @240 |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.83 | 1.20 | 0.32 | 5.35 | 30.3 | 22.3 | 22.29 | 44.9 |
| 2 | 3.83 | 1.05 | 0.34 | 5.22 | 29.6 | 21.8 | 10.88 | 91.9 |
| 4 | 3.82 | 0.92 | 0.38 | 5.12 | 29.0 | 21.3 | 5.33 | 187.5 |
| 6 | 3.82 | 0.84 | 0.42 | 5.08 | 28.8 | 21.2 | 3.53 | 283.5 |
| 8 | 3.82 | 0.78 | 0.46 | 5.06 | 28.7 | 21.1 | 2.64 | 379.4 |
| 12 | 3.82 | 0.70 | 0.54 | 5.06 | 28.7 | 21.1 | 1.76 | 569.3 |

vs the current sequential path (k x 30.20 ms, k x 5.33 gb): k=6 sequential = 181.2 ms /
32.0 gb, batched = 21.2-28.8 ms / 5.08 gb, i.e. 6.3x-8.6x less time and 6.3x less traffic.
the k=1 row reproduces the measured 30.2 ms at 176.5 gb/s by construction; the @240 column
is the recoverable target, not a measurement.

compute-bound check: dense arithmetic intensity at k=12 is ~18-40 flop/b (2 x ~2.9-6.4 g
params x k / 3.83 gb depending on the unverified bits/weight) vs machine balance
~120 flop/b (assumed ~28.7 tflops f32 = 40 cu x 128 fma/clk x 2 x ~2.8 ghz; no ghz constant
exists in the sources, UNVERIFIED) -> dram-bound for all k <= 12. register-fma is
sufficient; wmma is not needed for throughput (see 6.1).

## 6. kernel specs (bit-exactness constraint: per-token accumulation order must match the k=1 path)

### 6.1 dense shk2_4w weight-stationary multi-token gemv (new export, replaces grid.y re-dispatch)

current: sfc_bf16_shk2_gemv (nc16_sfc_bf16.loom S:3890) already launches
workgroups(ceil(n_out/64), n_tokens, 1) with per-token x indexing (S:4026-4053) and output
y[tok, row] (S:4128) - mechanically multi-token but each grid.y slice re-streams the whole
weight matrix, so dram traffic scales with k. decode: 4-way pipelined msb-first tans11,
96-bit reservoir, 6 b packed init per row (S:2814-2818, S:3987-3997), sm6 signed-6-bit side
stream 768 b per k16 tile (S:2903), scale const/row/col with packed per-column bases
(S:4013-4047); math is fp32 vector.dotf<reassoc|contract> 4xf32 (S:3410), one scalar
accumulator per thread per row, lds exactly 8192 b (2048-entry tlog=11 lut, S:3922-3928),
source-claimed ~40 vgpr 0 spills (S:3886, compiled value UNVERIFIED).

spec: keep the same decode and the same per-token k-ascending accumulation order; hold k
f32 accumulators per output row in registers (one per token) and issue k fmas per decoded
weight quad. dram traffic becomes independent of k. vgpr cost grows ~linearly in k
(+k accumulators + k x-vectors per k16 tile); the occupancy cliff model in section 7 gives
the k at which waves/simd drops a tier; beyond that cliff, tile output rows per thread
(fewer rows, more k per thread) or stage decoded bf16 tiles through lds. do NOT switch to
wmma_f32_16x16x16_bf16 for throughput: at k<=12 the kernel is dram-bound (section 5) and
wmma reorders accumulation, breaking bit-exactness vs the k=1 golden path.

### 6.2 dwz48 multi-token w2 zskip (new export; currently a hard error)

current: nc16_dwz48_w2_zskip (DWZ:1567) grid(ceil(k_split/2),1,1), wg 128, no token axis;
skip unit = one whole input column (3072 weights + stream + 3 sm6 tiles) when x[k]==0
(DWZ:1661-1676); 12 vector<4xf32> accumulators = 48 f32/thread; lds 4096 b; scalar fmaf;
issued bytes per active column ~5381 b fixed (5 b directory + 2304 b sm6 + 3072 b baseline
stream prefetch) plus variable refills; bit-exactness argument already proven for skipped
columns (exact +-0.0 terms never change an fp32 accumulator, DWZ header, memcmp==0 on cpu).

spec: x becomes [k, k_dim]; a column is decoded if any token has x[t,k]!=0 (union), decoded
once, and applied to all k tokens (zero activations contribute exact +-0.0, preserving
bit-exactness). expected byte saving is small (section 3.2: union ratio ~0.91 at k=6) but
this kernel is a correctness gate: without it verify-k k>1 errors at S:3050-3053.

### 6.3 v6 huf_pair unique-expert w1/w2 batch branch (the moe correctness gate + main moe win)

current kernels: nc16_k1_huf_pair_w1_batch (S:5035, grid(16, n_items, 1), wg 256 = 8
wave32, lds 16384 b expanded 2048x2xi32 lut, 16 wgs per item covering 4096 rows, item =
descriptor with slot/n_alive/e8m0 base/stream offsets) and nc16_k1_huf_pair_w2_zskip_batch
(S:5227, grid(8, n_items, 1), lds 20480 b actual, 8 wgs per item x 512 columns, output
partials [max_slots*8, 768]). older non-batch variants already carry a token axis
(grid.z=n_tokens, S:2412-2450). e8m0: 2^(e-128) exact incl subnormals (S:367-378), one i8
scale per 32-weight segment, fmaf(scale, dot, acc) (S:5166-5170). scale arrays 98,304 b per
matrix per slot (S:514-527 in the .cc; kernel views S:5146/S:5317).

spec: add the IsV6Slab branch to VkDispatchUniqueExpertsW1W2 (S:7640) that consumes the
already-built dedup list (S:8775-8797): one descriptor item per unique expert per layer,
with the m tokens that route to it gathered into a [m, 768] latent batch; w1 reads once and
issues m fmas per weight; w2 decodes union-active columns once and applies to the m tokens;
e8m0 scales read once per unique expert. store w2 scales pre-transposed to eliminate the
per-slot transpose traffic (transpose_w2_scales moves 196,608 b/slot, S:4574 comment;
the .cc already eliminated a 96 kib cpu transpose per expert at S:4061-4065). expected moe
bytes at k=6: 1.20 gb -> ~0.84 gb per call (ratio 0.696 = 0.847x0.659 + 0.153x0.914).

### 6.4 fused gdp chunk step (state amortization + k-token recurrence in one kernel)

current: VkDispatchGdpStepSeq (S:7085-7132) dispatches gdp_step grid(24,1,1) once per
token; state is externally sized (gdp_state_bytes S:9799-9801; snapshot comment 30.19 mib
total S:12644, ~0.94 mib/layer over 32 layers). the recurrence is sequential over tokens,
so per-token dispatch round-trips the state through dram k times.

spec: one kernel per gdp layer that loads the layer state once (~0.94 mib; fits in the
register file across 40 cus at ~24 kb/cu, or streamed through lds in chunks), applies the
k token updates in-kernel in order (householder chunked recurrence as in the cpu reference
gdp_mixer_chunkwise, GDP_CHUNK_TOK=32, 3 householders per token), writes state once.
rollback reuses the existing gdp_state_backup + VkDispatchGpuReplaySteps (<0.5 ms,
0 weight reads). the in_proj/wo projections feeding it are covered by 6.1 (batched gemm
m=k). gdp_in_proj alone is 12.1 ms of the k=1 baseline (S:11968 comment), the single
largest stage, so 6.1 applied to it is the biggest single ms win.

### 6.5 query-batched dsa decode (prefix kv read once)

current verify-k hot loop is strictly causal sequential append+decode per token
(S:7336-7364): n_ctx_bytes = n_tot x 256 x 4 bound per k and per v, i.e. ~2048 x n_tot
bytes/layer/token, ~16384 x n_tot across 8 layers per token (derived, not measured); at
n_tot=2048 that is 32 mib across 8 layers per token, paid k times.

spec: one decode kernel per dsa layer that reads the shared prefix kv once, appends the k
draft tokens' kv, and evaluates all k queries against prefix + earlier drafts with a
causal tree mask over the draft chain (no tree-mask argument exists in current
dispatches; causality is currently sequential n_tot=tp+1). rollback reuses
dsa_kv_rollback.CommitOrRollback. cold kv stays packed 512 b/token/layer fp8 (S:173-176).

### 6.6 penumbra multi-token lm_head export

current: VkRecordFinalReadoutAndLmHead selects vk_lmh_screen_k4/8/16, which are v5 q4_g128
cs screen kernels (tlwu_spec audit); the pen_eval_* phase-b fallback exists
(pen_eval_tau/pen_collect/pen_eval_ids/pen_fallback_scan/pen_argmax, S:8533-8618) but no
dedicated multi-token penumbra bitplane verify export is wired. the batched screen already
reads the 397-416 mib head once across all k tokens (S:8481-8482 comment), so the export
must preserve that property for the v6 penumbra format. lm_head is 262144x3072
(416.3 mb cold per bench B:section 4 comment).

### 6.7 gpu drafter forward_block + candidate head inside the same cb (t_draft 30 -> ~6 ms modeled)

drafter facts (verified from bin header + config + readme): dflash2_tlwu_q3.bin,
DF2P0001 v1, 78 tensors, 424.8M params exact (parsed from header), 164.85 mib packed
q3_g64 (152.2 mib data + 12.7 mib scales), 810.3 mib bf16 equivalent; 5 layers, hidden
3072, ffn 6144, 16 q heads / 2 kv heads / head_dim 128, sliding window 2048, block 16
(anchor + 15 masked), tap features = target layers 5/21/39/57 + final readout 72
concatenated 15360 -> fc; candidate selector rank 256 top-k 32 lives in the separate
model.safetensors; draft() caps k <= block-1 = 15 (tlwu_spec.py T:526-528; the header
text saying k=16 is inconsistent with the code, verified). the engine loads it with
device="cpu" (model_engine.py:3819 @6bf3226) and draft() always runs a full block-16
forward_block regardless of k (T:531-535), so t_draft is ~independent of k.

spec: run forward_block on gpu inside the verify cb (weights resident as q3_g64 packed
165 mib + on-gpu dequant per call, recommended over 810 mib bf16 residency for the 16 gib
cap; dequant ~424.8M params is ~0.1-0.2 ms of compute at f32 rates), then candidate
proposal = drafter hidden @ the target's own penumbra lm head (the readme states the
target supplies embedding and lm head, they are not stored in the drafter) producing
top-32 candidates, then the rank-256 selector walk. modeled t_draft ~5-7 ms per call
(810 mib bf16 or 165 mib packed + 416 mib head at 240 gb/s + ~14 gflop block-16 compute),
vs ~25-35 ms modeled on cpu (measured cpu constants: ~3 gb/s single-thread stream,
~235 gflops f32 single-core, 32 cores; multi-core scaling assumed, UNVERIFIED - no torch
was available to measure the real forward).

tap capture wiring (required, easy to miss): the batched vk* path must call
MaybeCaptureTap for all k positions (5 taps x 3072 f32 per token) or the drafter context
starves; the sequential path ingests taps per stepped token today.

## 7. occupancy / vgpr / lds cliff model (from 46adfee:scripts/loom_kernel_card.py)

verbatim model (L:429-433): vgpr/sgpr tier = min(floor(pool/rounded), max_sub);
lds tier = min((floor(pool/rounded)*wg_flat)//(4*sub), max_sub); rounded =
ceil(units/granularity)*granularity; pool units and granularity are parsed from compiler
reports and are subgroup-size normalized ("1536/24 for wave32, 768/12 for wave64",
L:432-433); max_subgroups_per_simd default 16 (L:546); lds domain = 4 simds (L:51);
grid capacity = cus x simds x max_sub wave slots (L:995-997). cliff margins are computed
as units-to-next-tier and units-above-current-tier (L:489-535).

derived but UNVERIFIED as hardware constants: if 1536/24 and 768/12 are the vgpr
pool/granularity pairs, full 16-wave occupancy requires raw vgpr units <= 96 (wave32) or
<= 48 (wave64). the card contains no fma/wmma ops-per-clock constants and no ghz constant;
its ms model is measured-profile + bytes (floor_ms = bytes/target_gbps, L:848-850).

action for neon: run loom-compile --compile-report=details on each new kernel and feed the
reports to loom_kernel_card.py to get exact vgpr/lds tiers per k variant; pick the k
tiling that stays on the top tier. source-claimed (uncompiled) resource numbers to beat:
shk2_gemv ~40 vgpr + 8 kib lds; dwz48 48 f32 accum/thread + 4 kib lds; huf_pair w1 batch
16 kib lds, w2 batch 20 kib lds.

## 8. 1-cb architecture for variable k

- extend the reusable-cb cache key (currently mode/abliterate/cs_margin, S:11896-11902)
  with k; pre-record one reusable cb per k in {1,2,4,6,8,12} (record-on-miss, replay-on-hit
  keeps gpu_submits=1.0 per iteration; cbs hold commands only, not data). the existing
  vk_lmh_screen_k4/k8/k16 slot pattern shows the codebase already thinks in per-k slots.
- alternative: a single indirect cb with k in a gpu-visible descriptor (launch configs
  already take n_tokens/n_items: shk2_gemv grid.y=n_tokens S:3897, huf_pair batch
  grid.y=n_items S:5040/S:5232). per-k register tiling may still force per-k kernel
  variants, so per-k recorded cbs are recommended first; indirect as phase 2.
- adaptive k: host picks k per iteration from remaining tokens and acceptance history
  (draft_minmax stats exist in health_snapshot); mid-iteration truncation already exists
  (*io_k_cur S:8640, write-back S:8728-8729) for early exit when a rejection is known
  mid-layer.
- acceptance + rollback submit accounting: argmax-vs-draft comparison runs on gpu
  (existing pen_argmax/pen_eval_ids phase-b kernels). two options:
  (a) host-driven commit/rollback with a second small submit only on rejection iterations
  (amortized gpu_submits ~1.0-1.3; matches the existing CommitOrRollback infra; recommended
  first), or (b) fully gpu-predicated rollback recorded inside the one cb (needs
  indirect/self-modifying command support in the hal - UNVERIFIED capability).
- specprefetch interplay: verify-k already drains prefetches first and submits unique cold
  misses as demand (S:12627); with dedup, cold misses per layer <= uniq(k) from section 3.1,
  which reduces exposed nvme time proportionally (t_ssd_exposed modeled as 0 in section 9;
  sensitivity: whole-page nvme 6.24 gb/s per analyze_decode_28layers.py SN5000S table).

## 9. tok/s operating surface (model)

formula: effective tok/s = E[emitted] / (t_draft + t_verify(k) + t_ssd_exposed), with
E[emitted] = 1 + sum_{i=1..k} alpha^i (iid per-token acceptance model; the +1 is the
correction/bonus token that is always emitted, matching generate_speculative semantics).
alpha anchors from the drafter readme's measured acceptance lengths at k=15 greedy
(h200/onnx runtime): pooled al=3.481 -> alpha=0.714; gsm8k 4.434 -> 0.779; math500 3.479 ->
0.714; humaneval 3.475 -> 0.714; mbpp 3.304 -> 0.698; aime 3.020 -> 0.669; mtbench 2.855 ->
0.650. chain correlation is not modeled (section 12).

scenario a: gpu drafter 6 ms (modeled), bw 240, kv optimistic, t_ssd=0.
scenario b: cpu drafter 30 ms (modeled), bw 176.5, kv pessimistic, t_ssd=0.

effective tok/s, scenario a:

| k \ alpha | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---|---|---|---|---|---|
| 2 | 78.9 | 83.3 | 87.9 | 92.7 | 97.6 | 102.8 |
| 4 | 101.4 | 111.6 | 123.0 | 135.7 | 149.8 | 165.5 |
| 6 | 112.6 | 127.6 | 145.5 | 166.8 | 192.1 | 222.1 |
| 8 | 118.1 | 136.6 | 159.8 | 189.1 | 226.1 | 273.0 |
| 12 | 121.9 | 144.2 | 174.5 | 216.4 | 275.4 | 359.4 |

effective tok/s, scenario b (current cpu drafter): k=2: 35.9-46.7; k=4: 43.6-71.1;
k=6: 45.9-90.6; k=8: 45.9-106.1; k=12: 43.4-128.1 across alpha 0.70-0.95. at pooled
alpha=0.714 this is ~45-52 tok/s: barely above the 33.1 baseline. the cpu drafter must move.

measured-al anchored points (scenario a): pooled alpha=0.714 -> k=6: 116.6, k=8: 122.9,
k=12: 127.5 tok/s. gsm8k alpha=0.779 -> k=6: 137.4, k=8: 149.2, k=12: 160.3. mtbench
alpha=0.650 -> k=6: 100.1, k=8: 103.3, k=12: 105.1.

required pins (scenario a verify times; t_draft budget = E[emitted]/target - t_verify):

100 tok/s sustained: k=6 needs t_draft <= 13.5 ms at alpha=0.75, <= 24.1 ms at 0.85,
<= 31.0 ms at 0.90 (t_verify 21.2 ms); k=8: <= 15.9 / 30.1 / 40.2 ms; k=12: <= 18.0 / 37.5
/ 53.5 ms; k=4: <= 9.2 / 15.7 / 19.6 ms.
140 tok/s burst: k=6: <= 3.6 ms at 0.75, <= 11.2 ms at 0.85, <= 16.1 ms at 0.90; k=8:
<= 5.3 / 15.5 / 22.7 ms; k=12: <= 6.8 / 20.8 / 32.2 ms; k=4: <= 0.5 / 5.2 / 7.9 ms.

reading: 100 tok/s sustained is comfortable at k=6-8 for any alpha >= 0.75 with a gpu
drafter in the 6-15 ms range; 140 burst needs alpha >= 0.80 at k=6-8, or alpha ~0.78
(gsm8k-like) at k=8-12. at the measured pooled alpha=0.714, plan on ~117-128 tok/s
sustained and treat 140 as burst-only on easier distributions.

## 10. rss budget check (must be re-verified after implementation; not measured here)

baseline <= 16.00 gib, 0 swap. deltas from this design: k-token activation buffers
(~k x a few mb), unique-expert descriptor lists (<= k*10 per layer x 28 layers, small),
gdp state backup 30.19 mib (already exists), dsa hot-ring rollback slots (already exist),
gpu drafter +165 mib packed q3_g64 (recommended) or +810 mib bf16, candidate selector
(from model.safetensors, size not measured here). keep the packed-drafter option to stay
inside the cap; re-run assert_total_ram_within_cap per emitted token as
generate_speculative already does.

## 11. build order, prioritized by modeled ms saved at k=6 vs the sequential path (181.2 ms)

1. dense weight-stationary multi-token shk2_4w gemv (6.1), applied to gdp in_proj/wo first
   (gdp_in_proj is 12.1 ms of the k=1 baseline): ~19.2 gb traffic avoided -> ~80 ms @240
   (~109 ms @176.5). biggest single win.
2. v6 huf_pair unique-expert w1/w2 batch branch (6.3): ~6.4 gb avoided -> ~27 ms @240.
   also the correctness gate for moe.
3. penumbra multi-token lm_head export (6.6): ~2.1 gb avoided at k=6 -> ~9 ms @240
   (overlaps item 1 if lm_head is inside the task's 3.83 gb dense bucket; listed separately
   because it is a distinct kernel family).
4. fused gdp chunk step (6.4) + query-batched dsa decode (6.5): ~1.4 gb avoided -> ~6 ms
   @240 plus removal of per-token dispatch overhead and state round-trips.
5. dwz48 multi-token w2 zskip (6.2): small bytes (~2 ms) but a hard correctness gate
   (current code errors on n_tokens!=1).
6. v6 e8m0 scale batch + pre-transposed scale storage (6.3): ~1-2 ms plus removal of
   per-expert transpose traffic.
7. gpu drafter forward_block + candidate head in-cb (6.7): t_draft ~30 -> ~6 ms modeled,
   ~24 ms per iteration at pooled acceptance. without this, items 1-6 only reach
   ~45-52 tok/s (scenario b).
8. tap capture wiring for the batched path (6.7 note): not a ms win, but mandatory for
   the tap-fed drafter to keep working.

suggested k ladder for neon: implement k=4 and k=8 first (matches existing
vk_lmh_screen_k4/k8 slots and the bench's k_vals), then k=2/6/12.

## 12. assumptions, unverified items, and risks (read before quoting any number)

- all t_verify and tok/s numbers are model-based. no gpu was compiled, dispatched, or
  measured (cpu-only constraint). the 30.20 ms / 5.33 gb k=1 baseline is task-provided and
  was not found in source comments.
- t_draft cpu ~30 ms and gpu ~6 ms are modeled from measured cpu constants (~3 gb/s
  single-thread stream, ~235 gflops f32 single-core, 32 cores) and the exact bin-header
  param count (424.8M); no torch was available to execute the real drafter forward.
  multi-core scaling efficiency is assumed, not measured.
- the alpha iid model is calibrated to readme-measured AL at k=15 on h200/onnx; acceptance
  correlation within a draft chain is not modeled, and the tlwu tap-fed wiring may shift
  acceptance vs the readme's original conditioning. treat alpha as a swept parameter,
  which is why section 9 presents the full 0.70-0.95 surface.
- sub-split assumptions: dense full-read fraction 0.976, moe w1+scale fraction 0.847,
  kv optimistic/pessimistic bounds. scenario a/b bracket them; exact packed bytes per
  expert are descriptor-driven and UNVERIFIED (probe constants used: w1 1.45 mib tans
  slab, w2 368 b/col, scales 98,304 b per matrix per slot from .cc S:514-527).
- compiled vgpr/lds/occupancy of all existing kernels is UNVERIFIED (source claims only);
  the derived <=96/<=48 vgpr full-occupancy thresholds are conditional on interpreting
  the card's 1536/24 and 768/12 pairs as pool/granularity.
- the 176.5 vs 240 gb/s gap at k=1 is decode/ISA overhead; how much of it closes when
  decode amortizes over k tokens is unmeasured. the surface is presented at both
  bandwidths for this reason.
- t_ssd_exposed assumed 0 (specprefetch keeps up); cold-miss nvme would add exposed time
  proportional to unique cold experts (6.24 gb/s whole-page).
- hal support for gpu-predicated rollback or indirect command buffers is UNVERIFIED.
- bit-exactness of every proposed kernel is argued from existing code comments (dwz48
  +-0.0 proof, shk2 same-order fma) but no 12/12 golden re-run was possible here.
- a different worker's live gpu bench (tests/bench_k1_v5_72l.py --mode e2e_gpu) was
  running on the machine during this task; this worker did not touch the gpu or that
  process.
- board note: the shikigami board connector exposes only start/ship by numeric id with no
  list action, and no item id was provided with this task, so no board start/ship was
  performed.

## 13. not exercised

no gpu kernel compiled or run; no loom-compile occupancy reports generated; no bit-exact
golden re-verification (12/12) executed; no live tok/s or gb/s measurement of any proposed
kernel; drafter forward_block not executed (no torch in the allowed pythons); nvme
specprefetch behavior not measured; rollback and commit paths not executed; adaptive-k
policy not implemented; indirect-cb variant not designed in detail; k>12 not modeled
(draft() caps at 15; trace windows measured to k=12); prefill-path verify-k not analyzed
(decode trace only).
