# forensic trace 04: 72-sublayer 1-cb dispatch graph, barrier autopsy, and nc16_hal_profile bottlenecks at 071000c

worker: nemochonk-dissect04-1cb-graph. pure forensics, no repo files modified, no builds, cpu-only (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""), nice -n 19, scratch in /tmp/dissect_v6/04/.

## 0. headline (read this first)

- primary metric: no code changed, so no delta vs the 30.20 ms/tok baseline. the 30.20 ms figure itself is doc-sourced only (results/arch_v7/10_v7_master_blueprint.md:331, "v6 from 30.2 ms to 55-57 ms/tok under sibling cpu load"); no log in this session reproduces 30.20 ms. the closest primary-source numbers at 071000c: production-mode p50 35.6-36.2 ms/tok (ab.log, 1 submit + 1 wait per token) and profile-mode spans 37.753 ms and 43.567 ms/tok (two nc16_hal_profile device logs). profile mode inflates the span; treat all per-dispatch averages below as upper bounds.
- mission hypothesis "loom_gpu_hal.cc emits a conservative flush between EVERY dispatch" is refuted in code: barriers are emitted only at barrier_after != 0 sites plus batch-begin, submit, and finalize. the record path already pairs independent dispatches with barrier_after=0 on the first of each pair.
- measured aggregate gap/barrier cost: 0.511 ms/tok (dispatch_tally_k1.log) and 0.455 ms/tok (k1_profile_fixed.log), i.e. 1.2-1.4% of the profiled span, with a uniform +0.7..0.8 us gap between consecutive tail dispatches. the mission's "0.4-1.2 ms pure bubble" estimate lands at its low end and is mostly real, but it is the total gap, not an additional hidden drain on top of dispatch time.
- the multi-ms items in the token are not barrier problems: nc16_k1_bf16_v5_multi [291x1] (gdp in_proj 6-way) measures 13.07-13.08 ms/tok (30-35% of span, a bytes/codec problem), and penumbra_fallback_scan averaged 4.537 ms/tok in one log (max 36.3 ms single invocation) vs 0.001 ms/tok in the cleaner log (an algorithmic overflow re-scan, workload-dependent).
- no existing log exercises the v6 megakernel path (k1_huf_pair_w1_batch, v6_shk2_ksplit, sfc_bf16_shk2_gemv, k1_bf16_w2_zskip). both device logs show only v5-named kernels. the 071000c headline kernels are unprofiled in every log found; they appear only in 1-wg sanitizer correctness gates (live_soak_logs/sanitizer_gate_1wg.log).

## 1. sources read (primary) and evidence status

read in full or in targeted ranges:
- git show 071000c:runtime/nc16_decode_step.cc (13370 lines; extracted to /tmp/dissect_v6/04/nc16_decode_step.cc)
- git show 071000c:runtime/loom_gpu_hal.cc (1363 lines; /tmp/dissect_v6/04/loom_gpu_hal.cc)
- git show 071000c:runtime/nc16_decode_step.h (720 lines; ws layout struct at lines 264-330)
- engine/config.py (HYBRID_LAYER_PATTERN + parse_layer_schedule, run live: 44 blocks, 72 sublayers, asserts pass)
- engine/model_engine.py:1290-1360 (decode ws slice layout, bump allocator)

logs found and read (none exist in the main repo results/ tree; all live in seimei worktrees):
- /home/q/.local/share/seimei/worktrees/ea4e4bce-nemochonk-v6-neon-22ms/results/kill_build_ksplit_logs/dispatch_tally_k1.log (worktree at 071000c; span 43.567 ms/tok, 747 dispatches/tok, gaps 0.511 ms/tok, p50 42.846 ms)
- /home/q/.local/share/seimei/worktrees/1361e697-nemochonk-v6-grind-r1/results/kill_build_ksplit_logs/k1_profile_fixed.log (span 37.753 ms/tok, 747 dispatches/tok, gaps 0.455 ms/tok, p50 39.909 ms; identical copy also in the a6c46b3c worktree at 071000c)
- .../kill_build_ksplit_logs/ab.log (production-mode interleaved A/B, p50 35.6-36.2 ms/tok, gpu_submits=1.0, gpu_waits=1.0 per token)
- sibling reports results/dissect_v6/02_moe_huf_e8m0_isa.md and 03_dwz_gdp_dsa_isa.md (concurrent workers; 03 cites the same dispatch_tally_k1.log)

unverified / not available:
- pm4 packet-level emission (EVENT_WRITE, RELEASE_MEM, SURFACE_SYNC, CS_PARTIAL_FLUSH) happens inside the external hrx-loom 0.3.0 runtime (iree_hal + libamdf, iree/hal/driver/amd registration per loom_gpu_hal.cc:1,23,247). that driver source is not vendored in this repo or in upstream/ (upstream/loom-fun-nano is a model package). the barrier-to-pm4 mapping below is therefore stated at the iree_hal_command_buffer_barrier call level only; any pm4 packet claim is unverified.
- the 30.20 ms baseline: doc-sourced, not log-verified here.
- per-dispatch durations in profile mode may be inflated by IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA (loom_gpu_hal.cc:988-991); the size of that tax is unverified (profiled p50 39.9-42.8 ms vs production p50 35.6-36.2 ms in different sessions, so not directly comparable).
- whether production mode (no profiling) achieves dispatch overlap for barrier_after=0 pairs: unverified. in both profile logs span = sum(dispatches) + gaps exactly, which means no measurable overlap occurred under profiling.

## 2. the graph: 44 blocks / 72 sublayers (engine/config.py, parser run live)

pattern "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-M-" parses to (repo's own asserts pass):

| block type | count | sublayers | record path |
|---|---|---|---|
| linear_attention (pure gdp) | 12 | 12 | RecordNonMoeBlock, nc16_decode_step.cc:5105-5253 |
| mlp (dense) | 4 | 4 | RecordNonMoeBlock |
| shortcut_moe_gdp (gdp + moe) | 20 | 40 | inline wave loop, nc16_decode_step.cc:11943-12232 |
| shortcut_moe_attn (dsa + moe) | 8 | 16 | inline wave loop |
| total | 44 | 72 | plus RecordFinalReadoutAndLmHead, :5672-5960 |

config: dim=3072, vocab=262144, n_experts=512, topk=10, n_moe_layers=28, n_gdp_layers=32, n_dsa_layers=8, dsa_topk=2048.

warm 1-cb gate (nc16_decode_step.cc:11878-11885, can_chained_1cb): !disable_chained_1cb && !ProfActive() && UseK1FastPath() && consec_zero_miss_layers >= 28 && k1_gpu_route_top10 && k1_gdp_step_fast_gated && dsa_kv_append_bf16 && gpu_item_to_slot_off != 0 && any_valid_v5_slot >= 0 && n_moe_layers <= 28 && n_experts <= 512 && topk <= 10 && n_total_kv <= dsa_topk && n_total_kv <= max_hot_kv_tokens. note: ProfActive() is gated on NC16_PROFILE_STAGES / NC16_PROFILE_K1 (nc16_decode_step.cc:948-950, 10043-10050), not on NC16_HAL_PROFILE, so the hal device profiler can profile the 1-cb path (both logs did: "8 steady 1-cB subs", gpu_submits=1.0). on a reuse hit the token is exactly one nc16_hal_reusable_submit_async + one WaitSignal (:11900-11920); the whole graph including all barriers is baked into the reusable cb at record time and re-executed every token.

## 3. per-token dispatch census

static model (from first-hand read of the record path; v5-kernel branch, which is what both logs exercised; tap capture off, abliterate off, penumbra greedy):

| block | dispatches/tok | barriers/tok | key sites |
|---|---|---|---|
| linear_attn x12 | 5 each = 60 | 5 each = 60 | rmsnorm(b=1) :5113, gdp in_proj multi/shk2(b=1) :5219-5226, gdp_step(b=1) :5229, gdp_wo ksplit(b=1) :5233 + combine(b=1) :5236 |
| mlp x4 | 4-5 each = 16-20 | same | rmsnorm(b=1) :5110, w1 shk2 or ksplit+combine :5119-5130, w2 zskip+combine (zskip b=1 inside DispatchK1W2ZskipAndCombine :1926) or ksplit+combine :5133-5145 |
| moe_gdp x20 | 22 each = 440 | 14 each = 280 | wave schedule :11955-12135 (detail below) |
| moe_attn x8 | 24 each = 192 | 16 each = 128 | :12086-12135 plus dsa kv_append + dsa_decode_core :12104-12130 |
| final readout + penumbra tail | 7 | 7 (+2 cb-level) | :5678-5830 |
| total | ~715-719 | ~493-497 + begin + finalize | |

with tap capture on add 5 dispatches; with abliterate on add up to 44. census subagent static count of the record path: 81 dispatch sites = 56 barrier=1, 14 barrier=0, 11 without a barrier parameter; inline moe loop 49 sites (33 b=1 / 14 b=0 / 2 no-param), RecordNonMoeBlock 32 sites (23 b=1 / 0 b=0 / 9 no-param). RecordNonMoeBlock has zero barrier=0 sites: every dispatch there is followed by a full barrier.

measured cross-check (both device logs agree): 747 dispatches/tok. top families (n/tok, ms/tok, avg us, grid, from dispatch_tally_k1.log; k1_profile_fixed.log in parentheses where it differs):

| kernel | grid | n/tok | ms/tok | avg us |
|---|---|---|---|---|
| nc16_k1_bf16_v5_multi (gdp in_proj 6-way) | 291x1 | 32.0 | 13.082 (13.065) | 408.8 (408.3) |
| nc16_penumbra_fallback_scan | 200x1 | 0.5 | 4.537 (0.001) | 4537.1 (0.7) |
| nc16_k1_mxfp4_v5_w1_batch (moe w1) | 32x10 | 28.0 | 3.513 (3.178) | 125.5 (113.5) |
| nc16_k1_e8m0_v5_batch | 20x1 | 28.0 | 2.985 (2.726) | 106.6 (97.4) |
| nc16_k1_bf16_v5_ksplit (shared_w1) | 64x4 | 28.0 | 2.888 (2.866) | 103.1 (102.3) |
| nc16_k1_mxfp4_v5_w2_zskip_batch (moe w2) | 8x10 | 28.0 | 2.519 (2.425) | 90.0 (86.6) |
| nc16_k1_bf16_v5_w2_zskip (shared_w2/mlp_w2) | 64x3 | 32.0 | 2.153 (2.090) | 67.3 (65.3) |
| nc16_k1_bf16_v5_ksplit (mlp_w1) | 192x4 | 4.0 | 1.654 (1.689) | 413.4 (422.2) |
| nc16_k1_bf16_v5_ksplit | 48x4 | 36.0 | 1.488 (1.431) | 41.3 (39.8) |
| nc16_k1_bf16_v5_ksplit (gdp_wo/shared_w2) | 48x8 | 32.0 | 1.308 (1.308) | 40.9 (40.9) |
| nc16_k1_ksplit_combine | 12x1 | 100.0 | 1.086 (0.990) | 10.9 (9.9) |
| nc16_k1_bf16_v5_multi_ks (dsa_multi) | 72x8 | 8.0 | 1.004 (0.998) | 125.5 (124.7) |
| nc16_penumbra_screen_w | 200x1 | 0.5 | 0.918 (0.853) | 917.7 (852.9) |
| nc16_k1_gpu_route_top10 | 1x1 | 28.0 | 0.834 (1.029) | 29.8 (36.8) |
| nc16_k1_bf16_v5_ksplit (moe_down) | 12x16 | 28.0 | 0.718 (0.690) | 25.6 (24.7) |
| nc16_k1_bf16_v5_ksplit (moe_gate) | 8x16 | 28.0 | 0.534 (0.500) | 19.1 (17.9) |
| nc16_penumbra_eval_ids | 1024x1 | 0.5 | 0.416 (0.124) | 416.1 (124.4) |
| nc16_k1_gdp_step_fast_gated | 24x1 | 29.0 | 0.396 (0.399) | 13.7 (13.7) |
| nc16_k1_hc_read_norm | 1x1 | 100.5 | 0.298 (0.280) | 3.0 (2.8) |
| nc16_k1_w2_combine_rmsnorm | 1x1 | 28.0 | 0.177 (0.161) | 6.3 (5.8) |
| nc16_k1_dsa_decode_coop_dyn | 8x1 | 8.0 | 0.092 (0.085) | 11.5 (10.7) |
| nc16_vec_add_write_streams | 12x1 | 28.0 | 0.069 (0.066) | 2.5 (2.3) |
| nc16_dsa_kv_append_bf16_dyn | 1x1 | 8.0 | 0.014 (0.013) | 1.8 (1.6) |
| nc16_penumbra_argmax | 1x1 | 0.5 | 0.003 (0.004) | 3.3 (3.6) |

model-vs-log validation: hc_read_norm n=100.5/tok measured vs 101 predicted statically (16 non-moe + 56 wave-1 + 28 ffn + 1 final). ksplit grids match the k1 ksplit table in ComputeK1AuxLayout (:10372-10503): moe_gate/moe_down ks=16, shared_w1/moe_up/dsa_wo ks=4, shared_w2/gdp_wo/mlp_w2 ks=8, mlp_w1 ks=4, dsa_multi ks=8 (v5) with grid 72x8. the log's 747 total matches the static model's ~715-770 range once the no-barrier-param sites and small combines are included.

per-moe_gdp-block wave anatomy (first-hand, :11955-12135): wave 1 = moe_pre_norm rmsnorm (b=0) + attn_norm rmsnorm (b=1); waves 2-3 = moe_gate ksplit (b=0) + moe_down ksplit (b=1), then comb gate (b=0) + comb down (b=1); wave 4 = gpu_route_top10 (b=1, alone); wave 5 = e8m0_batch (b=0) + gdp in_proj (b=1); wave 6 = gdp_step_fast_gated (b=1, alone); wave 7 = w1_batch (b=0) + gdp_wo ksplit (b=1); wave 8 = comb gdp_wo (b=1, alone); wave 8b = ffn rmsnorm (b=1, alone); wave 9 = w2_batch (b=0) + shared_w1 (b=1), then w2_combine_rmsnorm (b=1, alone in the shk2 branch; paired b=0 with comb shared_w1 in the else branch); wave 10 = shared_w2 zskip (b=0) + moe_up ksplit (b=1), then comb shared_w2 (b=0) + comb moe_up (b=1); wave 12 = vec_add_write_streams (b=1) + optional abliterate.

## 4. barrier autopsy (mission item 2)

hal emission points (loom_gpu_hal.cc), all iree_hal_command_buffer_barrier calls with no buffer ranges (global scope):
- batch begin: one host-write-visibility barrier, source HOST_WRITE|DISPATCH_WRITE -> target DISPATCH_READ|WRITE, stages HOST|DISPATCH -> DISPATCH (:1007-1021). baked into the reusable cb, so it executes every token.
- per dispatch: only when barrier_after != 0 (:1147-1148 -> nc16_hal_batch_barrier :1040-1061), full DISPATCH_WRITE -> DISPATCH_READ|WRITE, stages DISPATCH -> DISPATCH.
- submit: one barrier before queue_execute (:1160-1177); host_visible variant targets HOST_READ|DISPATCH_READ.
- finalize_reusable: one barrier DISPATCH_WRITE -> HOST_READ|DISPATCH_READ (:1294-1306), baked into the reusable cb.
- reusable submit: no barrier at all (:1321-1349).

refutation of the mission hypothesis: the hal does not flush between every dispatch. the record path sets barrier_after=0 on the first dispatch of each independent pair (14 such sites in the inline moe loop per the census subagent), and InitV5Ksplit's build loop barriers only on the last of ~100 independent build dispatches (:2600-2657, "const int bar = (i + 1u == list.size()) ? 1 : 0"). the conservative part that remains: every barrier that is emitted is global (no buffer ranges), so each one drains the whole pipeline and invalidates read caches for all buffers, not just the producing one.

measured cost: gaps/barriers 0.511 ms/tok (log 1) and 0.455 ms/tok (log 2) out of spans 43.567/37.753 ms (1.17-1.21%). the last-15 tail in both logs shows a uniform +0.7..0.8 us gap between every consecutive dispatch, all of which are b=1 sites in that region. dividing the aggregate gap by the static barrier count (~495/tok) gives ~0.9-1.0 us per barrier boundary on gfx1151 under profiling; the mission's 0.5-1.5 us per drain range is consistent with this. in both logs span = sum(dispatches) + gaps exactly, so no measurable dispatch overlap occurred under profiling; whether the b=0 pairs overlap in production mode is unverified (no production-mode device profile exists).

correction to sibling report 03: it attributes part of the 0.511 ms gaps to per-dispatch ProfSyncFlush in profile mode. the evidence here contradicts that for this log: ProfSyncFlush is a no-op unless ProfActive() (:955-956), ProfActive() is gated on NC16_PROFILE_STAGES/NC16_PROFILE_K1 (:948-950, 10043-10050), and the log's cpp_per_tok_ms shows gpu_submits=1.0, which is impossible if ProfSyncFlush had fired (it does submit+wait+begin per call). the 0.511 ms is in-cb barrier/launch gap, not instrumentation. the profile-mode span inflation caveat (metadata retention) still applies to per-dispatch durations.

pm4 level: unverified (external hrx-loom 0.3.0 / iree amd driver, not vendored). at the iree level each b=1 barrier is a full dispatch-stage execution barrier with dispatch-write source scope; on amd direct drivers this class of barrier typically maps to a release-mem with cache flush plus an acquire-mem invalidate and a pipeline wait, but the exact packet sequence for the pinned runtime was not inspected.

## 5. grid sizes vs 40 cus (mission item 1, tail-wave cliff)

census subagent: 29 distinct gx expressions, 12 gy, 2 gz, 48 complete grid triples across 131 direct Dispatch calls; no literal gx is divisible by 40; literal gx values are 1, 3, 8, 12, 16, 24, 32, 64. measured grids and wave math on 40 cus:

| grid | total wgs | waves | tail wave fill |
|---|---|---|---|
| 291x1 (gdp in_proj) | 291 | 7.275 | 11/40 (29 cus idle in tail) |
| 192x4 (mlp_w1 ksplit) | 768 | 19.2 | 8/40 (32 idle) |
| 64x4 (shared_w1) | 256 | 6.4 | 16/40 |
| 48x8 | 384 | 9.6 | 24/40 |
| 48x4 | 192 | 4.8 | 32/40 (8 idle) |
| 64x3 (w2_zskip) | 192 | 4.8 | 32/40 |
| 72x8 (dsa_multi) | 576 | 14.4 | 16/40 |
| 12x16 (moe_down) | 192 | 4.8 | 32/40 |
| 8x16 (moe_gate) | 128 | 3.2 | 8/40 (32 idle) |
| 32x10 (w1_batch) | 320 | 8.0 | exact |
| 8x10 (w2_batch) | 80 | 2.0 | exact |
| 200x1 (penumbra screen/scan) | 200 | 5.0 | exact |
| 24x1 (gdp_step) | 24 | 0.6 | 24/40 |
| 20x1 (e8m0) | 20 | 0.5 | 20/40 |
| 12x1 (combines, vec_add) | 12 | 0.3 | 12/40 |
| 8x1, 3x1, 2x1, 1x1 | 1-8 | <0.2 | mostly idle |

the big gemv grids waste a tail wave worth roughly (40 - tail)/40 of one wave each; for the 408 us in_proj that is on the order of 10 us per dispatch x 32 = ~0.3 ms/tok est. the tiny grids (1x1 route_top10, 1x1 rmsnorm, 24x1 gdp_step, 8x1 dsa_decode) are latency-bound and mostly cannot fill the gpu alone; the wave pairing exists precisely to co-schedule them with big kernels, but per section 4 no overlap was measurable under profiling.

## 6. redundant zero-inits, memsets, tiny dispatches (mission item 3)

memsets: 21 std::memset in nc16_decode_step.cc (census subagent count; 20 zero-fill, one -1 fill at :8777). nearly all are one-time init (ctx create :13004/:13022, probe ctxs, vk init :8478-8479/:8917, k1 aux :10935, dsa hot kv reset :11715). per-token host memsets exist only in the cold path (h_act zero, ~3 us for 160 KiB, :6372 with the code's own comment; subset-scoped variant :3897) and in tap-capture mode (:11795-11796, non-default). no standalone zero/fill/clear kernel dispatches exist; zeroing is fused into producers (pen_screen_w "zeroes surv_cnt & overflow", :5700 comment; the w1 kernel deliberately stores only alive rows with no zero-init, :4209 comment). mission item 3's memset hypothesis is refuted as a per-token cost.

tiny dispatches (measured, sub-10 us families): route_top10 1x1 avg 29.8-36.8 us x28 = 0.83-1.03 ms/tok (the largest tiny item, fully exposed alone in wave 4); hc_read_norm 1x1 avg 2.8-3.0 us x100.5 = 0.28-0.30 ms/tok; w2_combine_rmsnorm 1x1 avg 5.8-6.3 us x28 = 0.16-0.18 ms/tok; ksplit_combine [2x1]/[3x1]/[16x1]/[18x1]/[48x1] avg 1.8-3.2 us, n=4-100 each; vec_add_write_streams 12x1 avg 2.3-2.5 us x28 = 0.07 ms/tok; dsa_kv_append_dyn 1x1 avg 1.6-1.8 us x8; penumbra_argmax 1x1 avg 3.3-3.6 us; penumbra_collect 64x1 avg 1.9-15.9 us. summed dispatch time of the sub-10 us families is roughly 1.5-1.7 ms/tok (3.5-4.5% of span), plus their share of the ~495 barriers. these are the fusion candidates; each is individually small.

## 7. workspace aliasing serialization (mission item 4)

refuted for the warm path. the decode ws is a bump allocator of distinct slices (engine/model_engine.py:1290-1360, struct at nc16_decode_step.h:264-330): k1_ks_partial (128*3072*4), k1_ks_partial2 (32*768*4), k1_ks_partial3 exist as three separate partial buffers precisely so gate/down/up branches do not alias; routed_in, shared_in, x_norm, h_lat, router_logits, slot_out, h_act, v5_w1_scales, v5_w2_scales are all distinct offsets. the wave schedule reuses k1_ks_partial across waves within a block (moe_gate wave 2, gdp_wo wave 7, shared_w2 wave 10) but those uses are sequentially barrier-separated true dependencies, not artificial ones. the one by-design alias: ws.logits doubles as the cauchy-schwarz/penumbra upper-bound buffer (header comment "ub shares logits offset!", :5700), which is a true sequential dependency in the tail. all dispatches bind the same underlying ws_buf at different offsets, and since hal barriers carry no buffer ranges each emitted barrier is global; that is conservative but it is not aliasing-forced serialization. open question, unverified: in the warm path h_act is not host-zeroed (the cold path memsets it at :6372); k1_gpu_route_top10 binds ws.h_act (:2353-2366) so the zeroing may be fused into the router kernel, but the kernel source (hsaco) is not in the repo, so warm-path h_act staleness safety is unverified.

## 8. ranked strike list (mission item 5), estimated ms on the token

anchored to measured costs where a log exists; estimates marked est. ordered by expected value:

1. gdp in_proj 6-way multi [291x1], 13.07-13.08 ms/tok measured (30-35% of span). this is a bytes/codec problem, not a barrier problem: 32 dispatches x ~2.4 GB of bf16 weights. codec integration (shk2_4w class) est 2.5-3.3 ms/tok (cross-ref sibling 03 strike 1 and results/K1_250GBS_FLIGHT.md). grid retune 291 -> 280 or 320 wgs to kill the 11/40 tail wave: est 0.2-0.35 ms/tok. confidence high on the measured cost, medium on achieved gb/s after codec change.
2. penumbra_fallback_scan overflow re-scan: 4.537 ms/tok avg with max 36.3 ms in log 1, but 0.001 ms/tok in log 2 (no overflow occurred). workload-dependent spike, not a steady cost. make overflow structurally rare (verify screen_w/wrad actually active in the profiled config) or cap the re-scan; est up to ~4.5 ms/tok on spike tokens, ~0 on clean tokens. confidence high that the spike exists, medium on the fix.
3. k1_gpu_route_top10 1x1, 0.83-1.03 ms/tok measured, avg 29.8-36.8 us, alone in wave 4 with a barrier on both sides, 28x/tok. parallelize the top-10 (multi-wg partial top-k + second pass) or fuse into the comb-down producer; est 0.5-0.9 ms/tok. confidence high on the measured exposure, medium on the parallelized kernel cost.
4. RecordNonMoeBlock full serialization: 23 b=1 sites and zero b=0 sites (census subagent), 16 blocks x 4-5 barriers = 76-80 barriers/tok plus ~100 hc_read_norm dispatches token-wide (0.28-0.30 ms measured). pair independent dispatches where dependencies allow and fuse rmsnorm into the consumer projection; est 0.1-0.3 ms/tok. confidence medium (many of these barriers protect true dependencies; the win is fusion, not barrier deletion).
5. tiny-dispatch fusion cluster (hc_read_norm, w2_combine_rmsnorm, kv_append, argmax, small ksplit_combines, vec_add): ~1.5-1.7 ms/tok measured dispatch time plus ~200 of the barriers. fuse each into its producer or consumer (combine_mode=2 style fusion already exists for write_streams; extend it); est 0.3-0.8 ms/tok. confidence medium.
6. w2_combine_rmsnorm lone barrier in the shk2 branch (28/tok, :12115-12133): in the else branch it is already paired (b=0) with comb shared_w1; in the shk2 branch it sits alone between two barriers. restructure to pair it with the next wave's shared_w2 zskip (independent buffers); est 14-42 us/tok. confidence high on the code asymmetry, low on the ms.
7. comb gate || comb down wave (8+12=20 wgs = 0.5 wave, 2 dispatches + 2 barriers per moe block, 28/tok): fuse both combines into one kernel over both partial buffers; est 0.05-0.15 ms/tok. confidence medium.
8. wave-1 rmsnorm pair (2 wgs + 1 barrier per moe block, 28/tok): fuse moe_pre_norm + attn_norm into one 2-output dispatch; est 0.05-0.2 ms/tok. confidence medium.
9. host-side cpu_route 0.77-1.74 ms/tok measured (cpp_per_tok_ms in all three logs): rls replay is already async (StartAsyncRlsReplay), but FlushPendingDsaKv (fp8 pack + kv pager append for 8 dsa layers) runs on the host critical path after WaitSignal. defer it to overlap the next token's submit; est 0.01-0.05 ms/tok. confidence low-medium.
10. instrumentation strike (prerequisite for all of the above): no log exercises the v6 megakernel path (k1_huf_pair_w1_batch [16x10], v6_shk2_ksplit, sfc_bf16_shk2_gemv, k1_bf16_w2_zskip). capture an nc16_hal_profile run with the v6 archive before optimizing the v6 graph further; also record a production-mode span next to the profile-mode span in the same session to quantify the metadata-retention tax. confidence high that the gap exists.

honest total: the dispatch-graph-level strikes (items 3-9) sum to roughly 0.5-1.5 ms/tok est, i.e. about 1.5-4% of the 30.20-43.6 ms token, not the multi-ms bubble the mission hypothesized. the multi-ms items (1 and 2) are bytes/codec and algorithmic overflow, outside the dispatch graph. all estimates are unvalidated until measured; no builds or gpu runs were performed in this session.

## 9. checks run (verification)

- git show 071000c extraction of both .cc files and the .h: rc=0, line counts 13370 / 1363 / 720.
- engine/config.py parse_layer_schedule executed live (nice -n 19, cpu-only): 44 blocks, 72 sublayers, gdp=32, dsa=8, moe=28, mlp=4, repo asserts pass.
- static dispatch model cross-checked against two independent device logs: 747 dispatches/tok measured in both; hc_read_norm 100.5/tok measured vs 101 predicted; ksplit grids match ComputeK1AuxLayout ks table; e8m0 2.985 ms/tok measured vs the code comment's "3.11 ms".
- barrier emission points enumerated by direct read of loom_gpu_hal.cc (all iree_hal_command_buffer_barrier call sites: :1021, :1055, :1177, :1306).
- ProfSyncFlush non-firing in the profiled run verified via gpu_submits=1.0 in the log's cpp_per_tok_ms plus the ProfActive() gate read at :948-956.
- no builds, no compiles, no gpu device touched (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" throughout; only read-only git show, grep, sed, find, cat, and one nice -n 19 python3 parse).
- stray processes: verified 0 remaining at report time (ps check in the closing step of this session).

## 10. not exercised

not exercised: the v6 megakernel dispatch path (k1_huf_pair_w1_batch, v6_shk2_ksplit/multi, sfc_bf16_shk2_gemv, k1_bf16_w2_zskip, k1_huf_pair_w2_zskip_batch) has no device-profile log anywhere found; the cold-cache non-1cb pipelined path (RecordMoeStepA, RunMoeBodyAndChainTail, PrelaunchMoeMixerShared, ~29 waits/tok per the :11852 comment) was read only in part; verify_k / verify_commit paths not audited; tap-capture and abliterate-on variants not counted in the measured logs; pm4 packet-level barrier mapping (external hrx-loom 0.3.0 driver) not inspected; production-mode dispatch overlap for b=0 pairs unverified; the 30.20 ms baseline not reproduced from a log in this session; warm-path h_act zeroing safety unverified (kernel source absent); penumbra shortlist-cs mode and cs (non-penumbra) lm_head path not profiled in the logs read.
