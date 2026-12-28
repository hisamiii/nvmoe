# arch track 11: closing the 17-256 token mid-horizon eviction gap via multi-horizon rls and slow topic latents

worker: nemochonk-midhorizon-rls. cpu-only read-only research. all replays on the real 28-layer routing traces. no gpu/npu touched (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""), nice -n 19, OMP/MKL/OPENBLAS_NUM_THREADS=1, peak RSS 664 MiB (cap 0.8 GiB), no builds, no tracked repo file edited, scratch only in /tmp/arch_v7/11/.

## 0. headline

- **the 7.87 pp belady gap does not close with any of the six tested hypotheses. best result: +0.128 pp (83.7151% -> 83.8428%) on decode eval2k at 3,595 slots, from a combination of two small levers: layermult 1.3 on L00..L04 (+0.04..0.05 pp alone) and a cross-layer co-occurrence sketch scorer (+0.09..0.10 pp alone). that is 1.6% of the gap; the 88-90% target is not reached.**
- hypotheses 1-4 are honestly negative across every configuration tried (258 arms total, 106 above baseline, all of them in the lm/cooc family):
  - 3-timescale EMA (HL_slow 96..512, weights 0.25..2.0): monotonically worse, best -0.17 pp.
  - mid-horizon online RLS (H=64/128/256, gamma 0.94..0.99, alpha 12..96, update_every 32/64/128, replace or dual-horizon with H16): never beats the H16 baseline, best -0.004 pp.
  - slow topic latent h_topic (EMA of h_lat, HL 16/64/128, into the mid-horizon regressor): -0.28 pp or worse.
  - empirical reuse-hazard scorer (inter-arrival EMA, 2 shapes x 3 alphas): -0.72 pp to -9.18 pp, strongly negative.
- the co-occurrence sketch (hypothesis 5) is the only genuinely positive new signal: +0.088 pp alone at dim 256, robust across 3 seeds (+0.08..+0.10 pp) and across traces (decode +0.09, th_switch +0.11, prefill +0.00..+0.03), but it does **not** shrink the 17-256 eviction bucket (61.0% -> 61.6% of evictions on decode eval2k), so it is not harvesting the mid-horizon gap; it wins elsewhere (notably cold windows: cold96+32 +0.57 pp).
- live sanity: replay harness throughput ~680 tok/s per arm (python, single core); miss traffic 127.0-127.8 MiB/tok at 3,595 slots (baseline 127.8); peak RSS 664 MiB; **stray procs = 0** (verified at end of run).

## 1. method and validation (primary sources)

harness: copied from /tmp/arch_v7/06 (track 06 bit-exact V5DualEmaRls replay) into /tmp/arch_v7/11, then extended:

- `replay.py`: `py_v5` extended with a third log-EMA (hl3/w3) and two extra additive prediction terms (pred2/alpha2, pred3/alpha3); default path verified bit-identical (83.7151% twice). added `py_v5_heap`: identical eviction semantics with a lazy heap for candidate selection (the original O(N) rescan per burst-guard hold cascaded pathologically, up to 60x slowdown, when new score terms made freshly-inserted items the min-score candidates). **verified bit-exact vs py_v5 on miss vector + eviction log in 6 cases**: full-stream baseline (190,649 misses, 187,026 evictions), haz_a8, haz_a48, mid-RLS, ema3, guard=0 (1,536-token prefixes); speedups 1.0x-60.2x.
- `rls_np.py`: from-scratch numpy port of `nc16::OnlineGeometricRls::RunCausalTrace` (runtime/rls_cache.cc): features phi_s = h_s (bf16 hidden, exact in f32), target y_s[e] = sum_{k=1..H} gamma^k I(e in E_{s+k}), accumulated strictly causally via the reindexing trick c += xbar_u * I(e in E_u) with xbar_u = sum_{k=1..H} gamma^k h_{u-k} (exact finite-horizon truncation), G = f_pow*G + X^T X, W = (G + lambda*mean(diag(G))*I)^-1 c solved per update_every-block, predict-then-observe block order, W stored fp16. optional causal EMA feature (h_topic) and configurable horizon/gamma/forget/lambda/update_every.
- **validation against the repo-cached predictions** (/tmp/th_replay/pred_decode_flat.f32, produced by the repo's own V5Default pipeline): my H=16/gamma=0.60/forget=0.999/lambda=10/U=128 run matches with per-layer correlation 1.0000 on all 28 layers, overall corr 0.99999999, mean abs diff 3.1e-6 (rel 1.1e-4, fp16-rounding level). end-to-end through the cache replay: 83.7163% vs 83.7151% with the cached preds (0.001 pp, fp16-level eviction flips). this proves the sweep's mid-horizon preds are the same object as production, only with different H/gamma.
- baseline reproduction at the task budget: **83.7151% at 3,595 slots, decode eval2k, variable-size cap** (published 83.72%; track 06 also measured 83.72 at 3,595). cross-checks: th_switch base 84.4714% (published 84.47%), prefill base 87.8413% at 3,595 (published 87.85% at 3,596), decode eval2k eviction 17-256 bucket 61.0% (track 06: 61.1%).
- protocol: item id = layer*512+expert (14,336 items), 280 req/tok, token-major, replay from token 0, variable-size cap = slots x mean TOC slab (2,959,327.4 B), v5 scorer score = (e1 + e2 + 48*max(p,0)) * layer_mult / sz_mib, HL 4/24, layer_mult 1.15 on L00..L04, burst guard 1120 reqs, blend mode 0. windows: eval2k [2048,4096), nov128 [2048,2176), nov32 [2048,2080), cold96+32 [96,128); th_switch and prefill counted on their eval2k.

## 2. hypothesis 1: 3-timescale EMA (25 arms, all negative)

decode eval2k, 3,595 slots, cached H16 preds, guard 1120. baseline 83.7151%.

| arm | hit% | delta pp |
|---|---|---|
| base (HL 4/24, lm 1.15) | 83.7151 | 0 |
| ema3 hl96 w0.25 (best ema3) | 83.5465 | -0.169 |
| ema3 hl96 w0.5 / w1.0 / w2.0 | 83.3447 / 83.0539 / 82.7387 | -0.37 / -0.66 / -0.98 |
| ema3 hl192 w0.25..w2.0 | 83.1928 .. 81.7955 | -0.52 .. -1.92 |
| ema3 hl256 w0.25..w2.0 | 82.9077 .. 81.3093 | -0.81 .. -2.41 |
| ema3 hl512 w0.25..w2.0 | 81.9113 .. 79.9765 | -1.80 .. -3.74 |
| ema2 with slow HL replaced 96/192/256/512 | 82.7652 / 81.7013 / 81.1918 / 79.8877 | -0.95 .. -3.83 |
| ema3 + lm1.5 combos | 82.74 .. 81.09 | negative |
| **lm1.5 only (no third EMA)** | **83.7613** | **+0.046** |
| lm fine sweep 1.2/1.3/1.4/1.5/1.6/1.8/2.0/2.5 | 83.7388 / 83.7580 / 83.7514 / 83.7613 / 83.7442 / 83.7064 / 83.6405 / 83.4684 | peak +0.046 at 1.3-1.5 |
| lm1.5 with n_early_layers 3/8/12 | 83.7282 / 83.7181 / 83.6668 | worse than nl=5 |

finding: the dual-EMA 4/24 timescale pair is a sharp local optimum; any third timescale or slow-HL replacement degrades monotonically in both HL and weight. the only positive EMA-family lever is raising the early-layer multiplier from 1.15 to ~1.3 (+0.04..0.05 pp), consistent with track 06's early-layer starvation finding (L00..L05 are the hard band).

## 3. hypothesis 2: mid-horizon online RLS and dual-horizon (90 arms, all negative)

preds generated with the validated numpy port (strictly causal: predict block with current W, then observe; an H-horizon target at token t only fully enters W after token t+H is observed and solved, exactly as the repo semantics dictate). grid: H in {64,128,256} x gamma in {0.94,0.96,0.98,0.99} x alpha in {24,48,96} mid-only (pred normalized by 1.5/sum gamma^k to match the H16 scale), plus dual-horizon H16(alpha 48) + mid(alpha2 in {12,24,48}), plus update_every in {32,64} variants for 4 configs, plus triple combos with lm+cooc. 90 arms.

| arm class | best hit% | delta pp |
|---|---|---|
| mid-only (replace H16) | 83.4814 (H64 g0.94 a48); 83.4745 (H256 g0.94 a48) | -0.23 .. -0.24 |
| mid-only, all 36 grid arms | 82.84 .. 83.48 | all negative |
| dual H16+mid, 36 arms | 83.6764 (H16+H64 g0.94 a2=12) | -0.039 (best) |
| dual with U=32/64 (16 arms) | 83.7108 (H16+H64 g0.94 U32 a2=12) | -0.004 (best, still negative) |
| mid + lm1.3 + cooc triple | 83.8225 | below combo without mid (83.8396) |

finding: remembering 64-256 tokens of geometric-discounted future activation, whether blended additively with the H16 hazard or replacing it, at any weight and any update cadence, never beats the production H16/gamma=0.60 hazard. the mid-horizon label is learnable (the RLS fits it; preds correlate with realized hazard) but wiring it into the v5 score does not convert into hit rate. this extends track 06's HOPT B1 finding (perfect H<=8 oracle negative) to the 17-256 bucket with a real causal predictor.

## 4. hypothesis 3: slow topic latent h_topic (10 arms, all negative)

h_topic = causal EMA of h_lat (HL_h in {16,64,128}) used as the regressor feature (gram, xbar recursion, and prediction) for H=128/g=0.98 and H=256/g=0.98 and H=128/g=0.96 regressors; arms mid-only (alpha 48) and dual with H16 (alpha2 24).

| arm | hit% | delta pp |
|---|---|---|
| topic fhl16 mid / dual | 82.7769 / 83.4333 | -0.94 / -0.28 |
| topic fhl64 mid / dual | 82.4775 / 83.3752 | -1.24 / -0.34 |
| topic fhl128 mid / dual | 82.3694 / 83.3480 | -1.35 / -0.37 |
| topic H256 fhl64 mid / dual | 82.4709 / 83.3775 | -1.24 / -0.34 |
| topic H128 g0.96 fhl64 mid / dual | 82.4944 / 83.3723 | -1.22 / -0.34 |

finding: smoothing the feature does not help; it slightly hurts. the single-token h_lat already carries the topic signal the RLS can use, and the mid-horizon target itself is the binding constraint (section 3), not the feature.

## 5. hypothesis 4: empirical reuse-hazard scorer (9 arms, strongly negative)

per-expert causal state (last_seen, gap_ema with HL_g in {16,64}, count>=2 gate); hazard row computed before incorporating the token's own requests (strictly causal); shapes: r*exp(1-r) (peaks at age=gap_ema) and gaussian bump exp(-((r-1)/0.5)^2); added as an extra score term alpha2*max(p,0) on top of the full v5 baseline.

| arm | hit% | delta pp |
|---|---|---|
| haz hlg16 rexp a8/a24/a48 | 81.3002 / 78.7519 / 76.4441 | -2.41 / -4.96 / -7.27 |
| haz hlg64 rexp a8/a24/a48 | 81.5620 / 77.4686 / 74.5386 | -2.15 / -6.25 / -9.18 |
| haz hlg64 gauss a8/a24/a48 | 82.9977 / 82.3471 / 81.6908 | -0.72 / -1.37 / -2.02 |

finding: strongly negative at every weight. boosting items whose age approaches their typical inter-arrival gap causes the cache to hold overdue items and evict hotter ones; the v5 EMA+RLS score already encodes this information better. (the <1 MiB RAM / <10 us/tok budget was never the binding constraint; the signal itself is wrong.)

## 6. hypothesis 5: cross-layer co-residency affinity sketch (positive, small)

implementation: per-expert context vector u_e (dim d) = EMA (half-life HL_c tokens) of the summed random sign vectors of experts co-active with e in past tokens; affinity row at token t (computed before token t's requests, strictly causal) aff_e = <u_e, v_t> with v_t = sum of sign vectors of token t's 280 active experts; proportional in expectation to the number of currently-active experts that e has recently co-occurred with (sketch noise ~1/sqrt(d)). added as extra score term alpha2*max(aff*norm,0), norm=0.001. 94 arms across dim {128,256,512}, HL_c {16,32,48,64,128}, alpha {4..32}, 3 seeds.

| arm | hit% | delta pp |
|---|---|---|
| cooc d128 hlc32 a24 (first positive) | 83.7484 | +0.033 |
| cooc d256 hlc32 a8 | 83.8028 | +0.088 |
| cooc d256 hlc48 a12 (best alone) | 83.8130 | +0.098 |
| cooc d512 hlc32 a8 | 83.8068 | +0.092 (dim 512 no better than 256) |
| seed robustness d256 hlc32 a8: s1234/s999/s42 | 83.8028 / 83.7931 / 83.7824 | +0.088 / +0.078 / +0.067 |
| hlc sweep d256 a8-12 (16/32/48/64/128) | 83.77 .. 83.81 | flat, all positive |
| alpha sweep: optimum 8-12, declines by 24-32 | | |

finding: the only positive new signal. small (+0.07..+0.10 pp alone), robust in sign across seeds and half-lives, flat in HL_c 16..64, best at dim 256 and alpha 8..12. it does not shrink the 17-256 eviction bucket (section 8), so it is not harvesting the mid-horizon gap directly.

## 7. hypothesis 6: best-combination shootout (all windows, 3,595 and 3,900 slots)

best combo: **layermult 1.3 on L00..L04 + cooc sketch (d256, HL_c 32, alpha 10, norm 0.001) on top of the unmodified v5 scorer** (decode-tuned best was hlc48/a10 = 83.8428; hlc32/a10 = 83.8396 used uniformly across traces, difference within seed noise). eviction-age histogram measured on eval2k with log_evict.

| trace @ slots | arm | eval2k hit% (MiB/tok) | delta pp | nov128 | nov32 | cold96+32 | ev 17-256 bucket |
|---|---|---|---|---|---|---|---|
| decode @3595 | base | 83.7151 (127.8) | 0 | 79.9023 | 77.7009 | 80.8929 | 61.0% |
| decode @3595 | lm1.3 only | 83.7580 (127.7) | +0.043 | 79.9777 | 77.6897 | 80.8929 | n/a |
| decode @3595 | cooc only | 83.8011 (127.1) | +0.086 | 80.1590 | 77.9464 | 81.3616 | n/a |
| decode @3595 | **combo** | **83.8396 (127.0)** | **+0.125** | **80.2651 (+0.36)** | **77.9688 (+0.27)** | **81.4621 (+0.57)** | 61.6% (no shrink) |
| decode @3595 | dual mid (record) | 83.6764 (128.1) | -0.039 | 79.8131 | 77.5446 | 80.8929 | n/a |
| decode @3900 | base | 85.3894 (114.7) | 0 | 81.5569 | 79.0737 | 82.2210 | 61.1% |
| decode @3900 | **combo** | **85.4789 (114.2)** | **+0.090** | 81.7243 (+0.17) | 79.2969 (+0.22) | 82.7679 (+0.55) | 61.5% (no shrink) |
| prefill @3595 | base | 87.8413 (95.4) | 0 | | | | 62.1% |
| prefill @3595 | **combo** | **87.8734 (95.3)** | **+0.032** | | | | 62.2% |
| prefill @3900 | base | 89.1554 (85.1) | 0 | | | | 61.5% |
| prefill @3900 | **combo** | **89.1989 (84.9)** | **+0.044** | | | | 61.7% |
| th_switch @3595 | base | 84.4714 (122.0) | 0 | | | | 59.1% |
| th_switch @3595 | **combo** | **84.6197 (121.0)** | **+0.148** | | | | 59.4% |
| th_switch @3900 | base | 85.9370 (110.6) | 0 | | | | 58.7% |
| th_switch @3900 | **combo** | **86.0573 (109.8)** | **+0.120** | | | | 59.1% |

findings:
1. the combo is positive on every trace and both slot counts (+0.03..+0.15 pp eval2k), largest on th_switch and on short/cold windows (decode cold96+32 +0.57 pp, nov128 +0.36 pp) - it helps warmup and topic-switch transients more than steady state.
2. **the 61% 17-256 token eviction bucket does not shrink** (61.0% -> 61.6% decode @3595; same pattern everywhere). the hit-rate gain comes from better early-layer retention (lm) and co-activation affinity protection, not from fewer mid-horizon false evictions. the gap's root bucket is untouched by everything tested here.
3. MiB/tok improves slightly with the combo (127.8 -> 127.0 decode @3595) because hit rate rises.

## 8. cost, RAM, and shippability honest assessment

- replay harness (python, single core, nice 19): ~6 s per 4,096-token arm (~1.5 ms/tok) including cache sim; this is a replay cost, not a shippable number.
- cooc sketch measured cost (numpy single-thread, d256, full per-token affinity over all 14,336 items + full U decay): **307 us/tok**, memory-bound (14 MiB read+write per token for the decay alone). state: U + sign matrix = 28 MiB f32 (14 MiB f16) at d256; 7 MiB f32 at d128. **as implemented it exceeds the 100 us/tok budget**; a shippable variant needs lazy per-row decay (only 280 touched rows/token), resident-only affinity gather (~3.7 MB/token at d256), and/or stride-8 recomputation, projecting to roughly 30-100 us/tok at d64-d128 - **projected only, not replay-tested** (see not exercised). at d128 the replayed gain was +0.03..+0.07 pp, so the cost/benefit is marginal either way.
- mid-horizon RLS preds: same cost class as the production H16 RLS (the repo's async-solve design, <0.25 ms/tok critical path claimed in rls_cache.h comments; my offline numpy generation ran 7-30 ms/tok single-threaded). RAM identical to production RLS state (36.81 MiB compact fp16) plus an H+2-entry h ring per layer. moot, since every arm was negative.
- replay peak RSS 664 MiB worst arm (includes materialized 235 MB per-token score files, a replay artifact; deployable cooc state is the 14-28 MiB above). cap 0.8 GiB respected throughout.

## 9. verification ledger (checks run, with results)

1. baseline reproduction: 83.7151% decode eval2k @3,595 variable-size (published 83.72%) - pass.
2. numpy RLS vs repo-cached pred_decode_flat.f32: per-layer corr 1.0000 (28/28 layers), overall 0.99999999, rel diff 1.1e-4 - pass.
3. end-to-end: my H16 preds through the cache replay 83.7163% vs 83.7151% cached - pass (0.001 pp).
4. py_v5 extension default path bit-identical: 83.7151% twice - pass.
5. py_v5_heap vs py_v5 bit-exact (miss vector + eviction log): 6/6 cases incl. full-stream baseline (190,649 misses / 187,026 evictions) and 4 cascade arms - pass; speedups 1.0x-60.2x.
6. cross-trace baselines: th_switch 84.4714% (published 84.47%), prefill 87.8413% @3,595 (published 87.85% @3,596) - pass.
7. eviction 17-256 bucket at baseline 61.0% vs track 06's 61.1% - pass.
8. resource rules: CPU-only env vars set on every run, nice -n 19, single-thread BLAS, peak RSS 664 MiB < 0.8 GiB, no builds, no tracked repo files edited, scratch only in /tmp/arch_v7/11 - pass.
9. stray processes at end of run: 0 - pass (verified with ps before writing this report).
10. disk-full incident during cooc generation (shared /tmp 16 GB mount filled by multiple tenants): handled by deleting completed-sweep artifacts inside /tmp/arch_v7/11 only; all results preserved in JSON; .f32 artifacts deleted at end of run, regenerable via the scripts listed below.

## 10. artifacts (all in /tmp/arch_v7/11/, scripts regenerable)

scripts: replay.py (py_v5 + py_v5_heap), rls_np.py (causal RLS port), gen_preds.py, gen_hazard.py, gen_cooc.py, run_arms.py, shootout.py, sweep_ema3_heap.py, verify_heap.py, verify_heap2.py, time_cooc.py, collect.py. results: sweep_ema3_heap_3595.json, midrls_full_results.json, uvar_results.json, fhl_p1_results.json, hazcooc_p1_results.json, cooc_fine_results.json, lm_fine_results.json, combo1_results.json, refine2_results.json, shoot_{decode,prefill,thswitch}_{3595,3900}.json, plus .log files. spec_*.json arm definitions. large .f32 pred/cooc/hazard files deleted after the run (disk pressure on the shared /tmp mount); regenerate with the scripts above (rls_np.py decode <H> <gamma> <forget> <lam> <U> <out> [feature_hl]; gen_cooc.py <trace> <HL_c> <dim> <out> [seed]).

## 11. conclusions and recommendations

1. do not ship any of hypotheses 1-4: 3-timescale EMA, mid-horizon RLS (any H/gamma/alpha/cadence/dual variant), h_topic features, and the inter-arrival hazard scorer are all neutral-to-strongly-negative on the real traces. the production H16/gamma=0.60 RLS + dual-EMA 4/24 + lm 1.15 preset is a genuine local optimum.
2. the only shippable candidate from this track is the lm 1.15 -> 1.3 retune on L00..L04 (+0.04..0.05 pp, zero RAM, zero CPU) - worth a validation run on held-out traces before any change; note track 06/#979 found timescale retunes neutral, so treat +0.05 pp as within noise until confirmed on th_val/th_test.
3. the cooc sketch (+0.09..+0.10 pp alone, +0.13 pp combined) is real but small, costs 14-28 MiB state and (as implemented) >100 us/tok; it does not touch the 17-256 bucket. not worth shipping at current evidence; if pursued, first replay a stride-8/dim-64 variant to fit the CPU budget and re-verify the gain survives.
4. the 7.87 pp belady gap is not closable with zero-training causal scorers on these traces. every lever that sees 17-256 tokens ahead (mid-horizon RLS with real causal delayed updates, topic latents, hazard models, co-occurrence) either fails to convert signal into hit rate or wins elsewhere than the gap bucket. remaining plausible directions (outside this track's zero-training constraint): the #1018 learned head trained on the false-evict difference signal (track 06 section 7 spec), and #979's rejected-draft pollution filter (+1.68..+1.98 pp, needs speculative drafting).

## 12. limits and not exercised

- th_switch and prefill mid-horizon RLS arms not run: no H_28L hidden-state dump exists for th_switch (dump script covered decode+prefill only), and prefill mid preds were not generated after the decode arms went conclusively negative (90 arms).
- the C++ shippable cost of the cooc sketch with lazy-decay/resident-only/stride optimizations is a projection, not measured; no C++ build was allowed.
- hazard scorer arms on prefill/th_switch not run (files generated, hypothesis conclusively negative on decode).
- hypotheses 1-5 individually at 3,900 slots not swept (only base/lm/cooc/combo/dual_mid in the shootout).
- nov128/nov32/cold96+32 windows exist only for the decode trace per the track 06 protocol; prefill/th_switch counted on eval2k only.
- cooc grid beyond the tested points (dim {128,256,512} x HL_c {16..128} x alpha {4..32} x 3 seeds); gain magnitude varies +-0.02 pp across seeds.
- belady oracle at 3,900 slots not re-run (track 06 has 3,595/3,596: 91.48% uniform / 91.59% variable-size).
- live gpu/npu/nvme runs (forbidden for this track); the C++ UnifiedExpertCache binary itself (no builds; python port calibrated against its published outputs instead).
- variable-size belady (track 06's belady is uniform-slot).
- not exercised: none of the above was silently skipped - each is listed here explicitly.
