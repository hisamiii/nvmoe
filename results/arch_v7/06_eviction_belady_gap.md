# arch track 06: closing the 83.72% -> 91.59% belady gap and dynamic per-layer slot allocation

worker: nemochonk-arch06-eviction-opt. cpu-only read-only research. all replays on the real 28-layer routing traces. no gpu/npu touched (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""), nice -n 19, OMP_NUM_THREADS=1, peak RSS 336 MiB (cap 0.8 GiB), no builds, no tracked repo file edited.

## 0. headline

- live policy at the task budget (3,595 slots, decode eval2k): **83.72%** hit rate (45.6 miss/tok, 127.8 MiB/tok) with the exact published variable-size protocol, reproduced bit-exactly by a from-scratch python re-implementation of `V5DualEmaRls` (`runtime/rls_cache.cc` `AccessEmaRls`). uniform-slot convention: 83.56% (46.0 miss/tok). belady opt oracle: **91.48%** uniform (23.9 miss/tok) / 91.59% published variable-size. **gap: 7.76-7.92 pp.**
- **no classic algorithmic policy beats the live scorer.** best classic online policy at 3,595 slots: s3-fifo (small 10%) 81.86%, sieve+burst-guard 81.80%, slru 81.50% -- all 1.7-1.9 pp *below* the live 83.56-83.72%. the 7.9 pp gap is not closable by swapping the eviction algorithm.
- **per-layer heterogeneity is real and large**: at a flat 128 slots/layer the per-layer belady hit rate spans 73.4% (L01) to 97.3% (L15); lru spans 45.1% (L01) to 94.4% (L15). early layers are far harder. a **global unified pool beats flat 128/layer by +1.24 pp (oracle) / +1.53 pp (lru)**; static convex-optimal (marginal-hit-rate-equalized) per-layer caps with a 32-slot floor recover **+0.89 pp (oracle) / +1.36 pp (lru)** of that and are robust across all four windows.
- **1-hit wonders are not the problem**: only 5.4% (lru) / 6.8% (v5) of eval2k misses are never re-requested; 84-88% of misses are re-requested within 256 tokens. **79-82% of all evictions (lru and v5 alike) evict items that are re-requested within 256 tokens**, 61% of them in the 17-256 token mid-horizon bucket. that bucket *is* the gap.
- **warm-seeding from the prefill routing histogram does not beat natural warmup on the live scorer**: every seed arm lands 0.03-0.80 pp *below* natural demand-driven warmup, seeding EMA history from the histogram is actively harmful (-1.46 pp vs a cold cache), and vs a truly cold cache the best seed (recency) is worth only +1.30 pp on the first 256 decode tokens. cross-document seeds still transfer (43% item overlap, within 0.3 pp), so expert popularity is stationary across documents.
- **topic-shift detection via expert-histogram drift does not fire**: on `th_switch` (16 phase switches of 256 tokens) the causal 32-token-block histogram TV-distance signal is flat (0.33-0.77, no boundary spikes) and a mu+3*sigma detector produces **zero triggers**; on decode it fires 3 false positives in the warmup region with 0.00 pp net effect. even **oracle-perfect switch triggers** gain only +0.20..+0.26 pp (th_switch) / +0.02 pp (decode). first-touch admission bypass on top of v5 is neutral (-0.02/-0.01 pp).
- recommendation: keep the global pool; do not ship a classic policy swap or an admission filter; spec the `#1018` learned head against the 17-256 token reuse bucket with hard ship gates (section 7); better near-term roi is the `#979` zero-admit rejected-draft pollution filter (+1.68..+1.98 pp, needs speculative drafting) and the existing warm-prefill pinner.

## 1. primary sources and replay protocol

sources (all read-only):
- traces: `/home/q/Development/Scratch/mxfp4-entropy-probe/routing_28L_decode.npz` and `routing_28L_prefill.npz` (`IDX[28][4096][10]` int16, 512 experts/layer, top-10), `/tmp/th_replay/idx_28l_{decode,prefill,th_switch,th_val,th_test}.bin`, repo-cached causal rls predictions `/tmp/th_replay/pred_<trace>_{flat,prog}.f32` (float32 `[4096][14336]` token-major, produced by the repo's own `OnlineGeometricRls` V5Default pipeline).
- real slab sizes parsed from the model TOC: `models/nemochonk-nano-95b-mxfp4-v5.nc16`, 14,336 descriptors, mean 2,959,327.4 B (2.8222 MiB), min 737,280 B, max 3,055,616 B.
- policy source: `runtime/rls_cache.cc` (`AccessEmaRls`, `ComputeItemScore`, `AccessSieveGuarded`), `runtime/rls_cache.h` (`UnifiedCacheConfig::V5DualEmaRls`), `tests/bench_hopt_replay.cc` @ `25651e6` (published protocol), `results/BELADY_CACHE_HACKS_REPORT.md` @ `ff01bd3`/#979, `results/IOURING_PREFETCH_SIM_REPORT.md` + `tests/sim_iouring_prefetch.py` @ `06f23d2`, topic-head reports @ `81192f7`/`36410b1`, spec `e10d16e`.
- note: the task's `dfb1fd2f` is not a valid git object in this repo; the current `V5DualEmaRls` code in `runtime/` was used instead, as the task allowed.

protocol (matches `tests/sim_iouring_prefetch.py` hitrate mode and `bench_hopt_replay.cc`): item id = layer*512+expert (14,336 items), 280 requests/token, token-major flat stream, replay from token 0, count hits only inside the window. windows: eval2k [2048,4096), nov128 [2048,2176), nov32 [2048,2080), cold96+32 [96,128); `th_switch` is a separate 4,096-token trace (16 phase switches of 256 tokens, round-robin over code/reasoning/prose/tool_log captures) counted on [2048,4096) with warmup from 0 (my definition; the sim report does not pin its th_switch interval). capacity: uniform slots cap = slots x 2,943,000 B (sim convention) and variable-size cap = slots x mean TOC slab (published convention). v5 scorer: score = (e1 + e2 + 48*max(p,0)) * layer_mult / sz_mib, fast/slow log-EMA half-lives 4/24 tokens, layer_mult 1.15 for L00-L04, burst guard 1120 requests (bench value), `BeginToken(t+1, pred_t)`, blend mode 0, history survives eviction, no admission filter.

calibration (all exact matches, self-verified):

| check | mine | published | source |
|---|---|---|---|
| uniform lru, 3596, eval2k | 80.80% | 80.80% | sim report @ 06f23d2 |
| uniform belady, 3596, eval2k | 91.48% | 91.48% | sim report @ 06f23d2 |
| v5 variable-size, 3596, eval2k, flat preds, guard 1120 | **83.72%** | **83.72%** | DECODE_SSD_OVERLAP.md via bench_hopt_replay.cc |
| v5 variable-size, prog-warmup preds | 83.70% | 83.70% | HOPT_CACHE_N4_RESULTS.md |
| v5 variable-size, 3595 (task budget) | 83.72% | 83.72% (3596 row) | same |
| sieve+guard port, g=2240, 3596 | 81.82% | 81.81% | BELADY_CACHE_HACKS_REPORT.md |
| v5 variable-size, th_switch, 3595 | 84.47% | 84.47% | TOPIC_HORIZON_CACHE_REPORT.md |
| #979 eval2k decomposition cold misses | 847 | 847 | BELADY_CACHE_HACKS_REPORT.md |

## 2. per-layer zipf and working-set heterogeneity (task item 1)

method: per-layer independent replays (10 requests/token, local expert ids), hit-rate-vs-slots curves on a cap grid 0..512, for belady (oracle envelope) and lru (online), windows counted from one replay from token 0. allocation compared at 3,595 total slots: flat 128/layer (3,584 used), exact split (11 layers at 129), greedy marginal-hit-rate-equalized (unconstrained and with a 32-slot/layer floor), fit on eval2k and applied to all windows.

per-layer hit rate at 128 slots/layer (decode eval2k): belady spans **73.4% (L01) .. 97.3% (L15)**, lru spans **45.1% (L01) .. 94.4% (L15)**; L00-L05 are the hard band (belady 73-84%, lru 45-67%). this reproduces #979's early-layer starvation finding (their L01: dual 67.81% vs belady 87.35%, gap +19.54 pp, resident slots 199.1 vs 230.4).

allocation results (mean per-layer hit rate = global hit rate since all layers see 10 req/tok):

| policy | flat 128 | marginal (unconstr.) | marginal + min 32 | global pool |
|---|---|---|---|---|
| belady oracle, decode eval2k | 90.24% | 91.13% (+0.89) | 91.13% | **91.48%** |
| lru, decode eval2k | 79.27% | 79.46% (+0.19, starves L01 to 0 slots) | **80.63% (+1.36)** | **80.80%** |
| belady oracle, th_switch eval2k | 90.60% | 91.45% (+0.85) | 91.45% | 91.80% |
| lru, th_switch eval2k | 80.87% | 82.27% (+1.40) | 82.27% | 82.42% |

cross-window robustness (allocation fit on eval2k, applied unchanged): decode lru min-32 alloc gives +1.36 (eval2k), +1.19 (nov128), +0.96 (nov32), +1.39 (cold96+32) pp over flat 128; belady marginal alloc gives +0.89/+0.90/+1.30/+2.26 pp. fitting the allocation directly on the short windows (nov32, cold96+32) degenerates (one layer receives 1,435-1,771 slots) -- the allocation must be fit on a representative window.

answer to the task question: **yes, a global unified pool beats flat equal 128 slots/layer** (+1.24 pp oracle, +1.53 pp lru on decode eval2k; +1.20/+1.55 pp on th_switch), and static convex-optimal per-layer caps recover most of that advantage (+0.89 pp oracle, +1.36 pp lru with a 32-slot floor) without any runtime controller. the live cache is already a global pool (`rls_cache.cc` has no per-layer caps), so this lever is already harvested in production; a static per-layer cap scheme would be a *regression* vs the global pool unless it beats +1.5 pp, which the measured curves say it cannot. #979's dynamic per-layer controller confirms this: negative hit rate and 600-2300 us/tok.

## 3. algorithmic eviction shootout at 3,595 slots (task item 2)

all rows: hit% (miss/tok), window counted from one replay from token 0. full machine-readable results in `/tmp/arch_v7/06/shootout.json`.

decode trace:

| policy | eval2k | nov128 | nov32 | cold96+32 |
|---|---|---|---|---|
| belady opt (oracle) | **91.48** (23.9) | 89.25 (30.1) | 86.84 (36.8) | 89.82 (28.5) |
| v5dualemarl variable-size (published protocol) | **83.72** (45.6) | 79.90 (56.3) | 77.70 (62.4) | 80.89 (53.5) |
| v5dualemarl uniform slots | 83.56 (46.0) | 79.77 (56.6) | 77.54 (62.9) | 80.80 (53.8) |
| v5 without rls term (dual-ema only) | 81.99 (50.4) | 78.52 (60.1) | 77.19 (63.9) | 80.80 (53.8) |
| v5 guard=0 | 83.51 (46.2) | 79.48 (57.5) | 76.80 (65.0) | 80.80 (53.8) |
| s3-fifo small=10% promo=1 | 81.86 (50.8) | 77.79 (62.2) | 76.95 (64.5) | 81.21 (52.6) |
| sieve + burst guard 2240 | 81.80 (50.9) | 78.39 (60.5) | 76.99 (64.4) | 80.58 (54.4) |
| slru prot 80% | 81.50 (51.8) | 77.35 (63.4) | 76.52 (65.8) | 80.76 (53.9) |
| w-tinylfu w=10% rst=4k | 81.25 (52.5) | 76.05 (67.1) | 75.39 (68.9) | 80.83 (53.7) |
| lirs hir=10% | 81.24 (52.5) | 77.12 (64.1) | 76.34 (66.2) | 81.31 (52.3) |
| lru + ghost-2 admission | 80.88 (53.5) | 76.93 (64.6) | 74.38 (71.8) | 78.75 (59.5) |
| lru | 80.80 (53.8) | 78.43 (60.4) | 76.69 (65.3) | 79.85 (56.4) |
| 2q | 80.54 (54.5) | 77.16 (64.0) | 76.73 (65.2) | 78.19 (61.1) |
| arc | 80.29 (55.2) | 76.39 (66.1) | 75.03 (69.9) | 79.78 (56.6) |
| lirs hir=1% | 79.49 (57.4) | 74.02 (72.7) | 71.96 (78.5) | 78.12 (61.2) |
| sieve unguarded | 52.38 (133.3) | 53.58 (130.0) | 48.56 (144.0) | 75.87 (67.6) |

th_switch trace (eval2k / nov128 / cold96+32): belady 91.80 / 88.40 / 95.03; v5 variable-size 84.47 / 80.39 / 91.47; v5 uniform 84.28 / 80.12 / 91.15; v5 no-rls 83.08 / 78.48 / 91.15; sieve+guard 82.89 / 78.21 / 91.10; s3-fifo 82.83 / 78.02 / 91.44; lru 82.42 / 78.65 / 90.48; arc 81.59; ghost2 81.67; sieve unguarded 50.04.

prefill trace (eval2k): belady 93.34; v5 uniform 87.64; sieve+guard1120 85.77; lirs_h10 85.20; ghost2 85.17 (published prefill baseline 87.85% at 3,596 variable-size).

findings:
1. the live v5 scorer beats every classic policy by 1.7-2.9 pp on every trace and window. the rls term is worth +1.57 pp (83.56 -> 81.99 without it); the burst guard is worth +0.05 pp in uniform mode.
2. unguarded sieve is pathological on this workload (52.38% vs lru 80.80%): the hand chases freshly inserted items and thrashes. the repo's burst guard (protect items inserted within the last 1,120-2,240 requests) is not optional -- with it sieve reaches 81.80-81.82%, matching the repo's published 81.81%.
3. admission filters do not help: lru+ghost-2 (admit only on second sighting) gains +0.08 pp over lru on eval2k but loses on nov128/nov32/cold96+32; v5 + first-touch bypass is neutral (-0.02/-0.01 pp, section 5). consistent with #979 (H1 admission gates -0.9..-7 pp).
4. arc, 2q, lirs(1%), w-tinylfu all lose to plain lru here; s3-fifo and sieve+guard are the best classic policies but still below the live scorer.

## 4. one-hit-wonder forensics and where the gap actually lives (task item 2)

decode eval2k, 3,595 uniform slots (573,440 requests):

| metric | lru | v5 | belady |
|---|---|---|---|
| misses never re-requested | 5.4% | 6.8% | 8.2% |
| misses re-requested beyond 256 tok | 7.0% | 8.9% | 10.6% |
| misses re-requested within 256 tok | 87.5% | 84.3% | 81.2% |
| evictions hitting items re-requested <=16 tok | 22.5% | 17.7% | -- |
| evictions hitting items re-requested 17-256 tok | 59.8% | 61.1% | -- |
| evictions hitting items re-requested >256 tok | 10.1% | 12.3% | -- |
| evictions hitting items never re-requested | 7.6% | 8.8% | -- |

miss decomposition (mine, uniform 3,595 vs #979 published variable 3,596): cold 847 vs 847 (exact), both-miss 45,623 vs 45,049, false-evict (v5 miss, belady hit) 47,804 vs 47,461, v5-hit-belady-miss 2,407 vs 2,319; v5 misses 94,274 vs 93,357; belady misses 48,877 vs 48,215; hit rates 83.56/91.48 vs 83.72/91.59. the residual is the uniform-vs-variable slab size difference.

conclusion: **1-hit bypass is the wrong lever** (only 5-8% of misses are true one-hit wonders, and the strict never-admit-first-touch filter is neutral-to-negative). the gap is **false evictions of mid-horizon (17-256 token) reuse**: 61% of v5 evictions and 60% of lru evictions evict an item that comes back within 256 tokens. #979 measured the same shape (false-evict reuse buckets: 1-4 tok 8.05%, 5-16 tok 26.04%, 17-64 tok 51.95%, 65-256 tok 13.96%; 54% of baseline evictions evict belady-resident items). the live rls hazard predicts reuse only out to h=16 tokens (gamma 0.60); the 17-256 token bucket is exactly what it cannot see.

## 5. topic-shift / changepoint fast-decay detector (task item 2)

detector: causal 32-token blocks, per-layer request histogram, TV distance vs the previous 256 tokens, trigger when D_b > mu + k*sigma of past blocks (warmup 512 tokens). action on trigger: fast decay of all log-EMA history (subtract d from log_s and log_s2).

results:
- `th_switch` drift signal is **flat**: per-block D ranges 0.33-0.77 with no spikes aligned to the 256-token phase boundaries (the four source genres have similar first-order expert histograms after warmup; every trace saturates all 512 experts/layer within ~512 tokens). the mu+3*sigma detector produces **zero triggers** on th_switch, so the fast-decay arm never fires -- an honest negative for histogram-drift changepoint detection on this workload.
- v5 + first-touch admission bypass (never admit a never-before-seen item): th_switch eval2k 84.26% vs 84.28% base (-0.02 pp), decode eval2k 83.55% vs 83.56% base (-0.01 pp) -- neutral on both traces.
- detector-triggered fast decay on decode: the mu+3*sigma detector fires 3 times, all false positives in the warmup region (tokens 640/1024/1280, before the counted window), and both decay arms land at exactly 83.56% eval2k (0.00 pp vs base, only sub-block hit redistribution); on th_switch it fires zero times so the decay arms are bit-identical to base (84.28%).
- oracle-triggered decay (trigger at the true switch points, decay d in {2,4,8}, `/tmp/arch_v7/06/topic_oracle.json`): th_switch base 84.28% -> d2 84.48% / d4 84.53% / d8 84.54% (**+0.20..+0.26 pp upper bound with perfect switch knowledge**); decode base 83.56% -> 83.58% at all d (+0.02 pp). even a perfect topic-switch oracle cannot pay for itself: the causal detector never fires on the real switches, and the oracle ceiling is a quarter of a point.
- repo context: no changepoint detector exists anywhere in the inspected runtime/topic-head sources (verified by full scan); the learned topic-horizon head (#984) gained only +0.14..+0.15 pp eval2k and +0.46 pp cold96+32, below its +0.5 pp ship bar.

## 6. cold-start prefill -> decode warm-seeding (task item 3)

protocol: decode trace split at P=2048 (prefill period [0,2048) whose routing histogram is visible during prefill; decode period [2048,4096)). arms: cold (empty cache at 2048), natural (replay [0,2048) through the policy), freq-seed (resident set = top-3,595 items by prefill-period request count), freq-seed+ema (same plus EMA history initialized from the histogram), recency-seed (top-3,595 by last request), xdoc-freq-seed (histogram from the *prefill* trace, a different document). windows: first 256 decode tokens [2048,2304) and full [2048,4096).

lru arms (first256 / full2k): cold 76.86 / 80.60; natural 78.43 / 80.80; freq-seed 78.27 / 80.78; recency-seed 78.43 / 80.80; xdoc-freq-seed 78.12 / 80.76.
v5 arms (first256 / full2k): cold 79.11 / 83.36; natural 80.68 / 83.56; freq-seed 79.89 / 83.46; freq-seed+ema-history 77.65 / 83.18; recency-seed 80.41 / 83.53; xdoc-freq-seed 79.98 / 83.47 (full machine-readable results in `/tmp/arch_v7/06/seeding.json`).

findings: seeding the resident set beats a cold cache by **+0.8..+1.3 pp on the first 256 decode tokens** (recency seed best, +1.30 pp; freq +0.78 pp; xdoc +0.87 pp), but **seeding the EMA history from the histogram is actively harmful** (-1.46 pp vs cold, 77.65%: stale popularity scores evict hot items early). **no seed beats natural demand-driven warmup on the live scorer** (best arm, recency, is -0.27 pp on first256 and -0.03 pp on full2k; for lru the recency seed is identical to natural by construction and freq seed is -0.16 pp). cross-document transfer is real: the xdoc seed shares only 1,553 of 3,595 items (43%) with the same-doc freq seed yet lands within 0.09-0.31 pp of it -- expert popularity is stationary across documents (the prefill period sees 11,763 of 14,336 distinct items; the 3,595th most frequent prefill item was already requested >= 49 times). conclusion: the real system already warms the cache during prefill (demand flows through `UnifiedExpertCache` plus `WarmPrefillEngine` plus the #860 dual-horizon pinner), so an explicit histogram seed adds nothing on top of natural warmup; its only use is a fresh cache at session start (+0.8..+1.3 pp on first 256 tokens, one-time cost ~10.6 GB of slab loads), and even then seed the resident set only, never the EMA history.

## 7. data-driven #1018 learned-eviction-head spec (task item 4)

evidence base: (a) my shootout -- no algorithmic policy closes the gap, best classic is 1.7-1.9 pp below live; (b) my forensics -- the gap is mid-horizon (17-256 tok) false evictions; (c) #979 -- ~90 causal hacks negative, admission gates negative, per-layer controller negative, timescale retune neutral (the v5 preset is a local optimum); (d) HOPT B1 -- even a *perfect* oracle next-use predictor truncated to H<=8 tokens never beats v5 (oracle d-only H8 83.25% vs 83.72%); wired causal RLS-geom H8 scores 71.28%; (e) topic head #984 v1 -- target any-use in [t+17..t+256], features 1536 = h_lat(768) + slow EMA(768, HL 48), arch 1536->64->512 shared basis + per-layer b2, int8, stride 8/16/32, +32-44 us/tok, 191,008 B blob + 0.423 MiB state (= 1 slot, hence 3,596 -> 3,595 net), AUROC 0.8533 vs live RLS hazard 0.8008 on [17..256] labels, but cache gain only +0.14..+0.15 pp eval2k; (f) ttnu v2 -- per-layer low-rank heads r=8..32, +0.02 pp eval2k / +0.51 pp cold band at +91.8 us/tok (stride 32), no head beats the RLS hazard on held-out AUROC (0.8483), scale curve v2r16 decode AUROC 0.7825/0.8087/0.8157/0.8251 at 512/1,024/1,536/2,048 training tokens (~6k-10k tokens just to match RLS); (g) #1007 -- data scale 512 -> 2,048 tok gave +4.3 pp (the bottleneck was data, not architecture).

spec if a learned eviction scorer is added on top of the best algorithmic policy (v5dualemarl global pool):

- **target**: not next-use distance (HOPT B1 killed that) but the mid-horizon reuse label that matches the measured gap bucket: P(item re-requested within [t+17 .. t+256]) -- the #984 label -- plus a hard-negative weight on items evicted by v5 that belady would have kept (the false-evict class, 8.3% of requests). train on the *difference* signal, not raw occupancy.
- **features** (all causal, available at eviction time): h_lat[768] of the consuming layer, slow EMA of h_lat (HL 48), the live RLS hazard score p, fast/slow EMA state e1/e2, log1p recency, windowed request counts [8,32,128,1024], layer id, and prefill-period histogram count (the section 6 seed signal).
- **architecture**: keep the #984 shape (1536 -> 64 -> 512 shared trunk + per-layer bias, int8 symmetric, table sigmoid) -- v2's per-layer low-rank trunks cost 4x CPU for +0.0 pp; stride 32 tokens (v1 sweep showed stride 8/16/32 spread <= 0.05 pp, and stride 32 is 4x cheaper); blend additively into the v5 score with weight swept a priori on a validation trace, default 0 (bit-exact when off).
- **dataset**: NCTRACE1 dumper (magic "NCTR" v1, 64 B header, per chunk `uint16[28][10]` expert ids + `int16[768]` L5 MoE latent = 2,096 B/tok = 1.95 GiB per 1M tokens, 2.3 MB/s for a 15 min capture). minimum **100k tokens doc-disjoint** (50 docs x 2k) to beat the 6k-10k-token parity threshold with margin; target **1M tokens** across >= 4 genres with temporal + corpus-disjoint holdouts (th_val/th_test protocol). capture needs batched execution (>= 36 concurrent sequences) or prefill mode -- K=1 decode at 31.1 tok/s needs 8.9 h per 1M tokens.
- **ship gate** (hard): >= +1.0 pp eval2k on a corpus-disjoint holdout at <= +50 us/tok marginal CPU and <= 1 slot RAM, measured through the wired `UnifiedExpertCache` path with net slot charging (head state charged 1:1 like #984 did). expected value per current evidence is low (v1 +0.14 pp, v2 +0.02 pp, perfect H<=8 oracle negative) -- do not spend the #1018 capture budget without first re-verifying that the 17-256 tok label actually lifts cache hit rate when blended, using the existing decode/prefill traces (zero capture cost).

## 8. recommendations

1. keep the global unified pool and the v5dualemarl scorer; do not ship any classic policy swap (all measured 1.7-2.9 pp worse).
2. do not ship admission filters or histogram-drift topic decay (neutral-to-negative, detector never fires).
3. if per-layer structure is ever forced (e.g. class-capped multiclass pool), use static marginal-equalized caps with a >= 32-slot floor fit on a long representative window (+1.36 pp over flat 128 for lru, robust across windows) -- but note the global pool already beats this.
4. best near-term roi outside this track: #979's zero-admit rejected-draft pollution filter (+1.68..+1.98 pp at p_rej=0.40, zero RAM, negative marginal CPU) for the speculative-decoding path, and the existing warm-prefill pinner for cold start.
5. spend #1018 capture budget only after the zero-cost label-blend check in section 7 passes on existing traces.

## 9. verification and limits

- every number in sections 0-6 was produced by the replay harness in `/tmp/arch_v7/06/` (scripts: `replay.py`, `calib.py`, `calib_v5.py`, `shootout.py`, `perlayer2.py`, `forensics.py`, `topic.py`, `topic_oracle.py`, `seeding.py`; outputs: `*.json`, `*.log`) on the real traces, cpu-only, nice -n 19, single-threaded BLAS, peak RSS 336 MiB.
- calibration anchors reproduced exactly: sim lru 80.80 / belady 91.48; published v5 83.72 (3596 and 3595) and prog 83.70; repo sieve+guard 81.81 (mine 81.82); published th_switch v5 84.47 (mine 84.47); #979 cold misses 847 (mine 847).
- known approximations: (1) uniform-slot runs use the sim's 2,943,000 B slab convention while published rows use exact per-item TOC sizes (mean 2,959,327 B) -- this is the entire 83.56 vs 83.72 and 91.48 vs 91.59 residual; (2) my py_v5 tie-break uses exact-score equality then oldest last_req (the C++ heap comparator), and rebuilds scores vectorized once per token on the first eviction-needing miss, matching the C++ dirty-heap semantics; (3) per-layer allocation uses linear interpolation on an 8-slot cap grid; (4) th_switch window definition is mine (the sim report does not pin it); (5) subagent-read repo numbers (topic-head AUROCs, HOPT B1 rows, #979 hack table) come from worktree snapshots of the named commits, not commit-exact `git show`, except the rows I re-verified myself (83.72/91.59, sieve 81.81, layermult, H1c, cold 847, forensics decomposition).
- not exercised: live gpu/npu/nvme runs (forbidden for this track); the C++ `UnifiedExpertCache` binary itself (no builds allowed -- my python port is calibrated against its published outputs instead); variable-size belady (my belady is uniform-slot; published 91.59 is variable-size); per-layer curves on the prefill trace; w-tinylfu/arc/lirs hyperparameter tuning beyond the listed configs (tuned on prior-probe bests, not re-fit per window); the v5 scorer with per-layer half-life/alpha overrides (`SetPerLayerParams`); multiclass size-class caps; multi-session swarm sharing; prefetch/staging interactions (out of scope for this track).
