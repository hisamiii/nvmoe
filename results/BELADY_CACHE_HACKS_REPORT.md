# Belady-Gap Hacking Shootout (feat/belady-cache-hacks)

Base: `25651e6` (`feat/hopt-cache-n4`, inherits the exact calibrated 28L trace
replay harness). Goal: close the Belady gap (`Dual-EMA+RLS 83.72%` vs `Belady
OPT 91.59%` at 3,596 slots, decode eval2k; also measured at 4,000 slots and on
the prefill trace) with strictly causal, bit-exact (0 dropped experts),
< 50 us/tok marginal CPU, <= 16 MiB metadata RAM cache policies.

Coexistence: strictly 0% GPU / 0% NPU (`HIP_VISIBLE_DEVICES=""
ROCR_VISIBLE_DEVICES=""` for every command; `/dev/kfd` and
`/dev/accel/accel0` never opened), `nice -n 10` on all runs, peak RSS
<= 0.64 GiB (<= 2.0 GiB cap), 0 stray processes at end.

**Headline: honest negative on the gap itself.** ~90 causal configurations
were benchmarked head-to-head on the real 28L traces. The best consistent hack
closes **0.03-0.16 pp of the 7.87 pp decode gap (0.4-2.9% of it)**; every
"serious" policy class (H1 admission filtering, H2 per-layer budgeting, H3
causal Belady-imitation, protect-due overlays, timescale retuning) is
negative or noise-level. One clear situational win: **H1c zero-admit for
rejected-draft pollution recovers +1.68 to +1.98 pp of real-token hit rate**
under 40% draft rejection, on both traces and both slot counts. All code is
behind opt-in config flags, default off; the calibrated baseline reproduces
exactly (83.72% / 91.59% / 87.85% / 89.54%) after every change.

## Harness calibration (re-verified after every runtime change)

| policy (3,596 slots, decode eval2k) | measured | published | match |
|---|---|---|---|
| Belady OPT (oracle, inf) | 91.59% (66.2 MiB/t) | 91.59% (66.2) | exact |
| V5DualEmaRls flat ue=128 | 83.72% (127.8) | 83.72% (127.8) | exact |
| prefill baseline 3,596 / 4,000 | 87.85% / 89.54% | 87.85% / 89.54% (B1 notes) | exact |
| decode baseline 4,000 | 85.91% (110.6) | 85.91% (B1 table) | exact |

## Step 1: forensic dissection of the gap (decode, 3,596 slots unless noted)

Replay instrumentation: `--part forensics` replays Belady OPT and the wired
baseline over the full flat stream, sampling per-token residency bitmaps and
recording every baseline eviction.

**(a) 1-hit wonders are NOT the main problem.** Only **10.4%** of baseline
evictions (11.7% at 4,000; 13.6-15.2% on prefill) are items never reused
within 500 tokens. Scan pollution explains at most ~1 pp of the gap.

**(b) The gap is eviction CHOICE among medium-range items.** 54.0% of baseline
evictions evict an item Belady still had resident; 98.0% of those are
re-requested inside the eval window and missed. Eval2k miss decomposition:
cold 0.15%, both-miss (Belady also misses) 7.86%, **false evictions (Belady
hits) 8.28%** minus 0.40% dual-hit/Belady-miss = the 7.87 pp gap. False
evictions happen a median **17-64 tokens after the baseline evicted the item**
(52.0%; 26.0% at 5-16 tok, 14.0% at 65-256 tok), and gap requests themselves
reuse at 17-64 tok (55.7%) and 65-256 tok (37.4%). The RLS horizon (H=16,
gamma=0.60) and the dual EMA half-lives (4/24 tok) simply cannot see this
range — but see step 2: covering it causally does not pay.

**(c) Per-layer structure.** The gap is spread over all 28 layers (3.4-19.5 pp)
but worst in early layers: L00-L05 are **starved** (baseline holds fewer slots
than Belady there, e.g. L01: 199 vs 230 slots, gap 19.5 pp) while late layers
hold extra slots (L07-L15). Mean per-layer gap 7.87 pp (3,596) / 6.98 pp
(4,000) decode; 5.62 / 4.98 pp prefill. Full 28-row tables in
`results/belady_hacks_logs/forensics_decode.log` /
`forensics_prefill.log` (bench `--part forensics`).

## Step 2: hack shootout (eval2k hit%, decode 3,596 / 4,000; baseline 83.72 / 85.91, Belady 91.59 / 92.88)

All policies strictly causal (past trace + causal RLS preds only), run through
the wired `UnifiedExpertCache` production path (`--part hacks`).

| hack class | configs tried | best decode 3,596 | best decode 4,000 | verdict |
|---|---|---|---|---|
| H1 admission gates on baseline (freq-EMA th 1.5-3.0 x hl 16-64; 2-hit ghost w 64-256) | 12 | 82.83% | — | **negative** (-0.9 to -7 pp) |
| H2 per-layer slot controller (hit-density / miss-byte signal, eta 0.5/1.0, w=128) | 4 | 83.06% | — | **negative** and 600-2,300 us/tok (20-45x over budget) |
| H3 hawkeye reuse-distance EMA (key modes x default 8-128 tok x alpha 0.15-0.7 x size-aware x RLS-blend x bypass) | 36 | 71.62% | ~73% | **negative** (-12 pp); per-item reuse EMA is not predictive on this trace (expert reuse is context-driven) |
| H3xH4 protect-due overlay on baseline (shield items predicted due within 8-64 tok) | 12 | 83.72% | — | **negative/neutral** |
| stage-3 timescale retune (slow_mult 12-48, w_slow 1-4, fast HL 8/16, alpha 24-96, guard 0-17,920, sz_beta 0/0.5, pred_lag) | 25 | 83.72% (baseline itself) | 85.91% | **negative**; the #860 baseline is already a local optimum |
| classic references: U-S3-FIFO / SIEVE+guard | 2 | 81.97% / 81.81% | 84.31% / 84.09% | below baseline |
| **H2-static early-layer multiplier (layermult 1.5, band 5)** | 12 | **83.77% (+0.05)** | **85.94% (+0.03)** | **small consistent positive** (also prefill +0.06/+0.08) |
| prefill-only: alpha=96 (RLS weight) | 4 | 83.62% (decode: negative) | 85.85% | positive on prefill only (+0.09/+0.11) |
| **combo layermult1.5/b5 + alpha96** | 1 | 83.63% (decode: negative) | 85.85% | **best on prefill: 88.01% / 89.70% (+0.16/+0.16)** |

Gap closed by the best consistent hack (layermult 1.5/band5): **0.05/7.87 =
0.6%** of the decode gap at 3,596 slots (0.03/6.97 = 0.4% at 4,000); the
prefill combo closes 0.16/5.61 = 2.9% (3,596) and 0.16/4.98 = 3.2% (4,000).

### H1c rejected-draft pollution sim (the one clear win)

Sim: real tokens interleaved with rejected-draft tail tokens (p_rej = 0.40,
uniform-random experts per layer = wrong-token router output model); hit%
measured over real requests only. `zero-admit` flags polluted accesses via
`Access(item, nullptr, /*polluted=*/true)`: zero cache-state trace, never
admitted.

| scenario | real hit% | MiB/tok (real) | projected tok/s @5.786 GB/s |
|---|---|---|---|
| decode 3,596: polluted admitted (baseline) | 81.72% | 143.5 | 40.3 |
| decode 3,596: **zero-admit** | **83.70% (+1.98 pp)** | **127.9** | **45.2** |
| decode 4,000: admitted -> zero-admit | 84.02% -> **85.87% (+1.85)** | 125.5 -> **110.9** | 46.1 -> **52.2** |
| prefill 3,596: admitted -> zero-admit | 86.11% -> **87.87% (+1.76)** | 108.9 -> **95.1** | 53.1 -> **60.8** |
| prefill 4,000: admitted -> zero-admit | 87.88% -> **89.56% (+1.68)** | 95.1 -> **81.9** | 60.9 -> **70.7** |

Zero-admit fully cancels the pollution damage (recovers the clean-baseline hit
rate) on both traces and both slot counts, and stacks with layermult
(decode 3,596: 83.72%; prefill 4,000: 89.63%). Honest caveats: (1) the
polluted tokens' own read bytes (~220-230 MiB/tok at p_rej=0.40) are still
spent in this sim — avoiding those reads is the B3 draft-prefetch cancellation
problem, not the cache policy; (2) the wrong-token model is uniform-random
experts, harsher than a real drafter's distribution; (3) p_rej=0.50 and
K>1 draft tails not separately swept.

## Step 3: final validation tables (full 4-window stats, `--part final`)

decode, 3,596 slots (MiB/tok in parens; cap = projected tok/s at 5.786 GB/s peak / 5.2 sustained):

| policy | eval2k | nov128 | nov32 | cold96+32 | cap tok/s |
|---|---|---|---|---|---|
| Belady OPT (oracle ub) | 91.59% (66.2) | 89.35% | 86.83% | 89.82% | 87.4/78.5 |
| baseline V5DualEmaRls | 83.72% (127.8) | 79.91% | 77.70% | 80.89% | 45.3/40.7 |
| layermult 1.5/band5 | **83.77%** (127.8) | **80.09%** | **77.82%** | **80.98%** | 45.3/40.7 |
| combo lm+alpha96 | 83.63% (128.9) | 79.97% | 77.69% | 80.98% | 44.9/40.3 |

decode, 4,000 slots: baseline 85.91% (110.6) -> layermult **85.94%** (110.7),
nov128 82.06 -> 82.18, nov32 79.56 -> 79.82, cold96+32 82.60 -> 82.89;
Belady ub 92.88% (56.1).

prefill, 3,596 slots: baseline 87.85% (95.3) -> layermult 87.91% (95.1) ->
**combo 88.01% (94.3)**; Belady ub 93.46% (51.5). prefill, 4,000: baseline
89.54% (82.1) -> layermult 89.62% (81.7) -> **combo 89.70% (81.0)**; Belady ub
94.52% (43.2). Projected cap: prefill 3,596 baseline 60.7 -> combo 61.4 tok/s;
4,000: 70.5 -> 71.4 tok/s.

## Cost and memory of the new machinery

- Metadata RAM (all new per-item arrays, 14,336 items): hawkeye reuse-EMA
  (8 B) + has-history (1 B) + gate freq (8 B) + gate req stamps (16 B) =
  **~0.34 MiB total**, far under the 16 MiB budget. layermult and zero-admit
  add **0 bytes**.
- Marginal CPU vs the wired baseline in the same harness (absolute replay
  cost ~150 us/tok is dominated by the pre-existing LogAddExp2 EMA updates,
  not by this work): layermult **+0 us/tok** (multiplier baked into
  `inv_sz_pow_` at construction); zero-admit **< 0** (O(1) early-out replacing
  a full access); freq gate ~+0-19 us/tok (one exp2 per access); hawkeye
  6-50 us/tok depending on key mode (measured, but it lost anyway).
- Bit-exactness: all new code is cache-policy machinery; no router biasing,
  no expert dropping, no target-side math. The cache is transparent to expert
  compute, so the 0-dropped-experts invariant holds by construction.
  Causality: every new signal (reuse-distance EMA, gate frequency, ghost
  window, layer multiplier) is computed from past accesses only; the oracle
  stream is used solely by the pre-existing B1 replay upper bound.

## Shippable recommendations

1. **H1c zero-admit polluted accesses** (`Access(..., polluted=true)`):
   wire the speculative-decode controller to flag rejected-draft token
   accesses. +1.68 to +1.98 pp real hit rate under 40% rejection, zero RAM,
   negative marginal CPU. Default-off today (caller-driven flag); needs the
   decode-step caller to pass the flag — not wired into
   `nc16_decode_step.cc` in this task.
2. **layermult 1.5/band5** (`layer_mult_early=1.5, layer_mult_band=5`,
   replaces the fixed 1.15 3-band): +0.03 to +0.08 pp on every trace/slot
   combination measured. Marginal; keep default-off pending validation on
   more traces (only 2 traces x 2 slot counts exercised).
3. Everything else (H1 gates, H2 controller, H3 hawkeye, protect-due,
   timescale retunes): measured negative; code retained behind opt-in flags
   (default off, byte-exact parity preserved) for future work, exactly like
   the B1 hopt policy.

## Verification ledger

- Harness calibration exact after every runtime change: Belady 91.59%
  (66.2 MiB/t), baseline 83.72% (127.8), prefill 87.85%/89.54%, decode 4,000
  85.91% — all reproduced to the decimal.
- Full CMake build (all targets incl. new `test_belady_hacks`): **0 warnings**
  (-Wall -Wextra -Wpedantic where configured).
- C++ suite re-run: `test_uring_rls`, `test_gdp_ring`, `test_penumbra_lmhead`,
  `test_suffix_radix`, `test_warm_prefill_minmax`, `test_radix_prefill_floor`,
  `test_gdp_tree_wy`, `test_swarm_batch_sched` — all PASS; new
  `test_belady_hacks` **9/9 PASS** (capacity invariant, determinism,
  gate/ghost admission semantics, polluted zero-trace, SetClassCaps lazy
  enforcement, protect-due divergence, layermult construction; run in a
  no-NDEBUG build so asserts are live).
- Peak RSS across all runs <= 0.64 GiB; all heavy runs `nice -n 10`;
  0 stray processes at end; GPU/NPU untouched.
- Python tests not run (no numpy in this environment).

## Not exercised

Live GPU/NPU execution of any path; live NVMe measurement (all numbers are
trace replays + sims); wiring the `polluted` flag into `nc16_decode_step.cc`
or any production caller; p_rej values other than 0.40 and multi-token (K>1)
rejected-draft tails in the pollution sim; a real drafter's wrong-token
distribution (uniform-random model used); warm-regime (>91% hit) behavior of
the new policies; traces other than the 28L decode/prefill pair; per-layer
alpha/half-life tuning via `SetPerLayerParams`; LeCaR/regret-style policies
and count-min-sketch TinyLFU admission (designed but not implemented after
the freq/ghost gates measured negative); the H2 controller at controller
windows other than 128 tokens.
