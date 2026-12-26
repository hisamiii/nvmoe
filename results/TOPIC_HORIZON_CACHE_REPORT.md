# Topic-horizon cache eviction head (board #984)

Strictly causal hidden-state eviction head for `UnifiedExpertCache`, trained on a
fresh multi-phase capture, evaluated on doc-disjoint held-out traces at
`3,596` and `4,000` slots.

**Verdict: below the `+0.5 pp` ship bar. The head stays opt-in with default
`0` (bit-exact to the pre-existing policy). The gain is real but small:**
`+0.15 pp` on the primary `eval2k` window and `+0.46 pp` on the cold-heavy
`cold96+32` window, positive on every window and every trace, largest
`+0.57 .. +0.69 pp` on short windows of the phase-switch trace.

The interesting measured result is *why* it is small: the head is a materially
better predictor than the live RLS hazard for the `[17..256]` horizon
(`+5.25 pp` AUROC held out) but the cache's hit rate is dominated by reuse
inside 16 tokens, where the head only ties the hazard (`+0.52 pp` AUROC).

## 1. What was built

| piece | what it does |
| --- | --- |
| `runtime/nc16_decode_step.{h,cc}` | 0-FLOP tap extension: per-MoE-layer `h_lat[28][768]` host mirror of the exact bf16 vector the router consumed, plus `nc16_decode_read_taps_h()` |
| `tests/topic_horizon_capture.py` | teacher-forced multi-doc capture on `/dev/kfd`, saves `(xnorm, h_bf16, router, tokids, out_tok, lat_ms)` per doc |
| `tests/topic_horizon_corpus.py` | manifest builder: phase-balanced, doc-disjoint train/val/test by `sha256(path)` |
| `tests/topic_horizon_build_traces.py` | writes bench-format traces (`idx_28l_*.bin`, `inp_*.bin`, `H_28L_*.npy`) from captures or from the published npz |
| `tests/topic_horizon_train.py` | numpy Adam trainer, int8 export (`head.bin`/`head.npz`/`head.json`), AUROC harness, `freq-64` history-only probe, `[1..16]`/`[17..256]` label switch |
| `runtime/topic_horizon.{h,cc}` | int8 inference: `1536 -> 64 -> 512` shared basis + per-layer `b2[28][512]`, AVX2 `vpmovsxbw`/`vpmaddwd` dots, table sigmoid, causal slow EMA of `h_lat` |
| `runtime/rls_cache.{h,cc}` | opt-in blend seam: `topic_horizon_weight` (default `0`), `SetTopicScores`, plus experimentally rejected `replace` and `rescue` modes |
| `tests/bench_hopt_replay.cc` | part 8: `--h-dir/--head/--topic-weight/--topic-stride/--topic-mode/--topic-rescue-cut/--segment`, honest slot charging, marginal CPU, post-switch hit |
| `tests/test_topic_horizon.cc` | 25 checks, all pass, 0 warnings |
| `scripts/topic_horizon_run.sh` | end-to-end trace build + sweep |

### Head

* input `1536` = `h_lat[t-1]` (768) concat slow causal EMA of `h_lat` (768)
* trunk `1536 -> 64` ReLU, shared expert basis `64 -> 512`, per-layer bias
  `b2[28][512]`, sigmoid
* int8 symmetric per-row weights, per-sample int8 activations, `int32`
  accumulators; int8 vs fp32 max deviation `0.0049` (mean `0.0011`)
* label `y=1` iff `(l,e)` is used in `[t+17, t+256]` of the same document,
  window truncated at doc end and those rows masked; prevalence `44-49%` per
  layer; loss weight `x2` on `L00-L05`

### Honest RAM accounting

| item | bytes |
| --- | --- |
| int8 blob (weights + biases, `hid=64`) | 191,008 |
| runtime state (EMA + last latent + score buffer + 16 KiB sigmoid table) | 443,392 = 0.423 MiB |

`ceil(0.423 / 2.8222)` = **1 slot**. Every arm below, including `Dual-EMA+RLS`
and `Belady OPT`, was run at the same *net* slot count (`3596 -> 3595`,
`4000 -> 3999`). No arm gets free memory.

### Causality

The head scores token `t` from `h_lat[t-1]`, i.e. before any eviction decision
of token `t` (`tests/test_topic_horizon.cc`, `TestCausality`: perturbing latents
at `t >= 17` cannot change scores at `t <= 17`). The trace eval trains/evals
with the same one-token lag.

## 2. Corpus (fresh capture, not the published trace)

`figures: results/topic_horizon/capture.log`, `results/topic_horizon/manifest.json`

| | |
| --- | --- |
| documents | 45 (code 14, prose 14, reasoning 10, tool_log 7) |
| tokens | 36,000 (`800` per doc) |
| splits | train 25 docs / 20,000 tok, val 8 / 6,400, test 12 / 9,600 |
| disjointness | by `sha256(path)`; no path appears in two splits |
| tap liveness | `h_live = 1.000` on all 45 docs |
| capture cost | 2,097 s, `58.25 ms/tok` mean |
| live sanity | peak `VmHWM = 10.56 GiB` (cap 16), `swap = 0 KiB`, `gpu_busy = 0` and `/dev/kfd` free after exit, `/dev/accel` never opened |
| model self-agreement | `0.437 .. 0.859` (mean `0.642`) teacher-forced vs greedy |

Replay traces (bench `kTok = 4096`):

* `th_test` - 12 held-out test docs, 6 phase chunks of 800 (last 96)
* `th_val` - 8 val docs, tuning only
* `th_switch` - 16 phase switches of 256 tokens (code/reasoning/prose/tool_log round robin)

## 3. Held-out results

`Dual-EMA+RLS` (`V5DualEmaRls`, the #979 baseline) vs the same policy plus the
head. Head config `w=1.0`, `S=8` unless stated. Hit rates are percentage of
expert requests served from cache.

### `th_test`, net 3,595 slots (9.91 GiB)

| arm | eval2k | nov128 | nov32 | cold96+32 | post-switch[800] |
| --- | --- | --- | --- | --- | --- |
| Belady OPT (oracle UB) | 94.18 | 91.95 | 88.84 | 95.03 | 93.62 |
| Dual-EMA+RLS | 88.44 | 83.48 | 79.90 | 91.47 | 87.42 |
| **+ head `w=1 S=8`** | **88.58** | **83.66** | **80.22** | **91.93** | **87.61** |
| delta | +0.14 | +0.18 | +0.32 | +0.46 | +0.19 |
| + head `w=1 S=32` | 88.55 | 83.65 | 80.26 | 91.91 | 87.59 |
| + head `w=2 S=8` | 88.54 | 83.71 | 80.32 | 92.00 | 87.59 |

### `th_test`, net 3,999 slots (11.02 GiB)

| arm | eval2k | nov128 | nov32 | cold96+32 | post-switch[800] |
| --- | --- | --- | --- | --- | --- |
| Belady OPT | 95.13 | 93.36 | 91.77 | 95.03 | 94.65 |
| Dual-EMA+RLS | 90.13 | 85.70 | 82.34 | 92.89 | 89.18 |
| **+ head `w=1 S=8`** | **90.29** | **85.83** | **82.46** | **93.35** | **89.37** |
| delta | +0.16 | +0.13 | +0.12 | +0.46 | +0.19 |

### `th_switch`, 16 real phase switches (`--segment 256`)

| slots | arm | eval2k | nov128 | nov32 | cold96+32 | post-switch[256] |
| --- | --- | --- | --- | --- | --- | --- |
| 3595 | Belady OPT | 91.92 | 88.55 | 79.65 | 95.03 | 92.70 |
| 3595 | Dual-EMA+RLS | 84.47 | 80.39 | 75.15 | 91.47 | 85.14 |
| 3595 | **+ head** | **84.62** | **80.96** | **75.64** | **91.93** | **85.29** |
| 3595 | delta | +0.15 | +0.57 | +0.49 | +0.46 | +0.15 |
| 3999 | Dual-EMA+RLS | 86.38 | 82.29 | 76.94 | 92.89 | 87.03 |
| 3999 | **+ head** | **86.54** | **82.86** | **77.63** | **93.35** | **87.22** |
| 3999 | delta | +0.16 | +0.57 | +0.69 | +0.46 | +0.19 |

Every window, every stride (`S = 8/16/32`), both budgets, both test traces:
positive. Gap closed vs Belady OPT: `2.4%` of `eval2k`, `2.1%` of `nov128`,
`12.9%` of `cold96+32` at 3,595 slots. The stride does not matter (spread
`<= 0.05 pp`), so the cheapest setting `S=32` is free.

## 4. Arms that lost (reported, not cherry-picked)

Tuned on `th_val` only, same net slots:

| mechanism | best val delta | note |
| --- | --- | --- |
| additive, popularity head `w=0.5` | +0.11 pp eval2k | duplicating recency, `w >= 4` negative, `w=16` `-2.4 pp` |
| additive, starved head (`exclude_recent=64`) `w=0.5` | `-0.01 pp` | label is real but the head cannot rank cold candidates usefully |
| `replace` (head substitutes the RLS probability) | `-6.0 pp` (popularity), `-14.2 pp` (starved) | short-horizon reuse dominates; see section 5 |
| `rescue` overlay (`cut=0.05, w=0.5`) | +0.13 pp eval2k, `-0.03` nov128 | best clean mechanism, still far from the bar |
| random head `w=8` (sanity) | `-1.5 pp` | blend is live and weight-sensitive |

The shipped default is `w=0` with the scores still attached: verified bit-exact
against the baseline hit/miss stream on all four windows of `th_test` and by
`tests/test_topic_horizon.cc` ("`topic_horizon_weight=0` with scores attached is
bit-exact").

## 5. Why the gain is small (measured, not speculated)

AUROC on identical trace rows (held-out `th_test`, mean over 28 layers, 512
experts each):

| label | head (int8) | RLS hazard (live policy) | `freq-64` history probe |
| --- | --- | --- | --- |
| `[17..256]` | **0.8533** | 0.8008 | 0.7116 |
| `[1..16]` | 0.8130 (`[17..256]` head, out of domain) | **0.8250** | 0.8075 |

`th_test`, `[17..256]` per layer, head vs hazard: `L00 0.7778 / 0.7419`,
`L01 0.7976 / 0.7522`. On `th_val`: `L00 +2.8 pp`, `L05 +3.8 pp` - the early
layers #979 identified as carrying `10-19 pp` of the Belady gap are exactly
where the head beats the hazard.

A head trained on `[1..16]` (the hazard's own horizon) reaches only `0.8302` vs
the hazard's `0.8250`. So:

1. hidden-state latents do carry medium-horizon signal that a reuse-history
   model cannot see (`+5.25 pp` AUROC), and
2. that signal is worth almost nothing at the eviction boundary, because the
   hit rate is paid by reuse inside 16 tokens, where a geometric RLS hazard on
   request history is already at parity with the latent head, and
3. substituting a `[17..256]` prediction for the 16-token hazard is
   catastrophic (`-6 .. -14 pp`), which is the honest upper bound on how much
   the medium horizon matters *per decision*: the two horizons are not
   interchangeable.

At 3,595 slots the cache holds `~64%` of the 14,336 items. At that occupancy the
marginal eviction is a choice between two items that are both "cold" by the
hazard, and the head's extra information moves only a small fraction of them.

## 6. CPU

Marginal cost measured against a back-to-back reference loop on the identical
trace (`w=1`, `th_test`, 3 repeats, min):

| stride `S` | scored tokens | marginal CPU |
| --- | --- | --- |
| 8 | 512 | `+43.7 us/tok` |
| 16 | 256 | `+35.9 us/tok` |
| 32 | 128 | `+32.4 us/tok` |

All within the `< 50 us/tok` budget, and `0.09%` of a live `35.3 ms` decode
token. Per-*call* cost is not scale-invariant (`~350 us` at `S=8`, `~1050 us` at
`S=32`), which is not explained yet; only the total matters for the budget, and
it falls with stride. `hid=64` was chosen for this: `hid=8/64/128` measured
`136/291/491 us` per scored token in the isolated microbenchmark.

## 7. Reproduction

```bash
# capture (exclusive /dev/kfd; ~35 min)
/home/q/Downloads/bin/python3 tests/topic_horizon_capture.py \
    --manifest results/topic_horizon/manifest.json --out results/topic_horizon/taps

# traces + sweep
/home/q/Downloads/bin/python3 tests/topic_horizon_build_traces.py \
    --src captures --bin-dir /tmp/th_replay --h-dir results/topic_horizon/h
/home/q/Downloads/bin/python3 tests/topic_horizon_train.py train --hid 64 \
    --epochs 12 --rows-per-pair 32 --pool-reps 8 --out results/topic_horizon/head.npz
bash scripts/topic_horizon_run.sh

# one arm by hand
runtime/build/bench_hopt_replay --part topic --trace th_test --slots 3596 \
    --bin-dir /tmp/th_replay --pred-dir /tmp/th_replay \
    --h-dir results/topic_horizon/h --head results/topic_horizon/head.bin \
    --topic-weight 1 --topic-stride 32 --segment 800
```

Checks run for this report: `ninja -j 24` clean (0 warnings),
`test_topic_horizon` 25/25 pass, `test_belady_hacks` all pass (calibration
unchanged: `Belady 91.59% / V5DualEmaRls 83.72%` still reproduce on `--part
calib`), `w=0` bit-exactness on all four `th_test` windows, capture
`EXIT=0` with `/dev/kfd` released, `gpu_busy=0`, `swap=0`, no stray processes.

## 8. Limitations

* Capture uses a fresh KV prefix per document (`800` tokens each), so no doc is
  8k+ tokens long; cross-document KV state is not captured.
* The head's slow EMA starts at zero, so the first `~64` tokens of each doc are
  cold; training masks nothing for this (it is a feature, not a label issue).
* Replay treats each trace as one continuous 4,096-token session built from
  doc slices, which is not a real session but is the same shape the #979
  baseline was measured on, so the comparison is apples-to-apples.
* Tuning was done on `th_val` (8 docs). `th_test` and `th_switch` are disjoint
  from it, but the chosen `w=1, S=8` came from that tuning set.
* `Belady OPT` here is the truncated-horizon oracle the bench implements, not a
  true clairvoyant bound.
* `replace` and `rescue` modes remain in the code because the bench needs them
  to reproduce the negative arms; both are off by default and both are worse
  than the additive blend.
