# Blueprint B1/B3/B4/B5 Implementation & Empirical Verification (feat/hopt-cache-n4)

Base: `c84813d` (`perf/decode-ssd-overlap`) merged into `feat/hopt-cache-n4`.
Spec: `results/SPEC_2026_MOE_NVME_FRONTIER.md` (`e10d16e`), blueprints B1, B3, B4, B5.
Coexistence: strictly 0% GPU / 0% NPU (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` for
every command; `/dev/kfd` and `/dev/accel/accel0` never opened), peak RSS <= 1.26 GiB
(<= 2.0 GiB cap), read-only on model files and traces, `nice -n 10` on all replay runs.
Bit-exact target invariant preserved: all new code is cache-policy / prefetch-scheduling /
verification-state machinery; no router biasing, no expert dropping, no target-side math changes.

## Harness calibration (exact, against results/DECODE_SSD_OVERLAP.md sec 3)

Replay protocol: real `routing_28L_decode.npz` IDX + `input_ids` + `H_28L_decode.npy`,
exact `v5.nc16` TOC (14,336 slabs, mean 2.8222 MiB), flat request stream
`items[t*280 + l*10 + k]`, causal `OnlineGeometricRls` predictions (V5Default, ue=128,
async off). Windows: eval2k [2048..4096), nov128, nov32, cold96+32.

| Policy (3,596 slots) | eval2k measured | published | match |
|---|---|---|---|
| Belady OPT (bypass) | 91.59% (66.2 MiB/t) | 91.59% (66.2) | exact, all 4 windows |
| Belady OPT (no bypass) | 91.59% (66.2) | 91.59% (66.2) | exact |
| V5DualEmaRls flat ue=128 g=1120 | 83.72% (127.8) | 83.72% (127.8) | exact, all 4 windows |
| V5DualEmaRls prog-warmup (current default) | 83.70% (127.9) | n/a | documented delta vs pre-c84813d binary |

Note: the published 83.72% row was produced by a binary built before `c84813d` added
`progressive_warmup=true` to `V5Default()`; the flat (pre-c84813d) pipeline reproduces it
exactly, the current default gives 83.70%.

## B1 — finite-horizon next-use eviction (H-OPT 2612.35846): NEGATIVE, gate fails

Implemented `runtime/hopt_cache.{h,cc}` (standalone `HoptCache` + `HoptDistanceLut`
Bernoulli-geometric inversion of the RLS hazard score) and wired
`EvictionPolicy::kHoptNextUse` into `runtime/rls_cache.{h,cc}` behind opt-in config
(`UnifiedCacheConfig::V5HoptNextUse`), with oracle / RLS-geometric / EMA-blend forecast
modes, horizons H=1..8, two key modes (distance*size = repo Belady rule; distance-only
with LRU tie-break), 1-hit bypass (strict for forecast modes after measuring that the
oracle `>=` rule collapses admissions on horizon-cap ties).

Measured eval2k hit rate (MiB/tok), decode trace:

| slots | Belady OPT inf | V5DualEmaRls | oracle-trunc d-only H=4 | H=8 | wired RLS-geom d-only H=8 | wired EMA-blend d-only H=8 |
|---|---|---|---|---|---|---|
| 3,596 | 91.59% (66.2) | 83.72% (127.8) | 81.20% (147.0) | 83.25% (131.1) | 71.28% (221.5) | 73.18% (208.1) |
| 3,650 | 91.78% (64.7) | 84.04% (125.3) | 81.50% (144.7) | 83.48% (129.2) | 71.79% (217.4) | 73.66% (204.3) |
| 4,000 | 92.88% (56.1) | 85.91% (110.6) | 83.23% (131.1) | 84.99% (117.5) | 73.40% (204.4) | 74.77% (195.1) |

Prefill trace (`routing_28L_prefill.npz`), 3,596 / 4,000 slots: baseline 87.85% / 89.54%,
oracle-trunc d-only H=8 86.73% / 88.43%, wired RLS-geom H=8 75.59% / 77.47% — same ordering.

Findings:
1. **Even a perfect H<=8-token forecast (oracle-truncated) never beats the Dual-EMA+RLS
   baseline** on either real trace at any slot count. The Belady gap is long-range
   (reuse distances of tens to hundreds of tokens); an 8-token horizon captures ~0 of it
   (at 3,596 slots oracle H=8 closes -0.5pp, i.e. slightly negative).
2. The causal RLS-hazard forecast reaches only ~71-75% vs its own 83-85% oracle ceiling
   at the same H — forecast quality, not horizon, is the second limiter.
3. The byte-aware (distance*size) key is actively harmful at finite H (mass ties at the
   horizon cap evict by slab size): d*size H=4 = 64.89% vs d-only 81.20% at 3,596 slots.
4. **Decision gate (ship only if >=87% at H<=4 with >=80% forecast precision): FAILS.
   B1 is not shippable; the code stays behind the opt-in flag, default off.**

## B3 — draft-ahead NVMe prefetch into the K=1 slack: small positive delta

Implemented `IoPriority::kPrefetchDraft` (strictly lowest tier) in
`runtime/uring_provider.{h,cc}` with a staged+in-flight byte budget
(`SetDraftByteBudget`, default 63 MiB = 10.94 ms at 5.786 GB/s), epoch-tagged staging,
`CancelStaleEpoch` zero-I/O cancellation, and tag-based in-flight byte accounting
reconciled on every reap path. K=1 timeline sim (`bench_hopt_replay --part draft`):
GPU anchors 3.8 ms prolog + 28x0.95 ms + 1.75 ms lm_head = 32.15 ms; priority bus on the
measured QD-BW curve; tier-1 router lookahead at c84813d M6 calibration (r=0.90/p=0.85);
tier-2 draft-ahead via an online TokenExpertTable (top-4/layer, cnt>=2), proposal =
true next token w.p. draft acceptance else a wrong token; 16-slot ready ring; warm=2560,
eval=64, 3,660 slots, decode trace.

| config | exposed wait | delta vs baseline | tier-2 bytes/tok | useful |
|---|---|---|---|---|
| baseline (tier-1 only) | 10.81 ms/tok | — | 0 | — |
| + draft-ahead, accept=0.656 (MTP-calibrated) | 10.05 ms/tok | **-0.75 ms (-7%)** | 10.7 MiB | 2.1% |
| + draft-ahead, perfect acceptance (upper bound) | 9.18 ms/tok | **-1.63 ms (-15%)** | 24.1 MiB | 1.5% |

Honest caveats: the sim baseline (10.81 ms/tok) is a modeled bus, not the live c84813d
M6 measurement (6.09 ms/tok) — only the delta is comparable. Only ~2% of draft-prefetched
bytes are actually demanded (TokenExpertTable cold-miss precision is poor); the gain comes
from spending otherwise-idle K=1 bus slack, and zero-I/O cancellation rarely triggers
because the bus completes tier-2 within the step (wasted bytes dominate instead).

## B4 — TreeWY GDP tree verification: numerically close, NOT 0-ULP, fallback mandatory

Implemented `runtime/gdp_tree_wy.{h,cc}`: per-node pseudo-values R + lower-triangular
T (HH=3) + forward substitution D, `S_node = alpha*S_parent + sum_u k_u D_u^T`; exact
sequential path replicating `GdpSpecRing::ApplyRawToLayer` op order (compiled
`-ffp-contract=off`); verified wrapper with automatic fallback to the sequential result
on any ULP mismatch; bit-exact commit (anchor restore + sequential replay of the
accepted path). Test: `tests/test_gdp_tree_wy.cc`, **1,217 random trees** (1,200 small
L2/H3/K16/V8 + 24 full 32/24/3/128/64), all nodes verified.

| metric | small config | full config |
|---|---|---|
| max_abs_err (WY vs sequential) | 3.58e-7 | 5.96e-7 |
| nodes with any FP diff | 11,963 / 11,963 | 197 / 197 |
| greedy decision parity | 22,726 / 22,726 (100%) | 370 / 370 (100%) |
| commit bit-exact (memcmp) | 1,200 / 1,200 | 24 / 24 |
| automatic fallback engagements | 11,963 (100%) | 197 (100%) |

RAM (full config): GdpSpecRing bf16 anchor + 16-slot ring = 28.78 MiB (reproduced);
TreeWY fp32 anchor 24.0 MiB + 2.82 MiB/node -> 69.2 MiB at 16 nodes vs 408 MiB for
per-node state snapshots (5.9x less than snapshots, but 2.4x MORE than the ring at equal
depth — the savings are vs snapshots, not vs GdpSpecRing). **0-ULP gate fails on every
node (as the prior Twig probe's 1.79e-7 suggested); the sequential fallback engages 100%
of the time, so TreeWY adds verification-state memory without bit-exact parallel output.
Greedy parity is exact and commit is bit-exact.**

## B5 — n=2..4 continuous batching: NEGATIVE at fixed pool on real traces

Implemented `runtime/swarm_batch_sched.{h,cc}`: shared expert pool with per-session hot
floors (PARK-style protected share), floor-protected global-LRU eviction, cross-session
union dedup (resident = hit for all), joint K_1..K_n allocation (confidence-weighted
marginal benefit), tool-call prefill coalescing (75 ms window). Unit tests pass
(`tests/test_swarm_batch_sched.cc`: dedup, floor protection under flood, capacity
invariant over 20k random accesses, K allocation sums/monotonicity, coalescing).
Trace sim (`--part swarm`, 2,048 warm + 2,048 eval rounds, shared 3,596-slot pool,
decode + prefill traces):

| scenario | aggregate tok/s | vs single 36.9 | per-session hit |
|---|---|---|---|
| single-session baseline | 36.9 | 1.00x | 80.96% |
| same-stream x2 (dedup upper bound) | 72.3 | **1.96x** | 80.96% / 100% |
| same-repo nearby x2 (offsets 0/512) | 31.1 | 0.84x | 76.9% / 77.9% |
| same-repo nearby x4 | 25.8 | 0.70x | 71.8-73.7% |
| cross-repo x2 (decode+prefill) | 31.2 | 0.85x | 75.7% / 79.1% |
| cross-repo x4 | 24.8 | 0.67x | 68.8-74.0% |

At a fixed shared pool, n=2..4 **reduces** aggregate throughput on the real traces:
per-session hit rates drop (pool fragmentation) and measured cross-session dedup share
is near zero for nearby-span and cross-repo sessions — the spec's modeled f=0.3-0.7 is
not confirmed. Only near-identical demand streams (f->1) win. The spec's 1.36-1.78x
warm same-repo projection is not reproduced on novel traces; a warm-regime (>=91.5% hit)
multi-session run was not exercised.

## Verification ledger

- Full CMake build (LOOM/XDNA HALs off, as in c84813d): **0 warnings** (-Wall -Wextra
  -Wpedantic where configured) across all targets incl. new `bench_hopt_replay`,
  `test_gdp_tree_wy`, `test_swarm_batch_sched`.
- Existing C++ suite re-run with all changes: `test_uring_rls`, `test_gdp_ring`,
  `test_penumbra_lmhead`, `test_suffix_radix`, `test_warm_prefill_minmax`,
  `test_radix_prefill_floor` — all PASS.
- New: `test_gdp_tree_wy` PASS, `test_swarm_batch_sched` PASS, `bench_hopt_replay
  --part calib` exact-match PASS, `--part hopt/draft/swarm` ran to completion.
- `bench_decode_ssd_overlap` (c84813d live NVMe bench) re-run as a regression check for
  the `uring_provider` changes (see commit message / final report for result).
- Peak RSS across all runs <= 1.26 GiB. Python tests not run (no numpy in this
  environment).

## Not exercised

Live GPU/NPU execution of any new path; live NVMe measurement of B3 (sim only); warm
(>=91.5% hit) multi-session regime for B5; bf16 state/delta modes of the TreeWY class
(fp32 only); CoAct/draft-continuation forecasts wired into B1 eviction (RLS hazard +
EMA recency only); TreeWY integration into `nc16_decode_step.cc` GPU replay callback;
B5 joint-K and prefill coalescing under live multi-session load (unit-tested
synthetically + trace-simulated only).
