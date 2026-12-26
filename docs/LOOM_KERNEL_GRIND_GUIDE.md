# loom kernel grind guide (gfx1151 + xdna2 aie2p)

for non-frontier proxy agents (deepseek / m5max) grinding `.loom` kernels with
the unified profiler + judge. cpu-only tooling: every command runs with
`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`. never open `/dev/kfd`,
`/dev/dri/render*`, `/dev/accel/accel0`. never use hardware PMC counters
(`--profile-data=counter-ranges`, `rocprofv3`) on gfx1151 (known strix halo
kfd wedge). never edit production kernels in place: copy to a scratch path
first, judge the copy, and only then propose the diff.

## the loop: card -> suggest -> edit -> judge

```sh
# 1. card: one-screen bottleneck report for a kernel (cpu compile, ~1s)
python3 scripts/loom_kernel_card.py kernels/gpu/nc16_k1_dense.loom

#    read the occupancy block first:
#      "tier=N (report N)"        waves/simd per resource, cross-checked
#      "cliff: cut K vgpr -> M"   exact register cut that buys +1 wave tier
#      "cliff: add K vgpr (at U) -> drops to J"   the cliff you must not cross
#      "capped at max_waves"      occupancy is already 16/16; register cuts
#                                 gain 0 waves unless another resource limits
#      "cliff xcheck vs compiler: cut agrees, add agrees"   our math matches
#                                 the compiler's own cliff data; if it says
#                                 DISAGREES, trust the compiler and report it

# 2. suggest: compiler-ranked experiment hypotheses (top 5 findings)
python3 scripts/loom_kernel_card.py kernels/gpu/nc16_k1_dense.loom --suggest
#    or directly: loom-compile-report suggest <report.json> [--expand ID]

# 3. edit: copy the kernel to scratch, change ONE thing, re-card
cp kernels/gpu/x.loom /tmp/x_cand.loom && $EDITOR /tmp/x_cand.loom
python3 scripts/loom_kernel_card.py --diff kernels/gpu/x.loom /tmp/x_cand.loom
#    the diff shows vgpr/sgpr/lds/occupancy/spills/hazards/isa deltas plus
#    both sides' cliff margins; loom-compile-report diff also runs (strict
#    identity contract: same entries, same workload, or it refuses)

# 4. judge: serialized ab verdict (file-locked, single writer)
python3 scripts/loom_ab_judge.py --base kernels/gpu/x.loom --cand /tmp/x_cand.loom \
    --dry-run --mock-speedup 1.08 --json /tmp/verdict.json
#    gates: static compile (hazards=0, spills=0, scf.while=0) ->
#    --sanitizer=all compile -> asan 1-wg (real mode) -> parity (real mode) ->
#    interleaved ababa timing -> card diff -> ACCEPT/REJECT json.
#    accept requires speedup_p50 - 1 > max(1.5%, spread) AND pairwise win
#    rate >= 0.75; anything inside the noise floor is REJECT, never accepted.
```

## roofline pareto (where the ms/tok actually is)

```sh
python3 scripts/loom_kernel_card.py report.json \
    --profile-log results/rowblock_k1_logs/k1_hal_profile.log \
    --bytes-json my_bytes_per_tok.json
# joins NC16_HAL_PROFILE=1 ms/tok with physical bytes/tok against the
# measured 240.5 GB/s lpddr5x ceiling; prints achieved GB/s, % ceiling, and
# recoverable ms/tok if brought to 220 GB/s, sorted by recoverable desc.
# bytes json: {"kernel": bytes_per_tok} (physical stream bytes, not issued).
```

## npu (aie2p) cards

```sh
python3 scripts/loom_kernel_card.py kernels/npu/nc16_npu_dense_bfp16.loom \
    --target amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11
# reports spills/hazards, vliw pack ratio (coissued/instructions), matrix
# mix, and per-tile bank layout: 4x16 KiB banks vs maximum_bank_storage;
# "!! bank_pressure_gt87.5%" means one bank is nearly full.
```

## judge real mode (only when no other owner holds /dev/kfd)

```sh
NEMOCHONK_JUDGE_ALLOW_GPU=1 python3 scripts/loom_ab_judge.py \
    --base a.loom --cand b.loom --real-bench --i-own-the-gpu \
    --bench-cmd './my_ab_bench.sh {base} {cand} {out}' \
    --asan-cmd './run_1wg_asan.sh {artifact}' --parity-cmd './parity.sh {base} {cand}'
# bench hook must write {"windows":[{"side":"A","ms":..},{"side":"B",..}]}
# pmc commands are refused up front; hooks run in their own process group
# and are group-killed on timeout. the lock is /tmp/nemochonk_gpu_judge.lock.
```

## rules of the grind

- one change per candidate; if the card diff shows more than one resource
  moved, split the change.
- occupancy is waves/simd, not percent: 12 -> 16 waves is +33% latency
  hiding capacity, 16 -> 12 is the cliff you just fell off.
- scheduled pressure (peak_live_units) above final registers means the
  allocator already spilled or rematerialized; check spills before celebrating.
- a suggestion is a hypothesis: recompile, re-card, re-judge. never accept on
  static evidence alone.
- tests: `python3 -m unittest tests.test_loom_profiler` (50 tests, cpu-only);
  `NEMOCHONK_LOOM_INTEGRATION=1` adds live cpu compiles of real v6 kernels.
