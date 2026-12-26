// Copyright 2026 NemoChonk-16G Contributors
// Unit tests for ready-first out-of-order MoE execution
// (runtime/ready_first_moe.{h,cc}) and the dynamic prefill-mode RAM
// reclamation pool manager (runtime/mode_pool.{h,cc}). Pure CPU: runs under
// HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" with 0% GPU / 0% NPU.

#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "mode_pool.h"
#include "ready_first_moe.h"

namespace {

void TestPartition() {
  const bool ready[10] = {true, false, true, true, false,
                          true, true,  true, false, true};
  auto p = nc16::PartitionByReadiness(10, ready);
  assert(p.ready_rank.size() == 7 && p.pending_rank.size() == 3);
  const uint32_t exp_ready[7] = {0, 2, 3, 5, 6, 7, 9};
  const uint32_t exp_pending[3] = {1, 4, 8};
  for (size_t i = 0; i < 7; ++i) assert(p.ready_rank[i] == exp_ready[i]);
  for (size_t i = 0; i < 3; ++i) assert(p.pending_rank[i] == exp_pending[i]);
  // Deterministic: identical input -> identical output.
  auto p2 = nc16::PartitionByReadiness(10, ready);
  assert(p.ready_rank == p2.ready_rank && p.pending_rank == p2.pending_rank);
  std::printf("  [PASS] PartitionByReadiness: 7 ready / 3 pending, deterministic\n");
}

void TestTracker() {
  nc16::ReadyFirstMissTracker tr;
  // 4 misses registered in rank order; completions arrive OUT OF ORDER.
  tr.RegisterMiss(/*io_tag=*/101, /*rank=*/0, /*slab_slot=*/7);
  tr.RegisterMiss(102, 3, 2);
  tr.RegisterMiss(103, 1, 9);
  tr.RegisterMiss(104, 2, 5);
  assert(tr.MissCount() == 4 && tr.PendingCount() == 4);
  // Completion order: tag 103 (rank 1), 101 (rank 0), 104 (rank 2), 102 (rank 3).
  assert(tr.MarkCompleted(103) == 1);
  assert(tr.MarkCompleted(999) == -1);  // unknown tag (prefetch CQE)
  assert(tr.MarkCompleted(101) == 0);
  assert(tr.MarkCompleted(101) == -1);  // already completed
  assert(tr.MarkCompleted(104) == 2);
  assert(!tr.AllCompleted() && tr.CompletedCount() == 3);
  assert(tr.MarkCompleted(102) == 3);
  assert(tr.AllCompleted() && tr.PendingCount() == 0);

  // Accumulation order is FIXED (rank asc, slot asc), NOT completion order.
  std::vector<uint32_t> acc, comp;
  tr.AccumulationOrder(&acc);
  tr.CompletionOrder(&comp);
  const uint32_t exp_acc[4] = {0, 1, 2, 3};
  const uint32_t exp_comp[4] = {1, 0, 2, 3};
  assert(acc.size() == 4 && comp.size() == 4);
  for (int i = 0; i < 4; ++i) {
    assert(acc[i] == exp_acc[i]);
    assert(comp[i] == exp_comp[i]);
  }
  std::printf("  [PASS] ReadyFirstMissTracker: out-of-order completion, fixed accumulation order\n");
}

void TestBitExactAccumulate() {
  // Partials chosen to expose FP32 non-associativity: accumulating in
  // completion order vs fixed rank order gives different results, but
  // out-of-order COMPUTE + fixed-order ACCUMULATE must be 0-ULP identical
  // to strict in-order execution.
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-1.0e4f, 1.0e4f);
  for (int trial = 0; trial < 2000; ++trial) {
    const uint32_t n = 10;
    float partials[10];
    for (uint32_t i = 0; i < n; ++i) partials[i] = dist(rng);
    // Strict in-order reference (rank order 0..n-1).
    const uint32_t in_order[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const float ref = nc16::DeterministicAccumulate(partials, in_order, n);
    // Simulate out-of-order compute: partials are PRODUCED in scrambled
    // order into a scrambled buffer, then accumulated via the tracker's
    // fixed accumulation order.
    nc16::ReadyFirstMissTracker tr;
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    float scrambled[10];
    for (uint32_t i = 0; i < n; ++i) {
      tr.RegisterMiss(1000 + i, perm[i], 100 + i);
      scrambled[i] = partials[perm[i]];  // computed out of order
    }
    // Completions arrive in yet another random order.
    std::vector<uint32_t> cperm(n);
    for (uint32_t i = 0; i < n; ++i) cperm[i] = i;
    std::shuffle(cperm.begin(), cperm.end(), rng);
    for (uint32_t i = 0; i < n; ++i) tr.MarkCompleted(1000 + cperm[i]);
    std::vector<uint32_t> acc_order;
    tr.AccumulationOrder(&acc_order);
    // Map accumulation ranks back onto the scrambled buffer.
    float reordered[10];
    for (uint32_t i = 0; i < n; ++i) {
      // rank perm[i] lives at scrambled[i]; build rank-indexed view.
      reordered[perm[i]] = scrambled[i];
    }
    const float got = nc16::DeterministicAccumulate(reordered, acc_order.data(), n);
    assert(std::memcmp(&ref, &got, sizeof(float)) == 0 && "0-ULP bit-exactness broken");
  }
  std::printf("  [PASS] DeterministicAccumulate: 2000 trials out-of-order compute + fixed-order accumulate = 0-ULP bit-exact\n");
}

void TestLayerModel() {
  // Bursty layer: 8 hits, 2 misses; slow miss arrives at 2400 us, fast at 900.
  nc16::ReadyFirstLayerModel m;
  m.n_hit = 8;
  m.n_miss = 2;
  m.hit_compute_us = 760.0;   // 8/10 of the 950 us layer budget
  m.miss_compute_us = 95.0;   // 1/10 per expert
  m.miss_ready_us = {2400.0, 900.0};
  double b_wait = 0, b_layer = 0, r_wait = 0, r_layer = 0;
  m.Baseline(&b_wait, &b_layer);
  m.ReadyFirst(&r_wait, &r_layer);
  // Baseline: idle = 2400-760 = 1640; layer = 760+1640+190 = 2590.
  assert(std::fabs(b_wait - 1640.0) < 1e-9);
  assert(std::fabs(b_layer - 2590.0) < 1e-9);
  // Ready-first: fast miss compute (95us) hides under the slow read:
  // gpu_free=760 -> fast at 900: idle 140, compute to 995; slow at 2400:
  // idle 1405, compute to 2495. layer = 2495 < 2590.
  assert(std::fabs(r_wait - (140.0 + 1405.0)) < 1e-9);
  assert(std::fabs(r_layer - 2495.0) < 1e-9);
  assert(r_layer < b_layer);

  // Property: ready-first never loses to baseline, over random configurations.
  std::mt19937 rng(999);
  std::uniform_real_distribution<double> rd(50.0, 4000.0);
  for (int trial = 0; trial < 20000; ++trial) {
    nc16::ReadyFirstLayerModel t;
    t.n_hit = rng() % 11;
    t.n_miss = 10 - t.n_hit;
    t.hit_compute_us = 95.0 * t.n_hit;
    t.miss_compute_us = 95.0;
    for (uint32_t i = 0; i < t.n_miss; ++i) t.miss_ready_us.push_back(rd(rng));
    double bw, bl, rw, rl;
    t.Baseline(&bw, &bl);
    t.ReadyFirst(&rw, &rl);
    assert(rl <= bl + 1e-9 && "ready-first regressed vs baseline");
    assert(rw <= bw + 1e-9 && "ready-first exposed wait regressed");
  }
  std::printf("  [PASS] ReadyFirstLayerModel: bursty layer 2590->2495 us; 20000 random configs never regress\n");
}

void TestModePool() {
  const uint64_t GiB = 1024ULL * 1024 * 1024;
  const uint64_t MiB = 1024ULL * 1024;
  // Truthful budget: 15.34 GiB persistent + 661 MiB decode-only regions
  // = 16.00 GiB cap exactly.
  const uint64_t cap = 16ULL * GiB;
  const uint64_t persistent = cap - (400 + 232 + 29) * MiB;
  nc16::ModeSwitchPoolManager m(cap, persistent);
  assert(m.AddRegion("penumbra_screen", 400 * MiB));
  assert(m.AddRegion("dflash2_drafter", 232 * MiB));
  assert(m.AddRegion("gdp_spec_ring", 29 * MiB));
  assert(!m.AddRegion("penumbra_screen", 1 * MiB));  // duplicate name
  assert(m.DecodeTotalBytes() == cap);
  assert(m.ExtraPoolBytes() == 0 && !m.in_prefill_mode());
  assert(!m.EnterDecodeMode());  // double exit rejected

  assert(m.EnterPrefillMode());
  assert(m.in_prefill_mode());
  assert(m.ExtraPoolBytes() == (400 + 232 + 29) * MiB);
  assert(m.TruthfulTotalBytes() == cap);  // cap holds in both modes
  // +661 MiB at v6 HUF_PAIR mean slab ~2.54 MiB (660 MiB / 260 experts)
  // -> +260 extra resident experts.
  const uint64_t v6_mean_slab = 2600 * 1024;
  const uint64_t extra = m.ExtraSlots(v6_mean_slab);
  assert(extra >= 260 && extra <= 261);
  assert(!m.EnterPrefillMode());  // double enter rejected
  assert(!m.AddRegion("late_region", 1 * MiB));  // no topology change mid-borrow
  assert(m.EnterDecodeMode());
  assert(m.ExtraPoolBytes() == 0 && m.AuditZeroLeak());

  // 10k random mode cycles: byte-exact restore, zero leaks, cap always holds.
  // Same-mode repeats must be rejected; real transitions must succeed.
  std::mt19937 rng(7);
  for (int i = 0; i < 10000; ++i) {
    const bool want_prefill = (rng() & 1) != 0;
    if (want_prefill == m.in_prefill_mode()) {
      if (want_prefill) {
        assert(!m.EnterPrefillMode());  // double enter rejected
      } else {
        assert(!m.EnterDecodeMode());   // double exit rejected
      }
    } else if (want_prefill) {
      assert(m.EnterPrefillMode());
      assert(m.ExtraPoolBytes() == 661 * MiB);
    } else {
      assert(m.EnterDecodeMode());
      assert(m.ExtraPoolBytes() == 0);
    }
    assert(m.AuditZeroLeak());
    assert(m.TruthfulTotalBytes() <= cap);
  }
  assert(!m.in_prefill_mode());

  // Cap enforcement: a region that would exceed 16.00 GiB is rejected.
  nc16::ModeSwitchPoolManager over(cap, cap - 100 * MiB);
  assert(over.AddRegion("ok", 50 * MiB));
  assert(!over.AddRegion("too_big", 100 * MiB));
  std::printf("  [PASS] ModeSwitchPoolManager: +660 MiB -> +%llu v6 slots, 10k cycles zero-leak, cap enforced\n",
              static_cast<unsigned long long>(extra));
}

}  // namespace

int main() {
  std::printf("=== [UNIT] ready-first MoE + mode-pool reclamation ===\n");
  TestPartition();
  TestTracker();
  TestBitExactAccumulate();
  TestLayerModel();
  TestModePool();
  std::printf("ALL UNIT TESTS PASSED\n");
  return 0;
}
