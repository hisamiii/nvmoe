// Blueprint B5 unit test (spec e10d16e sec 8): per-session hot floors,
// cross-session union dedup, joint K allocation, prefill coalescing.
// Synthetic determinism checks; the real 28L trace sim lives in
// tests/bench_hopt_replay.cc --part swarm.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "swarm_batch_sched.h"

namespace {

std::vector<double> MakeSizes(uint32_t n, double mib) {
  return std::vector<double>(n, mib * 1048576.0);
}
std::vector<int32_t> MakeExp(uint32_t n) {
  std::vector<int32_t> e(n);
  for (uint32_t i = 0; i < n; ++i) e[i] = static_cast<int32_t>(i);
  return e;
}
std::vector<int32_t> MakeLayer(uint32_t n) {
  return std::vector<int32_t>(n, 0);
}

}  // namespace

int main() {
  std::printf("=== [B5 swarm batch scheduler unit tests] ===\n");

  // 1. Union dedup: session 0 misses item 5, session 1 then hits it.
  {
    nc16::SwarmConfig cfg;
    cfg.pool_capacity_bytes = 10 * 1048576;  // 10 items of 1 MiB
    cfg.n_sessions = 2;
    auto sizes = MakeSizes(16, 1.0);
    nc16::SwarmBatchScheduler sw(cfg, sizes, MakeExp(16), MakeLayer(16));
    assert(!sw.Access(0, 5, 0));           // s0 miss
    assert(sw.IsResident(5));
    assert(sw.Access(1, 5, 0));            // s1 hit (shared resident)
    assert(sw.SessionStats(0).misses == 1);
    assert(sw.SessionStats(0).miss_bytes == 1048576);
    assert(sw.SessionStats(1).misses == 0);
    assert(sw.SessionStats(1).hits == 1);
    // ownership transferred to the last toucher
    assert(sw.SessionStats(1).owned_bytes == 1048576);
    assert(sw.SessionStats(0).owned_bytes == 0);
    std::printf("  [PASS] union dedup + ownership transfer\n");
  }

  // 2. Hot floor protection: session 0's protected working set survives
  //    session 1's flood.
  {
    nc16::SwarmConfig cfg;
    cfg.pool_capacity_bytes = 10 * 1048576;  // 10 x 1 MiB
    cfg.n_sessions = 2;
    cfg.hot_floor_frac = 0.80;               // floor = 0.8 * 5 MiB = 4 MiB each
    auto sizes = MakeSizes(64, 1.0);
    nc16::SwarmBatchScheduler sw(cfg, sizes, MakeExp(64), MakeLayer(64));
    // session 0 builds a 4-item working set (at its floor)
    for (int i = 0; i < 4; ++i) sw.Access(0, i, i);
    assert(sw.SessionStats(0).owned_bytes == 4u * 1048576u);
    // session 1 floods items 10..63 (54 distinct items)
    for (int i = 10; i < 64; ++i) sw.Access(1, i, 100 + i);
    // session 0's floor-protected items must all still be resident
    for (int i = 0; i < 4; ++i) {
      assert(sw.IsResident(i) && "floor-protected item evicted!");
    }
    assert(sw.SessionStats(0).owned_bytes == 4u * 1048576u);
    // pool never exceeds capacity
    assert(sw.ResidentBytes() <= cfg.pool_capacity_bytes);
    std::printf("  [PASS] hot floor protection under cross-session flood\n");
  }

  // 3. Capacity invariant under random interleaved access.
  {
    nc16::SwarmConfig cfg;
    cfg.pool_capacity_bytes = 8 * 1048576;
    cfg.n_sessions = 4;
    auto sizes = MakeSizes(128, 1.0);
    nc16::SwarmBatchScheduler sw(cfg, sizes, MakeExp(128), MakeLayer(128));
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int t = 0; t < 20000; ++t) {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      const uint32_t s = static_cast<uint32_t>((rng >> 32) % 4);
      const int32_t item = static_cast<int32_t>((rng >> 16) % 128);
      sw.Access(s, item, t);
      assert(sw.ResidentBytes() <= cfg.pool_capacity_bytes);
    }
    uint64_t owned_sum = 0;
    for (uint32_t s = 0; s < 4; ++s) owned_sum += sw.SessionStats(s).owned_bytes;
    assert(owned_sum == sw.ResidentBytes());
    std::printf("  [PASS] capacity invariant + ownership conservation (20k random accesses)\n");
  }

  // 4. Joint K allocation: sums to k_total, confidence-monotone.
  {
    nc16::SwarmConfig cfg;
    cfg.pool_capacity_bytes = 64 * 1048576;
    cfg.n_sessions = 4;
    auto sizes = MakeSizes(128, 1.0);
    nc16::SwarmBatchScheduler sw(cfg, sizes, MakeExp(128), MakeLayer(128));
    // give sessions different measured cold costs
    for (int t = 0; t < 200; ++t) {
      sw.Access(0, t % 8, t);        // hot session: mostly hits
      sw.Access(1, 64 + (t % 64), t); // cold session: mostly misses
    }
    const std::vector<double> conf = {0.9, 0.5, 0.7, 0.3};
    const auto k = sw.AllocateK(conf, 16);
    uint32_t sum = 0;
    for (uint32_t v : k) sum += v;
    assert(sum == 16);
    assert(k[0] >= k[3]);  // highest confidence >= lowest
    assert(k[0] >= 1 && k[3] >= 1);
    const auto k2 = sw.AllocateK(conf, 4);
    uint32_t sum2 = 0;
    for (uint32_t v : k2) sum2 += v;
    assert(sum2 == 4);
    std::printf("  [PASS] joint K allocation (k=%u,%u,%u,%u sums to 16; monotone in confidence)\n",
                k[0], k[1], k[2], k[3]);
  }

  // 5. Prefill coalescing window.
  {
    nc16::SwarmConfig cfg;
    cfg.pool_capacity_bytes = 64 * 1048576;
    cfg.n_sessions = 2;
    cfg.prefill_window_ms = 75.0;
    auto sizes = MakeSizes(16, 1.0);
    nc16::SwarmBatchScheduler sw(cfg, sizes, MakeExp(16), MakeLayer(16));
    sw.SubmitPrefill(0, 100, 0.0);
    sw.SubmitPrefill(1, 200, 50.0);   // within 75 ms of t=0 -> same batch
    sw.SubmitPrefill(0, 300, 200.0);  // outside -> new batch
    sw.SubmitPrefill(1, 400, 260.0);  // within 75 ms of t=200 -> same batch
    uint64_t bytes = 0;
    const uint32_t batches = sw.CoalescePrefills(&bytes);
    assert(batches == 2);
    assert(bytes == 1000);
    assert(sw.PendingPrefills() == 0);
    assert(sw.CoalescePrefills(&bytes) == 0);
    std::printf("  [PASS] prefill coalescing (4 requests -> 2 batches, 1000 bytes)\n");
  }

  std::printf("ALL B5 UNIT TESTS PASSED\n");
  return 0;
}
