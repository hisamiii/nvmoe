// Copyright 2026 NemoChonk-16G Contributors
// Blueprint B5 (results/SPEC_2026_MOE_NVME_FRONTIER.md sec 8, PARK
// arXiv 2611.34584 / BigRabbit 2612.22935 / SpecSched 2612.19820):
// n=2..4 continuous-batching NVMe-MoE scheduler over a SHARED expert pool:
//   - per-session RLS hot floors (PARK-style protected share of the pool;
//     prevents cross-session eviction thrashing),
//   - cross-session cold-expert union dedup (a shared miss is read once;
//     accounted at round level by the trace sim),
//   - joint K_1..K_n verify-budget allocation by confidence-weighted
//     marginal benefit (SpecSched-style),
//   - tool-call prefill coalescing inside a configurable time window.
//
// Eviction: global LRU order with floor protection — the oldest resident
// whose owner session is over its hot floor is evicted first; if every
// owner is under floor (only possible below full pool) the oldest overall
// goes. Output-preserving by construction (cache policy only).

#ifndef NC16_RUNTIME_SWARM_BATCH_SCHED_H_
#define NC16_RUNTIME_SWARM_BATCH_SCHED_H_

#include <stddef.h>
#include <stdint.h>

#include <list>
#include <vector>

namespace nc16 {

struct SwarmConfig {
  uint64_t pool_capacity_bytes = 0;   // shared expert pool budget
  uint32_t n_sessions = 2;
  double hot_floor_frac = 0.80;       // protected share of each session's
                                      // equal pool share (cap / n_sessions)
  double buffer_reserve_frac = 0.05;  // PARK fluctuation reserve (unowned)
  double bw_bytes_per_s = 5.786e9;    // measured SN5000S peak
  double gpu_tok_per_s = 149.0;       // batch-amortized GPU verify capacity
  double k_decay = 0.70;              // acceptance decay per extra K token
  double prefill_window_ms = 75.0;    // tool-call prefill coalescing window
};

struct SwarmSessionStats {
  uint64_t requests = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t miss_bytes = 0;
  uint64_t owned_bytes = 0;       // resident bytes last touched by session
  uint64_t own_evictions = 0;      // own items evicted (by anyone)
};

class SwarmBatchScheduler {
 public:
  SwarmBatchScheduler(const SwarmConfig& cfg,
                      const std::vector<double>& item_sizes,
                      const std::vector<int32_t>& item_exp,
                      const std::vector<int32_t>& item_layer);

  // One expert demand by `session` at token `tok`. Returns true on hit.
  // Resident items are shared across sessions (union dedup): a hit for one
  // session is a hit for all. Misses are admitted, evicting per the
  // floor-protected LRU rule above.
  bool Access(uint32_t session, int32_t item, int64_t tok);

  bool IsResident(int32_t item) const;
  uint64_t ResidentBytes() const { return used_bytes_; }
  uint64_t FloorBytes(uint32_t session) const;
  const SwarmSessionStats& SessionStats(uint32_t s) const {
    return stats_[s];
  }
  const SwarmConfig& Config() const { return cfg_; }

  // Joint K_1..K_n allocation: greedy marginal-benefit. Each session starts
  // at K=1; each remaining token goes to the session with the highest
  // confidence_i * k_decay^K_i / cost_i, where cost_i is the max of the
  // GPU share and the session's measured cold-bytes-per-request bus time.
  // Returns K_i summing exactly to k_total (k_total >= n_sessions).
  std::vector<uint32_t> AllocateK(const std::vector<double>& confidence,
                                   uint32_t k_total) const;

  // Tool-call prefill coalescing: queue a prefill request; CoalescePrefills
  // groups all queued requests into batches spanning at most
  // prefill_window_ms each (oldest-first) and returns the batch count.
  void SubmitPrefill(uint32_t session, uint64_t bytes, double now_ms);
  uint32_t CoalescePrefills(uint64_t* out_total_bytes);
  uint32_t PendingPrefills() const { return static_cast<uint32_t>(pending_prefill_.size()); }

  // Accounting-structure RAM (excludes the pool itself, which the runtime's
  // slab pool owns).
  uint64_t AccountingBytes() const;

 private:
  struct PrefillReq {
    uint32_t session;
    uint64_t bytes;
    double ts_ms;
  };

  SwarmConfig cfg_;
  std::vector<double> item_size_;
  std::vector<int32_t> item_exp_;
  std::vector<int32_t> item_layer_;
  std::vector<uint8_t> resident_;
  std::vector<int32_t> owner_;       // last-touching session, -1 = none
  std::vector<std::list<int32_t>::iterator> lru_pos_;
  std::list<int32_t> lru_;           // front = most recently touched
  std::vector<SwarmSessionStats> stats_;
  std::vector<uint64_t> floor_bytes_;
  uint64_t used_bytes_ = 0;
  std::vector<PrefillReq> pending_prefill_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_SWARM_BATCH_SCHED_H_
