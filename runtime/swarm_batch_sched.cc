// Copyright 2026 NemoChonk-16G Contributors
// Blueprint B5: n=2..4 continuous-batching NVMe-MoE scheduler. See
// swarm_batch_sched.h for the policy documentation.

#include "swarm_batch_sched.h"

#include <algorithm>
#include <cmath>

namespace nc16 {

SwarmBatchScheduler::SwarmBatchScheduler(
    const SwarmConfig& cfg, const std::vector<double>& item_sizes,
    const std::vector<int32_t>& item_exp,
    const std::vector<int32_t>& item_layer)
    : cfg_(cfg),
      item_size_(item_sizes),
      item_exp_(item_exp),
      item_layer_(item_layer) {
  if (cfg_.n_sessions == 0) cfg_.n_sessions = 1;
  const size_t n = item_sizes.size();
  resident_.assign(n, 0);
  owner_.assign(n, -1);
  lru_pos_.resize(n);
  stats_.resize(cfg_.n_sessions);
  floor_bytes_.resize(cfg_.n_sessions);
  const uint64_t share = cfg_.pool_capacity_bytes / cfg_.n_sessions;
  for (uint32_t s = 0; s < cfg_.n_sessions; ++s) {
    floor_bytes_[s] = static_cast<uint64_t>(cfg_.hot_floor_frac * share);
  }
}

uint64_t SwarmBatchScheduler::FloorBytes(uint32_t session) const {
  if (session >= floor_bytes_.size()) return 0;
  return floor_bytes_[session];
}

bool SwarmBatchScheduler::IsResident(int32_t item) const {
  if (item < 0 || static_cast<size_t>(item) >= resident_.size()) return false;
  return resident_[item] != 0;
}

bool SwarmBatchScheduler::Access(uint32_t session, int32_t item, int64_t tok) {
  (void)tok;
  if (session >= cfg_.n_sessions || item < 0 ||
      static_cast<size_t>(item) >= resident_.size()) {
    return false;
  }
  SwarmSessionStats& st = stats_[session];
  ++st.requests;
  const double sz = item_size_[item];
  if (resident_[item]) {
    // Shared hit (union dedup): refresh recency and transfer ownership.
    ++st.hits;
    const int32_t old = owner_[item];
    if (old != static_cast<int32_t>(session) && old >= 0) {
      stats_[old].owned_bytes -= static_cast<uint64_t>(sz);
      st.owned_bytes += static_cast<uint64_t>(sz);
      owner_[item] = static_cast<int32_t>(session);
    }
    lru_.erase(lru_pos_[item]);
    lru_.push_front(item);
    lru_pos_[item] = lru_.begin();
    return true;
  }
  ++st.misses;
  st.miss_bytes += static_cast<uint64_t>(sz);
  const uint64_t cap = cfg_.pool_capacity_bytes;
  if (static_cast<uint64_t>(sz) > cap) return false;
  // Admit with floor-protected LRU eviction.
  while (used_bytes_ + static_cast<uint64_t>(sz) > cap && !lru_.empty()) {
    // Oldest resident whose owner is over its hot floor; fall back to the
    // oldest overall when every owner is protected.
    int32_t victim = lru_.back();
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
      const int32_t o = owner_[*it];
      if (o >= 0 && stats_[o].owned_bytes > floor_bytes_[o]) {
        victim = *it;
        break;
      }
    }
    const int32_t o = owner_[victim];
    resident_[victim] = 0;
    owner_[victim] = -1;
    lru_.erase(lru_pos_[victim]);
    used_bytes_ -= static_cast<uint64_t>(item_size_[victim]);
    if (o >= 0) {
      stats_[o].owned_bytes -= static_cast<uint64_t>(item_size_[victim]);
      ++stats_[o].own_evictions;
    }
  }
  if (used_bytes_ + static_cast<uint64_t>(sz) <= cap) {
    resident_[item] = 1;
    owner_[item] = static_cast<int32_t>(session);
    lru_.push_front(item);
    lru_pos_[item] = lru_.begin();
    used_bytes_ += static_cast<uint64_t>(sz);
    st.owned_bytes += static_cast<uint64_t>(sz);
  }
  return false;
}

std::vector<uint32_t> SwarmBatchScheduler::AllocateK(
    const std::vector<double>& confidence, uint32_t k_total) const {
  const uint32_t n = cfg_.n_sessions;
  std::vector<uint32_t> k(n, 1u);
  if (k_total < n) k_total = n;
  uint32_t remaining = k_total - n;
  // Per-session cost: max(GPU share per token, measured cold bus time).
  std::vector<double> cost(n, 1.0);
  for (uint32_t s = 0; s < n; ++s) {
    const double gpu_s = 1.0 / cfg_.gpu_tok_per_s;
    double bus_s = 0.0;
    if (stats_[s].requests > 0) {
      bus_s = (static_cast<double>(stats_[s].miss_bytes) /
               static_cast<double>(stats_[s].requests)) /
              cfg_.bw_bytes_per_s;
    }
    cost[s] = std::max(gpu_s, bus_s);
    if (cost[s] <= 0.0) cost[s] = 1e-9;
  }
  while (remaining > 0) {
    uint32_t best = 0;
    double best_mv = -1.0;
    for (uint32_t s = 0; s < n; ++s) {
      const double c = (s < confidence.size()) ? confidence[s] : 0.5;
      const double mv = c * std::pow(cfg_.k_decay, static_cast<double>(k[s])) / cost[s];
      if (mv > best_mv) {
        best_mv = mv;
        best = s;
      }
    }
    ++k[best];
    --remaining;
  }
  return k;
}

void SwarmBatchScheduler::SubmitPrefill(uint32_t session, uint64_t bytes,
                                        double now_ms) {
  pending_prefill_.push_back({session, bytes, now_ms});
}

uint32_t SwarmBatchScheduler::CoalescePrefills(uint64_t* out_total_bytes) {
  uint64_t total = 0;
  for (const auto& r : pending_prefill_) total += r.bytes;
  if (out_total_bytes) *out_total_bytes = total;
  if (pending_prefill_.empty()) return 0;
  std::sort(pending_prefill_.begin(), pending_prefill_.end(),
            [](const PrefillReq& a, const PrefillReq& b) {
              return a.ts_ms < b.ts_ms;
            });
  uint32_t batches = 0;
  double window_start = pending_prefill_.front().ts_ms;
  for (const auto& r : pending_prefill_) {
    if (r.ts_ms - window_start > cfg_.prefill_window_ms) {
      ++batches;
      window_start = r.ts_ms;
    }
  }
  ++batches;
  pending_prefill_.clear();
  return batches;
}

uint64_t SwarmBatchScheduler::AccountingBytes() const {
  const uint64_t n = resident_.size();
  // resident flag + owner + list iterator + list node overhead + stats
  return n * (1 + 4 + 2 * sizeof(void*)) +
         n * (sizeof(int32_t) + 2 * sizeof(void*)) +
         stats_.size() * sizeof(SwarmSessionStats) +
         floor_bytes_.size() * sizeof(uint64_t);
}

}  // namespace nc16
