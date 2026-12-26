// Copyright 2026 NemoChonk-16G Contributors
// Blueprint B1 (results/SPEC_2026_MOE_NVME_FRONTIER.md sec 6.2, H-OPT
// arXiv 2612.35846): finite-horizon next-use (Belady-class) eviction for the
// 28-layer MoE expert cache, with three forecast sources sharing one
// byte-aware eviction rule:
//
//   kOracleTruncated : true next-use distance truncated at horizon H
//                      (trace-replay-only upper bound of what horizon H
//                      can capture; H = UINT32_MAX reproduces exact Belady
//                      OPT vs results/DECODE_SSD_OVERLAP.md when
//                      lru_tie_break = false)
//   kRlsGeometric    : strictly causal; inverts the OnlineGeometricRls
//                      discounted future-hazard score p_e through a
//                      Bernoulli-geometric use model to recover a predicted
//                      per-token use probability q_e and next-use distance
//   kEmaBlend        : strictly causal; blends the RLS-geometric distance
//                      with an EMA recency distance proxy
//
// Eviction rule (byte-aware, mirrors the repo Belady OPT baseline):
//   key(i) = predicted_next_use_distance(i) * size_mib(i)
//   on admission overflow evict argmax key; optional 1-hit bypass when
//   key(incoming) >= max resident key (stream-through, no eviction).
//
// Distance units: internally all next-use distances are in REQUEST units
// (one request = one expert-slab access; reqs_per_token = 280 requests =
// 1 token at 28 layers x top-10). This makes kOracleTruncated with
// horizon == UINT32_MAX a line-by-line port of the repo Belady OPT baseline
// (strict-> argmax scan over clist, swap-remove, 1-hit bypass). Finite
// horizons cap the visible distance at H * reqs_per_token requests
// (sub-token distances stay exact). Forecast modes predict a token distance
// d_tok in [1, H+1] and convert to request units as d_tok * reqs_per_token,
// so oracle-truncated and forecast keys share one key space.

#ifndef NC16_RUNTIME_HOPT_CACHE_H_
#define NC16_RUNTIME_HOPT_CACHE_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace nc16 {

enum class HoptKeyMode : uint8_t {
  kDistanceSize = 0,  // key = distance * size_mib (repo Belady OPT rule;
                      // exact 91.59% parity at horizon = inf)
  kDistanceOnly = 1,  // key = distance only; ties broken by LRU recency,
                      // then larger size (fair finite-horizon variant: with
                      // horizon-capped distances most items tie at the cap
                      // and size-weighted keys evict by slab size)
};

enum class HoptForecastMode : uint8_t {
  kOracleTruncated = 0,  // replay-only: true next-use truncated at horizon
  kRlsGeometric = 1,     // causal: RLS hazard -> Bernoulli-geometric invert
  kEmaBlend = 2,         // causal: blend of RLS-geometric + EMA recency
};

struct HoptConfig {
  uint32_t horizon = 4;  // H tokens of lookahead (1..8; UINT32_MAX = inf)
  HoptForecastMode forecast = HoptForecastMode::kRlsGeometric;
  double gamma = 0.60;        // must match the RLS predictor gamma
  uint32_t rls_horizon = 16;  // must match the RLS predictor horizon
  double ema_blend = 0.5;     // weight of RLS distance in kEmaBlend
  bool allow_bypass = true;   // 1-hit bypass on admission (Belady baseline)
  bool lru_tie_break = false; // false = exact repo-Belady scan order parity
  HoptKeyMode key_mode = HoptKeyMode::kDistanceSize;
  uint32_t reqs_per_token = 280;  // 28 layers x top-10
  uint64_t capacity_bytes = 0;
  uint32_t n_layers = 28;
  uint32_t n_experts = 512;
};

struct HoptAccessResult {
  bool hit = false;
  uint32_t evicted_count = 0;
  uint64_t evicted_bytes = 0;
};

struct HoptStats {
  uint64_t total_requests = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t miss_bytes = 0;
  uint64_t evictions = 0;
  uint64_t bypasses = 0;
  uint64_t resident_bytes = 0;
  uint32_t resident_items = 0;
  uint64_t peak_resident_bytes = 0;
};

// Lookup table inverting the RLS discounted future-hazard score
//   p(q) = sum_{k=1..H_rls} gamma^k * q * (1-q)^(k-1)
// (expected discounted uses within the RLS horizon under an i.i.d.
// Bernoulli(q) per-token use model) back to a predicted next-use token
// distance d = min(H+1, ceil(1/q)). Monotone in p, so a fixed bucket table
// gives O(1) inversion per resident item per token.
class HoptDistanceLut {
 public:
  HoptDistanceLut() = default;
  HoptDistanceLut(double gamma, uint32_t rls_horizon, uint32_t horizon);

  // Predicted next-use distance in tokens for hazard score p (clamped to
  // [1, horizon+1]; horizon == UINT32_MAX means uncapped).
  inline uint32_t DistanceForHazard(float p) const {
    if (p <= 0.0f) return cap_dist_;
    int32_t b = static_cast<int32_t>(p * kInvBucket);
    if (b >= kBuckets) b = kBuckets - 1;
    if (b < 0) b = 0;
    return dist_lut_[b];
  }

  uint32_t CapDistance() const { return cap_dist_; }
  double MaxHazard() const { return max_hazard_; }

 private:
  static constexpr int32_t kBuckets = 4096;
  static constexpr double kInvBucket = kBuckets / 2.0;  // p in [0, 2]
  uint32_t cap_dist_ = 5;  // horizon + 1
  double max_hazard_ = 0.0;
  uint16_t dist_lut_[kBuckets] = {};
};

// Standalone byte-budgeted expert cache with finite-horizon next-use
// eviction. Used by the trace-replay bench (all forecast modes) and by unit
// tests; the production wiring lives in UnifiedExpertCache
// (EvictionPolicy::kHoptNextUse) and shares HoptDistanceLut.
class HoptCache {
 public:
  HoptCache(const HoptConfig& cfg, const std::vector<double>& item_sizes,
            const std::vector<int32_t>& item_exp,
            const std::vector<int32_t>& item_layer);

  // Oracle mode only: per-request-position absolute next-use request
  // indices (replay computes next_use[i] over the flat request stream,
  // exactly like the repo Belady baseline; use a large sentinel for
  // never-again). The cache truncates distances at the configured horizon.
  void SetOracleStream(const int64_t* next_use_by_req_pos,
                       int64_t n_positions);

  // Forecast modes: attach this token's causal RLS hazard scores
  // ([n_layers * n_experts] floats, same layout as UnifiedExpertCache
  // cur_pred_) and advance the token counter. Refreshes predicted distances
  // for all resident items (O(residents) O(1) table lookups).
  void BeginToken(int32_t tok, const float* pred_scores);

  HoptAccessResult Access(int32_t item_id);

  bool IsResident(int32_t item_id) const;
  uint64_t ResidentBytes() const { return static_cast<uint64_t>(used_bytes_); }
  const HoptStats& Stats() const { return stats_; }
  const HoptConfig& Config() const { return cfg_; }
  int64_t ReqSeq() const { return req_seq_; }

 private:
  uint32_t PredictDistanceTok(int32_t item, int64_t cur_req) const;
  double KeyFor(int32_t item, int64_t cur_req) const;

  HoptConfig cfg_;
  HoptDistanceLut lut_;
  int64_t cap_req_ = 0;  // horizon * reqs_per_token (INT64_MAX/4 = uncapped)
  std::vector<double> item_size_;
  std::vector<double> item_size_mib_;
  std::vector<int32_t> item_exp_;
  std::vector<int32_t> item_layer_;

  std::vector<uint8_t> in_c_;
  std::vector<int32_t> clist_;        // resident items (swap-remove order)
  std::vector<int64_t> cur_next_;      // absolute next-use request index
  std::vector<int64_t> last_req_;     // last access request index per item
  const int64_t* oracle_stream_ = nullptr;
  int64_t oracle_stream_n_ = 0;
  const float* cur_pred_ = nullptr;
  int64_t cur_tok_ = -1;
  int64_t req_seq_ = 0;
  double used_bytes_ = 0.0;
  HoptStats stats_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_HOPT_CACHE_H_
