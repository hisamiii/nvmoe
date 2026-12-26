// Copyright 2026 NemoChonk-16G Contributors
// Blueprint B1 (H-OPT arXiv 2612.35846 / spec e10d16e sec 6.2): finite-horizon
// next-use eviction. See hopt_cache.h for the model documentation.

#include "hopt_cache.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nc16 {

namespace {
constexpr int64_t kNeverSentinel = std::numeric_limits<int64_t>::max() / 4;
constexpr int64_t kUncappedReq = std::numeric_limits<int64_t>::max() / 4;
}  // namespace

HoptDistanceLut::HoptDistanceLut(double gamma, uint32_t rls_horizon,
                                 uint32_t horizon) {
  cap_dist_ = (horizon == std::numeric_limits<uint32_t>::max())
                  ? 65535u
                  : std::min<uint32_t>(horizon + 1u, 65535u);
  // max hazard p(1) = sum_{k=1..H_rls} gamma^k
  double maxh = 0.0;
  double gk = gamma;
  for (uint32_t k = 0; k < rls_horizon; ++k) {
    maxh += gk;
    gk *= gamma;
  }
  max_hazard_ = maxh;
  // f(q) = sum_{k=1..H_rls} gamma^k q (1-q)^(k-1), monotone increasing in q.
  auto f_of_q = [&](double q) {
    double s = 0.0;
    double gk2 = gamma;
    double qpow = 1.0;  // (1-q)^(k-1)
    for (uint32_t k = 0; k < rls_horizon; ++k) {
      s += gk2 * q * qpow;
      gk2 *= gamma;
      qpow *= (1.0 - q);
    }
    return s;
  };
  for (int32_t b = 0; b < kBuckets; ++b) {
    const double p = static_cast<double>(b) / kInvBucket;
    uint32_t d = cap_dist_;
    if (p >= maxh) {
      d = 1;  // hazard at max -> used every token
    } else if (p > 0.0) {
      double lo = 1e-9, hi = 1.0;
      for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (f_of_q(mid) < p) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      const double q = 0.5 * (lo + hi);
      if (q > 0.0) {
        double dd = std::ceil(1.0 / q);
        if (dd < 1.0) dd = 1.0;
        if (dd > static_cast<double>(cap_dist_)) dd = cap_dist_;
        d = static_cast<uint32_t>(dd);
      }
    }
    dist_lut_[b] = static_cast<uint16_t>(std::min<uint32_t>(d, 65535u));
  }
}

HoptCache::HoptCache(const HoptConfig& cfg,
                     const std::vector<double>& item_sizes,
                     const std::vector<int32_t>& item_exp,
                     const std::vector<int32_t>& item_layer)
    : cfg_(cfg),
      item_size_(item_sizes),
      item_exp_(item_exp),
      item_layer_(item_layer) {
  const size_t n = item_sizes.size();
  item_size_mib_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    item_size_mib_[i] = item_sizes[i] / 1048576.0;
  }
  in_c_.assign(n, 0);
  cur_next_.assign(n, kNeverSentinel);
  last_req_.assign(n, std::numeric_limits<int64_t>::min() / 4);
  clist_.reserve(4096);
  if (cfg_.horizon == std::numeric_limits<uint32_t>::max()) {
    cap_req_ = kUncappedReq;
  } else {
    cap_req_ = static_cast<int64_t>(cfg_.horizon) *
               static_cast<int64_t>(cfg_.reqs_per_token);
  }
  if (cfg_.forecast != HoptForecastMode::kOracleTruncated) {
    lut_ = HoptDistanceLut(cfg_.gamma, cfg_.rls_horizon, cfg_.horizon);
  }
}

void HoptCache::SetOracleStream(const int64_t* next_use_by_req_pos,
                                int64_t n_positions) {
  oracle_stream_ = next_use_by_req_pos;
  oracle_stream_n_ = n_positions;
}

void HoptCache::BeginToken(int32_t tok, const float* pred_scores) {
  cur_tok_ = tok;
  cur_pred_ = pred_scores;
  if (cfg_.forecast == HoptForecastMode::kOracleTruncated) return;
  // Refresh predicted next-use for all residents from this token's causal
  // hazard scores (O(residents) O(1) table lookups).
  const int64_t rpt = static_cast<int64_t>(cfg_.reqs_per_token);
  for (int32_t x : clist_) {
    cur_next_[x] = req_seq_ + static_cast<int64_t>(PredictDistanceTok(x, req_seq_)) * rpt;
  }
}

uint32_t HoptCache::PredictDistanceTok(int32_t item, int64_t cur_req) const {
  const uint32_t cap = lut_.CapDistance();
  uint32_t d_rls = cap;
  if (cur_pred_ != nullptr) {
    d_rls = lut_.DistanceForHazard(cur_pred_[item_exp_[item]]);
  }
  if (cfg_.forecast == HoptForecastMode::kRlsGeometric) return d_rls;
  // kEmaBlend: blend with an EMA recency distance proxy (tokens since last
  // access + 1, capped), weight cfg_.ema_blend on the RLS distance.
  const int64_t rpt = static_cast<int64_t>(cfg_.reqs_per_token);
  uint32_t d_rec = cap;
  const int64_t last = last_req_[item];
  if (last > std::numeric_limits<int64_t>::min() / 4 && cur_req > last) {
    const int64_t r = (cur_req - last) / rpt + 1;
    d_rec = static_cast<uint32_t>(
        std::min<int64_t>(r, static_cast<int64_t>(cap)));
  }
  const double w = cfg_.ema_blend;
  double d = w * static_cast<double>(d_rls) +
             (1.0 - w) * static_cast<double>(d_rec);
  if (d < 1.0) d = 1.0;
  if (d > static_cast<double>(cap)) d = static_cast<double>(cap);
  return static_cast<uint32_t>(d + 0.5);
}

double HoptCache::KeyFor(int32_t item, int64_t cur_req) const {
  int64_t d = cur_next_[item] - cur_req;
  if (d < 0) d = 0;
  // Finite-horizon truncation is applied at KEY time (relative to the
  // current request), not frozen at last-access time, so a beyond-horizon
  // item's visible distance stays pinned at the cap instead of decaying.
  if (cfg_.forecast == HoptForecastMode::kOracleTruncated && d > cap_req_) {
    d = cap_req_;
  }
  if (cfg_.key_mode == HoptKeyMode::kDistanceOnly) {
    return static_cast<double>(d);
  }
  return static_cast<double>(d) * item_size_mib_[item];
}

HoptAccessResult HoptCache::Access(int32_t item_id) {
  HoptAccessResult res{};
  const int32_t x = item_id;
  const double sz = item_size_[x];
  const double cap = static_cast<double>(cfg_.capacity_bytes);
  const int64_t cur_req = req_seq_++;
  const int64_t rpt = static_cast<int64_t>(cfg_.reqs_per_token);
  stats_.total_requests++;

  // Update next-use for x on every access (hit or miss), exactly like the
  // repo Belady baseline sets cur_next[x] = next_use[i] before the
  // residency check.
  if (cfg_.forecast == HoptForecastMode::kOracleTruncated) {
    int64_t nx = kNeverSentinel;
    if (oracle_stream_ != nullptr && cur_req < oracle_stream_n_) {
      nx = oracle_stream_[cur_req];
    }
    // Store the TRUE next use; the horizon cap is applied in KeyFor
    // relative to the current request.
    cur_next_[x] = nx;
  } else {
    cur_next_[x] = cur_req +
                   static_cast<int64_t>(PredictDistanceTok(x, cur_req)) * rpt;
  }
  last_req_[x] = cur_req;

  if (in_c_[x]) {
    res.hit = true;
    stats_.hits++;
    return res;
  }

  res.hit = false;
  stats_.misses++;
  stats_.miss_bytes += static_cast<uint64_t>(sz);
  if (sz > cap) return res;

  bool skip = false;
  while (used_bytes_ + sz > cap && !clist_.empty()) {
    size_t best_j = 0;
    double best_k = KeyFor(clist_[0], cur_req);
    for (size_t j = 1; j < clist_.size(); ++j) {
      const double ky = KeyFor(clist_[j], cur_req);
      bool take = ky > best_k;
      if (!take && ky == best_k) {
        if (cfg_.key_mode == HoptKeyMode::kDistanceOnly) {
          // LRU recency first, then larger slab (frees more bytes).
          take = last_req_[clist_[j]] < last_req_[clist_[best_j]] ||
                 (last_req_[clist_[j]] == last_req_[clist_[best_j]] &&
                  item_size_[clist_[j]] > item_size_[clist_[best_j]]);
        } else if (cfg_.lru_tie_break) {
          take = last_req_[clist_[j]] < last_req_[clist_[best_j]];
        }
      }
      if (take) {
        best_k = ky;
        best_j = j;
      }
    }
    const double kx = KeyFor(x, cur_req);
    // 1-hit bypass. Oracle mode keeps the repo Belady baseline's >= rule
    // (exact 91.59% parity verified). Forecast modes use strict >: with
    // horizon-capped distances most items tie at the cap, and >= would
    // bypass almost every admission (measured: hit rate collapse to 31-51%).
    const bool bypass_hit = (cfg_.forecast == HoptForecastMode::kOracleTruncated)
                                ? (kx >= best_k)
                                : (kx > best_k);
    if (cfg_.allow_bypass && bypass_hit) {
      skip = true;
      break;
    }
    const int32_t v = clist_[best_j];
    in_c_[v] = 0;
    used_bytes_ -= item_size_[v];
    clist_[best_j] = clist_.back();
    clist_.pop_back();
    res.evicted_count++;
    res.evicted_bytes += static_cast<uint64_t>(item_size_[v]);
    stats_.evictions++;
  }
  if (!skip && used_bytes_ + sz <= cap) {
    in_c_[x] = 1;
    used_bytes_ += sz;
    clist_.push_back(x);
  } else if (skip) {
    stats_.bypasses++;
  }

  stats_.resident_bytes = static_cast<uint64_t>(used_bytes_);
  stats_.resident_items = static_cast<uint32_t>(clist_.size());
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  return res;
}

bool HoptCache::IsResident(int32_t item_id) const {
  if (item_id < 0 || static_cast<size_t>(item_id) >= in_c_.size()) return false;
  return in_c_[item_id] != 0;
}

}  // namespace nc16
