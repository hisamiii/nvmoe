// Copyright 2026 NemoChonk-16G Contributors
// C++20 OmniSuffix-2026 implementation.

#include "omni_suffix.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nc16 {

namespace {

inline uint64_t Mix64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xFF51AFD7ED558CCDULL;
  k ^= k >> 33;
  k *= 0xC4CEB9FE1A85EC53ULL;
  k ^= k >> 33;
  return k ? k : 0x9E3779B97F4A7C15ULL;
}

inline uint64_t HashCtx1(uint32_t tag, int32_t a) {
  return Mix64((static_cast<uint64_t>(tag) << 32) ^ static_cast<uint32_t>(a));
}

inline uint64_t HashCtx2(uint32_t tag, int32_t a, int32_t b) {
  uint64_t h = Mix64((static_cast<uint64_t>(tag) << 32) ^ static_cast<uint32_t>(a));
  return Mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0x9E3779B97F4A7C15ULL));
}

inline uint64_t HashCtx3(uint32_t tag, int32_t a, int32_t b, int32_t c) {
  uint64_t h = HashCtx2(tag, a, b);
  return Mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0xBF58476D1CE4E5B9ULL));
}

inline uint64_t HashCtx4(uint32_t tag, int32_t a, int32_t b, int32_t c, int32_t d) {
  uint64_t h = HashCtx3(tag, a, b, c);
  return Mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x94D049BB133111EBULL));
}

inline uint32_t FloorPow2U32(uint64_t v) {
  if (v < 16) return 16;
  uint64_t p = 1;
  while ((p << 1) <= v && (p << 1) <= (1ULL << 28)) {
    p <<= 1;
  }
  return static_cast<uint32_t>(p);
}

}  // namespace

// ---------------------------------------------------------------------------
// Calibrated NC16-v5 (3,403 / 3,650 slots) + #884 Verify-K GPU Curves
// Measured directly on nemochonk-nano-95b-mxfp4-v5.nc16 + hotcold_28L_*.npz.
// ---------------------------------------------------------------------------
std::vector<BreakEvenPoint> DefaultNc16V5Decode3403Curve() {
  return {
      {1, 137.12, 1.000, 1.000, 1.000, 42.46},
      {2, 273.00, 1.991, 1.880, 1.547, 65.69},
      {3, 407.19, 2.970, 2.710, 2.104, 89.34},
      {4, 539.71, 3.936, 3.510, 2.651, 112.57},
      {5, 670.72, 4.891, 4.290, 3.164, 134.34},
      {6, 799.86, 5.833, 5.050, 3.658, 155.31},
      {8, 1053.13, 7.680, 6.540, 4.622, 196.26},
      {10, 1300.67, 9.486, 8.010, 5.573, 236.64},
      {12, 1541.06, 11.239, 9.440, 6.519, 276.78},
      {16, 1998.41, 14.574, 12.190, 8.430, 357.93},
      {32, 3619.30, 26.395, 22.010, 15.220, 646.23},
      {33, 3715.00, 27.093, 22.590, 15.630, 663.65},
  };
}

std::vector<BreakEvenPoint> DefaultNc16V5Decode3650Curve() {
  return {
      {1, 125.46, 1.000, 1.000, 1.000, 40.55},
      {2, 249.85, 1.991, 1.882, 1.522, 61.71},
      {3, 372.94, 2.973, 2.714, 2.067, 83.82},
      {4, 494.39, 3.941, 3.518, 2.601, 105.47},
      {5, 614.72, 4.900, 4.302, 3.092, 125.38},
      {6, 733.67, 5.848, 5.068, 3.568, 144.68},
      {8, 966.88, 7.707, 6.565, 4.499, 182.43},
      {10, 1194.85, 9.524, 8.044, 5.417, 219.66},
      {12, 1417.64, 11.299, 9.490, 6.329, 256.64},
      {16, 1841.12, 14.675, 12.280, 8.170, 331.29},
      {32, 3359.56, 26.777, 22.330, 14.840, 601.76},
      {33, 3450.00, 27.499, 22.930, 15.250, 618.39},
  };
}

std::vector<BreakEvenPoint> DefaultNc16V5WarmRepo3403Curve() {
  return {
      {1, 103.51, 1.000, 1.000, 1.000, 36.88},
      {2, 206.34, 1.993, 1.886, 1.462, 53.91},
      {3, 308.54, 2.981, 2.725, 1.964, 72.44},
      {4, 409.64, 3.957, 3.536, 2.460, 90.73},
      {5, 510.25, 4.929, 4.331, 2.918, 107.61},
      {6, 609.27, 5.886, 5.106, 3.368, 124.21},
      {8, 804.89, 7.776, 6.628, 4.260, 157.11},
      {10, 998.50, 9.646, 8.151, 5.125, 189.01},
      {12, 1184.94, 11.447, 9.620, 5.966, 220.03},
      {16, 1548.95, 14.964, 12.520, 7.650, 282.13},
      {32, 2863.33, 27.662, 23.060, 14.080, 519.27},
      {33, 2945.00, 28.451, 23.720, 14.480, 534.02},
  };
}

std::vector<BreakEvenPoint> DefaultNc16V5WarmRepo3650Curve() {
  return {
      {1, 94.28, 1.000, 1.000, 1.000, 35.32},
      {2, 187.96, 1.994, 1.888, 1.428, 50.43},
      {3, 281.35, 2.984, 2.729, 1.908, 67.39},
      {4, 373.32, 3.960, 3.541, 2.382, 84.13},
      {5, 465.46, 4.937, 4.340, 2.825, 99.78},
      {6, 555.93, 5.897, 5.118, 3.261, 115.18},
      {8, 735.04, 7.797, 6.648, 4.130, 145.87},
      {10, 912.66, 9.680, 8.180, 4.957, 175.08},
      {12, 1083.83, 11.496, 9.660, 5.764, 203.58},
      {16, 1421.68, 15.080, 12.610, 7.370, 260.31},
      {32, 2642.47, 28.028, 23.370, 13.660, 482.47},
      {33, 2718.00, 28.829, 24.040, 14.050, 496.25},
  };
}

// ---------------------------------------------------------------------------
// CompactSAM (O(1) Amortized Bounded Blumer Suffix Automaton w/ Recency)
// ---------------------------------------------------------------------------
void CompactSAM::Configure(uint64_t max_bytes) {
  if (max_bytes < 128ULL * 1024) max_bytes = 128ULL * 1024;
  // Budget split:
  //   10% tokens_ (4 B/tok)
  //   25% states_ + out_heads_ (28 B/state)
  //   40% edges_ open-addressed hash table (16 B/slot)
  //   25% out_nodes_ linked adjacency list (12 B/edge)
  const uint64_t tok_b = (max_bytes * 10) / 100;
  const uint64_t st_b = (max_bytes * 25) / 100;
  const uint64_t edge_b = (max_bytes * 40) / 100;
  const uint64_t out_b = max_bytes - tok_b - st_b - edge_b;

  max_tokens_ = static_cast<uint32_t>(std::max<uint64_t>(256, tok_b / sizeof(int32_t)));
  max_states_ = static_cast<uint32_t>(
      std::max<uint64_t>(256, st_b / (sizeof(SamState) + sizeof(OutListHead))));
  max_edge_slots_ = FloorPow2U32(edge_b / sizeof(EdgeSlot));
  max_out_nodes_ = static_cast<uint32_t>(std::max<uint64_t>(256, out_b / sizeof(OutNode)));
  Reset();
}

void CompactSAM::Reset() {
  tokens_.clear();
  tokens_.shrink_to_fit();
  states_.clear();
  states_.shrink_to_fit();
  out_heads_.clear();
  out_heads_.shrink_to_fit();
  out_nodes_.clear();
  out_nodes_.shrink_to_fit();

  states_.reserve(std::min<uint32_t>(4096, max_states_));
  out_heads_.reserve(std::min<uint32_t>(4096, max_states_));
  states_.push_back(SamState{});  // state 0 = root
  out_heads_.push_back(OutListHead{});

  const uint32_t init_edges = std::min<uint32_t>(8192, max_edge_slots_);
  edges_.assign(init_edges, EdgeSlot{});
  edge_count_ = 0;
  edge_mask_ = init_edges - 1;
  last_state_ = 0;
}

bool CompactSAM::NearCapacity(uint32_t incoming) const {
  if (tokens_.size() + incoming >= max_tokens_) return true;
  if (states_.size() + 2ULL * incoming + 4 >= max_states_) return true;
  if (out_nodes_.size() + 4ULL * incoming + 16 >= max_out_nodes_) return true;
  if ((edge_count_ + 4ULL * incoming + 16) * 10 >=
      static_cast<uint64_t>(max_edge_slots_) * 7) {
    return true;
  }
  return false;
}

uint64_t CompactSAM::MemoryBytes() const {
  return tokens_.capacity() * sizeof(int32_t) +
         states_.capacity() * sizeof(SamState) +
         out_heads_.capacity() * sizeof(OutListHead) +
         out_nodes_.capacity() * sizeof(OutNode) +
         edges_.capacity() * sizeof(EdgeSlot);
}

uint32_t CompactSAM::FindEdge(uint32_t st, int32_t tok) const {
  const uint64_t key = MakeKey(st, tok);
  uint32_t idx = static_cast<uint32_t>(Mix64(key)) & edge_mask_;
  while (true) {
    const EdgeSlot& s = edges_[idx];
    if (s.next == 0) return 0;
    if (s.key == key) return s.next;
    idx = (idx + 1) & edge_mask_;
  }
}

bool CompactSAM::GrowEdges() {
  const uint64_t next_sz = static_cast<uint64_t>(edges_.size()) * 2;
  if (next_sz > max_edge_slots_) return false;
  std::vector<EdgeSlot> ne(static_cast<size_t>(next_sz), EdgeSlot{});
  const uint32_t nmask = static_cast<uint32_t>(next_sz - 1);
  for (const EdgeSlot& s : edges_) {
    if (s.next == 0) continue;
    uint32_t idx = static_cast<uint32_t>(Mix64(s.key)) & nmask;
    while (ne[idx].next != 0) idx = (idx + 1) & nmask;
    ne[idx] = s;
  }
  edges_.swap(ne);
  edge_mask_ = nmask;
  return true;
}

bool CompactSAM::PutEdge(uint32_t st, int32_t tok, uint32_t next_st) {
  if ((edge_count_ + 1) * 10 >= edges_.size() * 7) {
    if (!GrowEdges()) return false;
  }
  const uint64_t key = MakeKey(st, tok);
  uint32_t idx = static_cast<uint32_t>(Mix64(key)) & edge_mask_;
  while (true) {
    EdgeSlot& s = edges_[idx];
    if (s.next == 0) {
      if (out_nodes_.size() >= max_out_nodes_) return false;
      s.key = key;
      s.next = next_st;
      edge_count_++;
      states_[st].n_out++;
      const uint32_t nid = static_cast<uint32_t>(out_nodes_.size());
      out_nodes_.push_back(OutNode{tok, next_st, out_heads_[st].head});
      out_heads_[st].head = nid;
      return true;
    }
    if (s.key == key) {
      s.next = next_st;
      // Also update linked out_node target for O(deg) cloning
      uint32_t nid = out_heads_[st].head;
      while (nid != 0xFFFFFFFFU) {
        if (out_nodes_[nid].tok == tok) {
          out_nodes_[nid].next_st = next_st;
          break;
        }
        nid = out_nodes_[nid].next_node;
      }
      return true;
    }
    idx = (idx + 1) & edge_mask_;
  }
}

bool CompactSAM::CloneEdges(uint32_t src_st, uint32_t dst_st) {
  uint32_t nid = out_heads_[src_st].head;
  while (nid != 0xFFFFFFFFU) {
    const int32_t tok = out_nodes_[nid].tok;
    const uint32_t nxt = out_nodes_[nid].next_st;
    const uint32_t next_nid = out_nodes_[nid].next_node;
    if (!PutEdge(dst_st, tok, nxt)) return false;
    nid = next_nid;
  }
  return true;
}

bool CompactSAM::ExtendToken(int32_t tok) {
  if (tokens_.size() >= max_tokens_ || states_.size() + 2 >= max_states_) {
    return false;
  }
  const int32_t pos = static_cast<int32_t>(tokens_.size());
  tokens_.push_back(tok);

  const uint32_t cur = static_cast<uint32_t>(states_.size());
  SamState cs;
  cs.link = 0;
  cs.len = states_[last_state_].len + 1;
  cs.last_pos = pos;
  cs.prev_pos = -1;
  cs.count = 1;
  states_.push_back(cs);
  out_heads_.push_back(OutListHead{});

  int32_t p = static_cast<int32_t>(last_state_);
  while (p != -1 && FindEdge(static_cast<uint32_t>(p), tok) == 0) {
    if (!PutEdge(static_cast<uint32_t>(p), tok, cur)) {
      last_state_ = cur;
      return false;
    }
    p = states_[static_cast<uint32_t>(p)].link;
  }

  if (p == -1) {
    states_[cur].link = 0;
  } else {
    const uint32_t q = FindEdge(static_cast<uint32_t>(p), tok);
    if (states_[static_cast<uint32_t>(p)].len + 1 == states_[q].len) {
      states_[cur].link = static_cast<int32_t>(q);
    } else {
      if (states_.size() >= max_states_) {
        states_[cur].link = static_cast<int32_t>(q);
        last_state_ = cur;
        return false;
      }
      const uint32_t clone = static_cast<uint32_t>(states_.size());
      SamState cl = states_[q];
      cl.len = states_[static_cast<uint32_t>(p)].len + 1;
      cl.n_out = 0;
      states_.push_back(cl);
      out_heads_.push_back(OutListHead{});

      if (!CloneEdges(q, clone)) {
        states_[cur].link = static_cast<int32_t>(q);
        last_state_ = cur;
        return false;
      }
      while (p != -1 && FindEdge(static_cast<uint32_t>(p), tok) == q) {
        if (!PutEdge(static_cast<uint32_t>(p), tok, clone)) break;
        p = states_[static_cast<uint32_t>(p)].link;
      }
      states_[q].link = static_cast<int32_t>(clone);
      states_[cur].link = static_cast<int32_t>(clone);
    }
  }
  last_state_ = cur;

  // Propagate recency & prior-occurrence up to 16 suffix links (O(1) bounded!)
  int32_t u = states_[cur].link;
  uint32_t hops = 0;
  while (u > 0 && hops < 16) {
    SamState& us = states_[static_cast<uint32_t>(u)];
    if (us.last_pos != pos) {
      us.prev_pos = us.last_pos;
      us.last_pos = pos;
    }
    us.count++;
    u = us.link;
    hops++;
  }
  return true;
}

uint32_t CompactSAM::ExtendMany(const int32_t* tokens, uint32_t count) {
  if (!tokens || count == 0) return 0;
  uint32_t added = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (!ExtendToken(tokens[i])) break;
    added++;
  }
  return added;
}

CompactSAM::MatchResult CompactSAM::MatchTail(const int32_t* query,
                                              uint32_t query_len,
                                              bool exclude_self) const {
  MatchResult res;
  if (!query || query_len == 0 || states_.size() <= 1) return res;

  const uint32_t start = (query_len > 32) ? (query_len - 32) : 0;
  int32_t st = 0;
  uint32_t ln = 0;
  for (uint32_t i = start; i < query_len; ++i) {
    const int32_t tok = query[i];
    while (st != -1 && FindEdge(static_cast<uint32_t>(st), tok) == 0) {
      st = states_[static_cast<uint32_t>(st)].link;
      ln = (st != -1) ? states_[static_cast<uint32_t>(st)].len : 0;
    }
    if (st == -1) {
      st = 0;
      ln = 0;
    } else {
      st = static_cast<int32_t>(FindEdge(static_cast<uint32_t>(st), tok));
      ln++;
    }
  }

  const int32_t n_toks = static_cast<int32_t>(tokens_.size());
  if (exclude_self) {
    while (st > 0) {
      const SamState& s = states_[static_cast<uint32_t>(st)];
      const int32_t pos = (s.last_pos < n_toks - 1) ? s.last_pos : s.prev_pos;
      if (pos >= 0 && pos < n_toks - 1) {
        res.match_len = std::min(ln, s.len);
        res.end_pos = pos;
        res.count = s.count;
        res.distinct_next = s.n_out;
        return res;
      }
      st = s.link;
      ln = (st > 0) ? states_[static_cast<uint32_t>(st)].len : 0;
    }
    return res;
  }

  if (st > 0 && ln > 0) {
    const SamState& s = states_[static_cast<uint32_t>(st)];
    if (s.last_pos >= 0 && s.last_pos < n_toks - 1) {
      res.match_len = std::min(ln, s.len);
      res.end_pos = s.last_pos;
      res.count = s.count;
      res.distinct_next = s.n_out;
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// CompactPpmRecap (Multi-Order Escape-Calibrated PPM-C + RECAP Top-K Memory)
// ---------------------------------------------------------------------------
void CompactPpmRecap::Configure(uint64_t max_bytes) {
  if (max_bytes < 64ULL * 1024) max_bytes = 64ULL * 1024;
  const uint32_t slots = FloorPow2U32(max_bytes / sizeof(Bucket));
  table_.assign(slots, Bucket{});
  mask_ = slots - 1;
  used_ = 0;
}

void CompactPpmRecap::Reset(bool clear_persistent) {
  if (clear_persistent) {
    std::fill(table_.begin(), table_.end(), Bucket{});
    used_ = 0;
    return;
  }
  // Retain persistent M1 entries (RECAP arXiv:2611.05894), clear request-local M2..M4.
  used_ = 0;
  for (Bucket& b : table_) {
    if (b.key != 0 && (b.flags & 1U) == 0) {
      b = Bucket{};
    } else if (b.key != 0) {
      used_++;
    }
  }
}

uint64_t CompactPpmRecap::MemoryBytes() const {
  return table_.capacity() * sizeof(Bucket);
}

CompactPpmRecap::Bucket* CompactPpmRecap::FindOrInsert(uint64_t key,
                                                       bool persistent) {
  if (table_.empty() || key == 0) return nullptr;
  uint32_t idx = static_cast<uint32_t>(key) & mask_;
  uint32_t worst_idx = idx;
  float worst_w = 1e30f;

  // Bounded 8-probe linear open addressing with low-weight replacement if full
  // (guarantees strict O(1) latency and strict constant RAM cap!).
  for (uint32_t p = 0; p < 8; ++p) {
    Bucket& b = table_[idx];
    if (b.key == key) return &b;
    if (b.key == 0) {
      b.key = key;
      b.flags = persistent ? 1U : 0U;
      used_++;
      return &b;
    }
    if (b.total_weight < worst_w && ((b.flags & 1U) == 0 || persistent)) {
      worst_w = b.total_weight;
      worst_idx = idx;
    }
    idx = (idx + 1) & mask_;
  }
  // Evict lowest-weight non-persistent bucket in probe neighborhood
  Bucket& ev = table_[worst_idx];
  ev = Bucket{};
  ev.key = key;
  ev.flags = persistent ? 1U : 0U;
  return &ev;
}

const CompactPpmRecap::Bucket* CompactPpmRecap::Find(uint64_t key) const {
  if (table_.empty() || key == 0) return nullptr;
  uint32_t idx = static_cast<uint32_t>(key) & mask_;
  for (uint32_t p = 0; p < 8; ++p) {
    const Bucket& b = table_[idx];
    if (b.key == key) return &b;
    if (b.key == 0) return nullptr;
    idx = (idx + 1) & mask_;
  }
  return nullptr;
}

void CompactPpmRecap::Update(uint64_t ctx_hash, int32_t next_tok, float weight,
                             float decay) {
  const bool persistent = (decay < 1.0f);
  Bucket* b = FindOrInsert(ctx_hash, persistent);
  if (!b) return;
  if (decay < 1.0f) {
    b->total_weight *= decay;
    for (uint32_t i = 0; i < kTopSlots; ++i) b->weights[i] *= decay;
  }
  b->total_weight += weight;
  int empty_slot = -1;
  uint32_t min_slot = 0;
  float min_w = b->weights[0];
  for (uint32_t i = 0; i < kTopSlots; ++i) {
    if (b->toks[i] == next_tok) {
      b->weights[i] += weight;
      return;
    }
    if (b->toks[i] < 0 && empty_slot < 0) empty_slot = static_cast<int>(i);
    if (b->weights[i] < min_w) {
      min_w = b->weights[i];
      min_slot = i;
    }
  }
  if (b->distinct < 65000) b->distinct++;
  if (empty_slot >= 0) {
    b->toks[empty_slot] = next_tok;
    b->weights[empty_slot] = weight;
  } else if (weight >= min_w) {
    b->toks[min_slot] = next_tok;
    b->weights[min_slot] = weight;
  }
}

void CompactPpmRecap::UpdateTopK(uint64_t ctx_hash, const int32_t* toks,
                                 const float* probs, uint32_t k,
                                 float scale_weight) {
  if (!toks || !probs || k == 0) return;
  // Entropy-confidence weighting: inv_eff_supp = exp(-H(p)) (RECAP Eq. 4-7)
  double sum_p = 0.0;
  for (uint32_t i = 0; i < k; ++i) sum_p += std::max(0.0f, probs[i]);
  if (sum_p <= 1e-9) return;
  double H = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    const double p = std::max(0.0, static_cast<double>(probs[i])) / sum_p;
    if (p > 1e-9) H -= p * std::log(p);
  }
  const float conf = static_cast<float>(std::exp(-H)) * scale_weight;
  const uint32_t use_k = std::min(k, kTopSlots);
  for (uint32_t i = 0; i < use_k; ++i) {
    const float w = static_cast<float>(probs[i] / sum_p) * conf;
    if (w > 0.02f) {
      Update(ctx_hash, toks[i], w, (i == 0) ? 0.90f : 1.0f);
    }
  }
}

CompactPpmRecap::PredResult CompactPpmRecap::QueryPpmC(
    uint64_t ctx_hash, double discount, double min_support) const {
  PredResult out;
  const Bucket* b = Find(ctx_hash);
  if (!b || b->total_weight < min_support || b->distinct == 0) return out;

  uint32_t best_i = 0;
  float best_w = b->weights[0];
  for (uint32_t i = 1; i < kTopSlots; ++i) {
    if (b->toks[i] >= 0 && b->weights[i] > best_w) {
      best_w = b->weights[i];
      best_i = i;
    }
  }
  if (b->toks[best_i] < 0 || best_w <= 0.0f) return out;

  // Exact PPM-C escape-penalized probability: p = top_w / (tot_w + distinct)
  const double p_ppmc =
      (static_cast<double>(best_w) /
       (static_cast<double>(b->total_weight) + static_cast<double>(b->distinct))) *
      discount;
  out.tok = b->toks[best_i];
  out.prob = p_ppmc;
  out.support = b->total_weight;
  out.distinct = b->distinct;
  return out;
}

// ---------------------------------------------------------------------------
// HoptRoutingPrior (< 4 MiB online tok_id -> M00..M05 routing prior)
// ---------------------------------------------------------------------------
void HoptRoutingPrior::Configure(uint64_t max_bytes) {
  if (max_bytes < 64ULL * 1024) max_bytes = 64ULL * 1024;
  const uint32_t slots = FloorPow2U32(max_bytes / sizeof(Entry));
  table_.assign(slots, Entry{});
  mask_ = slots - 1;
}

void HoptRoutingPrior::Reset() {
  std::fill(table_.begin(), table_.end(), Entry{});
}

uint64_t HoptRoutingPrior::MemoryBytes() const {
  return table_.capacity() * sizeof(Entry);
}

void HoptRoutingPrior::ObserveTokenRouting(int32_t tok_id, uint32_t layer_idx,
                                           const int32_t* active_experts,
                                           uint32_t topk) {
  if (table_.empty() || !active_experts || layer_idx >= kHoptPrefetchLayers ||
      topk == 0) {
    return;
  }
  const uint64_t key =
      (static_cast<uint64_t>(layer_idx + 1) << 32) | static_cast<uint32_t>(tok_id);
  uint32_t idx = static_cast<uint32_t>(Mix64(key)) & mask_;
  Entry* slot = nullptr;
  for (uint32_t p = 0; p < 4; ++p) {
    if (table_[idx].key == key || table_[idx].key == 0) {
      slot = &table_[idx];
      slot->key = key;
      break;
    }
    idx = (idx + 1) & mask_;
  }
  if (!slot) {
    slot = &table_[static_cast<uint32_t>(Mix64(key)) & mask_];
    *slot = Entry{};
    slot->key = key;
  }

  for (uint32_t j = 0; j < topk; ++j) {
    const int16_t exp = static_cast<int16_t>(active_experts[j]);
    int empty_i = -1;
    uint32_t min_i = 0;
    uint16_t min_c = slot->cnts[0];
    bool found = false;
    for (uint32_t i = 0; i < kTrackedExps; ++i) {
      if (slot->exps[i] == exp) {
        if (slot->cnts[i] < 65000) slot->cnts[i]++;
        found = true;
        break;
      }
      if (slot->exps[i] < 0 && empty_i < 0) empty_i = static_cast<int>(i);
      if (slot->cnts[i] < min_c) {
        min_c = slot->cnts[i];
        min_i = i;
      }
    }
    if (!found) {
      if (empty_i >= 0) {
        slot->exps[empty_i] = exp;
        slot->cnts[empty_i] = 1;
      } else if (min_c <= 1) {
        slot->exps[min_i] = exp;
        slot->cnts[min_i] = 1;
      }
    }
  }
}

uint32_t HoptRoutingPrior::PredictColdExperts(int32_t tok_id, uint32_t layer_idx,
                                              const uint8_t* resident_mask,
                                              int32_t* out_experts,
                                              uint32_t max_out) const {
  if (table_.empty() || !out_experts || max_out == 0 ||
      layer_idx >= kHoptPrefetchLayers) {
    return 0;
  }
  const uint64_t key =
      (static_cast<uint64_t>(layer_idx + 1) << 32) | static_cast<uint32_t>(tok_id);
  uint32_t idx = static_cast<uint32_t>(Mix64(key)) & mask_;
  const Entry* slot = nullptr;
  for (uint32_t p = 0; p < 4; ++p) {
    if (table_[idx].key == key) {
      slot = &table_[idx];
      break;
    }
    if (table_[idx].key == 0) return 0;
    idx = (idx + 1) & mask_;
  }
  if (!slot) return 0;

  // Sort tracked experts descending by count (tiny N=12 insertion sort)
  uint32_t order[kTrackedExps];
  for (uint32_t i = 0; i < kTrackedExps; ++i) order[i] = i;
  for (uint32_t i = 1; i < kTrackedExps; ++i) {
    uint32_t cur = order[i];
    uint32_t j = i;
    while (j > 0 && slot->cnts[order[j - 1]] < slot->cnts[cur]) {
      order[j] = order[j - 1];
      j--;
    }
    order[j] = cur;
  }

  uint32_t emitted = 0;
  for (uint32_t i = 0; i < kTrackedExps && emitted < max_out; ++i) {
    const int16_t exp = slot->exps[order[i]];
    // Require count >= 2 for sharp cold-expert precision (filters 1-hit tail noise!)
    if (exp < 0 || slot->cnts[order[i]] < 2) continue;
    if (resident_mask && resident_mask[exp] != 0) continue;
    out_experts[emitted++] = static_cast<int32_t>(exp);
  }
  return emitted;
}

// ---------------------------------------------------------------------------
// OmniSuffixEngine
// ---------------------------------------------------------------------------
OmniSuffixEngine::OmniSuffixEngine(const OmniConfig& cfg) : cfg_(cfg) {
  if (cfg_.max_draft_len > kMaxOmniDraftLen) {
    cfg_.max_draft_len = kMaxOmniDraftLen;
  }
  if (cfg_.max_memory_bytes < 1ULL * 1024 * 1024) {
    cfg_.max_memory_bytes = 1ULL * 1024 * 1024;
  }

  if (cfg_.use_repo_curve) {
    curve_ = (cfg_.cache_slots <= 3500) ? DefaultNc16V5WarmRepo3403Curve()
                                        : DefaultNc16V5WarmRepo3650Curve();
  } else {
    curve_ = (cfg_.cache_slots <= 3500) ? DefaultNc16V5Decode3403Curve()
                                        : DefaultNc16V5Decode3650Curve();
  }

  InitOnlinePriors();
  InitSubsystems();
}

void OmniSuffixEngine::InitOnlinePriors() {
  static constexpr double kP0Sess[10] = {
      0.15, 0.25, 0.40, 0.52, 0.65, 0.76, 0.85, 0.90, 0.92, 0.94};
  static constexpr double kP0Corp[8] = {
      0.10, 0.20, 0.35, 0.48, 0.58, 0.68, 0.75, 0.80};
  static constexpr double kP0Ren[8] = {
      0.15, 0.25, 0.40, 0.55, 0.74, 0.82, 0.88, 0.92};

  for (uint32_t b = 0; b < kMaxBuckets; ++b) {
    const double ps = kP0Sess[std::min<uint32_t>(b, 9)];
    ema_succ_[0][b] = ps * 4.0;
    ema_trials_[0][b] = 4.0;
    obs_cnt_[0][b] = 0;

    const double pc = kP0Corp[std::min<uint32_t>(b, 7)];
    ema_succ_[1][b] = pc * 4.0;
    ema_trials_[1][b] = 4.0;
    obs_cnt_[1][b] = 0;

    const double pr = kP0Ren[std::min<uint32_t>(b, 7)];
    ema_succ_[2][b] = pr * 3.0;
    ema_trials_[2][b] = 3.0;
    obs_cnt_[2][b] = 0;

    ema_succ_[3][b] = 0.80 * 4.0;
    ema_trials_[3][b] = 4.0;
    obs_cnt_[3][b] = 0;
  }
}

void OmniSuffixEngine::InitSubsystems() {
  // Strict memory partitioning guaranteeing MemoryBytes() <= cfg_.max_memory_bytes:
  //   32% Session CompactSAM
  //   24% Corpus CompactSAM
  //   18% Session PPM-C / RECAP table
  //   12% Corpus PPM-C table
  //   10% H-OPT routing prior (< 3.2 MiB at 32 MiB cap)
  //    4% Prompt-to-reply rename anchors & vote table (< 1.3 MiB)
  const uint64_t cap = cfg_.max_memory_bytes;
  const uint64_t sess_sam_b = (cap * 32) / 100;
  const uint64_t corp_sam_b = (cap * 24) / 100;
  const uint64_t sess_ppm_b = (cap * 18) / 100;
  const uint64_t corp_ppm_b = (cap * 12) / 100;
  const uint64_t hopt_b = cfg_.enable_hopt_prefetch ? ((cap * 10) / 100) : 0;
  const uint64_t ren_b = cap - sess_sam_b - corp_sam_b - sess_ppm_b - corp_ppm_b - hopt_b;

  sess_sam_.Configure(sess_sam_b);
  corp_sam_.Configure(corp_sam_b);
  sess_ppm_.Configure(sess_ppm_b);
  corp_ppm_.Configure(corp_ppm_b);
  if (hopt_b >= 64ULL * 1024) {
    hopt_prior_.Configure(hopt_b);
  }

  const uint32_t anchor_slots =
      FloorPow2U32(std::max<uint64_t>(256, (ren_b * 75 / 100) / sizeof(AnchorBucket)));
  left3_anchors_.assign(anchor_slots, AnchorBucket{});
  anchor_mask_ = anchor_slots - 1;

  const uint32_t vote_slots =
      FloorPow2U32(std::max<uint64_t>(128, (ren_b * 25 / 100) / sizeof(VoteSlot)));
  rename_votes_.assign(vote_slots, VoteSlot{});
  vote_mask_ = vote_slots - 1;

  confirmed_renames_.clear();
  confirmed_renames_.reserve(kMaxConfirmedRenames);
  prompt_len_ = 0;
  stats_.memory_bytes = MemoryBytes();
}

void OmniSuffixEngine::Reset(bool clear_corpus, bool clear_persistent_recap) {
  sess_sam_.Reset();
  sess_ppm_.Reset(clear_persistent_recap);
  if (clear_corpus) {
    corp_sam_.Reset();
    corp_ppm_.Reset(true);
    stats_.corpus_tokens = 0;
  }
  std::fill(left3_anchors_.begin(), left3_anchors_.end(), AnchorBucket{});
  std::fill(rename_votes_.begin(), rename_votes_.end(), VoteSlot{});
  confirmed_renames_.clear();
  prompt_len_ = 0;
  InitOnlinePriors();
  cascade_u_tok_ = 4.0;
  cascade_u_astar_ = 4.0;
  cascade_cooldown_ = 0;
  stats_.session_tokens = 0;
  stats_.confirmed_renames = 0;
  stats_.sam_states = sess_sam_.StateCount() + corp_sam_.StateCount();
  stats_.memory_bytes = MemoryBytes();
}

void OmniSuffixEngine::SetBreakEvenCurve(const std::vector<BreakEvenPoint>& curve) {
  if (!curve.empty()) {
    curve_ = curve;
    std::sort(curve_.begin(), curve_.end(),
              [](const BreakEvenPoint& a, const BreakEvenPoint& b) {
                return a.k < b.k;
              });
  }
}

double OmniSuffixEngine::AlphaStarE2E(uint32_t k_total) const {
  if (k_total <= 1 || curve_.empty()) return 1.0;
  if (k_total <= curve_.front().k) return curve_.front().alpha_star_e2e;
  if (k_total >= curve_.back().k) {
    if (curve_.size() >= 2) {
      const auto& p0 = curve_[curve_.size() - 2];
      const auto& p1 = curve_.back();
      const double slope = (p1.alpha_star_e2e - p0.alpha_star_e2e) /
                           static_cast<double>(std::max<uint32_t>(1, p1.k - p0.k));
      return p1.alpha_star_e2e + slope * static_cast<double>(k_total - p1.k);
    }
    return curve_.back().alpha_star_e2e;
  }
  for (size_t i = 1; i < curve_.size(); ++i) {
    if (k_total <= curve_[i].k) {
      const auto& p0 = curve_[i - 1];
      const auto& p1 = curve_[i];
      const double t = static_cast<double>(k_total - p0.k) /
                       static_cast<double>(std::max<uint32_t>(1, p1.k - p0.k));
      return p0.alpha_star_e2e + t * (p1.alpha_star_e2e - p0.alpha_star_e2e);
    }
  }
  return curve_.back().alpha_star_e2e;
}

double OmniSuffixEngine::MColdMiB(uint32_t k_total) const {
  if (curve_.empty()) return 125.46 * static_cast<double>(k_total);
  if (k_total <= curve_.front().k) return curve_.front().m_cold_mib;
  if (k_total >= curve_.back().k) return curve_.back().m_cold_mib;
  for (size_t i = 1; i < curve_.size(); ++i) {
    if (k_total <= curve_[i].k) {
      const auto& p0 = curve_[i - 1];
      const auto& p1 = curve_[i];
      const double t = static_cast<double>(k_total - p0.k) /
                       static_cast<double>(std::max<uint32_t>(1, p1.k - p0.k));
      return p0.m_cold_mib + t * (p1.m_cold_mib - p0.m_cold_mib);
    }
  }
  return curve_.back().m_cold_mib;
}

double OmniSuffixEngine::StepTimeMs(uint32_t k_total) const {
  if (curve_.empty()) return 40.55 * AlphaStarE2E(k_total);
  return curve_.front().t_step_ms * AlphaStarE2E(k_total);
}

uint64_t OmniSuffixEngine::MemoryBytes() const {
  return sess_sam_.MemoryBytes() + corp_sam_.MemoryBytes() +
         sess_ppm_.MemoryBytes() + corp_ppm_.MemoryBytes() +
         hopt_prior_.MemoryBytes() +
         left3_anchors_.capacity() * sizeof(AnchorBucket) +
         rename_votes_.capacity() * sizeof(VoteSlot) +
         confirmed_renames_.capacity() * sizeof(RenamePair);
}

uint64_t OmniSuffixEngine::AddCorpus(const int32_t* tokens, uint32_t count) {
  if (!tokens || count < 2) return 0;
  if (!corp_sam_.Tokens().empty()) {
    corp_sam_.ExtendToken(-1);  // File-boundary sentinel
  }
  const uint32_t added = corp_sam_.ExtendMany(tokens, count);
  for (uint32_t i = 0; i + 1 < added; ++i) {
    const int32_t t = tokens[i];
    const int32_t nxt = tokens[i + 1];
    if (i >= 1) {
      corp_ppm_.Update(HashCtx2(12, tokens[i - 1], t), nxt, 1.0f);
    }
    if (i >= 2) {
      corp_ppm_.Update(HashCtx3(13, tokens[i - 2], tokens[i - 1], t), nxt, 1.0f);
    }
  }
  stats_.corpus_tokens += added;
  stats_.sam_states = sess_sam_.StateCount() + corp_sam_.StateCount();
  stats_.memory_bytes = MemoryBytes();
  return added;
}

void OmniSuffixEngine::InsertLeft3Anchor(uint64_t l3_hash, int32_t pos) {
  if (left3_anchors_.empty() || l3_hash == 0) return;
  uint32_t idx = static_cast<uint32_t>(l3_hash) & anchor_mask_;
  for (uint32_t p = 0; p < 4; ++p) {
    AnchorBucket& b = left3_anchors_[idx];
    if (b.key == 0 || b.key == l3_hash) {
      b.key = l3_hash;
      if (b.count < 12) {
        b.pos[b.count++] = pos;
      }
      return;
    }
    idx = (idx + 1) & anchor_mask_;
  }
}

void OmniSuffixEngine::TryDiscoverRename() {
  const auto& toks = sess_sam_.Tokens();
  const int32_t n = static_cast<int32_t>(toks.size());
  if (prompt_len_ < 16 || n < static_cast<int32_t>(prompt_len_) + 8 ||
      confirmed_renames_.size() >= kMaxConfirmedRenames) {
    return;
  }

  const int32_t r0 = toks[static_cast<size_t>(n - 2)];
  const int32_t r1 = toks[static_cast<size_t>(n - 1)];

  for (int32_t l_new = 1; l_new <= static_cast<int32_t>(kMaxRenameSpanLen); ++l_new) {
    const int32_t l_start = n - 2 - l_new;
    if (l_start < static_cast<int32_t>(prompt_len_) + 2) continue;

    const uint64_t l3 = HashCtx3(
        77, toks[static_cast<size_t>(l_start - 3)],
        toks[static_cast<size_t>(l_start - 2)],
        toks[static_cast<size_t>(l_start - 1)]);

    // Find prompt anchor bucket
    uint32_t idx = static_cast<uint32_t>(l3) & anchor_mask_;
    const AnchorBucket* ab = nullptr;
    for (uint32_t p = 0; p < 4; ++p) {
      if (left3_anchors_[idx].key == l3) {
        ab = &left3_anchors_[idx];
        break;
      }
      if (left3_anchors_[idx].key == 0) break;
      idx = (idx + 1) & anchor_mask_;
    }
    if (!ab) continue;

    for (int i = static_cast<int>(ab->count) - 1; i >= 0; --i) {
      const int32_t p = ab->pos[i];
      if (p < 0 || p >= static_cast<int32_t>(prompt_len_) - 2) continue;
      for (int32_t l_old = 1; l_old <= static_cast<int32_t>(kMaxRenameSpanLen); ++l_old) {
        if (p + l_old + 1 < static_cast<int32_t>(prompt_len_) &&
            toks[static_cast<size_t>(p + l_old)] == r0 &&
            toks[static_cast<size_t>(p + l_old + 1)] == r1) {
          // Strip any shared prefix/suffix tokens to isolate minimal identifier rename!
          int32_t os0 = p, os1 = p + l_old;
          int32_t ns0 = l_start, ns1 = n - 2;
          while (os0 < os1 && ns0 < ns1 &&
                 toks[static_cast<size_t>(os0)] == toks[static_cast<size_t>(ns0)]) {
            os0++;
            ns0++;
          }
          while (os0 < os1 && ns0 < ns1 &&
                 toks[static_cast<size_t>(os1 - 1)] == toks[static_cast<size_t>(ns1 - 1)]) {
            os1--;
            ns1--;
          }
          const int32_t olen = os1 - os0;
          const int32_t nlen = ns1 - ns0;
          if (olen <= 0 || nlen <= 0 || olen > 5 || nlen > 5) {
            continue;
          }
          // Skip trivial single-byte/punctuation tokens (< 1050 in Tekken)
          if (olen == 1 && toks[static_cast<size_t>(os0)] < 1050) continue;
          // Ensure old_span and new_span are disjoint (filters comment/line insertions!)
          bool overlap_tok = false;
          for (int32_t a = 0; a < olen && !overlap_tok; ++a) {
            for (int32_t b = 0; b < nlen; ++b) {
              if (toks[static_cast<size_t>(os0 + a)] == toks[static_cast<size_t>(ns0 + b)]) {
                overlap_tok = true;
                break;
              }
            }
          }
          if (overlap_tok) continue;

          TokenSpan old_sp, new_sp;
          old_sp.len = static_cast<uint8_t>(olen);
          new_sp.len = static_cast<uint8_t>(nlen);
          uint64_t pair_h = 0x517CC1B727220A95ULL;
          for (int32_t k = 0; k < olen; ++k) {
            old_sp.toks[k] = toks[static_cast<size_t>(os0 + k)];
            pair_h = Mix64(pair_h ^ static_cast<uint32_t>(old_sp.toks[k]));
          }
          pair_h = Mix64(pair_h ^ 0xA5A5A5A5ULL);
          for (int32_t k = 0; k < nlen; ++k) {
            new_sp.toks[k] = toks[static_cast<size_t>(ns0 + k)];
            pair_h = Mix64(pair_h ^ static_cast<uint32_t>(new_sp.toks[k]));
          }
          if (old_sp == new_sp) continue;

          // Update vote table (confirm ONLY at >= 2 distinct reply occurrences!)
          uint32_t vidx = static_cast<uint32_t>(pair_h) & vote_mask_;
          for (uint32_t vp = 0; vp < 4; ++vp) {
            VoteSlot& vs = rename_votes_[vidx];
            if (vs.key == 0 || vs.key == pair_h) {
              vs.key = pair_h;
              if (vs.last_pos < l_start - 4) {
                vs.votes++;
                vs.last_pos = l_start;
                if (vs.votes == 2 && confirmed_renames_.size() < kMaxConfirmedRenames) {
                  bool conflict = false;
                  for (const auto& cr : confirmed_renames_) {
                    if (cr.old_span == old_sp || cr.new_span == new_sp) {
                      conflict = true;
                      break;
                    }
                  }
                  if (!conflict) {
                    confirmed_renames_.push_back(RenamePair{old_sp, new_sp});
                    stats_.confirmed_renames = confirmed_renames_.size();
                  }
                }
              }
              return;
            }
            vidx = (vidx + 1) & vote_mask_;
          }
          return;
        }
      }
    }
  }
}

void OmniSuffixEngine::CompactSessionIfNeeded(uint32_t incoming) {
  if (!sess_sam_.NearCapacity(incoming)) return;
  stats_.compactions++;
  const auto& old_toks = sess_sam_.Tokens();
  const size_t keep = std::min<size_t>(old_toks.size() / 2, 16384);
  std::vector<int32_t> tail(old_toks.end() - static_cast<ptrdiff_t>(keep),
                            old_toks.end());
  sess_sam_.Reset();
  sess_ppm_.Reset(false);  // Retain persistent M1!
  std::fill(left3_anchors_.begin(), left3_anchors_.end(), AnchorBucket{});
  std::fill(rename_votes_.begin(), rename_votes_.end(), VoteSlot{});
  confirmed_renames_.clear();
  prompt_len_ = 0;
  AppendSessionTokens(tail.data(), static_cast<uint32_t>(tail.size()), true);
}

void OmniSuffixEngine::AppendSessionTokens(const int32_t* tokens,
                                           uint32_t count, bool is_prompt) {
  if (!tokens || count == 0) return;
  CompactSessionIfNeeded(count);

  for (uint32_t i = 0; i < count; ++i) {
    const int32_t t = tokens[i];
    const uint32_t pos = static_cast<uint32_t>(sess_sam_.Tokens().size());
    if (!sess_sam_.ExtendToken(t)) {
      CompactSessionIfNeeded(count - i);
      sess_sam_.ExtendToken(t);
    }
    const auto& stoks = sess_sam_.Tokens();
    const uint32_t n = static_cast<uint32_t>(stoks.size());
    if (n >= 2) {
      const uint32_t p = n - 2;
      const int32_t tp = stoks[p];
      // Order 1 (persistent M1 with mild decay), Order 2, 3, 4 (request-local)
      sess_ppm_.Update(HashCtx1(1, tp), t, 1.0f, 0.995f);
      if (p >= 1) {
        sess_ppm_.Update(HashCtx2(2, stoks[p - 1], tp), t, 1.0f);
      }
      if (p >= 2) {
        sess_ppm_.Update(HashCtx3(3, stoks[p - 2], stoks[p - 1], tp), t, 1.0f);
      }
      if (p >= 3) {
        sess_ppm_.Update(
            HashCtx4(4, stoks[p - 3], stoks[p - 2], stoks[p - 1], tp), t, 1.0f);
        if (is_prompt && cfg_.enable_rename_bijection) {
          const uint64_t l3 =
              HashCtx3(77, stoks[p - 3], stoks[p - 2], stoks[p - 1]);
          InsertLeft3Anchor(l3, static_cast<int32_t>(p));
        }
      }
    }
    if (cfg_.enable_rename_bijection && !is_prompt && pos >= prompt_len_) {
      TryDiscoverRename();
    }
  }
  if (is_prompt) {
    prompt_len_ = static_cast<uint32_t>(sess_sam_.Tokens().size());
  }
  stats_.session_tokens = sess_sam_.Tokens().size();
  stats_.sam_states = sess_sam_.StateCount() + corp_sam_.StateCount();
  stats_.memory_bytes = MemoryBytes();
}

void OmniSuffixEngine::ObserveTargetTopK(const int32_t* context,
                                         uint32_t context_len,
                                         const int32_t* topk_tokens,
                                         const float* topk_probs, uint32_t k) {
  if (!cfg_.enable_ppm_recap || !context || context_len == 0 || !topk_tokens ||
      !topk_probs || k == 0) {
    return;
  }
  const int32_t t1 = context[context_len - 1];
  sess_ppm_.UpdateTopK(HashCtx1(1, t1), topk_tokens, topk_probs, k, 0.6f);
  if (context_len >= 2) {
    sess_ppm_.UpdateTopK(HashCtx2(2, context[context_len - 2], t1), topk_tokens,
                         topk_probs, k, 1.2f);
  }
  if (context_len >= 3) {
    sess_ppm_.UpdateTopK(
        HashCtx3(3, context[context_len - 3], context[context_len - 2], t1),
        topk_tokens, topk_probs, k, 1.8f);
  }
}

uint32_t OmniSuffixEngine::CanonicalizeTail(const int32_t* tail, uint32_t len,
                                            int32_t* out_canon,
                                            uint32_t max_out) const {
  uint32_t out_n = 0;
  uint32_t i = 0;
  while (i < len && out_n < max_out) {
    bool matched = false;
    for (const auto& rp : confirmed_renames_) {
      const uint32_t nl = rp.new_span.len;
      if (i + nl <= len && out_n + rp.old_span.len <= max_out) {
        bool eq = true;
        for (uint32_t j = 0; j < nl; ++j) {
          if (tail[i + j] != rp.new_span.toks[j]) {
            eq = false;
            break;
          }
        }
        if (eq) {
          for (uint32_t j = 0; j < rp.old_span.len; ++j) {
            out_canon[out_n++] = rp.old_span.toks[j];
          }
          i += nl;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      out_canon[out_n++] = tail[i++];
    }
  }
  return out_n;
}

uint32_t OmniSuffixEngine::TranslateDraft(const int32_t* raw, uint32_t len,
                                          int32_t* out_trans,
                                          uint32_t max_out) const {
  uint32_t out_n = 0;
  uint32_t i = 0;
  while (i < len && out_n < max_out) {
    bool matched = false;
    for (const auto& rp : confirmed_renames_) {
      const uint32_t ol = rp.old_span.len;
      if (i + ol <= len) {
        bool eq = true;
        for (uint32_t j = 0; j < ol; ++j) {
          if (raw[i + j] != rp.old_span.toks[j]) {
            eq = false;
            break;
          }
        }
        if (eq) {
          for (uint32_t j = 0; j < rp.new_span.len && out_n < max_out; ++j) {
            out_trans[out_n++] = rp.new_span.toks[j];
          }
          i += ol;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      out_trans[out_n++] = raw[i++];
    }
  }
  return out_n;
}

double OmniSuffixEngine::GetOnlineP(uint32_t src_idx, uint32_t bucket,
                                    double base_p) const {
  const uint32_t s = std::min<uint32_t>(src_idx, 3);
  const uint32_t b = std::min<uint32_t>(bucket, kMaxBuckets - 1);
  const double p_emp =
      ema_succ_[s][b] / std::max(1e-6, ema_trials_[s][b]);
  const double w_emp =
      std::min(0.88, static_cast<double>(obs_cnt_[s][b]) / 5.0);
  return std::clamp((1.0 - w_emp) * base_p + w_emp * p_emp, 0.05, 0.985);
}

uint32_t OmniSuffixEngine::RolloutPpmC(int32_t* out_toks, float* out_probs,
                                       uint32_t max_d) const {
  const auto& toks = sess_sam_.Tokens();
  const uint32_t n = static_cast<uint32_t>(toks.size());
  if (n == 0 || max_d == 0) return 0;

  int32_t sim[16];
  const uint32_t take = std::min<uint32_t>(n, 4);
  for (uint32_t i = 0; i < take; ++i) {
    sim[i] = toks[n - take + i];
  }
  uint32_t m = take;
  uint32_t out_n = 0;

  for (uint32_t step = 0; step < max_d && m < 15; ++step) {
    CompactPpmRecap::PredResult best;
    auto check = [&](const CompactPpmRecap& tbl, uint64_t h, double disc) {
      auto r = tbl.QueryPpmC(h, disc, cfg_.ppm_min_support);
      if (r.tok >= 0 && r.prob > best.prob) best = r;
    };
    if (m >= 4) check(sess_ppm_, HashCtx4(4, sim[m - 4], sim[m - 3], sim[m - 2], sim[m - 1]), 1.00);
    if (m >= 3) check(sess_ppm_, HashCtx3(3, sim[m - 3], sim[m - 2], sim[m - 1]), 0.98);
    if (m >= 2) check(sess_ppm_, HashCtx2(2, sim[m - 2], sim[m - 1]), 0.94);
    check(sess_ppm_, HashCtx1(1, sim[m - 1]), 0.88);
    if (!corp_sam_.Tokens().empty()) {
      if (m >= 3) check(corp_ppm_, HashCtx3(13, sim[m - 3], sim[m - 2], sim[m - 1]), 0.86);
      if (m >= 2) check(corp_ppm_, HashCtx2(12, sim[m - 2], sim[m - 1]), 0.80);
    }

    if (best.tok < 0 || best.prob < cfg_.ppm_min_prob) break;
    out_toks[out_n] = best.tok;
    out_probs[out_n] = static_cast<float>(std::clamp(best.prob, 0.05, 0.98));
    out_n++;
    sim[m++] = best.tok;
  }
  return out_n;
}

OmniDraftProposal OmniSuffixEngine::Propose() {
  stats_.total_propose_calls++;
  OmniDraftProposal prop;

  if (!cfg_.enable_speculation || cfg_.max_draft_len == 0) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  const auto& toks = sess_sam_.Tokens();
  const uint32_t n = static_cast<uint32_t>(toks.size());
  if (n < 2) {
    stats_.k1_fallback_steps++;
    return prop;
  }
  if (cascade_cooldown_ > 0) {
    cascade_cooldown_--;
    stats_.k1_fallback_steps++;
    return prop;
  }

  double best_gain = cfg_.breakeven_margin;
  int32_t best_horizon[kMaxOmniHorizonLen] = {};
  uint32_t best_horizon_len = 0;

  auto eval_chain = [&](OmniDraftSource src_enum, uint32_t src_idx, uint32_t ml,
                        const int32_t* cand, uint32_t cand_len,
                        const float* per_step_p, double branch_pen) {
    if (!cand || cand_len == 0) return;
    // Capture H-OPT decoupled horizon tokens even if draft doesn't clear break-even!
    if (cand_len > best_horizon_len) {
      best_horizon_len = std::min<uint32_t>(cand_len, kMaxOmniHorizonLen);
      std::memcpy(best_horizon, cand, sizeof(int32_t) * best_horizon_len);
    }

    const uint32_t d_cap = std::min(cand_len, cfg_.max_draft_len);
    double p_path = 1.0;
    double exp_a = 1.0;
    float tmp_step_p[kMaxOmniDraftLen];
    float tmp_path_p[kMaxOmniDraftLen];

    double p_const = 0.5;
    double ppm_mult = 1.0;
    if (!per_step_p) {
      const double len_f = 1.0 - std::exp(-0.40 * static_cast<double>(ml));
      double base_p = std::clamp((0.46 + 0.50 * len_f) * branch_pen, 0.10, 0.96);
      if (src_idx == 1) base_p *= 0.86;
      p_const = GetOnlineP(src_idx, ml, base_p);
    } else {
      ppm_mult = std::clamp(GetOnlineP(3, 0, 0.80) / 0.80, 0.65, 1.10);
    }

    for (uint32_t j = 0; j < d_cap; ++j) {
      const double pj = per_step_p
                            ? std::clamp(static_cast<double>(per_step_p[j]) * ppm_mult, 0.05, 0.97)
                            : p_const;
      p_path *= pj;
      exp_a += p_path;
      tmp_step_p[j] = static_cast<float>(pj);
      tmp_path_p[j] = static_cast<float>(p_path);

      const uint32_t k_tot = j + 2;
      const double astar = AlphaStarE2E(k_tot);
      const double gain = exp_a / astar;
      if (gain > best_gain) {
        best_gain = gain;
        prop.draft_len = j + 1;
        prop.match_len = ml;
        prop.source = src_enum;
        prop.expected_alpha = exp_a;
        prop.alpha_star_e2e = astar;
        std::memcpy(prop.tokens, cand, sizeof(int32_t) * (j + 1));
        std::memcpy(prop.step_probs, tmp_step_p, sizeof(float) * (j + 1));
        std::memcpy(prop.path_probs, tmp_path_p, sizeof(float) * (j + 1));
      }
    }
  };

  // Tier 1a: Exact Session Recency-First Blumer SAM (NEVER mutated by rename map!)
  const auto ms = sess_sam_.MatchTail(toks.data(), n, /*exclude_self=*/true);
  if (ms.match_len >= cfg_.min_sam_match_len && ms.end_pos >= 0 &&
      static_cast<uint32_t>(ms.end_pos + 1) < n) {
    const double bpen =
        (ms.match_len >= 6 || ms.distinct_next <= 2)
            ? 1.0
            : (1.0 / (1.0 + 0.15 * static_cast<double>(ms.distinct_next - 2)));
    const uint32_t avail = n - 1 - static_cast<uint32_t>(ms.end_pos);
    const uint32_t d_lim = std::min<uint32_t>(
        avail, std::min<uint32_t>(
                   cfg_.max_draft_len,
                   static_cast<uint32_t>(
                       std::floor(cfg_.adaptive_mult * static_cast<double>(ms.match_len)))));
    eval_chain(OmniDraftSource::kExactSessionSam, 0, ms.match_len,
               toks.data() + ms.end_pos + 1, d_lim, nullptr, bpen);
  }

  // Tier 1b: Exact Corpus SAM
  const auto& ctoks = corp_sam_.Tokens();
  if (!ctoks.empty()) {
    const auto mc = corp_sam_.MatchTail(toks.data(), n, /*exclude_self=*/false);
    if (mc.match_len >= cfg_.min_sam_match_len && mc.end_pos >= 0 &&
        static_cast<uint32_t>(mc.end_pos + 1) < ctoks.size()) {
      const double bpen =
          (mc.match_len >= 6 || mc.distinct_next <= 2)
              ? 1.0
              : (1.0 / (1.0 + 0.15 * static_cast<double>(mc.distinct_next - 2)));
      const uint32_t avail = static_cast<uint32_t>(ctoks.size()) - 1 -
                             static_cast<uint32_t>(mc.end_pos);
      const uint32_t d_lim = std::min<uint32_t>(
          avail, std::min<uint32_t>(
                     cfg_.max_draft_len,
                     static_cast<uint32_t>(
                         std::floor(1.5 * static_cast<double>(mc.match_len)))));
      int32_t c_buf[kMaxOmniDraftLen];
      uint32_t c_len = 0;
      for (uint32_t j = 0; j < d_lim; ++j) {
        const int32_t t = ctoks[static_cast<size_t>(mc.end_pos + 1 + j)];
        if (t < 0) break;  // Stop at file-boundary sentinel
        c_buf[c_len++] = t;
      }
      eval_chain(OmniDraftSource::kExactCorpusSam, 1, mc.match_len, c_buf, c_len,
                 nullptr, bpen);
    }
  }

  // Tier 2: Prompt-to-Reply Rename-Bijection Canonicalized SAM (>= 2-vote confirmed!)
  if (cfg_.enable_rename_bijection && !confirmed_renames_.empty()) {
    const uint32_t tail_len = std::min<uint32_t>(n, 32);
    const int32_t* tail_ptr = toks.data() + (n - tail_len);
    int32_t canon_tail[64];
    const uint32_t canon_len = CanonicalizeTail(tail_ptr, tail_len, canon_tail, 64);
    const auto mr = sess_sam_.MatchTail(canon_tail, canon_len, /*exclude_self=*/true);
    if (mr.match_len >= cfg_.min_sam_match_len && mr.end_pos >= 0 &&
        static_cast<uint32_t>(mr.end_pos + 1) < n) {
      const uint32_t avail = n - 1 - static_cast<uint32_t>(mr.end_pos);
      const uint32_t raw_lim = std::min<uint32_t>(
          avail, std::min<uint32_t>(
                     cfg_.max_draft_len + 8,
                     static_cast<uint32_t>(
                         std::floor(cfg_.adaptive_mult * static_cast<double>(mr.match_len)))));
      int32_t trans_buf[kMaxOmniDraftLen];
      const uint32_t trans_len = TranslateDraft(
          toks.data() + mr.end_pos + 1, raw_lim, trans_buf, cfg_.max_draft_len);
      bool changed = (canon_len != tail_len);
      if (!changed) {
        for (uint32_t j = 0; j < tail_len; ++j) {
          if (canon_tail[j] != tail_ptr[j]) {
            changed = true;
            break;
          }
        }
      }
      if (!changed) {
        const uint32_t cmp = std::min(trans_len, raw_lim);
        for (uint32_t j = 0; j < cmp; ++j) {
          if (trans_buf[j] != toks[static_cast<size_t>(mr.end_pos + 1 + j)]) {
            changed = true;
            break;
          }
        }
      }
      if (changed && trans_len > 0) {
        eval_chain(OmniDraftSource::kRenameCanonicalSam, 2, mr.match_len,
                   trans_buf, trans_len, nullptr, 1.0);
      }
    }
  }

  // Tier 3: Escape-Calibrated Multi-Order PPM-C + RECAP Rollout
  if (cfg_.enable_ppm_recap && cfg_.max_ppm_rollout > 0) {
    int32_t ppm_toks[kMaxOmniDraftLen];
    float ppm_probs[kMaxOmniDraftLen];
    const uint32_t ppm_len = RolloutPpmC(
        ppm_toks, ppm_probs, std::min(cfg_.max_ppm_rollout, cfg_.max_draft_len));
    if (ppm_len > 0) {
      eval_chain(OmniDraftSource::kPpmRecap, 3, ppm_len, ppm_toks, ppm_len,
                 ppm_probs, 1.0);
    }
  }

  // Populate H-OPT decoupled horizon tokens (D >= V, up to 8 tokens)
  if (prop.draft_len > 0) {
    prop.horizon_len = std::min<uint32_t>(prop.draft_len, kMaxOmniHorizonLen);
    std::memcpy(prop.horizon_tokens, prop.tokens,
                sizeof(int32_t) * prop.horizon_len);
    stats_.spec_active_steps++;
    stats_.total_drafted_tokens += prop.draft_len;
  } else {
    prop.horizon_len = best_horizon_len;
    if (best_horizon_len > 0) {
      std::memcpy(prop.horizon_tokens, best_horizon,
                  sizeof(int32_t) * best_horizon_len);
    }
    stats_.k1_fallback_steps++;
  }
  stats_.source_counts[static_cast<size_t>(prop.source)]++;
  return prop;
}

uint32_t OmniSuffixEngine::MidLayerTruncateSpecFit(
    uint32_t layer_idx, uint32_t n_layers, uint32_t k_cur,
    const float* path_probs, const uint32_t* marginal_cold_misses,
    double* cum_cold_slabs) {
  if (k_cur <= 1 || !path_probs || !marginal_cold_misses || !cum_cold_slabs ||
      n_layers == 0 || layer_idx >= n_layers) {
    return k_cur;
  }

  // Exact SpecFit + HybridSpec cumulative marginal-utility check:
  // Keeps token position k (1-based draft index k-1) iff calibrated P_path(k-1)
  // exceeds lambda* * remaining_marginal_ms * safety, using Bayesian shrinkage
  // over observed layers 0..layer_idx so single-layer spikes never falsely kill
  // high-confidence K=8 copy spans while false matches truncate immediately!
  const double t1_ms = StepTimeMs(1);
  const double lam_star = 1.0 / std::max(1.0, t1_ms);
  const uint32_t rem_after = n_layers - 1 - layer_idx;
  const double slab_bytes = cfg_.slab_mean_mib * (1024.0 * 1024.0);

  uint32_t new_k = 1;
  for (uint32_t k = 1; k < k_cur; ++k) {
    const double p_path = static_cast<double>(path_probs[k - 1]);
    const double dm = static_cast<double>(marginal_cold_misses[k]);
    const double obs_rate =
        (cum_cold_slabs[k] + dm) / static_cast<double>(layer_idx + 1);
    const double shrunk_rate =
        (static_cast<double>(layer_idx + 1) * obs_rate +
         6.0 * cfg_.mean_cold_slabs_per_layer) /
        static_cast<double>(layer_idx + 7);
    const double rem_slabs = dm + static_cast<double>(rem_after) * shrunk_rate;
    const double rem_ms =
        (rem_slabs * slab_bytes) / 6.05e9 * 1e3 +
        0.06 * static_cast<double>(rem_after + 1);
    if (p_path >= lam_star * rem_ms * cfg_.mid_layer_safety) {
      new_k = k + 1;
    } else {
      stats_.mid_layer_truncations++;
      break;
    }
  }
  for (uint32_t k = 0; k < new_k; ++k) {
    cum_cold_slabs[k] += static_cast<double>(marginal_cold_misses[k]);
  }
  return new_k;
}

void OmniSuffixEngine::ObserveVerification(OmniDraftSource source,
                                           uint32_t match_len,
                                           uint32_t drafted_len,
                                           uint32_t accepted_draft_len,
                                           uint32_t emitted_len) {
  stats_.total_verify_steps++;
  stats_.total_accepted_draft_tokens += accepted_draft_len;
  stats_.total_emitted_tokens += emitted_len;

  if (drafted_len > 0 && source != OmniDraftSource::kNone) {
    const uint32_t s = static_cast<uint32_t>(source) - 1;
    const uint32_t b = (source == OmniDraftSource::kPpmRecap)
                           ? 0
                           : std::min<uint32_t>(match_len, kMaxBuckets - 1);
    const double succ = static_cast<double>(accepted_draft_len);
    const double trials = (accepted_draft_len < drafted_len)
                              ? static_cast<double>(accepted_draft_len + 1)
                              : static_cast<double>(drafted_len);
    constexpr double kDecay = 0.92;
    ema_succ_[s][b] = ema_succ_[s][b] * kDecay + succ;
    ema_trials_[s][b] = ema_trials_[s][b] * kDecay + trials;
    obs_cnt_[s][b]++;

    // Cascade online utility safety monitor (arXiv:2506.20675)
    const double astar = AlphaStarE2E(drafted_len + 1);
    cascade_u_tok_ = 0.92 * cascade_u_tok_ + 0.08 * static_cast<double>(accepted_draft_len + 1);
    cascade_u_astar_ = 0.92 * cascade_u_astar_ + 0.08 * astar;
    if (cascade_u_tok_ < 0.94 * cascade_u_astar_) {
      cascade_cooldown_ = 3;
      stats_.cascade_cooldowns++;
    }
  }
}

void OmniSuffixEngine::ObserveLayerRouting(int32_t tok_id, uint32_t layer_idx,
                                           const int32_t* active_experts,
                                           uint32_t topk) {
  if (!cfg_.enable_hopt_prefetch) return;
  hopt_prior_.ObserveTokenRouting(tok_id, layer_idx, active_experts, topk);
}

uint32_t OmniSuffixEngine::PredictHorizonColdExperts(
    const int32_t* horizon_tokens, uint32_t horizon_len, uint32_t layer_idx,
    const uint8_t* resident_mask, int32_t* out_experts,
    uint32_t max_out) const {
  if (!cfg_.enable_hopt_prefetch || !horizon_tokens || horizon_len == 0 ||
      !out_experts || max_out == 0) {
    return 0;
  }
  uint32_t total = 0;
  for (uint32_t i = 0; i < horizon_len && total < max_out; ++i) {
    int32_t tmp[4];
    const uint32_t n = hopt_prior_.PredictColdExperts(
        horizon_tokens[i], layer_idx, resident_mask, tmp,
        std::min<uint32_t>(3, max_out - total));
    for (uint32_t j = 0; j < n && total < max_out; ++j) {
      bool dup = false;
      for (uint32_t u = 0; u < total; ++u) {
        if (out_experts[u] == tmp[j]) {
          dup = true;
          break;
        }
      }
      if (!dup) out_experts[total++] = tmp[j];
    }
  }
  return total;
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI wrappers
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_omni_create(uint32_t max_draft_len, uint32_t min_sam_match_len,
                       uint32_t max_ppm_rollout, double adaptive_mult,
                       double breakeven_margin, double ppm_min_prob,
                       uint64_t max_memory_bytes, int enable_speculation,
                       int enable_ppm_recap, int enable_rename_bijection,
                       int enable_hopt_prefetch, int use_repo_curve,
                       uint32_t cache_slots) {
  nc16::OmniConfig cfg;
  cfg.max_draft_len = max_draft_len;
  cfg.min_sam_match_len = min_sam_match_len;
  cfg.max_ppm_rollout = max_ppm_rollout;
  cfg.adaptive_mult = adaptive_mult;
  cfg.breakeven_margin = breakeven_margin;
  cfg.ppm_min_prob = ppm_min_prob;
  cfg.max_memory_bytes = max_memory_bytes;
  cfg.enable_speculation = (enable_speculation != 0);
  cfg.enable_ppm_recap = (enable_ppm_recap != 0);
  cfg.enable_rename_bijection = (enable_rename_bijection != 0);
  cfg.enable_hopt_prefetch = (enable_hopt_prefetch != 0);
  cfg.use_repo_curve = (use_repo_curve != 0);
  cfg.cache_slots = cache_slots;
  return new nc16::OmniSuffixEngine(cfg);
}

void nc16_omni_destroy(void* handle) {
  delete static_cast<nc16::OmniSuffixEngine*>(handle);
}

void nc16_omni_reset(void* handle, int clear_corpus, int clear_persistent_recap) {
  if (!handle) return;
  static_cast<nc16::OmniSuffixEngine*>(handle)->Reset(
      clear_corpus != 0, clear_persistent_recap != 0);
}

void nc16_omni_set_enabled(void* handle, int enabled) {
  if (!handle) return;
  static_cast<nc16::OmniSuffixEngine*>(handle)->SetEnabled(enabled != 0);
}

void nc16_omni_set_breakeven_curve(void* handle, const uint32_t* k_vals,
                                   const double* m_cold_mib,
                                   const double* alpha_star_e2e,
                                   const double* t_step_ms, uint32_t count) {
  if (!handle || !k_vals || !m_cold_mib || !alpha_star_e2e || !t_step_ms ||
      count == 0) {
    return;
  }
  std::vector<nc16::BreakEvenPoint> curve;
  curve.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    nc16::BreakEvenPoint pt;
    pt.k = k_vals[i];
    pt.m_cold_mib = m_cold_mib[i];
    pt.alpha_star_e2e = alpha_star_e2e[i];
    pt.t_step_ms = t_step_ms[i];
    curve.push_back(pt);
  }
  static_cast<nc16::OmniSuffixEngine*>(handle)->SetBreakEvenCurve(curve);
}

double nc16_omni_alpha_star_e2e(void* handle, uint32_t k_total) {
  if (!handle) return 1.0;
  return static_cast<nc16::OmniSuffixEngine*>(handle)->AlphaStarE2E(k_total);
}

double nc16_omni_m_cold_mib(void* handle, uint32_t k_total) {
  if (!handle) return 0.0;
  return static_cast<nc16::OmniSuffixEngine*>(handle)->MColdMiB(k_total);
}

double nc16_omni_step_time_ms(void* handle, uint32_t k_total) {
  if (!handle) return 40.55;
  return static_cast<nc16::OmniSuffixEngine*>(handle)->StepTimeMs(k_total);
}

uint64_t nc16_omni_add_corpus(void* handle, const int32_t* tokens,
                              uint32_t count) {
  if (!handle) return 0;
  return static_cast<nc16::OmniSuffixEngine*>(handle)->AddCorpus(tokens, count);
}

void nc16_omni_append_session(void* handle, const int32_t* tokens,
                              uint32_t count, int is_prompt) {
  if (!handle) return;
  static_cast<nc16::OmniSuffixEngine*>(handle)->AppendSessionTokens(
      tokens, count, is_prompt != 0);
}

void nc16_omni_observe_topk(void* handle, const int32_t* context,
                            uint32_t context_len, const int32_t* topk_tokens,
                            const float* topk_probs, uint32_t k) {
  if (!handle) return;
  static_cast<nc16::OmniSuffixEngine*>(handle)->ObserveTargetTopK(
      context, context_len, topk_tokens, topk_probs, k);
}

uint32_t nc16_omni_propose(void* handle, int32_t* out_tokens,
                           float* out_step_probs, float* out_path_probs,
                           int32_t* out_horizon_tokens,
                           uint32_t* out_horizon_len, uint32_t* out_match_len,
                           uint8_t* out_source, double* out_expected_alpha,
                           double* out_alpha_star_e2e) {
  if (!handle) return 0;
  nc16::OmniDraftProposal prop =
      static_cast<nc16::OmniSuffixEngine*>(handle)->Propose();
  if (out_tokens && prop.draft_len > 0) {
    std::memcpy(out_tokens, prop.tokens, sizeof(int32_t) * prop.draft_len);
  }
  if (out_step_probs && prop.draft_len > 0) {
    std::memcpy(out_step_probs, prop.step_probs, sizeof(float) * prop.draft_len);
  }
  if (out_path_probs && prop.draft_len > 0) {
    std::memcpy(out_path_probs, prop.path_probs, sizeof(float) * prop.draft_len);
  }
  if (out_horizon_tokens && prop.horizon_len > 0) {
    std::memcpy(out_horizon_tokens, prop.horizon_tokens,
                sizeof(int32_t) * prop.horizon_len);
  }
  if (out_horizon_len) *out_horizon_len = prop.horizon_len;
  if (out_match_len) *out_match_len = prop.match_len;
  if (out_source) *out_source = static_cast<uint8_t>(prop.source);
  if (out_expected_alpha) *out_expected_alpha = prop.expected_alpha;
  if (out_alpha_star_e2e) *out_alpha_star_e2e = prop.alpha_star_e2e;
  return prop.draft_len;
}

uint32_t nc16_omni_mid_layer_truncate(void* handle, uint32_t layer_idx,
                                      uint32_t n_layers, uint32_t k_cur,
                                      const float* path_probs,
                                      const uint32_t* marginal_cold_misses,
                                      double* cum_cold_slabs) {
  if (!handle) return k_cur;
  return static_cast<nc16::OmniSuffixEngine*>(handle)->MidLayerTruncateSpecFit(
      layer_idx, n_layers, k_cur, path_probs, marginal_cold_misses,
      cum_cold_slabs);
}

void nc16_omni_observe(void* handle, uint8_t source, uint32_t match_len,
                       uint32_t drafted_len, uint32_t accepted_draft_len,
                       uint32_t emitted_len) {
  if (!handle) return;
  static_cast<nc16::OmniSuffixEngine*>(handle)->ObserveVerification(
      static_cast<nc16::OmniDraftSource>(source), match_len, drafted_len,
      accepted_draft_len, emitted_len);
}

void nc16_omni_observe_routing(void* handle, int32_t tok_id, uint32_t layer_idx,
                               const int32_t* active_experts, uint32_t topk) {
  if (!handle) return;
  static_cast<nc16::OmniSuffixEngine*>(handle)->ObserveLayerRouting(
      tok_id, layer_idx, active_experts, topk);
}

uint32_t nc16_omni_predict_horizon_cold(void* handle,
                                        const int32_t* horizon_tokens,
                                        uint32_t horizon_len,
                                        uint32_t layer_idx,
                                        const uint8_t* resident_mask,
                                        int32_t* out_experts,
                                        uint32_t max_out) {
  if (!handle) return 0;
  return static_cast<nc16::OmniSuffixEngine*>(handle)
      ->PredictHorizonColdExperts(horizon_tokens, horizon_len, layer_idx,
                                  resident_mask, out_experts, max_out);
}

void nc16_omni_stats(void* handle, uint64_t* out_propose_calls,
                     uint64_t* out_spec_steps, uint64_t* out_k1_fallbacks,
                     uint64_t* out_source_counts_5, uint64_t* out_total_drafted,
                     uint64_t* out_total_accepted_draft,
                     uint64_t* out_total_emitted, uint64_t* out_verify_steps,
                     uint64_t* out_confirmed_renames,
                     uint64_t* out_cascade_cooldowns,
                     uint64_t* out_mid_truncations, uint64_t* out_memory_bytes,
                     uint64_t* out_session_tokens, uint64_t* out_corpus_tokens,
                     uint64_t* out_sam_states, uint64_t* out_compactions) {
  if (!handle) return;
  auto* eng = static_cast<nc16::OmniSuffixEngine*>(handle);
  const auto& s = eng->Stats();
  if (out_propose_calls) *out_propose_calls = s.total_propose_calls;
  if (out_spec_steps) *out_spec_steps = s.spec_active_steps;
  if (out_k1_fallbacks) *out_k1_fallbacks = s.k1_fallback_steps;
  if (out_source_counts_5) {
    std::memcpy(out_source_counts_5, s.source_counts, sizeof(s.source_counts));
  }
  if (out_total_drafted) *out_total_drafted = s.total_drafted_tokens;
  if (out_total_accepted_draft)
    *out_total_accepted_draft = s.total_accepted_draft_tokens;
  if (out_total_emitted) *out_total_emitted = s.total_emitted_tokens;
  if (out_verify_steps) *out_verify_steps = s.total_verify_steps;
  if (out_confirmed_renames) *out_confirmed_renames = s.confirmed_renames;
  if (out_cascade_cooldowns) *out_cascade_cooldowns = s.cascade_cooldowns;
  if (out_mid_truncations) *out_mid_truncations = s.mid_layer_truncations;
  if (out_memory_bytes) *out_memory_bytes = eng->MemoryBytes();
  if (out_session_tokens) *out_session_tokens = s.session_tokens;
  if (out_corpus_tokens) *out_corpus_tokens = s.corpus_tokens;
  if (out_sam_states) *out_sam_states = s.sam_states;
  if (out_compactions) *out_compactions = s.compactions;
}

}  // extern "C"
