// Copyright 2026 NemoChonk-16G Contributors
// C++20 Cache-Aware Zero-Weight SuffixDecoding Engine implementation.

#include "suffix_trie.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace nc16 {

namespace {

inline uint64_t SplitMix64Next(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

inline uint64_t RotL64(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

inline uint64_t HashU64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xFF51AFD7ED558CCDULL;
  k ^= k >> 33;
  k *= 0xC4CEB9FE1A85EC53ULL;
  k ^= k >> 33;
  return k;
}

inline uint32_t FloorPow2(uint64_t v) {
  if (v < 16) return 16;
  uint64_t p = 1;
  while ((p << 1) <= v && (p << 1) <= (1ULL << 30)) {
    p <<= 1;
  }
  return static_cast<uint32_t>(p);
}

}  // namespace

// ---------------------------------------------------------------------------
// ExactRng (Xoshiro256++ with exact 256-bit state checkpoint & rollback)
// ---------------------------------------------------------------------------
ExactRng::ExactRng(uint64_t seed) { Seed(seed); }

void ExactRng::Seed(uint64_t seed) {
  uint64_t x = seed;
  for (int i = 0; i < 4; ++i) {
    state_.s[i] = SplitMix64Next(x);
  }
  if ((state_.s[0] | state_.s[1] | state_.s[2] | state_.s[3]) == 0) {
    state_.s[0] = 0x9E3779B97F4A7C15ULL;
  }
}

uint64_t ExactRng::NextU64() {
  const uint64_t result = RotL64(state_.s[0] + state_.s[3], 23) + state_.s[0];
  const uint64_t t = state_.s[1] << 17;
  state_.s[2] ^= state_.s[0];
  state_.s[3] ^= state_.s[1];
  state_.s[1] ^= state_.s[2];
  state_.s[0] ^= state_.s[3];
  state_.s[2] ^= t;
  state_.s[3] = RotL64(state_.s[3], 45);
  return result;
}

double ExactRng::NextUniform01() {
  // Exact 53-bit dyadic uniform in [0, 1).
  return static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
}

int32_t ExactRng::SampleCategorical(const float* probs, uint32_t vocab_size) {
  if (!probs || vocab_size == 0) return 0;
  const double u = NextUniform01();
  double cdf = 0.0;
  int32_t last_nonzero = 0;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const double p = static_cast<double>(probs[i]);
    if (p > 0.0) {
      last_nonzero = static_cast<int32_t>(i);
      cdf += p;
      if (u < cdf) {
        return static_cast<int32_t>(i);
      }
    }
  }
  return last_nonzero;
}

// ---------------------------------------------------------------------------
// Target distribution & 100% Bit-Exact Greedy + Leviathan Stochastic Verifier
// ---------------------------------------------------------------------------
void ComputeTargetProbs(const float* logits, uint32_t vocab_size,
                        float temperature, uint32_t top_k, float top_p,
                        float min_p, float* out_probs) {
  if (!logits || !out_probs || vocab_size == 0) return;

  if (temperature <= 0.0f) {
    uint32_t best_idx = 0;
    float best_val = logits[0];
    for (uint32_t i = 1; i < vocab_size; ++i) {
      if (logits[i] > best_val) {
        best_val = logits[i];
        best_idx = i;
      }
    }
    std::memset(out_probs, 0, sizeof(float) * vocab_size);
    out_probs[best_idx] = 1.0f;
    return;
  }

  const double inv_t = 1.0 / static_cast<double>(temperature);
  double max_l = static_cast<double>(logits[0]) * inv_t;
  for (uint32_t i = 1; i < vocab_size; ++i) {
    const double v = static_cast<double>(logits[i]) * inv_t;
    if (v > max_l) max_l = v;
  }

  std::vector<double> tmp(vocab_size);
  double sum_exp = 0.0;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const double e = std::exp(static_cast<double>(logits[i]) * inv_t - max_l);
    tmp[i] = e;
    sum_exp += e;
  }
  const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
  double max_p = 0.0;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    tmp[i] *= inv_sum;
    if (tmp[i] > max_p) max_p = tmp[i];
  }

  const bool need_topk = (top_k > 0 && top_k < vocab_size);
  const bool need_topp = (top_p > 0.0f && top_p < 1.0f);
  const bool need_minp = (min_p > 0.0f);

  if (need_minp) {
    const double thresh = static_cast<double>(min_p) * max_p;
    for (uint32_t i = 0; i < vocab_size; ++i) {
      if (tmp[i] < thresh) tmp[i] = 0.0;
    }
  }

  if (need_topk || need_topp) {
    std::vector<uint32_t> order(vocab_size);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      if (tmp[a] != tmp[b]) return tmp[a] > tmp[b];
      return a < b;
    });
    if (need_topk) {
      for (uint32_t r = top_k; r < vocab_size; ++r) {
        tmp[order[r]] = 0.0;
      }
    }
    if (need_topp) {
      double cum = 0.0;
      bool cutoff = false;
      for (uint32_t r = 0; r < vocab_size; ++r) {
        const uint32_t idx = order[r];
        if (cutoff) {
          tmp[idx] = 0.0;
        } else {
          cum += tmp[idx];
          if (cum >= static_cast<double>(top_p)) {
            cutoff = true;
          }
        }
      }
    }
  }

  double norm = 0.0;
  for (uint32_t i = 0; i < vocab_size; ++i) norm += tmp[i];
  if (norm <= 0.0) {
    uint32_t best_idx = 0;
    float best_val = logits[0];
    for (uint32_t i = 1; i < vocab_size; ++i) {
      if (logits[i] > best_val) {
        best_val = logits[i];
        best_idx = i;
      }
    }
    std::memset(out_probs, 0, sizeof(float) * vocab_size);
    out_probs[best_idx] = 1.0f;
    return;
  }
  const double inv_norm = 1.0 / norm;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    out_probs[i] = static_cast<float>(tmp[i] * inv_norm);
  }
}

VerifyResult VerifyGreedyExact(const int32_t* draft_tokens, uint32_t draft_len,
                               const float* target_logits_flat,
                               uint32_t vocab_size) {
  VerifyResult res;
  if (!target_logits_flat || vocab_size == 0) return res;
  if (draft_len > kMaxSuffixDraftLen) draft_len = kMaxSuffixDraftLen;

  auto argmax_row = [&](uint32_t row) -> int32_t {
    const float* row_ptr =
        target_logits_flat + static_cast<size_t>(row) * vocab_size;
    uint32_t best_idx = 0;
    float best_val = row_ptr[0];
    for (uint32_t v = 1; v < vocab_size; ++v) {
      if (row_ptr[v] > best_val) {
        best_val = row_ptr[v];
        best_idx = v;
      }
    }
    return static_cast<int32_t>(best_idx);
  };

  for (uint32_t i = 0; i < draft_len; ++i) {
    const int32_t target_tok = argmax_row(i);
    if (draft_tokens && target_tok == draft_tokens[i]) {
      res.emitted_tokens[res.emitted_count++] = target_tok;
      res.accepted_draft_count++;
    } else {
      res.emitted_tokens[res.emitted_count++] = target_tok;
      res.all_accepted = false;
      return res;
    }
  }

  // All draft tokens matched: emit exact bonus token from row `draft_len`.
  res.emitted_tokens[res.emitted_count++] = argmax_row(draft_len);
  res.all_accepted = true;
  return res;
}

VerifyResult VerifyStochasticLeviathan(
    const int32_t* draft_tokens, const float* draft_probs, uint32_t draft_len,
    const float* target_probs_flat, uint32_t vocab_size, ExactRng* rng,
    const float* draft_dist_flat) {
  VerifyResult res;
  if (!target_probs_flat || vocab_size == 0 || !rng) return res;
  if (draft_len > kMaxSuffixDraftLen) draft_len = kMaxSuffixDraftLen;

  // When draft_len == 0 (pure K=1 fallback), consume the exact single
  // SampleCategorical draw matching pure K=1 bit-for-bit.
  if (draft_len == 0) {
    res.emitted_tokens[0] = rng->SampleCategorical(target_probs_flat, vocab_size);
    res.emitted_count = 1;
    res.accepted_draft_count = 0;
    res.all_accepted = true;
    res.post_rng_state = rng->SaveState();
    return res;
  }

  // Exact Leviathan et al. (arXiv:2211.17192) rejection sampling.
  // Pre-snapshot RNG checkpoints per position so if a caller rolls back or
  // stops early at position i, NO RNG draws from discarded positions > i occur.
  std::vector<float> residual(vocab_size);
  for (uint32_t i = 0; i < draft_len; ++i) {
    const float* p_row =
        target_probs_flat + static_cast<size_t>(i) * vocab_size;
    const int32_t x = draft_tokens[i];
    if (x < 0 || static_cast<uint32_t>(x) >= vocab_size) {
      // Invalid draft token: sample directly from exact p_row and stop.
      res.emitted_tokens[res.emitted_count++] =
          rng->SampleCategorical(p_row, vocab_size);
      res.all_accepted = false;
      res.post_rng_state = rng->SaveState();
      return res;
    }

    const double p_x = static_cast<double>(p_row[x]);
    double q_x = 1.0;
    if (draft_dist_flat) {
      q_x = static_cast<double>(
          draft_dist_flat[static_cast<size_t>(i) * vocab_size +
                          static_cast<size_t>(x)]);
    } else if (draft_probs) {
      q_x = static_cast<double>(draft_probs[i]);
    }
    if (q_x <= 0.0) q_x = 1.0;

    const double accept_prob = (p_x >= q_x) ? 1.0 : (p_x / q_x);
    const double u = rng->NextUniform01();
    if (u < accept_prob) {
      res.emitted_tokens[res.emitted_count++] = x;
      res.accepted_draft_count++;
    } else {
      // First rejection: sample exact residual p'(y) = norm(max(0, p(y) - q(y))).
      double rem_sum = 0.0;
      if (draft_dist_flat) {
        const float* q_row =
            draft_dist_flat + static_cast<size_t>(i) * vocab_size;
        for (uint32_t v = 0; v < vocab_size; ++v) {
          const double d =
              static_cast<double>(p_row[v]) - static_cast<double>(q_row[v]);
          const double pos = (d > 0.0) ? d : 0.0;
          residual[v] = static_cast<float>(pos);
          rem_sum += pos;
        }
      } else {
        // Dirac draft distribution q(x) = 1.0, q(y != x) = 0.0.
        // Residual is p(y) for y != x and max(0, p(x) - q_x) for y == x.
        for (uint32_t v = 0; v < vocab_size; ++v) {
          double pos = static_cast<double>(p_row[v]);
          if (static_cast<int32_t>(v) == x) {
            pos = std::max(0.0, pos - q_x);
          }
          residual[v] = static_cast<float>(pos);
          rem_sum += pos;
        }
      }

      if (rem_sum > 0.0) {
        const double inv_rem = 1.0 / rem_sum;
        for (uint32_t v = 0; v < vocab_size; ++v) {
          residual[v] = static_cast<float>(residual[v] * inv_rem);
        }
        res.emitted_tokens[res.emitted_count++] =
            rng->SampleCategorical(residual.data(), vocab_size);
      } else {
        // Floating-point edge case where p == q everywhere; sample from p_row.
        res.emitted_tokens[res.emitted_count++] =
            rng->SampleCategorical(p_row, vocab_size);
      }
      res.all_accepted = false;
      res.post_rng_state = rng->SaveState();
      return res;
    }
  }

  // All draft tokens accepted: sample exact bonus token from p_{draft_len}.
  const float* bonus_row =
      target_probs_flat + static_cast<size_t>(draft_len) * vocab_size;
  res.emitted_tokens[res.emitted_count++] =
      rng->SampleCategorical(bonus_row, vocab_size);
  res.all_accepted = true;
  res.post_rng_state = rng->SaveState();
  return res;
}

// ---------------------------------------------------------------------------
// Calibrated Break-Even Curves from results/frontier_synthesis_v5.md Table 1.1
// ---------------------------------------------------------------------------
std::vector<BreakEvenPoint> DefaultDecodeCotBreakEvenCurve() {
  return {
      {1, 122.86, 1.000, 1.000, 1.000, 43.23},
      {2, 246.79, 2.009, 1.912, 1.496, 64.66},
      {3, 371.24, 3.022, 2.783, 2.005, 86.68},
      {4, 496.03, 4.037, 3.633, 2.513, 108.61},
      {6, 748.82, 6.095, 5.319, 3.548, 153.38},
      {8, 1001.74, 8.154, 6.992, 4.591, 198.46},
      {12, 1491.82, 12.143, 10.247, 6.661, 287.95},
      {16, 1972.17, 16.052, 13.478, 8.760, 378.68},
      {24, 2877.80, 23.424, 19.624, 12.883, 556.87},
      {32, 3709.86, 30.196, 25.292, 16.856, 728.65},
      {33, 3810.00, 31.011, 25.975, 17.345, 749.80},
  };
}

std::vector<BreakEvenPoint> DefaultWarmRepoBreakEvenCurve() {
  // Warm multi-file repo code (prefill_code: 91.66 MiB/tok at K=1, 25.5 tok/s)
  return {
      {1, 91.66, 1.000, 1.000, 1.000, 39.22},
      {2, 183.30, 2.000, 1.904, 1.415, 55.50},
      {4, 366.60, 4.000, 3.595, 2.250, 88.24},
      {8, 733.20, 8.000, 6.860, 3.970, 155.70},
      {16, 1466.40, 16.000, 13.380, 7.440, 291.80},
      {32, 2800.00, 30.548, 25.500, 14.340, 562.40},
      {33, 2885.00, 31.475, 26.270, 14.770, 579.30},
  };
}

// ---------------------------------------------------------------------------
// SuffixTrie (Path-Compressed Reverse Suffix Radix Trie, <= 32 MiB bounded)
// ---------------------------------------------------------------------------
SuffixTrie::SuffixTrie(const SuffixConfig& config) : cfg_(config) {
  if (cfg_.max_depth == 0) cfg_.max_depth = 1;
  if (cfg_.max_depth > kMaxSuffixDepth) cfg_.max_depth = kMaxSuffixDepth;
  if (cfg_.max_draft_len > kMaxSuffixDraftLen) {
    cfg_.max_draft_len = kMaxSuffixDraftLen;
  }
  if (cfg_.max_memory_bytes < 256ULL * 1024) {
    cfg_.max_memory_bytes = 256ULL * 1024;
  }

  curve_ = cfg_.use_repo_curve ? DefaultWarmRepoBreakEvenCurve()
                               : DefaultDecodeCotBreakEvenCurve();

  // Calibrated initial per-token acceptance priors from frontier_synthesis_v5.md.
  // Represented as pseudo-counts (succ, trials) for right-censored geometric MLE.
  for (uint32_t l = 0; l < kLenBuckets; ++l) {
    double p0 = 0.20;
    if (l <= 1) {
      p0 = 0.15;
    } else if (l == 2) {
      p0 = 0.40;
    } else if (l == 3) {
      p0 = 0.58;
    } else if (l == 4) {
      p0 = 0.72;
    } else if (l == 5) {
      p0 = 0.80;
    } else if (l <= 7) {
      p0 = 0.88;
    } else {
      p0 = 0.93;
    }
    constexpr double kPriorWeight = 4.0;
    ema_succ_by_len_[l] = p0 * kPriorWeight;
    ema_trials_by_len_[l] = kPriorWeight;
    obs_by_len_[l] = 0;
  }

  InitBuffersAndLimits();
}

void SuffixTrie::InitBuffersAndLimits() {
  // Partition strict memory cap:
  //   25% token storage buffers (session + corpus)
  //   45% TrieNode pool
  //   30% flat open-addressed edge hash table
  const uint64_t cap = cfg_.max_memory_bytes;
  max_token_storage_bytes_ = cap / 4;
  const uint64_t node_budget = (cap * 45) / 100;
  const uint64_t edge_budget = cap - max_token_storage_bytes_ - node_budget;

  max_nodes_ = static_cast<uint32_t>(
      std::max<uint64_t>(64, node_budget / sizeof(TrieNode)));
  max_edge_slots_ = FloorPow2(edge_budget / sizeof(EdgeSlot));

  buffers_.clear();
  buffers_.emplace_back();  // buffers_[0] = live session buffer
  ResetTrieOnly();
}

void SuffixTrie::ResetTrieOnly() {
  nodes_.clear();
  nodes_.shrink_to_fit();
  nodes_.reserve(std::min<uint32_t>(4096, max_nodes_));
  nodes_.push_back(TrieNode{});  // node 0 = root (depth = 0)

  const uint32_t init_edges = std::min<uint32_t>(8192, max_edge_slots_);
  edges_.assign(init_edges, EdgeSlot{});
  edge_count_ = 0;
  edge_mask_ = init_edges - 1;
  stats_.trie_nodes = nodes_.size();
  stats_.memory_bytes = MemoryBytes();
}

void SuffixTrie::Reset(bool clear_corpus) {
  if (clear_corpus) {
    buffers_.clear();
    buffers_.emplace_back();
    stats_.corpus_tokens = 0;
  } else if (!buffers_.empty()) {
    buffers_[0].clear();
    buffers_[0].shrink_to_fit();
  }
  ResetTrieOnly();
  stats_.indexed_tokens = 0;

  // Re-index retained corpus buffers if clear_corpus == false.
  if (!clear_corpus) {
    for (uint32_t b = 1; b < buffers_.size(); ++b) {
      const uint32_t sz = static_cast<uint32_t>(buffers_[b].size());
      for (uint32_t p = 0; p + 1 < sz; ++p) {
        if (nodes_.size() + 2 >= max_nodes_) break;
        InsertSuffix(b, p);
      }
    }
  }
  stats_.trie_nodes = nodes_.size();
  stats_.memory_bytes = MemoryBytes();
}

void SuffixTrie::SetBreakEvenCurve(const std::vector<BreakEvenPoint>& curve) {
  if (!curve.empty()) {
    curve_ = curve;
    std::sort(curve_.begin(), curve_.end(),
              [](const BreakEvenPoint& a, const BreakEvenPoint& b) {
                return a.k < b.k;
              });
  }
}

double SuffixTrie::AlphaStarE2E(uint32_t k_total) const {
  if (k_total <= 1 || curve_.empty()) return 1.0;
  if (k_total <= curve_.front().k) return curve_.front().alpha_star_e2e;
  if (k_total >= curve_.back().k) {
    if (curve_.size() >= 2) {
      const auto& p0 = curve_[curve_.size() - 2];
      const auto& p1 = curve_.back();
      const double slope =
          (p1.alpha_star_e2e - p0.alpha_star_e2e) /
          static_cast<double>(std::max<uint32_t>(1, p1.k - p0.k));
      return p1.alpha_star_e2e +
             slope * static_cast<double>(k_total - p1.k);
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

double SuffixTrie::MColdMiB(uint32_t k_total) const {
  if (curve_.empty()) return 122.86 * static_cast<double>(k_total);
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

uint64_t SuffixTrie::MemoryBytes() const {
  uint64_t tok_bytes = 0;
  for (const auto& buf : buffers_) {
    tok_bytes += buf.capacity() * sizeof(int32_t);
  }
  const uint64_t node_bytes = nodes_.capacity() * sizeof(TrieNode);
  const uint64_t edge_bytes = edges_.capacity() * sizeof(EdgeSlot);
  return tok_bytes + node_bytes + edge_bytes;
}

uint32_t SuffixTrie::FindEdge(uint32_t parent_id, int32_t tok) const {
  const uint64_t key = EdgeKey(parent_id, tok);
  uint32_t idx = static_cast<uint32_t>(HashU64(key)) & edge_mask_;
  while (true) {
    const EdgeSlot& slot = edges_[idx];
    if (slot.child == 0) return 0;
    if (slot.key == key) return slot.child;
    idx = (idx + 1) & edge_mask_;
  }
}

bool SuffixTrie::GrowEdgeTable() {
  const uint64_t next_sz = static_cast<uint64_t>(edges_.size()) * 2;
  if (next_sz > max_edge_slots_) {
    return false;
  }
  std::vector<EdgeSlot> new_edges(static_cast<size_t>(next_sz), EdgeSlot{});
  const uint32_t new_mask = static_cast<uint32_t>(next_sz - 1);
  for (const EdgeSlot& slot : edges_) {
    if (slot.child == 0) continue;
    uint32_t idx = static_cast<uint32_t>(HashU64(slot.key)) & new_mask;
    while (new_edges[idx].child != 0) {
      idx = (idx + 1) & new_mask;
    }
    new_edges[idx] = slot;
  }
  edges_.swap(new_edges);
  edge_mask_ = new_mask;
  return true;
}

bool SuffixTrie::PutEdge(uint32_t parent_id, int32_t tok, uint32_t child_id) {
  if ((edge_count_ + 1) * 10 >= edges_.size() * 7) {
    if (!GrowEdgeTable()) {
      return false;
    }
  }
  const uint64_t key = EdgeKey(parent_id, tok);
  uint32_t idx = static_cast<uint32_t>(HashU64(key)) & edge_mask_;
  while (true) {
    EdgeSlot& slot = edges_[idx];
    if (slot.child == 0) {
      slot.key = key;
      slot.child = child_id;
      edge_count_++;
      return true;
    }
    if (slot.key == key) {
      slot.child = child_id;
      return true;
    }
    idx = (idx + 1) & edge_mask_;
  }
}

void SuffixTrie::UpdateNodeStats(TrieNode& node, uint32_t buf_id,
                                 uint32_t end_pos, int32_t next_tok) {
  node.total_count++;
  node.last_buf_id = buf_id;
  node.last_end_pos = end_pos;

  if (node.top_next_tok == next_tok) {
    node.top_next_count++;
    node.top_buf_id = buf_id;
    node.top_end_pos = end_pos;
  } else if (node.top_next_count == 0) {
    node.top_next_tok = next_tok;
    node.top_next_count = 1;
    node.top_buf_id = buf_id;
    node.top_end_pos = end_pos;
  } else {
    // Boyer-Moore / Space-Saving heavy-hitter update (O(1) space):
    // when tied at 1, prefer more recent occurrence (session edits!).
    if (node.top_next_count == 1) {
      node.top_next_tok = next_tok;
      node.top_buf_id = buf_id;
      node.top_end_pos = end_pos;
    }
  }
}

void SuffixTrie::CompactIfNeeded(uint32_t incoming_positions) {
  const uint64_t need_nodes = nodes_.size() + 2ULL * incoming_positions + 4;
  const bool edge_pressure =
      ((edge_count_ + 2ULL * incoming_positions + 4) * 10 >=
       static_cast<uint64_t>(max_edge_slots_) * 7);
  uint64_t tok_bytes = 0;
  for (const auto& buf : buffers_) {
    tok_bytes += buf.capacity() * sizeof(int32_t);
  }
  const bool tok_pressure = (tok_bytes > max_token_storage_bytes_);

  if (need_nodes <= max_nodes_ && !edge_pressure && !tok_pressure) {
    return;
  }

  // Strictly enforce max_memory_bytes: keep the most recent half of live
  // session tokens (and trim oldest corpus buffers if needed), then rebuild
  // the path-compressed trie cleanly with zero dangling references.
  stats_.evictions++;
  const uint32_t max_toks_allowed = static_cast<uint32_t>(
      std::max<uint64_t>(256, max_token_storage_bytes_ / sizeof(int32_t)));
  const uint32_t max_indexable = std::min<uint32_t>(
      max_toks_allowed,
      std::min<uint32_t>(max_nodes_ / 3,
                         static_cast<uint32_t>((max_edge_slots_ * 3) / 10)));
  const uint32_t keep_session = std::max<uint32_t>(128, max_indexable / 2);

  if (buffers_[0].size() > keep_session) {
    const size_t drop = buffers_[0].size() - keep_session;
    buffers_[0].erase(buffers_[0].begin(),
                      buffers_[0].begin() + static_cast<ptrdiff_t>(drop));
    buffers_[0].shrink_to_fit();
  }

  // If corpus + session still exceed token budget, drop oldest corpus buffers.
  uint64_t cur_toks = buffers_[0].size();
  while (buffers_.size() > 1) {
    uint64_t corp_sum = 0;
    for (size_t b = 1; b < buffers_.size(); ++b) corp_sum += buffers_[b].size();
    if (cur_toks + corp_sum <= max_indexable) break;
    buffers_.erase(buffers_.begin() + 1);
  }

  ResetTrieOnly();
  for (uint32_t b = 1; b < buffers_.size(); ++b) {
    const uint32_t sz = static_cast<uint32_t>(buffers_[b].size());
    for (uint32_t p = 0; p + 1 < sz; ++p) {
      if (nodes_.size() + 2 >= max_nodes_) break;
      InsertSuffix(b, p);
    }
  }
  const uint32_t ssz = static_cast<uint32_t>(buffers_[0].size());
  for (uint32_t p = 0; p + 1 < ssz; ++p) {
    if (nodes_.size() + 2 >= max_nodes_) break;
    InsertSuffix(0, p);
  }
  stats_.trie_nodes = nodes_.size();
  stats_.memory_bytes = MemoryBytes();
}

void SuffixTrie::InsertSuffix(uint32_t buf_id, uint32_t end_pos) {
  const auto& buf = buffers_[buf_id];
  if (end_pos + 1 >= buf.size()) return;
  const int32_t next_tok = buf[end_pos + 1];
  const uint32_t max_len =
      std::min<uint32_t>(cfg_.max_depth, end_pos + 1);
  if (max_len == 0) return;

  uint32_t cur = 0;  // root
  UpdateNodeStats(nodes_[cur], buf_id, end_pos, next_tok);

  while (nodes_[cur].depth < max_len) {
    const uint32_t cur_depth = nodes_[cur].depth;
    const int32_t edge_tok = buf[end_pos - cur_depth];
    const uint32_t child = FindEdge(cur, edge_tok);

    if (child == 0) {
      if (nodes_.size() >= max_nodes_) return;
      const uint32_t new_id = static_cast<uint32_t>(nodes_.size());
      TrieNode leaf;
      leaf.buf_id = buf_id;
      leaf.end_pos = end_pos;
      leaf.depth = max_len;
      leaf.total_count = 1;
      leaf.top_next_tok = next_tok;
      leaf.top_next_count = 1;
      leaf.top_buf_id = buf_id;
      leaf.top_end_pos = end_pos;
      leaf.last_buf_id = buf_id;
      leaf.last_end_pos = end_pos;
      if (!PutEdge(cur, edge_tok, new_id)) return;
      nodes_.push_back(leaf);
      return;
    }

    // Compare reversed key along edge cur -> child.
    const TrieNode& cn = nodes_[child];
    const uint32_t cmp_limit = std::min(max_len, cn.depth);
    const auto& cbuf = buffers_[cn.buf_id];
    uint32_t d = cur_depth + 1;  // edge_tok at cur_depth already matched
    while (d < cmp_limit && buf[end_pos - d] == cbuf[cn.end_pos - d]) {
      ++d;
    }

    if (d < cn.depth) {
      // Split edge cur -> child at depth d.
      if (nodes_.size() + 2 > max_nodes_) return;
      const uint32_t mid_id = static_cast<uint32_t>(nodes_.size());
      TrieNode mid = cn;  // Copy child's accumulated stats before splitting
      mid.depth = d;
      UpdateNodeStats(mid, buf_id, end_pos, next_tok);

      const int32_t child_split_tok = cbuf[cn.end_pos - d];
      nodes_.push_back(mid);
      // Re-link cur -> mid and mid -> child
      if (!PutEdge(cur, edge_tok, mid_id)) return;
      if (!PutEdge(mid_id, child_split_tok, child)) return;

      if (d < max_len) {
        const uint32_t leaf_id = static_cast<uint32_t>(nodes_.size());
        TrieNode leaf;
        leaf.buf_id = buf_id;
        leaf.end_pos = end_pos;
        leaf.depth = max_len;
        leaf.total_count = 1;
        leaf.top_next_tok = next_tok;
        leaf.top_next_count = 1;
        leaf.top_buf_id = buf_id;
        leaf.top_end_pos = end_pos;
        leaf.last_buf_id = buf_id;
        leaf.last_end_pos = end_pos;
        const int32_t new_split_tok = buf[end_pos - d];
        if (!PutEdge(mid_id, new_split_tok, leaf_id)) return;
        nodes_.push_back(leaf);
      }
      return;
    }

    // Matched entire edge to `child`.
    UpdateNodeStats(nodes_[child], buf_id, end_pos, next_tok);
    cur = child;
  }
}

uint64_t SuffixTrie::AddCorpus(const int32_t* tokens, uint32_t count) {
  if (!tokens || count < 2) return 0;

  // Enforce token storage cap for corpus buffers.
  uint64_t used_tok_bytes = 0;
  for (const auto& b : buffers_) used_tok_bytes += b.capacity() * sizeof(int32_t);
  const uint64_t avail_bytes =
      (max_token_storage_bytes_ > used_tok_bytes)
          ? (max_token_storage_bytes_ - used_tok_bytes)
          : 0;
  const uint32_t max_add = static_cast<uint32_t>(avail_bytes / sizeof(int32_t));
  const uint32_t take = std::min(count, max_add);
  if (take < 2) return 0;

  const uint32_t buf_id = static_cast<uint32_t>(buffers_.size());
  buffers_.emplace_back(tokens, tokens + take);
  uint64_t added = 0;
  for (uint32_t p = 0; p + 1 < take; ++p) {
    if (nodes_.size() + 2 >= max_nodes_ ||
        (edge_count_ + 4) * 10 >= static_cast<uint64_t>(max_edge_slots_) * 7) {
      break;
    }
    InsertSuffix(buf_id, p);
    added++;
  }
  stats_.corpus_tokens += take;
  stats_.indexed_tokens += added;
  stats_.trie_nodes = nodes_.size();
  stats_.memory_bytes = MemoryBytes();
  return added;
}

void SuffixTrie::AppendSessionTokens(const int32_t* tokens, uint32_t count) {
  if (!tokens || count == 0) return;

  CompactIfNeeded(count);
  auto& sess = buffers_[0];
  const uint32_t old_sz = static_cast<uint32_t>(sess.size());
  sess.insert(sess.end(), tokens, tokens + count);
  const uint32_t new_sz = static_cast<uint32_t>(sess.size());

  // Every position whose continuation (p + 1) just became known is indexed.
  if (new_sz >= 2) {
    const uint32_t start_p = (old_sz == 0) ? 0 : (old_sz - 1);
    for (uint32_t p = start_p; p + 1 < new_sz; ++p) {
      if (nodes_.size() + 2 >= max_nodes_ ||
          (edge_count_ + 4) * 10 >= static_cast<uint64_t>(max_edge_slots_) * 7) {
        CompactIfNeeded(new_sz - p);
        break;
      }
      InsertSuffix(0, p);
      stats_.indexed_tokens++;
    }
  }

  stats_.trie_nodes = nodes_.size();
  stats_.memory_bytes = MemoryBytes();
}

SuffixTrie::MatchInfo SuffixTrie::LookupLongestSuffix(
    const int32_t* rev_query, uint32_t q_len) const {
  MatchInfo best;
  if (!rev_query || q_len == 0 || nodes_.empty()) return best;

  const uint32_t lim = std::min(q_len, cfg_.max_depth);
  uint32_t cur = 0;
  while (nodes_[cur].depth < lim) {
    const uint32_t cur_depth = nodes_[cur].depth;
    const uint32_t child = FindEdge(cur, rev_query[cur_depth]);
    if (child == 0) break;

    const TrieNode& cn = nodes_[child];
    const auto& cbuf = buffers_[cn.buf_id];
    const uint32_t cmp_limit = std::min(lim, cn.depth);
    uint32_t d = cur_depth + 1;
    while (d < cmp_limit && rev_query[d] == cbuf[cn.end_pos - d]) {
      ++d;
    }
    best.node_id = child;
    best.match_len = d;
    if (d < cn.depth) {
      break;  // Partial match along compressed edge -> longest match found
    }
    cur = child;
  }
  return best;
}

double SuffixTrie::EstimateExpectedAlpha(uint32_t match_len, uint32_t k_total,
                                         double base_conf) const {
  if (k_total <= 1) return 1.0;
  const uint32_t b = std::min<uint32_t>(match_len, kLenBuckets - 1);
  const double p_emp =
      (ema_trials_by_len_[b] > 0.0)
          ? (ema_succ_by_len_[b] / ema_trials_by_len_[b])
          : 0.5;

  // Combine online uncensored geometric continuation rate p_emp with current
  // node's suffix match confidence (base_conf = top_next_count / total_count).
  const double len_factor =
      1.0 - std::exp(-0.45 * static_cast<double>(match_len));
  const double p_prior =
      std::clamp(base_conf * (0.55 + 0.45 * len_factor), 0.05, 0.985);
  const double w_emp =
      std::min(0.85, static_cast<double>(obs_by_len_[b]) / 6.0);
  const double p_step =
      std::clamp((1.0 - w_emp) * p_prior + w_emp * (p_emp * (0.35 + 0.65 * base_conf)),
                 0.05, 0.99);

  // Exact uncensored expected accepted tokens for verification batch K:
  // E[alpha(K)] = 1 + sum_{j=1}^{K-1} p_step^j
  double geom_alpha = 1.0;
  double p_pow = p_step;
  for (uint32_t j = 1; j < k_total; ++j) {
    geom_alpha += p_pow;
    p_pow *= p_step;
  }
  return std::clamp(geom_alpha, 1.0, static_cast<double>(k_total));
}

SuffixDraftProposal SuffixTrie::Propose(const int32_t* context,
                                        uint32_t context_len) {
  stats_.total_propose_calls++;
  SuffixDraftProposal prop;

  if (!cfg_.enable_speculation || cfg_.max_draft_len == 0) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  const int32_t* ctx_ptr = context;
  uint32_t ctx_len = context_len;
  if (!ctx_ptr) {
    ctx_ptr = buffers_[0].data();
    ctx_len = static_cast<uint32_t>(buffers_[0].size());
  }
  if (ctx_len < cfg_.min_match_len) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  const uint32_t q_len = std::min(ctx_len, cfg_.max_depth);
  int32_t rev_q[kMaxSuffixDepth];
  for (uint32_t d = 0; d < q_len; ++d) {
    rev_q[d] = ctx_ptr[ctx_len - 1 - d];
  }

  const MatchInfo m = LookupLongestSuffix(rev_q, q_len);
  prop.match_len = m.match_len;
  if (m.node_id == 0 || m.match_len < cfg_.min_match_len) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  const TrieNode& node = nodes_[m.node_id];
  prop.match_count = node.total_count;
  const double raw_conf =
      (node.total_count > 0)
          ? (static_cast<double>(node.top_next_count) /
             static_cast<double>(node.total_count))
          : 0.0;
  // Recency boost for unique/dominant exact matches in active coding session.
  prop.confidence = raw_conf;
  if (prop.confidence < cfg_.min_confidence) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  // Adaptive max draft length from L_match: d_cap = min(max_draft_len, floor(mult * L_match)).
  const uint32_t d_cap = std::min<uint32_t>(
      cfg_.max_draft_len,
      static_cast<uint32_t>(
          std::floor(cfg_.adaptive_mult * static_cast<double>(m.match_len))));
  if (d_cap == 0) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  // Build candidate continuation up to d_cap tokens.
  // Choose most frequent continuation (tie-broken by recency via UpdateNodeStats).
  uint32_t src_buf = (node.top_next_count > 1) ? node.top_buf_id : node.last_buf_id;
  uint32_t src_pos = (node.top_next_count > 1) ? node.top_end_pos : node.last_end_pos;
  const auto& sbuf = buffers_[src_buf];
  const uint32_t avail_slice =
      (src_pos + 1 < sbuf.size())
          ? static_cast<uint32_t>(sbuf.size() - (src_pos + 1))
          : 0;
  if (avail_slice == 0) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  int32_t cand_tokens[kMaxSuffixDraftLen];
  float cand_probs[kMaxSuffixDraftLen];
  uint32_t cand_len = 0;

  if (node.total_count == 1) {
    // Unique exact suffix match: direct O(d) continuation slice.
    cand_len = std::min(d_cap, avail_slice);
    for (uint32_t j = 0; j < cand_len; ++j) {
      cand_tokens[j] = sbuf[src_pos + 1 + j];
      cand_probs[j] = 1.0f;
    }
  } else {
    // Multi-occurrence match: follow trie transitions step-by-step for highest-
    // confidence branch, falling back to dominant slice when unique.
    int32_t rolling_rev[kMaxSuffixDepth];
    std::memcpy(rolling_rev, rev_q, sizeof(int32_t) * q_len);
    uint32_t cur_q_len = q_len;

    for (uint32_t j = 0; j < d_cap; ++j) {
      int32_t next_tok = -1;
      float tok_conf = 1.0f;
      if (j == 0) {
        next_tok = node.top_next_tok;
        tok_conf = static_cast<float>(raw_conf);
      } else {
        const MatchInfo mj = LookupLongestSuffix(rolling_rev, cur_q_len);
        if (mj.node_id != 0 && mj.match_len >= cfg_.min_match_len) {
          const TrieNode& nj = nodes_[mj.node_id];
          next_tok = (nj.top_next_count > 1)
                         ? nj.top_next_tok
                         : buffers_[nj.last_buf_id][nj.last_end_pos + 1];
          tok_conf = static_cast<float>(
              static_cast<double>(nj.top_next_count) /
              static_cast<double>(std::max<uint32_t>(1, nj.total_count)));
        } else if (j < avail_slice) {
          next_tok = sbuf[src_pos + 1 + j];
          tok_conf = static_cast<float>(raw_conf * 0.85);
        } else {
          break;
        }
      }
      cand_tokens[cand_len] = next_tok;
      cand_probs[cand_len] = std::clamp(tok_conf, 0.01f, 1.0f);
      cand_len++;

      // Shift rolling reversed context by 1 token.
      const uint32_t new_ql = std::min(cur_q_len + 1, cfg_.max_depth);
      for (uint32_t d = new_ql - 1; d >= 1; --d) {
        rolling_rev[d] = rolling_rev[d - 1];
      }
      rolling_rev[0] = next_tok;
      cur_q_len = new_ql;
    }
  }

  if (cand_len == 0) {
    stats_.k1_fallback_steps++;
    return prop;
  }

  // Stage 1 Break-Even Utility Gate (frontier_synthesis_v5.md):
  // Pick K = d + 1 in [2 .. cand_len + 1] maximizing E[alpha(K)] / alpha*_E2E(K),
  // requiring strict E[alpha(K)] > alpha*_E2E(K) * breakeven_margin.
  uint32_t best_d = 0;
  double best_gain = 1.0;
  double best_exp_alpha = 1.0;
  double best_astar = 1.0;

  for (uint32_t d = 1; d <= cand_len; ++d) {
    const uint32_t k_tot = d + 1;
    const double astar = AlphaStarE2E(k_tot);
    const double exp_a = EstimateExpectedAlpha(m.match_len, k_tot, prop.confidence);
    if (exp_a > astar * cfg_.breakeven_margin) {
      const double gain = exp_a / astar;
      if (gain > best_gain) {
        best_gain = gain;
        best_d = d;
        best_exp_alpha = exp_a;
        best_astar = astar;
      }
    }
  }

  if (best_d == 0) {
    // Expected acceptance below hardware break-even -> auto-fallback to K=1!
    stats_.k1_fallback_steps++;
    prop.draft_len = 0;
    prop.expected_alpha = 1.0;
    prop.alpha_star_e2e = 1.0;
    return prop;
  }

  prop.draft_len = best_d;
  prop.expected_alpha = best_exp_alpha;
  prop.alpha_star_e2e = best_astar;
  for (uint32_t j = 0; j < best_d; ++j) {
    prop.tokens[j] = cand_tokens[j];
    prop.token_probs[j] = cand_probs[j];
  }
  stats_.spec_active_steps++;
  stats_.total_drafted_tokens += best_d;
  return prop;
}

uint32_t SuffixTrie::MidLayerTruncate(uint32_t k_cur, uint32_t match_len,
                                      const uint32_t* marginal_cold_misses) {
  if (k_cur <= 1 || !marginal_cold_misses) return k_cur;
  const uint32_t budget = (match_len >= 6) ? cfg_.mid_layer_cold_budget_high
                                           : cfg_.mid_layer_cold_budget_low;
  uint32_t new_k = 1;
  for (uint32_t k = 1; k < k_cur; ++k) {
    if (marginal_cold_misses[k] <= budget) {
      new_k = k + 1;
    } else {
      stats_.mid_layer_truncations++;
      break;
    }
  }
  return new_k;
}

void SuffixTrie::ObserveVerification(uint32_t match_len, uint32_t drafted_len,
                                     uint32_t accepted_draft_len,
                                     uint32_t emitted_len) {
  stats_.total_verify_steps++;
  stats_.total_accepted_draft_tokens += accepted_draft_len;
  stats_.total_emitted_tokens += emitted_len;

  if (drafted_len > 0) {
    const uint32_t b = std::min<uint32_t>(match_len, kLenBuckets - 1);
    // Exact right-censored geometric sufficient statistics:
    //   - If accepted_draft_len < drafted_len: observed `acc` hits + 1 miss.
    //   - If accepted_draft_len == drafted_len: right-censored (`acc` hits, 0 misses).
    const double succ = static_cast<double>(accepted_draft_len);
    const double trials = (accepted_draft_len < drafted_len)
                              ? static_cast<double>(accepted_draft_len + 1)
                              : static_cast<double>(drafted_len);
    constexpr double kDecay = 0.92;
    ema_succ_by_len_[b] = ema_succ_by_len_[b] * kDecay + succ;
    ema_trials_by_len_[b] = ema_trials_by_len_[b] * kDecay + trials;
    obs_by_len_[b]++;
  }
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI wrappers
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_suffix_create(uint32_t max_depth, uint32_t max_draft_len,
                         uint32_t min_match_len, double adaptive_mult,
                         double breakeven_margin, double min_confidence,
                         uint64_t max_memory_bytes,
                         uint32_t mid_cold_budget_low,
                         uint32_t mid_cold_budget_high, int enable_speculation,
                         int use_repo_curve) {
  nc16::SuffixConfig cfg;
  cfg.max_depth = max_depth;
  cfg.max_draft_len = max_draft_len;
  cfg.min_match_len = min_match_len;
  cfg.adaptive_mult = adaptive_mult;
  cfg.breakeven_margin = breakeven_margin;
  cfg.min_confidence = min_confidence;
  cfg.max_memory_bytes = max_memory_bytes;
  cfg.mid_layer_cold_budget_low = mid_cold_budget_low;
  cfg.mid_layer_cold_budget_high = mid_cold_budget_high;
  cfg.enable_speculation = (enable_speculation != 0);
  cfg.use_repo_curve = (use_repo_curve != 0);
  return new nc16::SuffixTrie(cfg);
}

void nc16_suffix_destroy(void* handle) {
  delete static_cast<nc16::SuffixTrie*>(handle);
}

void nc16_suffix_reset(void* handle, int clear_corpus) {
  if (!handle) return;
  static_cast<nc16::SuffixTrie*>(handle)->Reset(clear_corpus != 0);
}

void nc16_suffix_set_enabled(void* handle, int enabled) {
  if (!handle) return;
  static_cast<nc16::SuffixTrie*>(handle)->SetEnabled(enabled != 0);
}

void nc16_suffix_set_breakeven_curve(void* handle, const uint32_t* k_vals,
                                     const double* m_cold_mib,
                                     const double* alpha_star_e2e,
                                     uint32_t count) {
  if (!handle || !k_vals || !m_cold_mib || !alpha_star_e2e || count == 0) return;
  std::vector<nc16::BreakEvenPoint> curve;
  curve.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    nc16::BreakEvenPoint pt;
    pt.k = k_vals[i];
    pt.m_cold_mib = m_cold_mib[i];
    pt.alpha_star_e2e = alpha_star_e2e[i];
    curve.push_back(pt);
  }
  static_cast<nc16::SuffixTrie*>(handle)->SetBreakEvenCurve(curve);
}

double nc16_suffix_alpha_star_e2e(void* handle, uint32_t k_total) {
  if (!handle) return 1.0;
  return static_cast<nc16::SuffixTrie*>(handle)->AlphaStarE2E(k_total);
}

double nc16_suffix_m_cold_mib(void* handle, uint32_t k_total) {
  if (!handle) return 0.0;
  return static_cast<nc16::SuffixTrie*>(handle)->MColdMiB(k_total);
}

uint64_t nc16_suffix_add_corpus(void* handle, const int32_t* tokens,
                                uint32_t count) {
  if (!handle) return 0;
  return static_cast<nc16::SuffixTrie*>(handle)->AddCorpus(tokens, count);
}

void nc16_suffix_append_session(void* handle, const int32_t* tokens,
                                uint32_t count) {
  if (!handle) return;
  static_cast<nc16::SuffixTrie*>(handle)->AppendSessionTokens(tokens, count);
}

uint32_t nc16_suffix_propose(void* handle, const int32_t* context,
                             uint32_t context_len, int32_t* out_tokens,
                             float* out_probs, uint32_t* out_match_len,
                             uint32_t* out_match_count, double* out_confidence,
                             double* out_expected_alpha,
                             double* out_alpha_star_e2e) {
  if (!handle) return 0;
  nc16::SuffixDraftProposal prop =
      static_cast<nc16::SuffixTrie*>(handle)->Propose(context, context_len);
  if (out_tokens && prop.draft_len > 0) {
    std::memcpy(out_tokens, prop.tokens, sizeof(int32_t) * prop.draft_len);
  }
  if (out_probs && prop.draft_len > 0) {
    std::memcpy(out_probs, prop.token_probs, sizeof(float) * prop.draft_len);
  }
  if (out_match_len) *out_match_len = prop.match_len;
  if (out_match_count) *out_match_count = prop.match_count;
  if (out_confidence) *out_confidence = prop.confidence;
  if (out_expected_alpha) *out_expected_alpha = prop.expected_alpha;
  if (out_alpha_star_e2e) *out_alpha_star_e2e = prop.alpha_star_e2e;
  return prop.draft_len;
}

uint32_t nc16_suffix_mid_layer_truncate(void* handle, uint32_t k_cur,
                                        uint32_t match_len,
                                        const uint32_t* marginal_cold_misses) {
  if (!handle) return k_cur;
  return static_cast<nc16::SuffixTrie*>(handle)->MidLayerTruncate(
      k_cur, match_len, marginal_cold_misses);
}

void nc16_suffix_observe(void* handle, uint32_t match_len,
                         uint32_t drafted_len, uint32_t accepted_draft_len,
                         uint32_t emitted_len) {
  if (!handle) return;
  static_cast<nc16::SuffixTrie*>(handle)->ObserveVerification(
      match_len, drafted_len, accepted_draft_len, emitted_len);
}

void nc16_suffix_stats(void* handle, uint64_t* out_propose_calls,
                       uint64_t* out_spec_steps, uint64_t* out_k1_fallbacks,
                       uint64_t* out_total_drafted,
                       uint64_t* out_total_accepted_draft,
                       uint64_t* out_total_emitted,
                       uint64_t* out_verify_steps,
                       uint64_t* out_mid_truncations,
                       uint64_t* out_memory_bytes,
                       uint64_t* out_indexed_tokens,
                       uint64_t* out_corpus_tokens, uint64_t* out_trie_nodes,
                       uint64_t* out_evictions) {
  if (!handle) return;
  auto* trie = static_cast<nc16::SuffixTrie*>(handle);
  const auto& s = trie->Stats();
  if (out_propose_calls) *out_propose_calls = s.total_propose_calls;
  if (out_spec_steps) *out_spec_steps = s.spec_active_steps;
  if (out_k1_fallbacks) *out_k1_fallbacks = s.k1_fallback_steps;
  if (out_total_drafted) *out_total_drafted = s.total_drafted_tokens;
  if (out_total_accepted_draft)
    *out_total_accepted_draft = s.total_accepted_draft_tokens;
  if (out_total_emitted) *out_total_emitted = s.total_emitted_tokens;
  if (out_verify_steps) *out_verify_steps = s.total_verify_steps;
  if (out_mid_truncations) *out_mid_truncations = s.mid_layer_truncations;
  if (out_memory_bytes) *out_memory_bytes = trie->MemoryBytes();
  if (out_indexed_tokens) *out_indexed_tokens = s.indexed_tokens;
  if (out_corpus_tokens) *out_corpus_tokens = s.corpus_tokens;
  if (out_trie_nodes) *out_trie_nodes = s.trie_nodes;
  if (out_evictions) *out_evictions = s.evictions;
}

void* nc16_rng_create(uint64_t seed) { return new nc16::ExactRng(seed); }

void nc16_rng_destroy(void* rng) { delete static_cast<nc16::ExactRng*>(rng); }

void nc16_rng_seed(void* rng, uint64_t seed) {
  if (!rng) return;
  static_cast<nc16::ExactRng*>(rng)->Seed(seed);
}

void nc16_rng_save_state(void* rng, uint64_t out_state[4]) {
  if (!rng || !out_state) return;
  nc16::RngState st = static_cast<nc16::ExactRng*>(rng)->SaveState();
  std::memcpy(out_state, st.s, sizeof(st.s));
}

void nc16_rng_restore_state(void* rng, const uint64_t state[4]) {
  if (!rng || !state) return;
  nc16::RngState st;
  std::memcpy(st.s, state, sizeof(st.s));
  static_cast<nc16::ExactRng*>(rng)->RestoreState(st);
}

double nc16_rng_uniform01(void* rng) {
  if (!rng) return 0.0;
  return static_cast<nc16::ExactRng*>(rng)->NextUniform01();
}

int32_t nc16_rng_sample_categorical(void* rng, const float* probs,
                                    uint32_t vocab_size) {
  if (!rng) return 0;
  return static_cast<nc16::ExactRng*>(rng)->SampleCategorical(probs, vocab_size);
}

void nc16_compute_target_probs(const float* logits, uint32_t vocab_size,
                               float temperature, uint32_t top_k, float top_p,
                               float min_p, float* out_probs) {
  nc16::ComputeTargetProbs(logits, vocab_size, temperature, top_k, top_p, min_p,
                           out_probs);
}

uint32_t nc16_verify_greedy(const int32_t* draft_tokens, uint32_t draft_len,
                            const float* target_logits_flat,
                            uint32_t vocab_size, int32_t* out_emitted_tokens,
                            uint32_t* out_accepted_draft_count) {
  nc16::VerifyResult r = nc16::VerifyGreedyExact(draft_tokens, draft_len,
                                                 target_logits_flat, vocab_size);
  if (out_emitted_tokens && r.emitted_count > 0) {
    std::memcpy(out_emitted_tokens, r.emitted_tokens,
                sizeof(int32_t) * r.emitted_count);
  }
  if (out_accepted_draft_count) {
    *out_accepted_draft_count = r.accepted_draft_count;
  }
  return r.emitted_count;
}

uint32_t nc16_verify_stochastic(const int32_t* draft_tokens,
                                const float* draft_probs, uint32_t draft_len,
                                const float* target_probs_flat,
                                uint32_t vocab_size, void* rng_handle,
                                const float* draft_dist_flat,
                                int32_t* out_emitted_tokens,
                                uint32_t* out_accepted_draft_count) {
  if (!rng_handle) return 0;
  auto* rng = static_cast<nc16::ExactRng*>(rng_handle);
  nc16::VerifyResult r = nc16::VerifyStochasticLeviathan(
      draft_tokens, draft_probs, draft_len, target_probs_flat, vocab_size, rng,
      draft_dist_flat);
  if (out_emitted_tokens && r.emitted_count > 0) {
    std::memcpy(out_emitted_tokens, r.emitted_tokens,
                sizeof(int32_t) * r.emitted_count);
  }
  if (out_accepted_draft_count) {
    *out_accepted_draft_count = r.accepted_draft_count;
  }
  return r.emitted_count;
}

}  // extern "C"
