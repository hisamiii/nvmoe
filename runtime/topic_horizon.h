// Copyright 2026 NemoChonk-16G Contributors
// Topic-horizon eviction head (board #984): a compact int8 MLP that predicts,
// from the current MoE latent, which (layer, expert) pairs the router will use
// in the MEDIUM future window [t+LO .. t+HI] (default 17..256 tokens).
//
// Why this horizon: results/BELADY_CACHE_HACKS_REPORT.md (feat/belady-cache-
// hacks) proved that 54% of the Dual-EMA+RLS false evictions kill Belady-
// resident experts reused 17-256 tokens later, a range the RLS predictor
// (horizon 16, gamma 0.60) and the dual EMA half-lives (4/24 tok) cannot see.
// The head gives the existing eviction rule a causal estimate for exactly that
// blind spot.
//
// Model (per token, one shared trunk, layer-conditioned output):
//   x[l]     = [ h_lat[l] (768) , slow causal EMA of h_lat[l] (768) ]
//   z[l]     = relu(int8_dot(W1, x[l]) + b1)                     1536 -> 128
//   logit[l] = int8_dot(W2, z[l]) + b2[l]                        128 -> 512
//   phat[l,e]= sigmoid(logit[l,e])          P(use in [t+LO .. t+HI])
// int8 symmetric per-row weights with float32 scales, int8 per-sample
// activations, int32 accumulators. Full RAM: ~0.45 MiB (weights + EMA state +
// the 28x512 score buffer), i.e. ONE 2.8222 MiB expert slot, which the replay
// bench subtracts from the cache budget so reported gains are net.
//
// Causality: x[l] uses only this token's latent and past EMAs; scores are
// consumed from the NEXT token boundary on, because a whole-token head cannot
// see all 28 layer latents before token t's own layer-0 eviction decision.
// SetTopicHorizonScores is therefore called with scores computed at t-1.

#ifndef NC16_RUNTIME_TOPIC_HORIZON_H_
#define NC16_RUNTIME_TOPIC_HORIZON_H_

#include <stdint.h>

#include <string>
#include <vector>

namespace nc16 {

struct TopicHorizonConfig {
  uint32_t hid = 128;          // hidden width of the trunk
  uint32_t latent_dim = 768;   // engine expert_latent_dim
  uint32_t n_layers = 28;      // MoE layers
  uint32_t n_experts = 512;    // experts per MoE layer
  uint32_t stride_tok = 8;     // recompute the MLP every S tokens (1 = always)
  double ema_half_life_tok = 48.0;  // slow topic EMA half-life
};

class TopicHorizonHead {
 public:
  explicit TopicHorizonHead(const TopicHorizonConfig& cfg);

  // Loads the int8 blob written by tests/topic_horizon_train.py
  // ("THHD0001" magic + int32 shape header + W1/s1/b1/W2/s2/b2). Returns
  // false on magic/shape mismatch, leaving the head unusable (has_scores()
  // stays false, ObserveToken becomes a no-op).
  bool LoadWeights(const std::string& path);
  bool Loaded() const { return loaded_; }

  // Feeds one token's per-layer latents ([n_layers * latent_dim], layer-major,
  // the bf16-rounded h_lat the router consumed) into the causal EMA state and,
  // every stride_tok tokens, recomputes all 28x512 occupancy probabilities.
  // Zero GPU work, no allocation, no SSD traffic.
  void ObserveToken(int64_t tok, const float* h_lat_layers);

  // Last computed probabilities, [n_layers * n_experts] float32, indexed by
  // layer * n_experts + expert (the UnifiedExpertCache item_exp_ layout).
  const float* scores() const { return phat_.data(); }
  bool has_scores() const { return has_scores_; }

  // Exact resident bytes: weights + EMA state + score buffer + scratch.
  uint64_t RamBytes() const;
  uint64_t WeightBytes() const { return weight_bytes_; }
  uint64_t ScoredTokens() const { return scored_tokens_; }
  const TopicHorizonConfig& Config() const { return cfg_; }

 private:
  void Forward();

  TopicHorizonConfig cfg_;
  bool loaded_ = false;
  bool has_scores_ = false;
  uint64_t weight_bytes_ = 0;
  uint64_t scored_tokens_ = 0;
  int64_t last_scored_tok_ = -1;

  std::vector<int8_t> w1_;   // [hid][in_dim]
  std::vector<float> s1_;    // [hid]
  std::vector<float> b1_;    // [hid]
  std::vector<int8_t> w2_;   // [n_experts][hid]
  std::vector<float> s2_;    // [n_experts]
  std::vector<float> b2_;    // [n_layers][n_experts]

  std::vector<float> ema_;   // [n_layers][latent_dim] slow causal EMA
  std::vector<float> ema_last_;  // [n_layers][latent_dim] last observed latent
  std::vector<float> phat_;  // [n_layers][n_experts]
  std::vector<float> xf_;    // [in_dim] scratch
  std::vector<int8_t> xq_;   // [in_dim] scratch
  std::vector<int8_t> zq_;   // [hid] scratch
  std::vector<float> zf_;    // [hid] scratch
  std::vector<float> sig_;   // sigmoid lookup table (4096 entries, 16 KiB)
};

}  // namespace nc16

#endif  // NC16_RUNTIME_TOPIC_HORIZON_H_
