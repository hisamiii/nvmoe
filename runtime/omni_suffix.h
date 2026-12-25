// Copyright 2026 NemoChonk-16G Contributors
// C++20 OmniSuffix-2026: Frontier Bit-Exact Training-Free Speculative Engine
// Successor to #878 SuffixDecoding for <= 16.00 GiB NVMe-MoE (NemoChonk-Nano-95B).
//
// Synthesizes 5 primary-verified 2025-2026 breakthroughs (0 MiB model weights,
// strictly bounded <= 32 MiB CPU RAM, < 30 us/step CPU latency, 100% bit-exact):
//   1. Dual Recency-First Blumer Suffix Automaton (Session + Repo Corpus)
//      [SAM-Decoding arXiv:2411.10666 + Recency & Restraint arXiv:2611.19455]
//   2. Live Prompt-to-Reply Rename-Bijection Canonicalizer (>= 2-vote confirmed
//      multi-token identifier renames: old_span <-> new_span, 0 false positives)
//   3. Escape-Calibrated Multi-Order PPM-C + RECAP Memory (orders 1..4 + optional
//      target top-k logit recycling) [LZP/LZM arXiv:2611.01874 + RECAP arXiv:2611.05894]
//   4. Online Right-Censored Geometric MLE + Calibrated NC16-v5 Dinkelbach K*
//      + Cascade Utility Safety Guard [CalTree-LR arXiv:2612.31111 + Cascade 2506.20675]
//   5. Cumulative SpecFit + HybridSpec Probability-Aware Mid-Layer Causal Prefix
//      Truncation + H-OPT Decoupled D>V Horizon Cold-Expert Prefetch Hints
//      [SpecFit arXiv:2610.15417 + HybridSpec arXiv:2611.04055 + H-OPT arXiv:2612.35846]

#ifndef NC16_RUNTIME_OMNI_SUFFIX_H_
#define NC16_RUNTIME_OMNI_SUFFIX_H_

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <vector>

#include "suffix_trie.h"

namespace nc16 {

constexpr uint32_t kMaxOmniDraftLen = 32;
constexpr uint32_t kMaxOmniHorizonLen = 8;
constexpr uint32_t kMaxRenameSpanLen = 6;
constexpr uint32_t kMaxConfirmedRenames = 16;
constexpr uint32_t kHoptPrefetchLayers = 6;  // M00..M05 (r=0.406, 64.4% cold prec)

enum class OmniDraftSource : uint8_t {
  kNone = 0,
  kExactSessionSam = 1,
  kExactCorpusSam = 2,
  kRenameCanonicalSam = 3,
  kPpmRecap = 4,
};

struct OmniConfig {
  uint32_t max_draft_len = 16;          // Maximum drafted tokens d (K = d + 1 <= 33)
  uint32_t min_sam_match_len = 4;       // Minimum exact SAM match length
  uint32_t max_ppm_rollout = 4;         // Max multi-step PPM-C / RECAP rollout
  double adaptive_mult = 2.0;           // Max draft len cap = floor(mult * L_match)
  double breakeven_margin = 1.025;      // Strict safety margin over alpha*_E2E(K)
  double ppm_min_prob = 0.62;           // Minimum PPM-C escape probability
  double ppm_min_support = 2.0;         // Minimum context support for PPM-C
  uint64_t max_memory_bytes = 32ULL * 1024 * 1024;  // Hard <= 32 MiB CPU RAM cap
  bool enable_speculation = true;       // Toggleable opt-in; false => pure K=1
  bool enable_ppm_recap = true;         // Tier 3: escape-calibrated PPM-C + RECAP
  bool enable_rename_bijection = true;  // Tier 2: prompt-to-reply rename bijection
  bool enable_hopt_prefetch = true;     // Tier 5b: decoupled D>V tok_id->M00..M05 table
  bool use_repo_curve = false;          // false=decode_28l, true=warm_repo_prefill
  uint32_t cache_slots = 3650;          // 3403 (conservative wired) or 3650 (warm v5)
  double slab_mean_mib = 2.8222;        // Real live NC16-v5 mean slab size
  double mean_cold_slabs_per_layer = 1.60;  // Steady-state Dual-EMA+RLS misses/layer
  double mid_layer_safety = 0.92;       // SpecFit cumulative mid-layer gate factor
};

struct OmniDraftProposal {
  uint32_t draft_len = 0;         // 0 => pure K=1 fallback
  uint32_t match_len = 0;         // Exact or canonicalized match length (or PPM len)
  uint32_t horizon_len = 0;       // H-OPT decoupled lookahead D >= draft_len (<= 8)
  OmniDraftSource source = OmniDraftSource::kNone;
  double expected_alpha = 1.0;    // Calibrated E[alpha(K)]
  double alpha_star_e2e = 1.0;    // Hardware break-even alpha*_E2E(K)
  int32_t tokens[kMaxOmniDraftLen] = {};
  float step_probs[kMaxOmniDraftLen] = {};  // Conditional calibrated p_hat(j)
  float path_probs[kMaxOmniDraftLen] = {};  // Cumulative P_path(j) = prod_{i<=j} p_hat(i)
  int32_t horizon_tokens[kMaxOmniHorizonLen] = {};  // H-OPT D>V prefetch tokens
};

struct OmniStats {
  uint64_t total_propose_calls = 0;
  uint64_t spec_active_steps = 0;
  uint64_t k1_fallback_steps = 0;
  uint64_t source_counts[5] = {};  // Indexed by OmniDraftSource
  uint64_t total_drafted_tokens = 0;
  uint64_t total_accepted_draft_tokens = 0;
  uint64_t total_emitted_tokens = 0;
  uint64_t total_verify_steps = 0;
  uint64_t confirmed_renames = 0;
  uint64_t cascade_cooldowns = 0;
  uint64_t mid_layer_truncations = 0;
  uint64_t memory_bytes = 0;
  uint64_t session_tokens = 0;
  uint64_t corpus_tokens = 0;
  uint64_t sam_states = 0;
  uint64_t compactions = 0;
};

// Calibrated real NC16-v5 + #884 K=1/4/8/16 GPU verify break-even curves.
std::vector<BreakEvenPoint> DefaultNc16V5Decode3403Curve();
std::vector<BreakEvenPoint> DefaultNc16V5Decode3650Curve();
std::vector<BreakEvenPoint> DefaultNc16V5WarmRepo3403Curve();
std::vector<BreakEvenPoint> DefaultNc16V5WarmRepo3650Curve();

// O(1) amortized bounded Blumer Suffix Automaton with exact recency tracking
// (both last_pos and strictly-prior prev_pos so dynamic self-SAM finds prior matches).
class CompactSAM {
 public:
  struct MatchResult {
    uint32_t match_len = 0;
    int32_t end_pos = -1;
    uint32_t count = 0;
    uint32_t distinct_next = 0;
  };

  CompactSAM() = default;
  void Configure(uint64_t max_bytes);
  void Reset();

  bool ExtendToken(int32_t tok);
  uint32_t ExtendMany(const int32_t* tokens, uint32_t count);

  MatchResult MatchTail(const int32_t* query, uint32_t query_len,
                        bool exclude_self) const;

  const std::vector<int32_t>& Tokens() const { return tokens_; }
  uint32_t StateCount() const { return static_cast<uint32_t>(states_.size()); }
  bool NearCapacity(uint32_t incoming) const;
  uint64_t MemoryBytes() const;

 private:
  struct SamState {
    int32_t link = -1;
    uint32_t len = 0;
    int32_t last_pos = -1;
    int32_t prev_pos = -1;
    uint32_t count = 0;
    uint32_t n_out = 0;
  };

  struct EdgeSlot {
    uint64_t key = 0;    // (uint64_t(state) << 32) | uint32_t(tok)
    uint32_t next = 0;   // 0 = empty (state 0 is root and never a transition target)
    uint32_t pad = 0;
  };

  static inline uint64_t MakeKey(uint32_t st, int32_t tok) {
    return (static_cast<uint64_t>(st) << 32) | static_cast<uint32_t>(tok);
  }

  uint32_t FindEdge(uint32_t st, int32_t tok) const;
  bool PutEdge(uint32_t st, int32_t tok, uint32_t next_st);
  bool GrowEdges();
  bool CloneEdges(uint32_t src_st, uint32_t dst_st);

  std::vector<int32_t> tokens_;
  std::vector<SamState> states_;
  std::vector<EdgeSlot> edges_;
  // Small per-state adjacency ring/overflow to make CloneEdges O(deg) instead of O(|edges|)!
  struct OutListHead {
    uint32_t head = 0xFFFFFFFFU;
  };
  struct OutNode {
    int32_t tok = 0;
    uint32_t next_st = 0;
    uint32_t next_node = 0xFFFFFFFFU;
  };
  std::vector<OutListHead> out_heads_;
  std::vector<OutNode> out_nodes_;

  uint32_t edge_count_ = 0;
  uint32_t edge_mask_ = 0;
  uint32_t last_state_ = 0;

  uint32_t max_tokens_ = 0;
  uint32_t max_states_ = 0;
  uint32_t max_edge_slots_ = 0;
  uint32_t max_out_nodes_ = 0;
};

// Bounded open-addressed Multi-Order PPM-C + RECAP context table (orders 1..4).
class CompactPpmRecap {
 public:
  struct PredResult {
    int32_t tok = -1;
    double prob = 0.0;
    double support = 0.0;
    uint32_t distinct = 0;
  };

  void Configure(uint64_t max_bytes);
  void Reset(bool clear_persistent = false);

  void Update(uint64_t ctx_hash, int32_t next_tok, float weight, float decay = 1.0f);
  void UpdateTopK(uint64_t ctx_hash, const int32_t* toks, const float* probs,
                  uint32_t k, float scale_weight);
  PredResult QueryPpmC(uint64_t ctx_hash, double discount, double min_support) const;

  uint64_t MemoryBytes() const;

 private:
  static constexpr uint32_t kTopSlots = 4;

  struct Bucket {
    uint64_t key = 0;  // 0 = empty
    int32_t toks[kTopSlots] = {-1, -1, -1, -1};
    float weights[kTopSlots] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total_weight = 0.0f;
    uint16_t distinct = 0;
    uint16_t flags = 0;  // bit 0: persistent M1 across requests
  };

  Bucket* FindOrInsert(uint64_t key, bool persistent);
  const Bucket* Find(uint64_t key) const;

  std::vector<Bucket> table_;
  uint32_t mask_ = 0;
  uint32_t used_ = 0;
};

// Compact < 4 MiB H-OPT online tok_id -> M00..M05 routing prior table
// (64.4% exact cold-miss precision on real hotcold_28L_decode.npz).
class HoptRoutingPrior {
 public:
  void Configure(uint64_t max_bytes);
  void Reset();

  void ObserveTokenRouting(int32_t tok_id, uint32_t layer_idx,
                           const int32_t* active_experts, uint32_t topk);
  // Predicts up to max_out expert IDs for (tok_id, layer_idx), skipping any
  // expert where resident_mask[e] != 0 if resident_mask != nullptr.
  uint32_t PredictColdExperts(int32_t tok_id, uint32_t layer_idx,
                              const uint8_t* resident_mask,
                              int32_t* out_experts, uint32_t max_out) const;
  uint64_t MemoryBytes() const;

 private:
  static constexpr uint32_t kTrackedExps = 12;
  struct Entry {
    uint64_t key = 0;  // (layer_idx+1) << 32 | uint32_t(tok_id), 0=empty
    int16_t exps[kTrackedExps] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    uint16_t cnts[kTrackedExps] = {};
  };
  std::vector<Entry> table_;
  uint32_t mask_ = 0;
};

class OmniSuffixEngine {
 public:
  explicit OmniSuffixEngine(const OmniConfig& cfg = OmniConfig{});

  void Reset(bool clear_corpus = false, bool clear_persistent_recap = false);
  void SetEnabled(bool enabled) { cfg_.enable_speculation = enabled; }
  bool IsEnabled() const { return cfg_.enable_speculation; }

  void SetBreakEvenCurve(const std::vector<BreakEvenPoint>& curve);
  double AlphaStarE2E(uint32_t k_total) const;
  double MColdMiB(uint32_t k_total) const;
  double StepTimeMs(uint32_t k_total) const;

  // Add static repo corpus buffer (indexed into Corpus SAM + Corpus PPM orders 2..3).
  uint64_t AddCorpus(const int32_t* tokens, uint32_t count);

  // Append prompt or generated session tokens.
  // Passing is_prompt=true marks the prompt/reply boundary for zero-FP rename discovery.
  void AppendSessionTokens(const int32_t* tokens, uint32_t count,
                           bool is_prompt = false);

  // Optional RECAP (arXiv:2611.05894) target top-k logit recycling hook.
  void ObserveTargetTopK(const int32_t* context, uint32_t context_len,
                         const int32_t* topk_tokens, const float* topk_probs,
                         uint32_t k);

  // Propose calibrated speculative draft (or draft_len=0 -> pure K=1) + H-OPT horizon.
  OmniDraftProposal Propose();

  // Stage 2: Cumulative SpecFit + HybridSpec probability-aware mid-layer causal prefix
  // truncation BEFORE io_uring SSD submission at layer `layer_idx` in [0..n_layers-1].
  // Updates `cum_cold_slabs[0..k_cur-1]` in place and returns k_new in [1, k_cur].
  uint32_t MidLayerTruncateSpecFit(uint32_t layer_idx, uint32_t n_layers,
                                   uint32_t k_cur, const float* path_probs,
                                   const uint32_t* marginal_cold_misses,
                                   double* cum_cold_slabs);

  // Record exact verification outcome (updates per-source online geometric MLE & Cascade guard).
  void ObserveVerification(OmniDraftSource source, uint32_t match_len,
                           uint32_t drafted_len, uint32_t accepted_draft_len,
                           uint32_t emitted_len);

  // H-OPT routing prior hooks (M00..M05).
  void ObserveLayerRouting(int32_t tok_id, uint32_t layer_idx,
                           const int32_t* active_experts, uint32_t topk);
  uint32_t PredictHorizonColdExperts(const int32_t* horizon_tokens,
                                     uint32_t horizon_len, uint32_t layer_idx,
                                     const uint8_t* resident_mask,
                                     int32_t* out_experts,
                                     uint32_t max_out) const;

  uint64_t MemoryBytes() const;
  const OmniConfig& Config() const { return cfg_; }
  const OmniStats& Stats() const { return stats_; }

 private:
  struct TokenSpan {
    uint8_t len = 0;
    int32_t toks[kMaxRenameSpanLen] = {};

    bool operator==(const TokenSpan& o) const {
      if (len != o.len) return false;
      for (uint8_t i = 0; i < len; ++i) {
        if (toks[i] != o.toks[i]) return false;
      }
      return true;
    }
  };

  struct RenamePair {
    TokenSpan old_span;
    TokenSpan new_span;
  };

  struct AnchorBucket {
    uint64_t key = 0;  // 0 = empty
    uint8_t count = 0;
    int32_t pos[12] = {};
  };

  struct VoteSlot {
    uint64_t key = 0;
    int32_t last_pos = -9999;
    uint16_t votes = 0;
  };

  static constexpr uint32_t kMaxBuckets = 16;

  void InitSubsystems();
  void CompactSessionIfNeeded(uint32_t incoming);
  void InsertLeft3Anchor(uint64_t l3_hash, int32_t pos);
  void TryDiscoverRename();

  uint32_t CanonicalizeTail(const int32_t* tail, uint32_t len,
                            int32_t* out_canon, uint32_t max_out) const;
  uint32_t TranslateDraft(const int32_t* raw, uint32_t len,
                          int32_t* out_trans, uint32_t max_out) const;

  double GetOnlineP(uint32_t src_idx, uint32_t bucket, double base_p) const;
  void InitOnlinePriors();

  uint32_t RolloutPpmC(int32_t* out_toks, float* out_probs, uint32_t max_d) const;

  OmniConfig cfg_;
  std::vector<BreakEvenPoint> curve_;

  CompactSAM sess_sam_;
  CompactSAM corp_sam_;
  CompactPpmRecap sess_ppm_;
  CompactPpmRecap corp_ppm_;
  HoptRoutingPrior hopt_prior_;

  // Prompt-to-reply rename discovery structures (< 512 KiB fixed cap)
  std::vector<AnchorBucket> left3_anchors_;
  uint32_t anchor_mask_ = 0;
  std::vector<VoteSlot> rename_votes_;
  uint32_t vote_mask_ = 0;
  std::vector<RenamePair> confirmed_renames_;
  uint32_t prompt_len_ = 0;

  // Online right-censored geometric MLE per (src in 0..3, bucket in 0..15)
  std::array<std::array<double, kMaxBuckets>, 4> ema_succ_ = {};
  std::array<std::array<double, kMaxBuckets>, 4> ema_trials_ = {};
  std::array<std::array<uint64_t, kMaxBuckets>, 4> obs_cnt_ = {};

  // Cascade online safety utility monitor
  double cascade_u_tok_ = 4.0;
  double cascade_u_astar_ = 4.0;
  uint32_t cascade_cooldown_ = 0;

  OmniStats stats_;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/omni_suffix.py)
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_omni_create(uint32_t max_draft_len, uint32_t min_sam_match_len,
                       uint32_t max_ppm_rollout, double adaptive_mult,
                       double breakeven_margin, double ppm_min_prob,
                       uint64_t max_memory_bytes, int enable_speculation,
                       int enable_ppm_recap, int enable_rename_bijection,
                       int enable_hopt_prefetch, int use_repo_curve,
                       uint32_t cache_slots);
void nc16_omni_destroy(void* handle);
void nc16_omni_reset(void* handle, int clear_corpus, int clear_persistent_recap);
void nc16_omni_set_enabled(void* handle, int enabled);
void nc16_omni_set_breakeven_curve(void* handle, const uint32_t* k_vals,
                                   const double* m_cold_mib,
                                   const double* alpha_star_e2e,
                                   const double* t_step_ms, uint32_t count);
double nc16_omni_alpha_star_e2e(void* handle, uint32_t k_total);
double nc16_omni_m_cold_mib(void* handle, uint32_t k_total);
double nc16_omni_step_time_ms(void* handle, uint32_t k_total);

uint64_t nc16_omni_add_corpus(void* handle, const int32_t* tokens, uint32_t count);
void nc16_omni_append_session(void* handle, const int32_t* tokens,
                              uint32_t count, int is_prompt);
void nc16_omni_observe_topk(void* handle, const int32_t* context,
                            uint32_t context_len, const int32_t* topk_tokens,
                            const float* topk_probs, uint32_t k);

uint32_t nc16_omni_propose(void* handle, int32_t* out_tokens,
                           float* out_step_probs, float* out_path_probs,
                           int32_t* out_horizon_tokens,
                           uint32_t* out_horizon_len, uint32_t* out_match_len,
                           uint8_t* out_source, double* out_expected_alpha,
                           double* out_alpha_star_e2e);

uint32_t nc16_omni_mid_layer_truncate(void* handle, uint32_t layer_idx,
                                      uint32_t n_layers, uint32_t k_cur,
                                      const float* path_probs,
                                      const uint32_t* marginal_cold_misses,
                                      double* cum_cold_slabs);

void nc16_omni_observe(void* handle, uint8_t source, uint32_t match_len,
                       uint32_t drafted_len, uint32_t accepted_draft_len,
                       uint32_t emitted_len);

void nc16_omni_observe_routing(void* handle, int32_t tok_id, uint32_t layer_idx,
                               const int32_t* active_experts, uint32_t topk);
uint32_t nc16_omni_predict_horizon_cold(void* handle,
                                        const int32_t* horizon_tokens,
                                        uint32_t horizon_len,
                                        uint32_t layer_idx,
                                        const uint8_t* resident_mask,
                                        int32_t* out_experts, uint32_t max_out);

void nc16_omni_stats(void* handle, uint64_t* out_propose_calls,
                     uint64_t* out_spec_steps, uint64_t* out_k1_fallbacks,
                     uint64_t* out_source_counts_5, uint64_t* out_total_drafted,
                     uint64_t* out_total_accepted_draft,
                     uint64_t* out_total_emitted, uint64_t* out_verify_steps,
                     uint64_t* out_confirmed_renames,
                     uint64_t* out_cascade_cooldowns,
                     uint64_t* out_mid_truncations, uint64_t* out_memory_bytes,
                     uint64_t* out_session_tokens, uint64_t* out_corpus_tokens,
                     uint64_t* out_sam_states, uint64_t* out_compactions);

}  // extern "C"

#endif  // NC16_RUNTIME_OMNI_SUFFIX_H_
