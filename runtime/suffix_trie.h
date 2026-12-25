// Copyright 2026 NemoChonk-16G Contributors
// C++20 Cache-Aware Zero-Weight SuffixDecoding Engine (0 MiB model weight RAM,
// strictly bounded CPU trie <= 32 MiB, < 50 us/step lookup & update, 100%
// mathematically bit-exact greedy & Leviathan stochastic verification with
// exact PRNG state checkpoint/rollback).
//
// Calibrated directly against results/frontier_synthesis_v5.md (9fce156):
//   - M_cold(K) and hardware E2E break-even alpha*(K) curves (Table 1.1)
//   - Stage 1: Pre-verify L_match & expected-alpha vs alpha*_E2E(K) gate
//              (auto-falls back to K=1 on unseen prompts -> 0% overhead)
//   - Stage 2: Mid-layer exact causal prefix truncation K_cur(L) before
//              io_uring SSD slab submission
//   - Stage 3: Exact greedy argmax and Leviathan et al. (arXiv:2211.17192)
//              lossless rejection sampling with exact Xoshiro256++ RNG rollback.

#ifndef NC16_RUNTIME_SUFFIX_TRIE_H_
#define NC16_RUNTIME_SUFFIX_TRIE_H_

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <vector>

namespace nc16 {

constexpr uint32_t kMaxSuffixDraftLen = 32;
constexpr uint32_t kMaxSuffixDepth = 64;

// Calibrated break-even point from results/frontier_synthesis_v5.md Table 1.1.
struct BreakEvenPoint {
  uint32_t k = 1;                // Total verification batch size K = 1 + draft_len
  double m_cold_mib = 122.86;    // Cold expert SSD bytes M_cold(K)
  double alpha_star_bytes = 1.0; // M_cold(K) / M_cold(1)
  double alpha_star_nvme = 1.0;  // NVMe barrier time ratio
  double alpha_star_e2e = 1.0;   // Hardware E2E step time ratio T_step(K) / T_step(1)
  double t_step_ms = 43.23;      // Calibrated E2E step latency in ms
};

struct SuffixConfig {
  uint32_t max_depth = 32;            // Maximum indexed suffix depth (<= 64)
  uint32_t max_draft_len = 16;        // Maximum drafted tokens d (<= 32, K = d + 1)
  uint32_t min_match_len = 4;         // Minimum L_match required to speculate
  double adaptive_mult = 1.5;         // d_cap = min(max_draft_len, floor(mult * L_match))
  double breakeven_margin = 1.02;     // Require E[alpha] > alpha*_E2E(K) * margin
  double min_confidence = 0.25;       // Minimum suffix continuation confidence
  uint64_t max_memory_bytes = 32ULL * 1024 * 1024;  // Hard <= 32 MiB CPU RAM cap
  uint32_t mid_layer_cold_budget_low = 1;   // Max marginal cold misses/layer (L_match < 6)
  uint32_t mid_layer_cold_budget_high = 2;  // Max marginal cold misses/layer (L_match >= 6)
  bool enable_speculation = true;     // Toggleable opt-in; false => pure K=1 untouched
  bool use_repo_curve = false;        // false=decode_cot_code (122.86 MiB), true=repo (91.66 MiB)
};

struct SuffixDraftProposal {
  uint32_t draft_len = 0;         // 0 => auto-fallback to pure K=1
  uint32_t match_len = 0;         // Longest matched suffix length L_match
  uint32_t match_count = 0;       // Total occurrences of matched suffix
  double confidence = 0.0;        // Empirical continuation confidence in [0, 1]
  double expected_alpha = 1.0;    // Predicted accepted tokens for K = draft_len + 1
  double alpha_star_e2e = 1.0;    // Break-even alpha*_E2E(K)
  int32_t tokens[kMaxSuffixDraftLen] = {};
  float token_probs[kMaxSuffixDraftLen] = {};  // Per-token draft prob q_i(x_i)
};

struct SuffixStats {
  uint64_t total_propose_calls = 0;
  uint64_t spec_active_steps = 0;
  uint64_t k1_fallback_steps = 0;
  uint64_t total_drafted_tokens = 0;
  uint64_t total_accepted_draft_tokens = 0;
  uint64_t total_emitted_tokens = 0;
  uint64_t total_verify_steps = 0;
  uint64_t mid_layer_truncations = 0;
  uint64_t memory_bytes = 0;
  uint64_t indexed_tokens = 0;
  uint64_t corpus_tokens = 0;
  uint64_t trie_nodes = 0;
  uint64_t evictions = 0;
};

// Serializable Xoshiro256++ PRNG state for 100% bit-exact rollback on
// speculative rejection or mid-layer causal prefix truncation.
struct RngState {
  uint64_t s[4] = {0, 0, 0, 0};

  bool operator==(const RngState& o) const {
    return s[0] == o.s[0] && s[1] == o.s[1] && s[2] == o.s[2] && s[3] == o.s[3];
  }
  bool operator!=(const RngState& o) const { return !(*this == o); }
};

class ExactRng {
 public:
  explicit ExactRng(uint64_t seed = 0x5EED123456789ABCULL);

  void Seed(uint64_t seed);
  uint64_t NextU64();
  // Exact uniform double in [0, 1) using top 53 bits.
  double NextUniform01();

  RngState SaveState() const { return state_; }
  void RestoreState(const RngState& st) { state_ = st; }

  // Sample exact categorical index from normalized probabilities p[0..vocab-1].
  int32_t SampleCategorical(const float* probs, uint32_t vocab_size);

 private:
  RngState state_;
};

// Exact verification result for a speculative batch of length K = 1 + draft_len.
struct VerifyResult {
  uint32_t emitted_count = 0;         // In [1, draft_len + 1]
  uint32_t accepted_draft_count = 0;  // In [0, draft_len]
  bool all_accepted = false;
  int32_t emitted_tokens[kMaxSuffixDraftLen + 1] = {};
  RngState post_rng_state = {};       // Exact PRNG state after accepted/emitted step
};

// 100% bit-exact greedy argmax verifier (lowest-index tie-break).
// target_logits_flat has shape [draft_len + 1, vocab_size].
VerifyResult VerifyGreedyExact(const int32_t* draft_tokens, uint32_t draft_len,
                               const float* target_logits_flat,
                               uint32_t vocab_size);

// 100% mathematically identical stochastic verifier (Leviathan et al. 2023)
// with exact PRNG state rollback so discarded draft positions never advance
// or perturb the RNG stream.
// - target_probs_flat has shape [draft_len + 1, vocab_size], each row sums to 1.
// - If draft_probs is nullptr, treats each draft token as Dirac q_i(x_i) = 1.0.
// - Otherwise draft_probs[i] is q_i(draft_tokens[i]) in (0, 1], with optional
//   full draft distribution draft_dist_flat (if nullptr, residual adjusts only
//   at draft_tokens[i] which is exact for single-point / top-1 suffix drafts).
VerifyResult VerifyStochasticLeviathan(
    const int32_t* draft_tokens, const float* draft_probs, uint32_t draft_len,
    const float* target_probs_flat, uint32_t vocab_size, ExactRng* rng,
    const float* draft_dist_flat = nullptr);

// Exact temperature + top-k + top-p + min-p softmax filter (shared by K=1 and
// K>1 verification so target distributions match bit-for-bit).
void ComputeTargetProbs(const float* logits, uint32_t vocab_size,
                        float temperature, uint32_t top_k, float top_p,
                        float min_p, float* out_probs);

// Default calibrated curves directly from results/frontier_synthesis_v5.md.
std::vector<BreakEvenPoint> DefaultDecodeCotBreakEvenCurve();
std::vector<BreakEvenPoint> DefaultWarmRepoBreakEvenCurve();

// Path-compressed reverse suffix radix trie with strict memory cap <= 32 MiB.
class SuffixTrie {
 public:
  explicit SuffixTrie(const SuffixConfig& config = SuffixConfig{});

  // Reset live session tokens & trie (retaining optional corpus unless clear_corpus=true).
  void Reset(bool clear_corpus = false);

  // Toggle speculation on/off cleanly without mutating session history.
  void SetEnabled(bool enabled) { cfg_.enable_speculation = enabled; }
  bool IsEnabled() const { return cfg_.enable_speculation; }

  // Override calibrated break-even curve (must be sorted ascending by k).
  void SetBreakEvenCurve(const std::vector<BreakEvenPoint>& curve);

  // Interpolated hardware break-even alpha*_E2E(K) and M_cold(K) for K in [1..33].
  double AlphaStarE2E(uint32_t k_total) const;
  double MColdMiB(uint32_t k_total) const;

  // Add an optional repo-file corpus buffer (read-only reference history).
  // Returns number of indexed suffix positions.
  uint64_t AddCorpus(const int32_t* tokens, uint32_t count);

  // Append prompt or newly accepted tokens to the live session history and
  // incrementally update the reverse suffix radix trie.
  void AppendSessionTokens(const int32_t* tokens, uint32_t count);

  // Propose up to cfg_.max_draft_len speculative tokens given current context
  // tail (if context == nullptr, uses the tail of the live session buffer).
  // Automatically falls back to draft_len = 0 (K=1) when L_match < min_match_len
  // or E[alpha] <= alpha*_E2E(K) * breakeven_margin.
  SuffixDraftProposal Propose(const int32_t* context = nullptr,
                              uint32_t context_len = 0);

  // Stage 2: Mid-layer exact causal prefix truncation before io_uring reads.
  // Given current active verification batch size k_cur and exact per-position
  // marginal cold misses delta_m[0..k_cur-1] from UnifiedExpertCache at layer L,
  // returns truncated k_new in [1, k_cur].
  uint32_t MidLayerTruncate(uint32_t k_cur, uint32_t match_len,
                            const uint32_t* marginal_cold_misses);

  // Record verification outcome to update rolling E[alpha | L_match] estimator
  // and statistics.
  void ObserveVerification(uint32_t match_len, uint32_t drafted_len,
                           uint32_t accepted_draft_len,
                           uint32_t emitted_len);

  uint64_t MemoryBytes() const;
  const SuffixConfig& Config() const { return cfg_; }
  const SuffixStats& Stats() const { return stats_; }

 private:
  struct TrieNode {
    uint32_t buf_id = 0;          // Buffer index (0 = session, >=1 = corpus)
    uint32_t end_pos = 0;         // End index of suffix in buffers_[buf_id]
    uint32_t depth = 0;           // Matched suffix length at this node
    uint32_t total_count = 0;     // Number of suffix occurrences
    int32_t top_next_tok = -1;    // Dominant continuation token
    uint32_t top_next_count = 0;  // Count of dominant continuation token
    uint32_t top_buf_id = 0;      // Buffer containing dominant continuation
    uint32_t top_end_pos = 0;     // Position containing dominant continuation
    uint32_t last_buf_id = 0;     // Most recent occurrence buffer
    uint32_t last_end_pos = 0;    // Most recent occurrence position
  };

  struct EdgeSlot {
    uint64_t key = 0;     // (uint64_t(parent_id) << 32) | uint32_t(token_id)
    uint32_t child = 0;   // 0 = empty slot (root is 0 and never a child)
    uint32_t pad = 0;
  };

  struct MatchInfo {
    uint32_t node_id = 0;
    uint32_t match_len = 0;
  };

  static constexpr uint32_t kLenBuckets = 16;

  void InitBuffersAndLimits();
  void ResetTrieOnly();
  void CompactIfNeeded(uint32_t incoming_positions);

  inline int32_t BufToken(uint32_t buf_id, uint32_t pos) const {
    return buffers_[buf_id][pos];
  }
  inline uint64_t EdgeKey(uint32_t parent_id, int32_t tok) const {
    return (static_cast<uint64_t>(parent_id) << 32) |
           static_cast<uint32_t>(tok);
  }

  uint32_t FindEdge(uint32_t parent_id, int32_t tok) const;
  bool PutEdge(uint32_t parent_id, int32_t tok, uint32_t child_id);
  bool GrowEdgeTable();

  void UpdateNodeStats(TrieNode& node, uint32_t buf_id, uint32_t end_pos,
                       int32_t next_tok);
  void InsertSuffix(uint32_t buf_id, uint32_t end_pos);

  MatchInfo LookupLongestSuffix(const int32_t* rev_query, uint32_t q_len) const;
  double EstimateExpectedAlpha(uint32_t match_len, uint32_t k_total,
                               double base_conf) const;

  SuffixConfig cfg_;
  std::vector<BreakEvenPoint> curve_;

  // buffers_[0] = live session tokens; buffers_[1..] = optional repo corpus.
  std::vector<std::vector<int32_t>> buffers_;
  std::vector<TrieNode> nodes_;
  std::vector<EdgeSlot> edges_;
  uint32_t edge_count_ = 0;
  uint32_t edge_mask_ = 0;

  uint32_t max_nodes_ = 0;
  uint32_t max_edge_slots_ = 0;
  uint64_t max_token_storage_bytes_ = 0;

  // Online right-censored geometric MLE per match-length bucket:
  // tracks discounted successes & trials so E[alpha(K)] is never artificially
  // capped by prior draft length K.
  std::array<double, kLenBuckets> ema_succ_by_len_ = {};
  std::array<double, kLenBuckets> ema_trials_by_len_ = {};
  std::array<uint64_t, kLenBuckets> obs_by_len_ = {};

  SuffixStats stats_;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/suffix_spec.py)
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_suffix_create(uint32_t max_depth, uint32_t max_draft_len,
                         uint32_t min_match_len, double adaptive_mult,
                         double breakeven_margin, double min_confidence,
                         uint64_t max_memory_bytes,
                         uint32_t mid_cold_budget_low,
                         uint32_t mid_cold_budget_high, int enable_speculation,
                         int use_repo_curve);
void nc16_suffix_destroy(void* handle);
void nc16_suffix_reset(void* handle, int clear_corpus);
void nc16_suffix_set_enabled(void* handle, int enabled);
void nc16_suffix_set_breakeven_curve(void* handle, const uint32_t* k_vals,
                                     const double* m_cold_mib,
                                     const double* alpha_star_e2e,
                                     uint32_t count);
double nc16_suffix_alpha_star_e2e(void* handle, uint32_t k_total);
double nc16_suffix_m_cold_mib(void* handle, uint32_t k_total);
uint64_t nc16_suffix_add_corpus(void* handle, const int32_t* tokens,
                                uint32_t count);
void nc16_suffix_append_session(void* handle, const int32_t* tokens,
                                uint32_t count);
uint32_t nc16_suffix_propose(void* handle, const int32_t* context,
                             uint32_t context_len, int32_t* out_tokens,
                             float* out_probs, uint32_t* out_match_len,
                             uint32_t* out_match_count, double* out_confidence,
                             double* out_expected_alpha,
                             double* out_alpha_star_e2e);
uint32_t nc16_suffix_mid_layer_truncate(void* handle, uint32_t k_cur,
                                        uint32_t match_len,
                                        const uint32_t* marginal_cold_misses);
void nc16_suffix_observe(void* handle, uint32_t match_len,
                         uint32_t drafted_len, uint32_t accepted_draft_len,
                         uint32_t emitted_len);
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
                       uint64_t* out_evictions);

// Exact RNG + Greedy / Leviathan Stochastic Verifier C ABI
void* nc16_rng_create(uint64_t seed);
void nc16_rng_destroy(void* rng);
void nc16_rng_seed(void* rng, uint64_t seed);
void nc16_rng_save_state(void* rng, uint64_t out_state[4]);
void nc16_rng_restore_state(void* rng, const uint64_t state[4]);
double nc16_rng_uniform01(void* rng);
int32_t nc16_rng_sample_categorical(void* rng, const float* probs,
                                    uint32_t vocab_size);

void nc16_compute_target_probs(const float* logits, uint32_t vocab_size,
                               float temperature, uint32_t top_k, float top_p,
                               float min_p, float* out_probs);

uint32_t nc16_verify_greedy(const int32_t* draft_tokens, uint32_t draft_len,
                            const float* target_logits_flat,
                            uint32_t vocab_size, int32_t* out_emitted_tokens,
                            uint32_t* out_accepted_draft_count);

uint32_t nc16_verify_stochastic(const int32_t* draft_tokens,
                                const float* draft_probs, uint32_t draft_len,
                                const float* target_probs_flat,
                                uint32_t vocab_size, void* rng_handle,
                                const float* draft_dist_flat,
                                int32_t* out_emitted_tokens,
                                uint32_t* out_accepted_draft_count);

}  // extern "C"

#endif  // NC16_RUNTIME_SUFFIX_TRIE_H_
