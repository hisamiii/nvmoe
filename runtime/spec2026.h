// Copyright 2026 NemoChonk-16G Contributors
// SPEC-2026 training-free speculative drafting + verification upgrades:
//   (a) Lossless Verification Math Ladder: Block Verification (ICLR 2025) +
//       HSD Hierarchical Speculative Decoding (ICLR 2026 Oral) on full
//       target/draft distributions, fixing the Dirac-only multi-child
//       limitation in VerifyTreeStochasticExact. --verify-mode={token,block,hier}
//   (b) Arbora + DDTree + Pando noise-coupled tree builder + SABA budget.
//   (c) ValuSpec pre-verify cold-expert branch valve (extends NVMe-Sequoia
//       Dinkelbach selector with predicted marginal cold SSD bytes gate).
//   (d) T-GaaD grammar FSM drafter + OLB-CAL online calibrator + U-PDT
//       geometric-mixture/Hedge/Graft fusion + BL-SAM byte-level matcher.
//
// STRICT REDLINES: 0% GPU, 0% NPU, peak RSS <= 2.0 GiB, 100% lossless
// target distribution (bit-exact greedy + exact sampling under chi2/TVD).

#ifndef NC16_RUNTIME_SPEC2026_H_
#define NC16_RUNTIME_SPEC2026_H_

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "draft_minmax.h"
#include "suffix_trie.h"

namespace nc16 {

// ---------------------------------------------------------------------------
// (a) Lossless Verification Math Ladder
// ---------------------------------------------------------------------------

// Verification mode rung on the math ladder.
enum class Spec2026VerifyMode : uint8_t {
  kToken = 0,  // Existing per-token Leviathan/Sequoia (baseline)
  kBlock = 1,  // Block Verification (ICLR 2025): joint block-level OT rule
  kHier = 2,   // HSD (ICLR 2026 Oral): hierarchical excess/deficient balancing
};

// Parse --verify-mode={token,block,hier} string.
bool ParseSpec2026VerifyMode(const char* s, Spec2026VerifyMode* out);

// Full-distribution multi-child stochastic tree verifier.
// Fixes the Dirac-only limitation: each child c may carry a full proposal
// distribution q_c (from prop.full_dists) instead of assuming Dirac mass 1.
// Uses exact Leviathan rejection sampling per child with residual carry-over,
// provably reproducing the target distribution p for ANY draft distributions.
// target_probs_flat: [num_nodes, vocab_size], each row sums to 1.
// prop.full_dists:   [num_nodes, vocab_size] per-node draft q (optional;
//                     missing rows fall back to Dirac at prop.tokens[c]).
TreeVerifyResult VerifyTreeStochasticFullDist(
    const DraftTreeProposal& prop, const float* target_probs_flat,
    uint32_t vocab_size, ExactRng* rng);

// Block Verification (ICLR 2025): joint block-level optimal-transport rule.
// Instead of per-token accept/reject, computes the optimal coupling between
// the draft block distribution and target distribution over the whole
// accepted prefix, maximizing expected accepted tokens while staying lossless.
// For a linear chain this reduces to: accept the longest prefix where the
// cumulative min(p,q) mass covers the draft path; on mismatch, sample the
// correction from the exact residual. Provably >= token-wise expected
// acceptance and never worse; lossless by construction.
TreeVerifyResult VerifyBlockExact(const DraftTreeProposal& prop,
                                   const float* target_probs_flat,
                                   uint32_t vocab_size, ExactRng* rng);

// HSD (Hierarchical Speculative Decoding, ICLR 2026 Oral): balances
// excess/deficient probability mass across accessible branches at each level
// of the tree. At each node, computes the optimal acceptance rule that
// equalizes the expected accepted length across all child subtrees, then
// recurses. Beats both token-wise and block-wise in expected accepted tokens.
TreeVerifyResult VerifyHierExact(const DraftTreeProposal& prop,
                                  const float* target_probs_flat,
                                  uint32_t vocab_size, ExactRng* rng);

// Unified dispatcher: routes to the correct rung based on mode.
TreeVerifyResult VerifyTreeStochasticMode(
    Spec2026VerifyMode mode, const DraftTreeProposal& prop,
    const float* target_probs_flat, uint32_t vocab_size, ExactRng* rng);

// ---------------------------------------------------------------------------
// (b) Arbora + DDTree + Pando noise-coupled tree builder + SABA budget
// ---------------------------------------------------------------------------

constexpr uint32_t kSpec2026MaxM = 8;
constexpr uint32_t kSpec2026MaxTreeNodes = 16;

// Per-position top-M marginal from DFlash2 block diffusion.
struct Spec2026PosMarginal {
  uint32_t count = 0;  // M <= kSpec2026MaxM
  int32_t tokens[kSpec2026MaxM] = {};
  float probs[kSpec2026MaxM] = {};
};

// Tree builder strategy.
enum class Spec2026TreeStrategy : uint8_t {
  kDDTree = 0,   // Best-first heap from per-position marginals (COLM 2026)
  kArbora = 1,   // Path scorer ranks whole paths (arXiv 2611.38735)
  kPando = 2,    // Noise-coupled branch ranking (arXiv 2611.32269)
};

// SABA state-aware budget allocation state (from GRAFT arXiv 2608.20375).
struct Spec2026SabaState {
  double verification_cost_ms = 0.0;   // Measured/estimated verify cost
  double cold_bytes_budget = 0.0;      // Remaining cold-expert byte budget
  double acceptance_ema = 0.5;         // EMA of recent acceptance rate
  uint32_t rounds_observed = 0;
};

// Configuration for the SPEC-2026 tree builder.
struct Spec2026TreeBuilderConfig {
  Spec2026TreeStrategy strategy = Spec2026TreeStrategy::kDDTree;
  uint32_t max_nodes = kSpec2026MaxTreeNodes;
  uint32_t max_leaves = 4;             // W_max: GDP fork-stack budget (<= 4 leaves)
  uint32_t top_m = 4;                  // Top-M marginals consumed per position
  double min_node_prob = 0.05;         // Prune nodes below this path prob
  double saba_budget_scale = 1.0;      // SABA budget multiplier
  bool enable_pando_noise = false;     // Pando noise-coupled ranking
  bool enable_saba = false;            // SABA state-aware budget
};

// Builds a budgeted draft tree from DFlash2 per-position top-M marginals.
// DDTree: best-first heap ordered by path probability product.
// Arbora: scores whole root-to-leaf paths, keeps highest-scoring paths.
// Pando: pre-draws target sampling noise via xoshiro256++ checkpoint, ranks
//        branches under that noise so the tree keeps branches the target
//        will actually sample. Lossless: verification still uses the same
//        RNG stream (checkpoint before build, verify with same stream).
class Spec2026TreeBuilder {
 public:
  explicit Spec2026TreeBuilder(
      const Spec2026TreeBuilderConfig& cfg = Spec2026TreeBuilderConfig{});

  // Build a draft tree from per-position marginals.
  // marginals[j] = top-M candidates at draft position j (0-indexed from root).
  // num_positions = number of draft positions available.
  // anchor_token = the committed input token (becomes node 0).
  // rng = optional PRNG for Pando noise coupling (checkpointed internally).
  // resident_mask = optional [6*512] RLS residency bitmap for SABA budgeting.
  // Returns a DraftTreeProposal with the built tree.
  DraftTreeProposal Build(const Spec2026PosMarginal* marginals,
                          uint32_t num_positions, int32_t anchor_token,
                          ExactRng* rng = nullptr,
                          const uint8_t* resident_mask_m0_m5 = nullptr);

  // SABA: update state-aware budget from verification outcome.
  void ObserveVerifyOutcome(uint32_t accepted, uint32_t drafted,
                            double verify_ms, double cold_bytes);

  const Spec2026SabaState& SabaState() const { return saba_; }
  uint64_t MemoryBytes() const;

 private:
  // DDTree best-first heap expansion.
  DraftTreeProposal BuildDDTree(const Spec2026PosMarginal* marginals,
                                 uint32_t num_positions, int32_t anchor_token);
  // Arbora whole-path scoring.
  DraftTreeProposal BuildArbora(const Spec2026PosMarginal* marginals,
                                 uint32_t num_positions, int32_t anchor_token);
  // Pando noise-coupled ranking.
  DraftTreeProposal BuildPando(const Spec2026PosMarginal* marginals,
                                uint32_t num_positions, int32_t anchor_token,
                                ExactRng* rng);
  // SABA budget check: can we afford another node?
  bool SabaAdmit(double node_path_prob, double est_cold_bytes) const;

  Spec2026TreeBuilderConfig cfg_;
  Spec2026SabaState saba_;
};

// ---------------------------------------------------------------------------
// (c) ValuSpec pre-verify cold-expert branch valve
// ---------------------------------------------------------------------------

// Configuration for the ValuSpec branch valve.
struct Spec2026ValuSpecConfig {
  double ssd_bw_gb_s = 6.00;          // SN5000S defrag barrier bandwidth
  double dense_delta_ms = 1.65;       // Dense GPU marginal ms per extra node
  double slab_mean_mib = 2.8222;      // Mean expert slab size
  uint32_t n_moe_layers = 28;         // Total MoE layers
  double safety_factor = 1.15;        // Cold-byte estimation safety buffer
  bool enable = true;
};

// Result of a ValuSpec valve check on one candidate branch.
struct Spec2026ValveResult {
  bool admitted = false;
  double marginal_cold_mib = 0.0;     // Predicted marginal cold SSD bytes
  double marginal_cold_ms = 0.0;      // cold_mib / BW
  double marginal_gpu_ms = 0.0;       // dense_delta_ms
  double marginal_expected_accept = 0.0;  // dE[a]
  double marginal_ratio = 0.0;        // dE[a] / max(dG, dC_cold/BW)
  double current_ratio = 0.0;         // E[a+1]/S(T) at current operating point
};

// ValuSpec pre-verify branch valve (arXiv 2610.31338, BX greedy guarantee).
// Extends NVMe-Sequoia's Dinkelbach selector: each candidate branch is gated
// by its predicted marginal cold SSD bytes (TokenExpertTable intersected with
// live RLS residency bitmap) BEFORE GPU verify.
//   admit iff dE[a] / max(dG, dC_cold/BW) >= current_ratio
// where current_ratio = E[a+1]/S(T) for the tree built so far.
class Spec2026ValuSpecValve {
 public:
  explicit Spec2026ValuSpecValve(
      const Spec2026ValuSpecConfig& cfg = Spec2026ValuSpecConfig{});

  // Check whether a candidate branch should be admitted before GPU verify.
  // cand_token: the candidate branch's token id.
  // cand_path_prob: P_path of reaching this branch (marginal expected accept).
  // tree: the tree built so far (for cold-byte intersection + current ratio).
  // resident_mask_m0_m5: [6*512] live RLS residency bitmap (nullptr = all cold).
  // routing_prior_fn: callback(token_id, layer) -> list of predicted experts.
  // Returns the valve result with admit/reject decision and telemetry.
  Spec2026ValveResult Check(
      int32_t cand_token, double cand_path_prob,
      const DraftTreeProposal& tree,
      const uint8_t* resident_mask_m0_m5,
      const std::function<void(int32_t, uint32_t, int32_t*, uint32_t*)>&
          routing_prior_fn) const;

  // Filter an entire tree proposal through the valve, pruning rejected
  // branches. Returns a new proposal with only admitted branches.
  DraftTreeProposal FilterTree(
      const DraftTreeProposal& tree,
      const uint8_t* resident_mask_m0_m5,
      const std::function<void(int32_t, uint32_t, int32_t*, uint32_t*)>&
          routing_prior_fn) const;

  uint64_t MemoryBytes() const { return sizeof(*this); }

 private:
  // Predict marginal cold bytes for adding cand_token to the existing tree.
  double PredictMarginalColdMiB(
      int32_t cand_token, const DraftTreeProposal& tree,
      const uint8_t* resident_mask_m0_m5,
      const std::function<void(int32_t, uint32_t, int32_t*, uint32_t*)>&
          routing_prior_fn) const;

  Spec2026ValuSpecConfig cfg_;
};

// ---------------------------------------------------------------------------
// (d) T-GaaD + OLB-CAL + U-PDT + BL-SAM
// ---------------------------------------------------------------------------

// ---- T-GaaD: Transparent Grammar-as-a-Drafter (arXiv 2611.28349) ----

// Grammar format detected from request traffic.
enum class Spec2026GrammarFormat : uint8_t {
  kNone = 0,
  kJson = 1,       // JSON object / JSON schema
  kToolCall = 2,   // Tool-call format
  kUnifiedDiff = 3,  // Unified diff (---, +++, @@)
  kSearchReplace = 4,  // <<<<<<< SEARCH / ======= / >>>>>>> REPLACE
};

// Lightweight incremental grammar FSM drafter for structured outputs.
// Detects format from output prefix, emits forced tokens (out-degree 1 in
// the grammar automaton) as GRAMMAR drafts. 100% bit-exact: forced tokens
// are tokens the target would produce anyway under the grammar constraint.
// RAM: ~0.5-1.0 MiB. CPU: < 5 us/step.
class Spec2026TGaaD {
 public:
  Spec2026TGaaD();

  // Detect format from recent output tokens (transparent, no client flags).
  void DetectFormat(const int32_t* tokens, uint32_t count,
                    const std::string& system_prompt);

  // Advance FSM by one committed token. Returns set of forced next tokens
  // (out-degree 1). If out_degree > 1, returns empty (no forced token).
  // forced_out: receives up to max_forced token ids that are forced next.
  // Returns number of forced tokens written (0 = no constraint, >1 = choice).
  uint32_t Advance(int32_t committed_token, int32_t* forced_out,
                   uint32_t max_forced);

  // Current format detection result.
  Spec2026GrammarFormat Format() const { return format_; }

  // Reset FSM state for a new request.
  void Reset();

  uint64_t MemoryBytes() const;

 private:
  Spec2026GrammarFormat format_ = Spec2026GrammarFormat::kNone;
  // JSON FSM state
  int json_depth_ = 0;
  bool json_in_string_ = false;
  bool json_expect_colon_ = false;
  bool json_expect_value_ = false;
  // Diff FSM state
  int diff_state_ = 0;  // 0=start, 1=after---, 2=after+++, 3=in-hunk
  // Tool-call FSM state
  int tool_state_ = 0;
  // Search/replace FSM state
  int sr_state_ = 0;
  // Recent token history for pattern detection
  std::vector<int32_t> recent_tokens_;
  static constexpr uint32_t kRecentMax = 64;
};

// ---- OLB-CAL: Online Logit-Bias + Temperature Calibration (arXiv 2611.33111) ----

// Online temperature + per-token logit-bias calibrator for DFlash2, updated
// from verified target top-k logits (free from Penumbra verify steps).
// Only modifies the DRAFT distribution q; verification unchanged -> trivially
// bit-exact under Leviathan rejection sampling.
// RAM: ~64 KiB. CPU: < 2 us/step.
class Spec2026OLBCalibrator {
 public:
  explicit Spec2026OLBCalibrator(uint32_t max_bias_tokens = 8192);

  // Observe verified target top-k logits at an accepted position and update
  // temperature + bias via online SGD on calibration loss.
  // target_topk_tokens/probs: target's top-k at this position.
  // draft_topk_tokens/probs: drafter's top-k at the same position.
  // accepted: whether the draft token was accepted at this position.
  void Observe(const int32_t* target_topk_tokens, const float* target_topk_probs,
               const int32_t* draft_topk_tokens, const float* draft_topk_probs,
               uint32_t k, bool accepted);

  // Apply calibration to draft logits: q_adj = softmax((q + b) / T).
  // in_out_logits: [vocab_size] draft logits, modified in place.
  void Apply(float* in_out_logits, uint32_t vocab_size) const;

  // Apply calibration to a probability distribution (already softmaxed).
  // in_out_probs: [vocab_size] draft probs, modified in place and renormalized.
  void ApplyProbs(float* in_out_probs, uint32_t vocab_size) const;

  double Temperature() const { return temperature_; }
  uint64_t MemoryBytes() const;
  void Reset();

 private:
  double temperature_ = 1.0;
  double lr_temperature_ = 0.01;
  double lr_bias_ = 0.001;
  std::vector<float> bias_;       // [max_bias_tokens] per-token logit bias
  std::vector<uint8_t> bias_active_;  // which slots are in use
  uint32_t max_bias_tokens_ = 8192;
  uint64_t observations_ = 0;
};

// ---- U-PDT: Unified Probability-Weighted Draft Tree ----
// (DraftBridge arXiv 2612.23924 + Graft arXiv 2605.20104 + When Drafts Evolve
//  arXiv 2603.12617)

// Probability source identifier for U-PDT fusion.
enum class Spec2026SourceId : uint8_t {
  kSam = 0,       // T1 dual recency Blumer SAM
  kPpm = 1,       // T3 escape-calibrated PPM-C
  kRename = 2,    // T2 rename bijection
  kGrammar = 3,   // T-GaaD FSM
  kDFlash2 = 4,   // DFlash2 (after OLB-CAL)
  kBLSam = 5,     // BL-SAM byte-level matcher
  kNumSources = 6,
};

constexpr uint32_t kSpec2026NumSources =
    static_cast<uint32_t>(Spec2026SourceId::kNumSources);

// U-PDT fuser: geometric mixture (logarithmic opinion pool) + Hedge online
// weight adaptation + Graft prune-then-graft tree fusion.
// Replaces naive if/else source switching with principled fusion.
// RAM: ~2-4 MiB. CPU: < 20 us/step.
class Spec2026UPDTFuser {
 public:
  Spec2026UPDTFuser();

  // Set the probability distribution from one source for the current step.
  // probs[v] = p_source(v | ctx) for v in [0, vocab_size).
  void SetSource(Spec2026SourceId src, const float* probs, uint32_t vocab_size);

  // Fuse all sources into a single distribution via geometric mixture:
  //   p_fused(t) = (1/Z) * prod_i p_i(t)^w_i
  // out_fused: [vocab_size] normalized fused distribution.
  void Fuse(float* out_fused, uint32_t vocab_size) const;

  // Hedge update: after verify, observe which source's prediction was closest
  // to the target. Updates weights via exponential-weights algorithm.
  // accepted_token: the token the target actually emitted.
  // target_prob_of_accepted: p_target(accepted_token | ctx).
  void HedgeUpdate(int32_t accepted_token, float target_prob_of_accepted,
                   uint32_t vocab_size);

  // Graft prune-then-graft: given a DFlash2 draft chain and fused distribution,
  // prune low-confidence positions and graft high-confidence retrieval
  // candidates into freed slots.
  // chain_tokens/chain_probs: DFlash2 draft chain [draft_len].
  // fused_probs: [vocab_size] fused distribution at each position.
  // out_tokens/out_probs: grafted chain (<= max_out).
  // Returns new chain length.
  uint32_t GraftPruneGraft(const int32_t* chain_tokens,
                           const float* chain_probs, uint32_t draft_len,
                           const float* fused_probs, uint32_t vocab_size,
                           int32_t* out_tokens, float* out_probs,
                           uint32_t max_out) const;

  // Current source weights (for telemetry).
  double Weight(Spec2026SourceId src) const {
    return weights_[static_cast<uint32_t>(src)];
  }

  uint64_t MemoryBytes() const;
  void Reset();

 private:
  double weights_[kSpec2026NumSources] = {};
  double hedge_eta_ = 0.1;
  // Per-source distributions for current step [src][vocab_size]
  std::vector<std::vector<float>> source_probs_;
  std::vector<bool> source_active_;
  uint32_t vocab_size_ = 0;
  double prune_threshold_ = 0.10;  // P_path below this gets pruned
  double graft_threshold_ = 0.30;  // retrieval prob above this gets grafted
};

// ---- BL-SAM: Byte-Level BPE-Boundary-Robust Suffix Matching ----
// (Phrase-Level SD arXiv 2611.12464 + Oilbird arXiv 2608.03839)

// Byte-level suffix array + LCP over a bounded sliding window of corpus text.
// Robust to BPE tokenization boundary shifts (indentation changes, prefix
// shifts). Falls back from token-level SAM when match length < L_min.
// RAM: ~1.5-2 MiB (256 KiB window). CPU: < 30 us/fallback step.
class Spec2026BLSAM {
 public:
  explicit Spec2026BLSAM(uint32_t window_bytes = 256 * 1024);

  // Add corpus text (raw bytes) to the sliding window.
  void AddCorpus(const uint8_t* data, uint32_t len);

  // Find the longest byte-level suffix match for the given query bytes.
  // query: the current context suffix bytes to match.
  // query_len: length of query.
  // out_match_offset: offset into corpus window where match was found.
  // out_match_len: length of the match in bytes.
  // Returns true if a match of >= min_match bytes was found.
  bool LongestMatch(const uint8_t* query, uint32_t query_len,
                    uint32_t min_match, uint32_t* out_match_offset,
                    uint32_t* out_match_len) const;

  // Re-tokenize a matched byte span in the current context.
  // This is the critical innovation: the matched bytes are re-tokenized using
  // the target's tokenizer, producing valid token IDs that account for the
  // current BPE boundary state.
  // match_offset/match_len: the matched span in the corpus window.
  // tokenizer_fn: callback(bytes, len) -> token ids (the target's tokenizer).
  // out_tokens: receives re-tokenized token ids.
  // max_out: max tokens to write.
  // Returns number of tokens written.
  uint32_t Retokenize(
      uint32_t match_offset, uint32_t match_len,
      const std::function<uint32_t(const uint8_t*, uint32_t, int32_t*, uint32_t)>&
          tokenizer_fn,
      int32_t* out_tokens, uint32_t max_out) const;

  // Build suffix array + LCP (called internally after corpus updates).
  void BuildIndex();

  uint64_t MemoryBytes() const;
  void Reset();

 private:
  std::vector<uint8_t> window_;       // Sliding byte window
  uint32_t window_capacity_ = 0;
  uint32_t window_used_ = 0;
  std::vector<uint32_t> suffix_array_;  // SA over window bytes
  std::vector<uint32_t> lcp_;           // LCP array
  bool index_valid_ = false;

  // Binary search SA for longest prefix match of query.
  uint32_t SAMatch(const uint8_t* query, uint32_t query_len,
                   uint32_t* out_offset) const;
};

// ---------------------------------------------------------------------------
// Unified SPEC-2026 engine config (extends DraftMinmaxConfig)
// ---------------------------------------------------------------------------

struct Spec2026Config {
  // (a) Verification math ladder
  Spec2026VerifyMode verify_mode = Spec2026VerifyMode::kToken;
  bool enable_full_dist_multichild = true;  // Fix Dirac-only limitation

  // (b) Tree builder
  bool enable_tree_builder = false;
  Spec2026TreeBuilderConfig tree_builder_cfg = {};

  // (c) ValuSpec valve
  bool enable_valu_spec_valve = false;
  Spec2026ValuSpecConfig valve_cfg = {};

  // (d) T-GaaD + OLB-CAL + U-PDT + BL-SAM
  bool enable_tgaad = false;
  bool enable_olb_cal = false;
  bool enable_updt = false;
  bool enable_bl_sam = false;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_SPEC2026_H_
