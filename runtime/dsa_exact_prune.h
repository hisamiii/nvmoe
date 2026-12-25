// Copyright 2026 NemoChonk-16G Contributors
// Mathematically 0-FN Bit-Exact Cauchy-Schwarz DSA Lightning Indexer Pruner.
//
// Implements the Canopy (64-token KV page centroid + rounding-safe L2 radius +
// optional AABB) and optional Stage-2 Penumbra (4-bit collapsed-head shadow key)
// exact pruning certificates proved in results/npu_dsa_frontier.md:
//
// Exact NemoChonk-Nano-95B DSA Lightning Indexer score:
//   I(t, s) = sum_{h=0..3} w_{t,h} * ReLU((q_{t,h}^T k_s) / sqrt(128))
//   where w_{t,h} is SIGNED (56.45% negative on real Layer 5).
//
// Certified Upper Bounds (all mathematically sound with IEEE-754 ULP slack):
//   1. Signed Two-Sided Per-Head Bound:
//        L_h = q_s[h]^T k_hat - ||q_s[h]||_2 * r
//        U_h = q_s[h]^T k_hat + ||q_s[h]||_2 * r
//        UB_2side = sum_{w_h >= 0} w_h * ReLU(U_h) + sum_{w_h < 0} w_h * ReLU(L_h)
//   2. Collapsed-Head Linear + Exact ReLU-Hinge Slack Bound:
//        q_eff = sum_h w_h * q_s[h]
//        UB_coll = q_eff^T k_hat + ||q_eff||_2 * r + sum_{w_h > 0} w_h * ReLU(-L_h)
//   3. Unified Exact Certificate:
//        UB_safe = min(UB_2side, UB_coll) + delta_fp32 >= fl(I(t, s))
//   Pruning strictly when UB_safe < tau_k (strict '<' preserves ALL ties at
//   tau_k) guarantees 0 false negatives and 100% bit-identical canonical top-k
//   index and score sets against brute-force exact scoring.

#ifndef NC16_RUNTIME_DSA_EXACT_PRUNE_H_
#define NC16_RUNTIME_DSA_EXACT_PRUNE_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace nc16 {

// Exact NemoChonk-Nano-95B DSA Lightning Indexer constants (params.json)
inline constexpr uint32_t kDsaIdxHeads = 4;
inline constexpr uint32_t kDsaIdxDim = 128;
inline constexpr uint32_t kDsaPageTokens = 64;
inline constexpr uint32_t kDsaDefaultTopK = 2048;
inline constexpr double kDsaIdxScale = 0.08838834764831845;  // 1 / sqrt(128)

// Conservative IEEE-754 FP32 rounding slack for d=128 dot products
// (gamma_128 = 7.63e-6; 2e-5 relative + 1e-4 absolute covers any order).
inline constexpr float kDsaFp32RelSlack = 2.0e-5f;
inline constexpr float kDsaFp32AbsSlack = 1.0e-4f;

// Rounding-safe BF16 conversion helpers (round-to-nearest-even).
uint16_t FloatToBf16Rne(float x);
float Bf16ToFloat(uint16_t b);

// Exact deterministic per-token DSA Lightning Indexer score:
//   I(t, s) = sum_{h=0..3} w[h] * ReLU(float(dot_f64(q[h]/sqrt(128), k_s)))
// Identical whether evaluated in brute-force scan or surviving-page scan.
float ExactDsaScoreToken(const double q_scaled[kDsaIdxHeads * kDsaIdxDim],
                         const double w[kDsaIdxHeads],
                         const float* k_s);

// Brute-force exact reference over all num_tokens keys (k_all is [num_tokens, 128]).
// Outputs canonical top-k sorted by (-score, ascending token_id).
void BruteForceDsaTopK(const float iq[kDsaIdxHeads * kDsaIdxDim],
                       const float iw[kDsaIdxHeads],
                       const float* k_all,
                       uint32_t num_tokens,
                       uint32_t topk,
                       std::vector<uint32_t>* out_indices,
                       std::vector<float>* out_scores);

struct DsaPruneConfig {
  uint32_t topk = kDsaDefaultTopK;
  uint32_t page_tokens = kDsaPageTokens;
  uint32_t hot_window_tokens = 2048;  // Recent RAM-resident tokens seeded first
  uint32_t seed_pages = 64;           // Extra top centroid-ranked pages for tau seeding
  bool quantize_centroid_bf16 = true; // Store rounding-safe BF16 centroid mu_B_quant
  bool use_aabb = true;               // Optional componentwise [k_min, k_max] tightening
  bool use_penumbra_4bit = false;     // Optional Stage-2 4-bit collapsed-head shadow scan
};

// Compact per-64-token KV page metadata for Canopy pruning.
// Stores BF16-quantized (or FP32) centroid mu_B and rounding-safe exact L2
// radius r_B = max_{s in B} ||k_s - mu_B_quant||_2 + eps_ulp.
struct DsaPageCanopyMeta {
  uint16_t mu_bf16[kDsaIdxDim];  // 256 B quantized centroid (exact if quantize_centroid_bf16)
  float mu_f32[kDsaIdxDim];      // Decoded centroid matching mu_B_quant exactly
  float k_min[kDsaIdxDim];       // Componentwise page minimum (for optional AABB)
  float k_max[kDsaIdxDim];       // Componentwise page maximum (for optional AABB)
  float radius = 0.0f;           // Exact upward-rounded max ||k_s - mu_B_quant||_2 + eps_ulp
  float max_knorm = 0.0f;        // Upward-rounded max ||k_s||_2 in page (for FP32 slack)
  uint32_t valid_tokens = 0;     // 1..page_tokens
};

// Optional Stage-2 per-key 4-bit Penumbra shadow key index (64 B packed codes +
// lo, step, exact residual L2 norm eps, knorm per token).
struct DsaPenumbra4BitIndex {
  uint32_t num_tokens = 0;
  float mu_g[kDsaIdxDim] = {};
  std::vector<float> lo;
  std::vector<float> step;
  std::vector<float> eps;       // Upward-rounded ||k_s - k_hat_s||_2 + eps_ulp
  std::vector<float> knorm;     // Upward-rounded ||k_s||_2
  std::vector<uint8_t> packed;  // [num_tokens * (kDsaIdxDim / 2)] 4-bit packed nibbles

  void Build(const float* k_all, uint32_t n_tokens, uint32_t cal_len = 2048);
  bool Built() const { return num_tokens > 0 && !packed.empty(); }
};

struct DsaPruneStats {
  uint32_t total_tokens = 0;
  uint32_t total_pages = 0;
  uint32_t seed_pages = 0;
  uint32_t canopy_pruned_pages = 0;
  uint32_t canopy_surviving_pages = 0;
  uint32_t penumbra_scanned_tokens = 0;
  uint32_t penumbra_pruned_tokens = 0;
  uint32_t exact_scored_tokens = 0;
  float tau_seed = 0.0f;
  float tau_final = 0.0f;

  double PagePruneFrac() const {
    return total_pages > 0
               ? static_cast<double>(canopy_pruned_pages) / static_cast<double>(total_pages)
               : 0.0;
  }
  double TokenPruneFrac() const {
    return total_tokens > 0
               ? 1.0 - (static_cast<double>(exact_scored_tokens) / static_cast<double>(total_tokens))
               : 0.0;
  }
};

struct DsaTopKResult {
  std::vector<uint32_t> indices;  // Canonical top-k sorted by (-score, ascending token_id)
  std::vector<float> scores;
  DsaPruneStats stats;
};

// Precomputed query invariants reused across all pages and shadow keys.
struct DsaQueryPrecomp {
  double q_scaled_f64[kDsaIdxHeads * kDsaIdxDim];
  double w_f64[kDsaIdxHeads];
  float q_scaled[kDsaIdxHeads * kDsaIdxDim];
  float w[kDsaIdxHeads];
  float q_norm[kDsaIdxHeads];
  float q_eff[kDsaIdxDim];
  float q_eff_norm = 0.0f;
  float sum_abs_w_qnorm = 0.0f;
};

DsaQueryPrecomp PrepareDsaQuery(const float iq[kDsaIdxHeads * kDsaIdxDim],
                                const float iw[kDsaIdxHeads]);

// Production Canopy (+ optional Penumbra) exact DSA indexer pruner.
class DsaExactPruner {
 public:
  explicit DsaExactPruner(const DsaPruneConfig& config = DsaPruneConfig{});

  // Build page metadata (and optional Penumbra shadow keys) from contiguous
  // [num_tokens, 128] FP32 keys (typically already FP8-E4M3 quantized).
  void BuildIndex(const float* k_all, uint32_t num_tokens);

  // Append a single complete or partial page (1..page_tokens keys) incrementally.
  void AppendPage(const float* k_page, uint32_t valid_tokens);

  void Clear();

  uint32_t NumPages() const { return static_cast<uint32_t>(pages_.size()); }
  uint32_t NumTokens() const { return num_tokens_; }
  const DsaPruneConfig& Config() const { return cfg_; }
  const std::vector<DsaPageCanopyMeta>& Pages() const { return pages_; }
  const DsaPenumbra4BitIndex& Penumbra() const { return penumbra_; }

  // Stage 1a: Coarse page UB scan over all pages.
  // Populates out_ub[P] (exact safe upper bound) and out_cent[P] (centroid score).
  void ComputePageUpperBounds(const DsaQueryPrecomp& qp,
                              std::vector<float>* out_ub,
                              std::vector<float>* out_cent) const;

  // End-to-end 0-FN bit-exact top-k retrieval:
  //   Stage 0: Seed tau_k on hot recent window + top centroid-ranked pages.
  //   Stage 1: Certified Canopy page pruning (strict UB_safe < tau_k).
  //   Stage 2: Optional Penumbra 4-bit per-key pruning on surviving pages.
  //   Stage 3: Exact token scoring on surviving keys -> canonical top-k.
  DsaTopKResult QueryExactTopK(const float iq[kDsaIdxHeads * kDsaIdxDim],
                               const float iw[kDsaIdxHeads],
                               const float* k_all,
                               uint32_t num_tokens) const;

  // Verify a pruned result against brute-force exact scoring.
  // Returns number of false negatives (must be 0) and writes max_score_diff.
  static uint32_t VerifyAgainstBruteForce(const float iq[kDsaIdxHeads * kDsaIdxDim],
                                          const float iw[kDsaIdxHeads],
                                          const float* k_all,
                                          uint32_t num_tokens,
                                          uint32_t topk,
                                          const DsaTopKResult& result,
                                          float* out_max_score_diff);

 private:
  DsaPageCanopyMeta BuildPageMeta(const float* k_page, uint32_t valid_tokens) const;

  DsaPruneConfig cfg_;
  uint32_t num_tokens_ = 0;
  std::vector<DsaPageCanopyMeta> pages_;
  DsaPenumbra4BitIndex penumbra_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_DSA_EXACT_PRUNE_H_
