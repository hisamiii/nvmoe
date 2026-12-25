// Copyright 2026 NemoChonk-16G Contributors
// Mathematically 0-FN Bit-Exact Cauchy-Schwarz DSA Lightning Indexer Pruner.
//
// Implements the Canopy (64-token KV page centroid + rounding-safe L2 radius +
// optional AABB) and optional Stage-2 Penumbra (4-bit collapsed-head shadow key)
// exact pruning certificates proved in results/npu_dsa_frontier.md:
//
// Exact NemoChonk-Nano-95B DSA Lightning Indexer score:
//   I(t, s) = sum_{h=0..3} iw_{t,h} * ReLU((q_{t,h}^T k_s) / sqrt(128))
//   where iw_{t,h} = (x_t @ weights_proj^T)[h] / sqrt(4) is SIGNED (56.45%
//   negative on real Layer 5; total factor on raw weights_proj is 1/sqrt(512),
//   unified with Automodel Nemotron4MultiHeadIndexer, gen_dsa_prefill.py,
//   nc16_dsa_decode.loom, and nc16_dsa_exact_prune.loom).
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

// Rounding-safe BF16 / OCP FP8 E4M3FN / upward-rounded FP16 conversion helpers.
uint16_t FloatToBf16Rne(float x);
float Bf16ToFloat(uint16_t b);

// Exact OCP FP8 E4M3FN conversion (0x7F -> +qNaN, 0xFF -> -qNaN, max +-448.0).
uint8_t FloatToFp8E4M3Rne(float x);
float Fp8E4M3ToFloat(uint8_t b);
void QuantizeFp8E4M3Vec128(const float in[kDsaIdxDim],
                           uint8_t out_fp8[kDsaIdxDim],
                           float* out_scale,
                           float out_dequant[kDsaIdxDim]);

// IEEE-754 binary16 conversion with strict upward rounding (Guarantees
// Fp16ToFloat(FloatToFp16RoundUp(v)) >= v for all v >= 0; kills Mutant M2).
uint16_t FloatToFp16Rne(float x);
uint16_t FloatToFp16RoundUp(double x);
float Fp16ToFloat(uint16_t h);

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
  uint32_t hot_window_tokens = 2048;   // Recent RAM-resident tokens seeded first
  uint32_t seed_pages = 64;            // Extra top centroid-ranked pages for tau seeding
  bool quantize_centroid_bf16 = true;  // Store rounding-safe BF16 centroid mu_B_quant
  bool quantize_centroid_fp8 = false;  // Store per-page scaled FP8 E4M3FN centroid mu_B_quant
  bool use_aabb = true;                // Optional componentwise [k_min, k_max] tightening
  bool use_penumbra_4bit = false;      // Optional Stage-2 4-bit collapsed-head shadow scan
  bool quantize_penumbra_fp16 = true;  // Store FP16 lo/step and upward-rounded FP16 eps
};

// Compact per-64-token KV page metadata for Canopy pruning.
// Stores quantized (FP8 E4M3FN or BF16) centroid mu_B and rounding-safe exact L2
// radius r_B = max_{s in B} ||k_s - mu_B_quant||_2 + eps_ulp strictly against
// the stored quantized centroid (kills Mutant M3).
struct DsaPageCanopyMeta {
  uint16_t mu_bf16[kDsaIdxDim];  // 256 B BF16 centroid
  uint8_t mu_fp8[kDsaIdxDim];    // 128 B OCP FP8 E4M3FN centroid
  float mu_fp8_scale = 0.0f;     // Per-page FP8 E4M3FN dequant scale
  float mu_f32[kDsaIdxDim];      // Exact decoded stored centroid (FP8, BF16, or FP32)
  float k_min[kDsaIdxDim];       // Componentwise page minimum (for optional AABB)
  float k_max[kDsaIdxDim];       // Componentwise page maximum (for optional AABB)
  float radius = 0.0f;           // Exact upward-rounded max ||k_s - mu_B_quant||_2 + eps_ulp
  uint16_t radius_f16 = 0;       // Upward-rounded FP16 copy of radius
  float max_knorm = 0.0f;        // Upward-rounded max ||k_s||_2 in page (for FP32 slack)
  uint32_t valid_tokens = 0;     // 1..page_tokens
};

// Optional Stage-2 per-key 4-bit Penumbra shadow key index (64 B packed codes +
// 2 B FP16 lo + 2 B FP16 step + 2 B strictly upward-rounded FP16 eps = 70 B/tok).
struct DsaPenumbra4BitIndex {
  uint32_t num_tokens = 0;
  bool quantize_fp16 = true;
  float mu_g[kDsaIdxDim] = {};
  std::vector<uint16_t> lo_f16;
  std::vector<uint16_t> step_f16;
  std::vector<uint16_t> eps_f16;  // Upward-rounded FP16 eps >= ||k_s - k_hat_s||_2
  std::vector<float> lo;          // Exact decoded lo matching lo_f16 when quantize_fp16
  std::vector<float> step;        // Exact decoded step matching step_f16 when quantize_fp16
  std::vector<float> eps;         // Exact decoded upward-rounded eps (>= exact residual norm)
  std::vector<float> knorm;       // Upward-rounded ||k_s||_2
  std::vector<uint8_t> packed;    // [num_tokens * (kDsaIdxDim / 2)] 4-bit packed nibbles

  void Build(const float* k_all, uint32_t n_tokens, uint32_t cal_len = 2048,
             bool use_fp16_meta = true);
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

  // Set or update a specific page index (used by SsdKvPager when closing/updating pages).
  const DsaPageCanopyMeta& SetPage(uint32_t page_index, const float* k_page, uint32_t valid_tokens);

  // Compute sound Canopy page metadata (with r_B strictly against quantized mu_B).
  DsaPageCanopyMeta BuildPageMeta(const float* k_page, uint32_t valid_tokens) const;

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
                               uint32_t num_tokens,
                               uint32_t topk_override = 0) const;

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
  DsaPruneConfig cfg_;
  uint32_t num_tokens_ = 0;
  std::vector<DsaPageCanopyMeta> pages_;
  DsaPenumbra4BitIndex penumbra_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_DSA_EXACT_PRUNE_H_
