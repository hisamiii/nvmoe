// Copyright 2026 NemoChonk-16G Contributors
// Mathematically 0-FN Bit-Exact Cauchy-Schwarz DSA Lightning Indexer Pruner.

#include "dsa_exact_prune.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace nc16 {

namespace {

inline float RoundUpSafe(double v) {
  if (v <= 0.0) return 0.0f;
  // Inflate by 1e-5 relative + 1e-6 absolute and step up 2 ULPs in float32
  // so float32 sqrt / dot rounding can never underestimate a norm or radius.
  float f = static_cast<float>(v * (1.0 + 1.0e-5) + 1.0e-6);
  f = std::nextafter(f, std::numeric_limits<float>::infinity());
  f = std::nextafter(f, std::numeric_limits<float>::infinity());
  return f;
}

inline double DotF64_128(const double* a, const float* b) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  for (uint32_t d = 0; d < kDsaIdxDim; d += 4) {
    s0 += a[d + 0] * static_cast<double>(b[d + 0]);
    s1 += a[d + 1] * static_cast<double>(b[d + 1]);
    s2 += a[d + 2] * static_cast<double>(b[d + 2]);
    s3 += a[d + 3] * static_cast<double>(b[d + 3]);
  }
  return (s0 + s1) + (s2 + s3);
}

inline float DotF32_128(const float* a, const float* b) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  for (uint32_t d = 0; d < kDsaIdxDim; d += 4) {
    s0 += static_cast<double>(a[d + 0]) * static_cast<double>(b[d + 0]);
    s1 += static_cast<double>(a[d + 1]) * static_cast<double>(b[d + 1]);
    s2 += static_cast<double>(a[d + 2]) * static_cast<double>(b[d + 2]);
    s3 += static_cast<double>(a[d + 3]) * static_cast<double>(b[d + 3]);
  }
  return static_cast<float>((s0 + s1) + (s2 + s3));
}

struct ScoredToken {
  float score;
  uint32_t id;
};

inline bool CanonicalHigher(const ScoredToken& a, const ScoredToken& b) {
  if (a.score != b.score) return a.score > b.score;
  return a.id < b.id;
}

void SelectCanonicalTopK(std::vector<ScoredToken>* cands,
                         uint32_t topk,
                         std::vector<uint32_t>* out_indices,
                         std::vector<float>* out_scores) {
  const uint32_t k = std::min<uint32_t>(topk, static_cast<uint32_t>(cands->size()));
  if (k == 0) {
    out_indices->clear();
    out_scores->clear();
    return;
  }
  if (cands->size() > k) {
    std::nth_element(cands->begin(), cands->begin() + k, cands->end(), CanonicalHigher);
    cands->resize(k);
  }
  std::sort(cands->begin(), cands->end(), CanonicalHigher);
  out_indices->resize(k);
  out_scores->resize(k);
  for (uint32_t i = 0; i < k; ++i) {
    (*out_indices)[i] = (*cands)[i].id;
    (*out_scores)[i] = (*cands)[i].score;
  }
}

}  // namespace

uint16_t FloatToBf16Rne(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0U) {
    return static_cast<uint16_t>((u >> 16) | 0x0040U);  // quiet NaN
  }
  const uint32_t lsb = (u >> 16) & 1U;
  const uint32_t bias = 0x7FFFU + lsb;
  return static_cast<uint16_t>((u + bias) >> 16);
}

float Bf16ToFloat(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

float ExactDsaScoreToken(const double q_scaled[kDsaIdxHeads * kDsaIdxDim],
                         const double w[kDsaIdxHeads],
                         const float* k_s) {
  double total = 0.0;
  for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
    const double d = DotF64_128(q_scaled + h * kDsaIdxDim, k_s);
    const float df = static_cast<float>(d);
    if (df > 0.0f) {
      total += w[h] * static_cast<double>(df);
    }
  }
  return static_cast<float>(total);
}

DsaQueryPrecomp PrepareDsaQuery(const float iq[kDsaIdxHeads * kDsaIdxDim],
                                const float iw[kDsaIdxHeads]) {
  DsaQueryPrecomp qp{};
  double q_eff_d[kDsaIdxDim] = {};
  double sum_abs_w_qn = 0.0;

  for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
    qp.w[h] = iw[h];
    qp.w_f64[h] = static_cast<double>(iw[h]);
    double sq = 0.0;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      const double qs = static_cast<double>(iq[h * kDsaIdxDim + d]) * kDsaIdxScale;
      qp.q_scaled_f64[h * kDsaIdxDim + d] = qs;
      qp.q_scaled[h * kDsaIdxDim + d] = static_cast<float>(qs);
      sq += qs * qs;
      q_eff_d[d] += qp.w_f64[h] * qs;
    }
    const double qn = std::sqrt(sq);
    qp.q_norm[h] = RoundUpSafe(qn);
    sum_abs_w_qn += std::abs(qp.w_f64[h]) * qn;
  }

  double qeff_sq = 0.0;
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    qp.q_eff[d] = static_cast<float>(q_eff_d[d]);
    qeff_sq += q_eff_d[d] * q_eff_d[d];
  }
  qp.q_eff_norm = RoundUpSafe(std::sqrt(qeff_sq));
  qp.sum_abs_w_qnorm = RoundUpSafe(sum_abs_w_qn);
  return qp;
}

void BruteForceDsaTopK(const float iq[kDsaIdxHeads * kDsaIdxDim],
                       const float iw[kDsaIdxHeads],
                       const float* k_all,
                       uint32_t num_tokens,
                       uint32_t topk,
                       std::vector<uint32_t>* out_indices,
                       std::vector<float>* out_scores) {
  const DsaQueryPrecomp qp = PrepareDsaQuery(iq, iw);
  std::vector<ScoredToken> cands(num_tokens);
  for (uint32_t s = 0; s < num_tokens; ++s) {
    cands[s].score = ExactDsaScoreToken(qp.q_scaled_f64, qp.w_f64, k_all + static_cast<size_t>(s) * kDsaIdxDim);
    cands[s].id = s;
  }
  SelectCanonicalTopK(&cands, topk, out_indices, out_scores);
}

void DsaPenumbra4BitIndex::Build(const float* k_all, uint32_t n_tokens, uint32_t cal_len) {
  num_tokens = n_tokens;
  lo.resize(n_tokens);
  step.resize(n_tokens);
  eps.resize(n_tokens);
  knorm.resize(n_tokens);
  packed.assign(static_cast<size_t>(n_tokens) * (kDsaIdxDim / 2), 0);
  if (n_tokens == 0) return;

  const uint32_t cal = std::min(n_tokens, cal_len);
  double mean_d[kDsaIdxDim] = {};
  for (uint32_t s = 0; s < cal; ++s) {
    const float* ks = k_all + static_cast<size_t>(s) * kDsaIdxDim;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      mean_d[d] += static_cast<double>(ks[d]);
    }
  }
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    mu_g[d] = static_cast<float>(mean_d[d] / static_cast<double>(cal));
  }

  constexpr float kLevels = 15.0f;
  for (uint32_t s = 0; s < n_tokens; ++s) {
    const float* ks = k_all + static_cast<size_t>(s) * kDsaIdxDim;
    float xc[kDsaIdxDim];
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    double ksq = 0.0;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      const float v = ks[d] - mu_g[d];
      xc[d] = v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      ksq += static_cast<double>(ks[d]) * static_cast<double>(ks[d]);
    }
    const float st = std::max((mx - mn) / kLevels, 1.0e-6f);
    lo[s] = mn;
    step[s] = st;
    knorm[s] = RoundUpSafe(std::sqrt(ksq));

    uint8_t* dst = packed.data() + static_cast<size_t>(s) * (kDsaIdxDim / 2);
    double rsq = 0.0;
    for (uint32_t d = 0; d < kDsaIdxDim; d += 2) {
      const float q0f = std::clamp(std::nearbyint((xc[d + 0] - mn) / st), 0.0f, kLevels);
      const float q1f = std::clamp(std::nearbyint((xc[d + 1] - mn) / st), 0.0f, kLevels);
      const uint8_t q0 = static_cast<uint8_t>(q0f);
      const uint8_t q1 = static_cast<uint8_t>(q1f);
      dst[d >> 1] = static_cast<uint8_t>(q0 | (q1 << 4));

      const double kh0 = static_cast<double>(mu_g[d + 0]) + static_cast<double>(mn) +
                         static_cast<double>(q0) * static_cast<double>(st);
      const double kh1 = static_cast<double>(mu_g[d + 1]) + static_cast<double>(mn) +
                         static_cast<double>(q1) * static_cast<double>(st);
      const double e0 = static_cast<double>(ks[d + 0]) - kh0;
      const double e1 = static_cast<double>(ks[d + 1]) - kh1;
      rsq += e0 * e0 + e1 * e1;
    }
    eps[s] = RoundUpSafe(std::sqrt(rsq));
  }
}

DsaExactPruner::DsaExactPruner(const DsaPruneConfig& config) : cfg_(config) {}

void DsaExactPruner::Clear() {
  num_tokens_ = 0;
  pages_.clear();
  penumbra_ = DsaPenumbra4BitIndex{};
}

DsaPageCanopyMeta DsaExactPruner::BuildPageMeta(const float* k_page, uint32_t valid_tokens) const {
  DsaPageCanopyMeta meta{};
  meta.valid_tokens = valid_tokens;
  if (valid_tokens == 0) return meta;

  double sum[kDsaIdxDim] = {};
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    meta.k_min[d] = std::numeric_limits<float>::infinity();
    meta.k_max[d] = -std::numeric_limits<float>::infinity();
  }

  for (uint32_t i = 0; i < valid_tokens; ++i) {
    const float* ks = k_page + static_cast<size_t>(i) * kDsaIdxDim;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      const float v = ks[d];
      sum[d] += static_cast<double>(v);
      if (v < meta.k_min[d]) meta.k_min[d] = v;
      if (v > meta.k_max[d]) meta.k_max[d] = v;
    }
  }

  const double inv_n = 1.0 / static_cast<double>(valid_tokens);
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    const float m_raw = static_cast<float>(sum[d] * inv_n);
    const uint16_t m_bf = FloatToBf16Rne(m_raw);
    meta.mu_bf16[d] = m_bf;
    // Measure radius strictly around the STORED centroid (mu_B_quant if BF16, else FP32)
    // so quantization error of the centroid itself is 100% absorbed into r_B!
    meta.mu_f32[d] = cfg_.quantize_centroid_bf16 ? Bf16ToFloat(m_bf) : m_raw;
  }

  double max_rsq = 0.0;
  double max_ksq = 0.0;
  for (uint32_t i = 0; i < valid_tokens; ++i) {
    const float* ks = k_page + static_cast<size_t>(i) * kDsaIdxDim;
    double rsq = 0.0;
    double ksq = 0.0;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      const double kv = static_cast<double>(ks[d]);
      const double diff = kv - static_cast<double>(meta.mu_f32[d]);
      rsq += diff * diff;
      ksq += kv * kv;
    }
    if (rsq > max_rsq) max_rsq = rsq;
    if (ksq > max_ksq) max_ksq = ksq;
  }

  meta.radius = RoundUpSafe(std::sqrt(max_rsq));
  meta.max_knorm = RoundUpSafe(std::sqrt(max_ksq));
  return meta;
}

void DsaExactPruner::AppendPage(const float* k_page, uint32_t valid_tokens) {
  pages_.push_back(BuildPageMeta(k_page, valid_tokens));
  num_tokens_ += valid_tokens;
}

void DsaExactPruner::BuildIndex(const float* k_all, uint32_t num_tokens) {
  Clear();
  if (num_tokens == 0) return;
  const uint32_t B = cfg_.page_tokens;
  const uint32_t num_pages = (num_tokens + B - 1) / B;
  pages_.reserve(num_pages);
  for (uint32_t p = 0; p < num_pages; ++p) {
    const uint32_t start = p * B;
    const uint32_t valid = std::min(B, num_tokens - start);
    pages_.push_back(BuildPageMeta(k_all + static_cast<size_t>(start) * kDsaIdxDim, valid));
  }
  num_tokens_ = num_tokens;
  if (cfg_.use_penumbra_4bit) {
    penumbra_.Build(k_all, num_tokens);
  }
}

void DsaExactPruner::ComputePageUpperBounds(const DsaQueryPrecomp& qp,
                                            std::vector<float>* out_ub,
                                            std::vector<float>* out_cent) const {
  const uint32_t P = static_cast<uint32_t>(pages_.size());
  out_ub->resize(P);
  out_cent->resize(P);

  float q_pos[kDsaIdxHeads * kDsaIdxDim];
  float q_neg[kDsaIdxHeads * kDsaIdxDim];
  float qe_pos[kDsaIdxDim];
  float qe_neg[kDsaIdxDim];
  if (cfg_.use_aabb) {
    for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
      for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
        const float v = qp.q_scaled[h * kDsaIdxDim + d];
        q_pos[h * kDsaIdxDim + d] = v > 0.0f ? v : 0.0f;
        q_neg[h * kDsaIdxDim + d] = v < 0.0f ? v : 0.0f;
      }
    }
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      const float v = qp.q_eff[d];
      qe_pos[d] = v > 0.0f ? v : 0.0f;
      qe_neg[d] = v < 0.0f ? v : 0.0f;
    }
  }

  for (uint32_t p = 0; p < P; ++p) {
    const DsaPageCanopyMeta& pg = pages_[p];
    double l_h[kDsaIdxHeads];
    double i_cent = 0.0;
    double ub_2side = 0.0;
    double lin_mu = 0.0;

    for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
      const double dm = DotF64_128(qp.q_scaled_f64 + h * kDsaIdxDim, pg.mu_f32);
      const double rad = static_cast<double>(qp.q_norm[h]) * static_cast<double>(pg.radius);
      double u = dm + rad;
      double l = dm - rad;
      if (cfg_.use_aabb) {
        const double u_ab = static_cast<double>(DotF32_128(q_pos + h * kDsaIdxDim, pg.k_max)) +
                            static_cast<double>(DotF32_128(q_neg + h * kDsaIdxDim, pg.k_min));
        const double l_ab = static_cast<double>(DotF32_128(q_pos + h * kDsaIdxDim, pg.k_min)) +
                            static_cast<double>(DotF32_128(q_neg + h * kDsaIdxDim, pg.k_max));
        if (u_ab < u) u = u_ab;
        if (l_ab > l) l = l_ab;
      }
      l_h[h] = l;
      if (dm > 0.0) {
        i_cent += qp.w_f64[h] * dm;
      }
      if (qp.w_f64[h] >= 0.0) {
        ub_2side += qp.w_f64[h] * (u > 0.0 ? u : 0.0);
      } else {
        ub_2side += qp.w_f64[h] * (l > 0.0 ? l : 0.0);
      }
      lin_mu += qp.w_f64[h] * dm;
    }

    double lin_best = lin_mu + static_cast<double>(qp.q_eff_norm) * static_cast<double>(pg.radius);
    if (cfg_.use_aabb) {
      const double lin_ab = static_cast<double>(DotF32_128(qe_pos, pg.k_max)) +
                            static_cast<double>(DotF32_128(qe_neg, pg.k_min));
      if (lin_ab < lin_best) lin_best = lin_ab;
    }
    double hinge = 0.0;
    for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
      if (qp.w_f64[h] > 0.0 && l_h[h] < 0.0) {
        hinge += qp.w_f64[h] * (-l_h[h]);
      }
    }
    const double ub_coll = lin_best + hinge;
    const double fp_slack = static_cast<double>(kDsaFp32RelSlack) *
                                static_cast<double>(qp.sum_abs_w_qnorm) *
                                static_cast<double>(pg.max_knorm) +
                            static_cast<double>(kDsaFp32AbsSlack);
    const double ub_safe = std::min(ub_2side, ub_coll) + fp_slack;
    (*out_ub)[p] = static_cast<float>(ub_safe);
    (*out_cent)[p] = static_cast<float>(i_cent);
  }
}

DsaTopKResult DsaExactPruner::QueryExactTopK(const float iq[kDsaIdxHeads * kDsaIdxDim],
                                             const float iw[kDsaIdxHeads],
                                             const float* k_all,
                                             uint32_t num_tokens) const {
  DsaTopKResult res{};
  const uint32_t B = cfg_.page_tokens;
  const uint32_t P = static_cast<uint32_t>(pages_.size());
  res.stats.total_tokens = num_tokens;
  res.stats.total_pages = P;

  if (num_tokens == 0 || P == 0) {
    return res;
  }

  const DsaQueryPrecomp qp = PrepareDsaQuery(iq, iw);
  const uint32_t topk = std::min(cfg_.topk, num_tokens);

  // Stage 1a: Coarse page UB scan
  std::vector<float> ub_page;
  std::vector<float> i_cent;
  ComputePageUpperBounds(qp, &ub_page, &i_cent);

  // Stage 0: Seed tau_k using hot recent window + top centroid-ranked pages
  std::vector<uint8_t> seed_mask(P, 0);
  const uint32_t n_hot_pages = std::min(P, (cfg_.hot_window_tokens + B - 1) / B);
  for (uint32_t p = P - n_hot_pages; p < P; ++p) {
    seed_mask[p] = 1;
  }

  std::vector<uint32_t> rem_pages;
  rem_pages.reserve(P - n_hot_pages);
  for (uint32_t p = 0; p < P; ++p) {
    if (!seed_mask[p]) rem_pages.push_back(p);
  }
  if (!rem_pages.empty() && cfg_.seed_pages > 0) {
    const uint32_t take = std::min<uint32_t>(cfg_.seed_pages, static_cast<uint32_t>(rem_pages.size()));
    std::nth_element(rem_pages.begin(), rem_pages.begin() + take, rem_pages.end(),
                     [&](uint32_t a, uint32_t b) { return i_cent[a] > i_cent[b]; });
    for (uint32_t i = 0; i < take; ++i) {
      seed_mask[rem_pages[i]] = 1;
    }
  }

  std::vector<ScoredToken> candidates;
  candidates.reserve(static_cast<size_t>(n_hot_pages + cfg_.seed_pages) * B + topk);

  uint32_t n_seed_pages = 0;
  for (uint32_t p = 0; p < P; ++p) {
    if (!seed_mask[p]) continue;
    ++n_seed_pages;
    const uint32_t start = p * B;
    const uint32_t valid = pages_[p].valid_tokens;
    for (uint32_t i = 0; i < valid; ++i) {
      const uint32_t tok = start + i;
      const float sc = ExactDsaScoreToken(qp.q_scaled_f64, qp.w_f64,
                                          k_all + static_cast<size_t>(tok) * kDsaIdxDim);
      candidates.push_back(ScoredToken{sc, tok});
    }
  }
  res.stats.seed_pages = n_seed_pages;

  float tau = -std::numeric_limits<float>::infinity();
  if (candidates.size() >= topk) {
    std::vector<float> seed_scores(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) seed_scores[i] = candidates[i].score;
    std::nth_element(seed_scores.begin(), seed_scores.begin() + (topk - 1), seed_scores.end(),
                     std::greater<float>());
    tau = seed_scores[topk - 1];
  }
  res.stats.tau_seed = tau;

  // Stage 1b: Certified Canopy page pruning (strict UB < tau preserves all ties!)
  std::vector<uint32_t> surv_pages;
  surv_pages.reserve(P);
  uint32_t canopy_pruned = 0;
  for (uint32_t p = 0; p < P; ++p) {
    if (seed_mask[p]) continue;
    if (ub_page[p] < tau) {
      ++canopy_pruned;
    } else {
      surv_pages.push_back(p);
    }
  }
  res.stats.canopy_pruned_pages = canopy_pruned;
  res.stats.canopy_surviving_pages = static_cast<uint32_t>(surv_pages.size());

  // Stage 2 (optional Penumbra 4-bit) + Stage 3 (exact scoring on survivors)
  const bool use_pen = cfg_.use_penumbra_4bit && penumbra_.Built() &&
                       penumbra_.num_tokens == num_tokens;

  double q_mu[kDsaIdxHeads] = {};
  double q_sum[kDsaIdxHeads] = {};
  if (use_pen) {
    for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
      q_mu[h] = DotF64_128(qp.q_scaled_f64 + h * kDsaIdxDim, penumbra_.mu_g);
      double qs = 0.0;
      for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
        qs += qp.q_scaled_f64[h * kDsaIdxDim + d];
      }
      q_sum[h] = qs;
    }
  }

  for (uint32_t p : surv_pages) {
    const uint32_t start = p * B;
    const uint32_t valid = pages_[p].valid_tokens;
    for (uint32_t i = 0; i < valid; ++i) {
      const uint32_t tok = start + i;
      if (use_pen) {
        ++res.stats.penumbra_scanned_tokens;
        const uint8_t* pk = penumbra_.packed.data() + static_cast<size_t>(tok) * (kDsaIdxDim / 2);
        const double lo_s = static_cast<double>(penumbra_.lo[tok]);
        const double st_s = static_cast<double>(penumbra_.step[tok]);
        const double eps_s = static_cast<double>(penumbra_.eps[tok]);
        const double kn_s = static_cast<double>(penumbra_.knorm[tok]);

        double d_h[kDsaIdxHeads] = {};
        for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
          const double* qh = qp.q_scaled_f64 + h * kDsaIdxDim;
          double acc = 0.0;
          for (uint32_t d = 0; d < kDsaIdxDim; d += 2) {
            const uint8_t byte = pk[d >> 1];
            acc += qh[d + 0] * static_cast<double>(byte & 0x0FU);
            acc += qh[d + 1] * static_cast<double>(byte >> 4);
          }
          d_h[h] = acc * st_s + q_mu[h] + q_sum[h] * lo_s;
        }

        double ub_2s = 0.0;
        double lin_c = static_cast<double>(qp.q_eff_norm) * eps_s;
        double hinge_c = 0.0;
        for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
          const double rad = static_cast<double>(qp.q_norm[h]) * eps_s;
          const double u = d_h[h] + rad;
          const double l = d_h[h] - rad;
          if (qp.w_f64[h] >= 0.0) {
            ub_2s += qp.w_f64[h] * (u > 0.0 ? u : 0.0);
          } else {
            ub_2s += qp.w_f64[h] * (l > 0.0 ? l : 0.0);
          }
          lin_c += qp.w_f64[h] * d_h[h];
          if (qp.w_f64[h] > 0.0 && l < 0.0) {
            hinge_c += qp.w_f64[h] * (-l);
          }
        }
        const double fp_slack = static_cast<double>(kDsaFp32RelSlack) *
                                    static_cast<double>(qp.sum_abs_w_qnorm) * kn_s +
                                static_cast<double>(kDsaFp32AbsSlack);
        const float ub_pen = static_cast<float>(std::min(ub_2s, lin_c + hinge_c) + fp_slack);
        if (ub_pen < tau) {
          ++res.stats.penumbra_pruned_tokens;
          continue;
        }
      }

      const float sc = ExactDsaScoreToken(qp.q_scaled_f64, qp.w_f64,
                                          k_all + static_cast<size_t>(tok) * kDsaIdxDim);
      candidates.push_back(ScoredToken{sc, tok});
    }
  }

  res.stats.exact_scored_tokens = static_cast<uint32_t>(candidates.size());
  SelectCanonicalTopK(&candidates, topk, &res.indices, &res.scores);
  res.stats.tau_final = res.scores.empty() ? -std::numeric_limits<float>::infinity()
                                           : res.scores.back();
  return res;
}

uint32_t DsaExactPruner::VerifyAgainstBruteForce(const float iq[kDsaIdxHeads * kDsaIdxDim],
                                                 const float iw[kDsaIdxHeads],
                                                 const float* k_all,
                                                 uint32_t num_tokens,
                                                 uint32_t topk,
                                                 const DsaTopKResult& result,
                                                 float* out_max_score_diff) {
  std::vector<uint32_t> ref_idx;
  std::vector<float> ref_sc;
  BruteForceDsaTopK(iq, iw, k_all, num_tokens, topk, &ref_idx, &ref_sc);

  const uint32_t k = static_cast<uint32_t>(ref_idx.size());
  if (result.indices.size() != k || result.scores.size() != k) {
    if (out_max_score_diff) *out_max_score_diff = std::numeric_limits<float>::infinity();
    return k;
  }

  float max_diff = 0.0f;
  uint32_t mismatches = 0;
  for (uint32_t i = 0; i < k; ++i) {
    const float diff = std::abs(ref_sc[i] - result.scores[i]);
    if (diff > max_diff) max_diff = diff;
    if (ref_idx[i] != result.indices[i] || ref_sc[i] != result.scores[i]) {
      ++mismatches;
    }
  }
  if (out_max_score_diff) *out_max_score_diff = max_diff;
  return mismatches;
}

}  // namespace nc16
