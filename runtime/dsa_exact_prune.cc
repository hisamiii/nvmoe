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

uint8_t FloatToFp8E4M3Rne(float x) {
  if (std::isnan(x)) {
    return std::signbit(x) ? 0xFFU : 0x7FU;
  }
  const uint8_t sign = std::signbit(x) ? 0x80U : 0x00U;
  float ax = std::abs(x);
  if (ax > 448.0f) ax = 448.0f;
  if (ax < (1.0f / 512.0f)) {
    // Subnormal round-to-nearest-even below 2^-9 -> 0 (halfway 2^-10 ties to even 0)
    return (ax > (1.0f / 1024.0f)) ? static_cast<uint8_t>(sign | 1U) : sign;
  }
  int e = static_cast<int>(std::floor(std::log2(ax)));
  if (e < -6) {
    int m = static_cast<int>(std::nearbyint(ax * 512.0f));
    if (m <= 0) return sign;
    if (m >= 8) return static_cast<uint8_t>(sign | (1U << 3));  // 2^-6 normal
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
  }
  const float scale = std::ldexp(1.0f, e);
  int mant = static_cast<int>(std::nearbyint((ax / scale - 1.0f) * 8.0f));
  if (mant >= 8) {
    mant = 0;
    e += 1;
  }
  int eb = e + 7;
  if (eb < 1) eb = 1;
  if (eb > 15) {
    eb = 15;
    mant = 6;
  } else if (eb == 15 && mant > 6) {
    // OCP FP8 E4M3FN reserves exp=15, mant=7 for NaN; max finite is 448.0 (eb=15, mant=6).
    mant = 6;
  }
  return static_cast<uint8_t>(sign | ((eb & 0x0F) << 3) | (mant & 0x07));
}

float Fp8E4M3ToFloat(uint8_t b) {
  const uint32_t sgn31 = static_cast<uint32_t>(b & 0x80U) << 24;
  const uint32_t abs_b = b & 0x7FU;
  if (abs_b == 0x7FU) {
    const uint32_t nan_u = 0x7FC00000U | sgn31;
    float nan_f = 0.0f;
    std::memcpy(&nan_f, &nan_u, sizeof(nan_f));
    return nan_f;
  }
  const uint32_t exp = (b >> 3) & 0x0FU;
  const uint32_t mant = b & 0x07U;
  if (exp == 0U) {
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    uint32_t mag_u = 0;
    std::memcpy(&mag_u, &mag, sizeof(mag_u));
    mag_u |= sgn31;
    float out_f = 0.0f;
    std::memcpy(&out_f, &mag_u, sizeof(out_f));
    return out_f;
  }
  const uint32_t out_u = sgn31 | ((exp + 120U) << 23) | (mant << 20);
  float out_f = 0.0f;
  std::memcpy(&out_f, &out_u, sizeof(out_f));
  return out_f;
}

void QuantizeFp8E4M3Vec128(const float in[kDsaIdxDim],
                           uint8_t out_fp8[kDsaIdxDim],
                           float* out_scale,
                           float out_dequant[kDsaIdxDim]) {
  float amax = 0.0f;
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    const float a = std::abs(in[d]);
    if (a > amax) amax = a;
  }
  const float scale = (amax > 1.0e-12f) ? (amax / 448.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  if (out_scale) *out_scale = scale;
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    const uint8_t q = FloatToFp8E4M3Rne(in[d] * inv_scale);
    out_fp8[d] = q;
    if (out_dequant) {
      out_dequant[d] = Fp8E4M3ToFloat(q) * scale;
    }
  }
}

uint16_t FloatToFp16Rne(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000U;
  const uint32_t exp_raw = (u >> 23) & 0xFFU;
  uint32_t mant = u & 0x7FFFFFU;
  if (exp_raw == 0xFFU) {
    if (mant != 0U) return static_cast<uint16_t>(sign | 0x7E00U);  // qNaN
    return static_cast<uint16_t>(sign | 0x7C00U);                  // Inf
  }
  int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000U;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half = 1U << (shift - 1);
    const uint32_t rem = mant & ((1U << shift) - 1U);
    uint32_t m = mant >> shift;
    if (rem > half || (rem == half && (m & 1U))) ++m;
    return static_cast<uint16_t>(sign | m);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
  const uint32_t round_bit = (mant >> 12) & 1U;
  const uint32_t sticky = (mant & 0xFFFU) != 0U ? 1U : 0U;
  uint32_t m = mant >> 13;
  if (round_bit && (sticky || (m & 1U))) {
    ++m;
    if (m >= 1024U) {
      m = 0U;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

float Fp16ToFloat(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1FU;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFU;
  uint32_t u = 0;
  if (exp == 0U) {
    if (mant == 0U) {
      u = sign;
    } else {
      int e = -14;
      while ((mant & 0x400U) == 0U) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3FFU;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31U) {
    u = sign | 0x7F800000U | (mant << 13);
  } else {
    u = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint16_t FloatToFp16RoundUp(double x) {
  if (std::isnan(x)) return 0x7E00U;
  if (x <= 0.0) return 0x0000U;
  if (x > 65504.0) return 0x7C00U;  // +inf preserves soundness (UB >= exact)
  uint16_t h = FloatToFp16Rne(static_cast<float>(x));
  // Positive binary16 bit patterns 0x0000..0x7C00 are strictly monotonic, so
  // incrementing h is exact IEEE-754 nextafter(h, +inf) in FP16!
  while (h < 0x7C00U && static_cast<double>(Fp16ToFloat(h)) < x) {
    ++h;
  }
  return h;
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

void DsaPenumbra4BitIndex::Build(const float* k_all, uint32_t n_tokens,
                                 uint32_t cal_len, bool use_fp16_meta) {
  num_tokens = n_tokens;
  quantize_fp16 = use_fp16_meta;
  lo_f16.resize(n_tokens);
  step_f16.resize(n_tokens);
  eps_f16.resize(n_tokens);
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
    const float st_raw = std::max((mx - mn) / kLevels, 1.0e-6f);
    // Clamp lo/step into finite FP16 range when quantize_fp16 is enabled and
    // measure residual strictly against the DECODED stored lo/step.
    const float mn_clamped = std::clamp(mn, -65504.0f, 65504.0f);
    const float st_clamped = std::clamp(st_raw, 1.0e-6f, 65504.0f);
    lo_f16[s] = FloatToFp16Rne(mn_clamped);
    step_f16[s] = FloatToFp16Rne(st_clamped);
    const float lo_eff = use_fp16_meta ? Fp16ToFloat(lo_f16[s]) : mn;
    const float st_eff =
        use_fp16_meta ? std::max(Fp16ToFloat(step_f16[s]), 1.0e-6f) : st_raw;
    lo[s] = lo_eff;
    step[s] = st_eff;
    knorm[s] = RoundUpSafe(std::sqrt(ksq));

    uint8_t* dst = packed.data() + static_cast<size_t>(s) * (kDsaIdxDim / 2);
    double rsq = 0.0;
    for (uint32_t d = 0; d < kDsaIdxDim; d += 2) {
      const float q0f = std::clamp(std::nearbyint((xc[d + 0] - lo_eff) / st_eff), 0.0f, kLevels);
      const float q1f = std::clamp(std::nearbyint((xc[d + 1] - lo_eff) / st_eff), 0.0f, kLevels);
      const uint8_t q0 = static_cast<uint8_t>(q0f);
      const uint8_t q1 = static_cast<uint8_t>(q1f);
      dst[d >> 1] = static_cast<uint8_t>(q0 | (q1 << 4));

      const double kh0 = static_cast<double>(mu_g[d + 0]) + static_cast<double>(lo_eff) +
                         static_cast<double>(q0) * static_cast<double>(st_eff);
      const double kh1 = static_cast<double>(mu_g[d + 1]) + static_cast<double>(lo_eff) +
                         static_cast<double>(q1) * static_cast<double>(st_eff);
      const double e0 = static_cast<double>(ks[d + 0]) - kh0;
      const double e1 = static_cast<double>(ks[d + 1]) - kh1;
      rsq += e0 * e0 + e1 * e1;
    }
    // Strictly round eps UP in FP16 (nextafter +inf / +1 FP16 ULP) so
    // eps[s] >= ||k_s - kh_s||_2 ALWAYS holds (kills Mutant M2).
    const float eps_safe_f32 = RoundUpSafe(std::sqrt(rsq));
    eps_f16[s] = FloatToFp16RoundUp(static_cast<double>(eps_safe_f32));
    eps[s] = use_fp16_meta ? Fp16ToFloat(eps_f16[s]) : eps_safe_f32;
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
  float m_raw_arr[kDsaIdxDim];
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    m_raw_arr[d] = static_cast<float>(sum[d] * inv_n);
    meta.mu_bf16[d] = FloatToBf16Rne(m_raw_arr[d]);
  }
  float mu_fp8_deq[kDsaIdxDim];
  QuantizeFp8E4M3Vec128(m_raw_arr, meta.mu_fp8, &meta.mu_fp8_scale, mu_fp8_deq);

  // Measure radius STRICTLY against the STORED quantized centroid
  // (FP8 E4M3FN if quantize_centroid_fp8, else BF16 if quantize_centroid_bf16,
  // else FP32) so centroid quantization error is 100% absorbed into r_B (kills Mutant M3).
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    if (cfg_.quantize_centroid_fp8) {
      meta.mu_f32[d] = mu_fp8_deq[d];
    } else if (cfg_.quantize_centroid_bf16) {
      meta.mu_f32[d] = Bf16ToFloat(meta.mu_bf16[d]);
    } else {
      meta.mu_f32[d] = m_raw_arr[d];
    }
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
  meta.radius_f16 = FloatToFp16RoundUp(static_cast<double>(meta.radius));
  meta.max_knorm = RoundUpSafe(std::sqrt(max_ksq));
  return meta;
}

void DsaExactPruner::AppendPage(const float* k_page, uint32_t valid_tokens) {
  pages_.push_back(BuildPageMeta(k_page, valid_tokens));
  num_tokens_ += valid_tokens;
}

const DsaPageCanopyMeta& DsaExactPruner::SetPage(uint32_t page_index,
                                                 const float* k_page,
                                                 uint32_t valid_tokens) {
  if (page_index >= pages_.size()) {
    pages_.resize(static_cast<size_t>(page_index) + 1);
  }
  pages_[page_index] = BuildPageMeta(k_page, valid_tokens);
  const uint32_t end_tok = page_index * cfg_.page_tokens + valid_tokens;
  if (end_tok > num_tokens_) num_tokens_ = end_tok;
  return pages_[page_index];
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
    penumbra_.Build(k_all, num_tokens, 2048, cfg_.quantize_penumbra_fp16);
  }
}

void DsaExactPruner::ComputePageUpperBounds(const DsaQueryPrecomp& qp,
                                            std::vector<float>* out_ub,
                                            std::vector<float>* out_cent) const {
  const uint32_t P = static_cast<uint32_t>(pages_.size());
  out_ub->resize(P);
  out_cent->resize(P);

  double q_pos[kDsaIdxHeads * kDsaIdxDim];
  double q_neg[kDsaIdxHeads * kDsaIdxDim];
  double qe_pos[kDsaIdxDim];
  double qe_neg[kDsaIdxDim];
  if (cfg_.use_aabb) {
    for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
      for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
        const double v = qp.q_scaled_f64[h * kDsaIdxDim + d];
        q_pos[h * kDsaIdxDim + d] = v > 0.0 ? v : 0.0;
        q_neg[h * kDsaIdxDim + d] = v < 0.0 ? v : 0.0;
      }
    }
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      double qe_d = 0.0;
      for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
        qe_d += qp.w_f64[h] * qp.q_scaled_f64[h * kDsaIdxDim + d];
      }
      qe_pos[d] = qe_d > 0.0 ? qe_d : 0.0;
      qe_neg[d] = qe_d < 0.0 ? qe_d : 0.0;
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
        const double u_ab = DotF64_128(q_pos + h * kDsaIdxDim, pg.k_max) +
                            DotF64_128(q_neg + h * kDsaIdxDim, pg.k_min);
        const double l_ab = DotF64_128(q_pos + h * kDsaIdxDim, pg.k_min) +
                            DotF64_128(q_neg + h * kDsaIdxDim, pg.k_max);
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
      const double lin_ab = DotF64_128(qe_pos, pg.k_max) +
                            DotF64_128(qe_neg, pg.k_min);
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
                                             uint32_t num_tokens,
                                             uint32_t topk_override) const {
  DsaTopKResult res{};
  const uint32_t B = cfg_.page_tokens;
  const uint32_t req_pages = (num_tokens + B - 1) / B;
  const uint32_t P = std::min<uint32_t>(static_cast<uint32_t>(pages_.size()), req_pages);
  res.stats.total_tokens = num_tokens;
  res.stats.total_pages = P;

  if (num_tokens == 0 || P == 0) {
    return res;
  }

  const DsaQueryPrecomp qp = PrepareDsaQuery(iq, iw);
  const uint32_t req_topk = (topk_override > 0) ? topk_override : cfg_.topk;
  const uint32_t topk = std::min(req_topk, num_tokens);

  // Stage 1a: Coarse page UB scan
  std::vector<float> ub_page;
  std::vector<float> i_cent;
  ComputePageUpperBounds(qp, &ub_page, &i_cent);
  ub_page.resize(P);
  i_cent.resize(P);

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
    const uint32_t valid = std::min(pages_[p].valid_tokens, num_tokens - start);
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
    const uint32_t valid = std::min(pages_[p].valid_tokens, num_tokens - start);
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
