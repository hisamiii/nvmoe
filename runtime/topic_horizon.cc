// Copyright 2026 NemoChonk-16G Contributors
// Topic-horizon eviction head: int8 inference + causal EMA state.
// See runtime/topic_horizon.h for the model and the causality contract.

#include "topic_horizon.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <cstring>

#include <algorithm>

namespace nc16 {
namespace {

constexpr char kMagic[8] = {'T', 'H', 'H', 'D', '0', '0', '0', '1'};

// Table-driven sigmoid: 4096 entries over [-16, 16] plus saturation tails.
// Max error ~1.3e-3 (well under the quantization noise of the int8 weights),
// ~5 cycles instead of an expf call, and the table is 16 KiB of L1.
constexpr int32_t kSigEntries = 4096;
constexpr float kSigLo = -16.0f;
constexpr float kSigHi = 16.0f;

// Built once per head (never in a function-local static: the guarded-init
// check would cost more than the expf it replaces).
void FillSigmoidTable(float* t) {
  for (int32_t i = 0; i < kSigEntries; ++i) {
    const float x = kSigLo + (kSigHi - kSigLo) * static_cast<float>(i) /
                                 static_cast<float>(kSigEntries - 1);
    t[i] = 1.0f / (1.0f + expf(-x));
  }
}

inline float Sigmoid(const float* table, float x) {
  if (x <= kSigLo) return table[0];
  if (x >= kSigHi) return table[kSigEntries - 1];
  const float f = (x - kSigLo) * ((kSigEntries - 1) / (kSigHi - kSigLo));
  return table[static_cast<int32_t>(f)];
}

// Symmetric int8 quantization of one float vector with a per-vector scale.
// Returns the scale (max|x| / 127, floored at 1e-8).
inline float QuantizeRow(const float* x, uint32_t n, int8_t* out) {
  float mx = 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    const float a = fabsf(x[i]);
    if (a > mx) mx = a;
  }
  const float s = (mx > 0.0f) ? mx / 127.0f : 1e-8f;
  const float inv = 1.0f / s;
  // Round half away from zero without lrintf: that call follows the dynamic
  // rounding mode, so GCC emits an out-of-line libm call per element and the
  // quantizer (not the matvec) becomes the bottleneck.
  for (uint32_t i = 0; i < n; ++i) {
    const float v = x[i] * inv;
    int32_t q = static_cast<int32_t>(v + ((v >= 0.0f) ? 0.5f : -0.5f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out[i] = static_cast<int8_t>(q);
  }
  return s;
}

#if defined(__AVX2__)
#include <immintrin.h>

inline int32_t Hsum256(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                            _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}
#endif

// int8 dot product with int32 accumulation. AVX2 path: widen 16 int8 to i16
// (vpmovsxbw) and use vpmaddwd, i.e. 16 int8 MACs per 2 uops; scalar fallback
// otherwise. Both paths are exact int32 math, so results are bit-identical.
inline int32_t DotI8(const int8_t* a, const int8_t* b, uint32_t n) {
  uint32_t i = 0;
  int32_t acc = 0;
#if defined(__AVX2__)
  __m256i accv = _mm256_setzero_si256();
  for (; i + 16 <= n; i += 16) {
    const __m256i a16 = _mm256_cvtepi8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256i b16 = _mm256_cvtepi8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    accv = _mm256_add_epi32(accv, _mm256_madd_epi16(a16, b16));
  }
  acc = Hsum256(accv);
#endif
  for (; i < n; ++i) {
    acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return acc;
}

}  // namespace

TopicHorizonHead::TopicHorizonHead(const TopicHorizonConfig& cfg) : cfg_(cfg) {
  const uint32_t in_dim = 2 * cfg_.latent_dim;
  w1_.assign(static_cast<size_t>(cfg_.hid) * in_dim, 0);
  s1_.assign(cfg_.hid, 1.0f);
  b1_.assign(cfg_.hid, 0.0f);
  w2_.assign(static_cast<size_t>(cfg_.n_experts) * cfg_.hid, 0);
  s2_.assign(cfg_.n_experts, 1.0f);
  b2_.assign(static_cast<size_t>(cfg_.n_layers) * cfg_.n_experts, 0.0f);
  ema_.assign(static_cast<size_t>(cfg_.n_layers) * cfg_.latent_dim, 0.0f);
  ema_last_.assign(static_cast<size_t>(cfg_.n_layers) * cfg_.latent_dim, 0.0f);
  phat_.assign(static_cast<size_t>(cfg_.n_layers) * cfg_.n_experts, 0.0f);
  xf_.assign(in_dim, 0.0f);
  sig_.assign(kSigEntries, 0.0f);
  FillSigmoidTable(sig_.data());
  xq_.assign(in_dim, 0);
  zq_.assign(cfg_.hid, 0);
  zf_.assign(cfg_.hid, 0.0f);
}

bool TopicHorizonHead::LoadWeights(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "topic_horizon: cannot open %s\n", path.c_str());
    return false;
  }
  char magic[8];
  int32_t hdr[6] = {0, 0, 0, 0, 0, 0};
  bool ok = std::fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
            std::memcmp(magic, kMagic, sizeof(kMagic)) == 0 &&
            std::fread(hdr, sizeof(int32_t), 6, f) == 6;
  if (!ok) {
    std::fprintf(stderr, "topic_horizon: bad header in %s\n", path.c_str());
    std::fclose(f);
    return false;
  }
  const uint32_t hid = static_cast<uint32_t>(hdr[0]);
  const uint32_t in_dim = static_cast<uint32_t>(hdr[1]);
  const uint32_t n_experts = static_cast<uint32_t>(hdr[2]);
  const uint32_t n_layers = static_cast<uint32_t>(hdr[3]);
  if (in_dim != 2 * cfg_.latent_dim || n_experts != cfg_.n_experts ||
      n_layers != cfg_.n_layers || hid == 0 || hid > 1024) {
    std::fprintf(stderr,
                 "topic_horizon: shape mismatch blob(hid=%u,in=%u,e=%u,L=%u) "
                 "cfg(in=%u,e=%u,L=%u)\n",
                 hid, in_dim, n_experts, n_layers, 2 * cfg_.latent_dim,
                 cfg_.n_experts, cfg_.n_layers);
    std::fclose(f);
    return false;
  }
  // the trunk width is a property of the trained blob, not of the caller
  cfg_.hid = hid;
  w1_.assign(static_cast<size_t>(cfg_.hid) * in_dim, 0);
  s1_.assign(cfg_.hid, 1.0f);
  b1_.assign(cfg_.hid, 0.0f);
  w2_.assign(static_cast<size_t>(cfg_.n_experts) * cfg_.hid, 0);
  zq_.assign(cfg_.hid, 0);
  zf_.assign(cfg_.hid, 0.0f);
  auto rd = [f](void* dst, size_t n) { return std::fread(dst, 1, n, f) == n; };
  ok = rd(w1_.data(), w1_.size()) &&
       rd(s1_.data(), s1_.size() * sizeof(float)) &&
       rd(b1_.data(), b1_.size() * sizeof(float)) &&
       rd(w2_.data(), w2_.size()) &&
       rd(s2_.data(), s2_.size() * sizeof(float)) &&
       rd(b2_.data(), b2_.size() * sizeof(float));
  std::fclose(f);
  if (!ok) {
    std::fprintf(stderr, "topic_horizon: truncated blob %s\n", path.c_str());
    return false;
  }
  weight_bytes_ = static_cast<uint64_t>(w1_.size()) + w2_.size() +
                  (s1_.size() + b1_.size() + s2_.size() + b2_.size()) *
                      sizeof(float);
  loaded_ = true;
  return true;
}

void TopicHorizonHead::ObserveToken(int64_t tok, const float* h_lat_layers) {
  if (!loaded_ || h_lat_layers == nullptr) return;
  const float af = static_cast<float>(
      1.0 - ::pow(0.5, 1.0 / std::max(cfg_.ema_half_life_tok, 1.0)));
  const float keep = 1.0f - af;
  const uint32_t ld = cfg_.latent_dim;
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    const float* h = h_lat_layers + static_cast<size_t>(l) * ld;
    float* e = ema_.data() + static_cast<size_t>(l) * ld;
    std::memcpy(ema_last_.data() + static_cast<size_t>(l) * ld, h,
                ld * sizeof(float));
    for (uint32_t i = 0; i < ld; ++i) e[i] = keep * e[i] + af * h[i];
  }
  const uint32_t stride = std::max(cfg_.stride_tok, 1u);
  if (tok % static_cast<int64_t>(stride) == 0 || !has_scores_) Forward();
  last_scored_tok_ = tok;
}

void TopicHorizonHead::Forward() {
  const uint32_t ld = cfg_.latent_dim;
  const uint32_t in_dim = 2 * ld;
  const uint32_t hid = cfg_.hid;
  const uint32_t n_exp = cfg_.n_experts;
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    std::memcpy(xf_.data(), ema_last_.data() + static_cast<size_t>(l) * ld,
                ld * sizeof(float));
    std::memcpy(xf_.data() + ld, ema_.data() + static_cast<size_t>(l) * ld,
                ld * sizeof(float));
    const float sx = QuantizeRow(xf_.data(), in_dim, xq_.data());
    for (uint32_t j = 0; j < hid; ++j) {
      const int32_t acc = DotI8(w1_.data() + static_cast<size_t>(j) * in_dim,
                                xq_.data(), in_dim);
      float z = static_cast<float>(acc) * (sx * s1_[j]) + b1_[j];
      zf_[j] = (z < 0.0f) ? 0.0f : z;
    }
    const float sz = QuantizeRow(zf_.data(), hid, zq_.data());
    float* out = phat_.data() + static_cast<size_t>(l) * n_exp;
    const float* b2l = b2_.data() + static_cast<size_t>(l) * n_exp;
    for (uint32_t e = 0; e < n_exp; ++e) {
      const int32_t acc = DotI8(w2_.data() + static_cast<size_t>(e) * hid,
                                zq_.data(), hid);
      out[e] = Sigmoid(sig_.data(),
                       static_cast<float>(acc) * (sz * s2_[e]) + b2l[e]);
    }
  }
  has_scores_ = true;
  ++scored_tokens_;
}

uint64_t TopicHorizonHead::RamBytes() const {
  return weight_bytes_ +
         static_cast<uint64_t>(ema_.size() + ema_last_.size() + phat_.size() +
                               xf_.size() + zf_.size()) *
             sizeof(float) +
         static_cast<uint64_t>(xq_.size() + zq_.size()) +
         static_cast<uint64_t>(sig_.size()) * sizeof(float);
}

}  // namespace nc16
