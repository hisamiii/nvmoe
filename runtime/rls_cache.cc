// Copyright 2026 NemoChonk-16G Contributors
// Unified 28-layer tANS-in-RAM cache + 36.8 MiB online geometric-hazard RLS
// + O(1) U-S3-FIFO fallback.

#include "rls_cache.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace nc16 {

namespace {

inline double LogAddExp2(double a, double b) {
  if (a == -1.0e300) return b;
  if (b == -1.0e300) return a;
  if (a < b) {
    double t = a;
    a = b;
    b = t;
  }
  double d = b - a;
  if (d < -60.0) return a;
  return a + std::log2(1.0 + std::exp2(d));
}

// IEEE-754 float32 <-> float16 conversion (hardware F16C/AVX-512 when available).
inline uint16_t FloatToFp16Scalar(float x) {
#if defined(__F16C__)
  __m128 v = _mm_set_ss(x);
  __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
  return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
#else
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFU;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               ((mant + 0x1000U) >> 13));
#endif
}

inline float Fp16ToFloatScalar(uint16_t h) {
#if defined(__F16C__)
  __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
  __m128 f = _mm_cvtph_ps(v);
  return _mm_cvtss_f32(f);
#else
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1FU;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFU;
  uint32_t u = 0;
  if (exp == 0) {
    u = sign;
  } else if (exp == 31) {
    u = sign | 0x7F800000U | (mant << 13);
  } else {
    u = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

inline void ConvertF32ToFp16(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
#if defined(__AVX512F__)
  for (; i + 16 <= n; i += 16) {
    __m512 v = _mm512_loadu_ps(src + i);
    __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
  }
#elif defined(__F16C__) && defined(__AVX__)
  for (; i + 8 <= n; i += 8) {
    __m256 v = _mm256_loadu_ps(src + i);
    __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = FloatToFp16Scalar(src[i]);
  }
}

inline void ConvertFp16ToF32(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
#if defined(__AVX512F__)
  for (; i + 16 <= n; i += 16) {
    __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    __m512 v = _mm512_cvtph_ps(h);
    _mm512_storeu_ps(dst + i, v);
  }
#elif defined(__F16C__) && defined(__AVX__)
  for (; i + 8 <= n; i += 8) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m256 v = _mm256_cvtph_ps(h);
    _mm256_storeu_ps(dst + i, v);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = Fp16ToFloatScalar(src[i]);
  }
}

// Exact BF16 <-> float32 conversion (zero loss for BF16 hidden states h_t).
inline uint16_t FloatToBf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

inline float Bf16ToFloat(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Fast 4-expert AVX-512 dot product: h_t[d] . W[e..e+3][d]
inline void DotF32Fp16x4(const float* x, const uint16_t* w0, const uint16_t* w1,
                         const uint16_t* w2, const uint16_t* w3, uint32_t d,
                         float* out4) {
  uint32_t i = 0;
#if defined(__AVX512F__)
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps();
  __m512 a3 = _mm512_setzero_ps();
  for (; i + 16 <= d; i += 16) {
    __m512 vx = _mm512_loadu_ps(x + i);
    a0 = _mm512_fmadd_ps(vx, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i))), a0);
    a1 = _mm512_fmadd_ps(vx, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i))), a1);
    a2 = _mm512_fmadd_ps(vx, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i))), a2);
    a3 = _mm512_fmadd_ps(vx, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i))), a3);
  }
  out4[0] = _mm512_reduce_add_ps(a0);
  out4[1] = _mm512_reduce_add_ps(a1);
  out4[2] = _mm512_reduce_add_ps(a2);
  out4[3] = _mm512_reduce_add_ps(a3);
#else
  out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
  for (; i < d; ++i) {
    float xv = x[i];
    out4[0] += xv * Fp16ToFloatScalar(w0[i]);
    out4[1] += xv * Fp16ToFloatScalar(w1[i]);
    out4[2] += xv * Fp16ToFloatScalar(w2[i]);
    out4[3] += xv * Fp16ToFloatScalar(w3[i]);
  }
}

// Fast AVX-512 dot product: float32[d] . fp16[d]
inline float DotF32Fp16(const float* x, const uint16_t* w_fp16, uint32_t d) {
  uint32_t i = 0;
#if defined(__AVX512F__)
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  for (; i + 32 <= d; i += 32) {
    __m512 x0 = _mm512_loadu_ps(x + i);
    __m512 x1 = _mm512_loadu_ps(x + i + 16);
    __m512 w0 = _mm512_cvtph_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_fp16 + i)));
    __m512 w1 = _mm512_cvtph_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_fp16 + i + 16)));
    acc0 = _mm512_fmadd_ps(x0, w0, acc0);
    acc1 = _mm512_fmadd_ps(x1, w1, acc1);
  }
  acc0 = _mm512_add_ps(acc0, acc1);
  for (; i + 16 <= d; i += 16) {
    __m512 x0 = _mm512_loadu_ps(x + i);
    __m512 w0 = _mm512_cvtph_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_fp16 + i)));
    acc0 = _mm512_fmadd_ps(x0, w0, acc0);
  }
  float sum = _mm512_reduce_add_ps(acc0);
#else
  float sum = 0.0f;
#endif
  for (; i < d; ++i) {
    sum += x[i] * Fp16ToFloatScalar(w_fp16[i]);
  }
  return sum;
}

// Vectorized AXPY: y[0..n-1] += a * x[0..n-1]
inline void AxpyF32(float a, const float* x, float* y, uint32_t n) {
  uint32_t i = 0;
#if defined(__AVX512F__)
  __m512 va = _mm512_set1_ps(a);
  for (; i + 16 <= n; i += 16) {
    __m512 vy = _mm512_loadu_ps(y + i);
    __m512 vx = _mm512_loadu_ps(x + i);
    _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, vx, vy));
  }
#endif
  for (; i < n; ++i) {
    y[i] += a * x[i];
  }
}

// Vectorized Scale: y[0..n-1] *= a
inline void ScaleF32(float a, float* y, uint32_t n) {
  uint32_t i = 0;
#if defined(__AVX512F__)
  __m512 va = _mm512_set1_ps(a);
  for (; i + 16 <= n; i += 16) {
    __m512 vy = _mm512_loadu_ps(y + i);
    _mm512_storeu_ps(y + i, _mm512_mul_ps(va, vy));
  }
#endif
  for (; i < n; ++i) {
    y[i] *= a;
  }
}

// In-place Cholesky factorization of symmetric positive definite A (d x d,
// row-major, lower triangle written with L such that A = L * L^T).
bool CholeskyDecompose(float* a, uint32_t d) {
  for (uint32_t i = 0; i < d; ++i) {
    float* row_i = a + static_cast<size_t>(i) * d;
    for (uint32_t j = 0; j < i; ++j) {
      const float* row_j = a + static_cast<size_t>(j) * d;
      float sum = row_i[j];
      uint32_t k = 0;
#if defined(__AVX512F__)
      __m512 acc = _mm512_setzero_ps();
      for (; k + 16 <= j; k += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(row_i + k),
                              _mm512_loadu_ps(row_j + k), acc);
      }
      sum -= _mm512_reduce_add_ps(acc);
#endif
      for (; k < j; ++k) {
        sum -= row_i[k] * row_j[k];
      }
      row_i[j] = sum / row_j[j];
    }
    float diag = row_i[i];
    uint32_t k = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; k + 16 <= i; k += 16) {
      __m512 v = _mm512_loadu_ps(row_i + k);
      acc = _mm512_fmadd_ps(v, v, acc);
    }
    diag -= _mm512_reduce_add_ps(acc);
#endif
    for (; k < i; ++k) {
      diag -= row_i[k] * row_i[k];
    }
    if (diag <= 1e-12f) return false;
    row_i[i] = std::sqrt(diag);
  }
  return true;
}

// Blocked lower-triangle G = f_pow * G + X^T * X (X is [block_len x d] row-major).
// Computes lower triangle and mirrors to upper triangle so G stays symmetric.
void UpdateGramLowerBlocked(float* g, float f_pow, const float* x_blk,
                            uint32_t block_len, uint32_t d) {
  // Transpose X [block_len x d] -> Xt [d x block_len] for contiguous SIMD dots!
  std::vector<float> xt(static_cast<size_t>(d) * block_len);
  for (uint32_t s = 0; s < block_len; ++s) {
    const float* xs = x_blk + static_cast<size_t>(s) * d;
    for (uint32_t i = 0; i < d; ++i) {
      xt[static_cast<size_t>(i) * block_len + s] = xs[i];
    }
  }
  for (uint32_t i = 0; i < d; ++i) {
    const float* xti = xt.data() + static_cast<size_t>(i) * block_len;
    float* gi = g + static_cast<size_t>(i) * d;
    uint32_t j = 0;
    for (; j + 3 <= i; j += 4) {
      const float* xj0 = xt.data() + static_cast<size_t>(j + 0) * block_len;
      const float* xj1 = xt.data() + static_cast<size_t>(j + 1) * block_len;
      const float* xj2 = xt.data() + static_cast<size_t>(j + 2) * block_len;
      const float* xj3 = xt.data() + static_cast<size_t>(j + 3) * block_len;
      uint32_t s = 0;
#if defined(__AVX512F__)
      __m512 a0 = _mm512_setzero_ps();
      __m512 a1 = _mm512_setzero_ps();
      __m512 a2 = _mm512_setzero_ps();
      __m512 a3 = _mm512_setzero_ps();
      for (; s + 16 <= block_len; s += 16) {
        __m512 vi = _mm512_loadu_ps(xti + s);
        a0 = _mm512_fmadd_ps(vi, _mm512_loadu_ps(xj0 + s), a0);
        a1 = _mm512_fmadd_ps(vi, _mm512_loadu_ps(xj1 + s), a1);
        a2 = _mm512_fmadd_ps(vi, _mm512_loadu_ps(xj2 + s), a2);
        a3 = _mm512_fmadd_ps(vi, _mm512_loadu_ps(xj3 + s), a3);
      }
      float d0 = _mm512_reduce_add_ps(a0);
      float d1 = _mm512_reduce_add_ps(a1);
      float d2 = _mm512_reduce_add_ps(a2);
      float d3 = _mm512_reduce_add_ps(a3);
#else
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#endif
      for (; s < block_len; ++s) {
        float vi = xti[s];
        d0 += vi * xj0[s];
        d1 += vi * xj1[s];
        d2 += vi * xj2[s];
        d3 += vi * xj3[s];
      }
      gi[j + 0] = f_pow * gi[j + 0] + d0;
      gi[j + 1] = f_pow * gi[j + 1] + d1;
      gi[j + 2] = f_pow * gi[j + 2] + d2;
      gi[j + 3] = f_pow * gi[j + 3] + d3;
    }
    for (; j <= i; ++j) {
      const float* xtj = xt.data() + static_cast<size_t>(j) * block_len;
      uint32_t s = 0;
#if defined(__AVX512F__)
      __m512 acc = _mm512_setzero_ps();
      for (; s + 16 <= block_len; s += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(xti + s),
                              _mm512_loadu_ps(xtj + s), acc);
      }
      float dot = _mm512_reduce_add_ps(acc);
#else
      float dot = 0.0f;
#endif
      for (; s < block_len; ++s) dot += xti[s] * xtj[s];
      gi[j] = f_pow * gi[j] + dot;
    }
  }
  // Mirror lower triangle -> upper triangle.
  for (uint32_t i = 0; i < d; ++i) {
    const float* gi = g + static_cast<size_t>(i) * d;
    for (uint32_t j = 0; j < i; ++j) {
      g[static_cast<size_t>(j) * d + i] = gi[j];
    }
  }
}

// Solve (L * L^T) * X = B in-place on B (d x nrhs, row-major) using 64-col
// AVX-512 register blocking for BOTH forward and back substitution (transposing
// L -> Lt once so back substitution also does zero inner-loop stores).
void CholeskySolveMultiRhs(const float* l_mat, float* b, uint32_t d,
                           uint32_t nrhs) {
#if defined(__AVX512F__)
  // Transpose lower-triangular L -> upper-triangular Lt once (O(d^2), ~0.1 ms).
  std::vector<float> lt(static_cast<size_t>(d) * d, 0.0f);
  for (uint32_t i = 0; i < d; ++i) {
    const float* l_row = l_mat + static_cast<size_t>(i) * d;
    for (uint32_t k = 0; k <= i; ++k) {
      lt[static_cast<size_t>(k) * d + i] = l_row[k];
    }
  }
  uint32_t c = 0;
  for (; c + 64 <= nrhs; c += 64) {
    // Forward substitution: L * Z = B for columns [c..c+63]
    for (uint32_t i = 0; i < d; ++i) {
      const float* l_row = l_mat + static_cast<size_t>(i) * d;
      float* bi = b + static_cast<size_t>(i) * nrhs + c;
      __m512 r0 = _mm512_loadu_ps(bi + 0);
      __m512 r1 = _mm512_loadu_ps(bi + 16);
      __m512 r2 = _mm512_loadu_ps(bi + 32);
      __m512 r3 = _mm512_loadu_ps(bi + 48);
      for (uint32_t k = 0; k < i; ++k) {
        __m512 vl = _mm512_set1_ps(l_row[k]);
        const float* bk = b + static_cast<size_t>(k) * nrhs + c;
        r0 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 0), r0);
        r1 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 16), r1);
        r2 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 32), r2);
        r3 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 48), r3);
      }
      __m512 inv = _mm512_set1_ps(1.0f / l_row[i]);
      _mm512_storeu_ps(bi + 0, _mm512_mul_ps(r0, inv));
      _mm512_storeu_ps(bi + 16, _mm512_mul_ps(r1, inv));
      _mm512_storeu_ps(bi + 32, _mm512_mul_ps(r2, inv));
      _mm512_storeu_ps(bi + 48, _mm512_mul_ps(r3, inv));
    }
    // Back substitution: L^T * X = Z (zero stores inside k loop!)
    for (int32_t i = static_cast<int32_t>(d) - 1; i >= 0; --i) {
      const float* lt_row = lt.data() + static_cast<size_t>(i) * d;
      float* bi = b + static_cast<size_t>(i) * nrhs + c;
      __m512 r0 = _mm512_loadu_ps(bi + 0);
      __m512 r1 = _mm512_loadu_ps(bi + 16);
      __m512 r2 = _mm512_loadu_ps(bi + 32);
      __m512 r3 = _mm512_loadu_ps(bi + 48);
      for (uint32_t k = static_cast<uint32_t>(i) + 1; k < d; ++k) {
        __m512 vl = _mm512_set1_ps(lt_row[k]);
        const float* bk = b + static_cast<size_t>(k) * nrhs + c;
        r0 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 0), r0);
        r1 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 16), r1);
        r2 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 32), r2);
        r3 = _mm512_fnmadd_ps(vl, _mm512_loadu_ps(bk + 48), r3);
      }
      __m512 inv = _mm512_set1_ps(1.0f / lt_row[i]);
      _mm512_storeu_ps(bi + 0, _mm512_mul_ps(r0, inv));
      _mm512_storeu_ps(bi + 16, _mm512_mul_ps(r1, inv));
      _mm512_storeu_ps(bi + 32, _mm512_mul_ps(r2, inv));
      _mm512_storeu_ps(bi + 48, _mm512_mul_ps(r3, inv));
    }
  }
  if (c == nrhs) return;
#endif
  // Scalar/tail fallback for remaining columns (if nrhs not multiple of 64).
  for (uint32_t i = 0; i < d; ++i) {
    const float* l_row = l_mat + static_cast<size_t>(i) * d;
    float* b_row = b + static_cast<size_t>(i) * nrhs;
    for (uint32_t k = 0; k < i; ++k) {
      float lik = l_row[k];
      if (lik != 0.0f) {
        AxpyF32(-lik, b + static_cast<size_t>(k) * nrhs, b_row, nrhs);
      }
    }
    ScaleF32(1.0f / l_row[i], b_row, nrhs);
  }
  for (int32_t i = static_cast<int32_t>(d) - 1; i >= 0; --i) {
    const float lii = l_mat[static_cast<size_t>(i) * d + i];
    float* b_row = b + static_cast<size_t>(i) * nrhs;
    ScaleF32(1.0f / lii, b_row, nrhs);
    for (int32_t k = 0; k < i; ++k) {
      const float lik = l_mat[static_cast<size_t>(i) * d + k];
      if (lik != 0.0f) {
        AxpyF32(-lik, b_row, b + static_cast<size_t>(k) * nrhs, nrhs);
      }
    }
  }
}

void PackUpperTriangleFp16Scaled(const float* g_full, uint16_t* g_tri,
                                 uint32_t d, float* out_scale) {
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < d; ++i) {
    const float* row = g_full + static_cast<size_t>(i) * d;
    for (uint32_t j = i; j < d; ++j) {
      float a = std::fabs(row[j]);
      if (a > max_abs) max_abs = a;
    }
  }
  const float scale = (max_abs > 1e-12f) ? (max_abs / 16384.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  *out_scale = scale;

  std::vector<float> tmp(d);
  size_t off = 0;
  for (uint32_t i = 0; i < d; ++i) {
    const float* row = g_full + static_cast<size_t>(i) * d + i;
    const uint32_t len = d - i;
    for (uint32_t k = 0; k < len; ++k) tmp[k] = row[k] * inv_scale;
    ConvertF32ToFp16(tmp.data(), g_tri + off, len);
    off += len;
  }
}

void UnpackUpperTriangleFp16Scaled(const uint16_t* g_tri, float* g_full,
                                   uint32_t d, float scale) {
  size_t off = 0;
  for (uint32_t i = 0; i < d; ++i) {
    float* row = g_full + static_cast<size_t>(i) * d;
    const uint32_t len = d - i;
    ConvertFp16ToF32(g_tri + off, row + i, len);
    ScaleF32(scale, row + i, len);
    off += len;
    for (uint32_t j = i + 1; j < d; ++j) {
      g_full[static_cast<size_t>(j) * d + i] = row[j];
    }
  }
}

}  // namespace

// ============================================================================
// OnlineGeometricRls
// ============================================================================

OnlineGeometricRls::OnlineGeometricRls(const RlsPredictorConfig& config)
    : cfg_(config) {
  const uint32_t L = cfg_.n_layers;
  const uint32_t E = cfg_.n_experts;
  const uint32_t D = cfg_.latent_dim;
  tri_elems_ = static_cast<uint64_t>(D) * (D + 1) / 2ULL;

  // Compact persistent state (exact 36.81 MiB for L=28, D=768, E=512).
  w_layer_ptrs_.resize(L);
  w_layer_mu_.resize(L);
  for (uint32_t l = 0; l < L; ++l) {
    w_layer_ptrs_[l] = std::make_unique<uint16_t[]>(static_cast<size_t>(E) * D);
    std::memset(w_layer_ptrs_[l].get(), 0,
                static_cast<size_t>(E) * D * sizeof(uint16_t));
  }
  g_fp16_tri_.assign(static_cast<size_t>(L) * tri_elems_, 0);
  xbar_fp16_.assign(static_cast<size_t>(L) * D, 0);
  g_fp16_scale_.assign(L, 1.0f);
  layer_solved_ = std::make_unique<std::atomic<uint32_t>[]>(L);
  for (uint32_t l = 0; l < L; ++l) {
    layer_solved_[l].store(0, std::memory_order_relaxed);
  }

  if (!cfg_.compact_fp16_state) {
    g_fp32_.assign(static_cast<size_t>(L) * D * D, 0.0f);
    c_fp32_.assign(static_cast<size_t>(L) * D * E, 0.0f);
    xbar_cur_f64_.assign(static_cast<size_t>(L) * D, 0.0);
  }

  const uint32_t ring_h = cfg_.horizon + 2;
  h_ring_bf16_.assign(static_cast<size_t>(L) * ring_h * D, 0);
  layer_step_.assign(L, 0);

  front_batch_.block_len = 0;
  if (cfg_.compact_fp16_state) {
    front_batch_.x_u16.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0);
    front_batch_.xbar_u16.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0);
  } else {
    front_batch_.x_f32.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0.0f);
    front_batch_.xbar_f32.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0.0f);
  }
  front_batch_.idx.assign(static_cast<size_t>(L) * cfg_.update_every * 16, -1);
  front_batch_.topk.assign(static_cast<size_t>(L) * cfg_.update_every, 0);

  if (cfg_.async_background_solve) {
    // Pre-allocate 1 spare batch so 128-tok handoff does 0 allocations/page-faults
    SolveBatch spare;
    if (cfg_.compact_fp16_state) {
      spare.x_u16.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0);
      spare.xbar_u16.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0);
    } else {
      spare.x_f32.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0.0f);
      spare.xbar_f32.assign(static_cast<size_t>(L) * cfg_.update_every * D, 0.0f);
    }
    spare.idx.assign(static_cast<size_t>(L) * cfg_.update_every * 16, -1);
    spare.topk.assign(static_cast<size_t>(L) * cfg_.update_every, 0);
    bg_free_batches_.push_back(std::move(spare));
    bg_thread_ = std::thread(&OnlineGeometricRls::BackgroundWorkerLoop, this);
  }

  const uint32_t pt = std::min(cfg_.predict_threads, L);
  if (pt > 1) {
    pred_threads_.reserve(pt - 1);
    for (uint32_t tid = 1; tid < pt; ++tid) {
      pred_threads_.emplace_back(&OnlineGeometricRls::PredictWorkerLoop, this, tid);
    }
  }
}

OnlineGeometricRls::~OnlineGeometricRls() {
  if (!pred_threads_.empty()) {
    {
      std::lock_guard<std::mutex> lk(pred_mu_);
      pred_stop_ = true;
    }
    pred_cv_.notify_all();
    for (auto& t : pred_threads_) {
      if (t.joinable()) t.join();
    }
  }
  if (bg_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(bg_mu_);
      bg_stop_ = true;
    }
    bg_cv_.notify_one();
    bg_thread_.join();
  }
}

uint64_t OnlineGeometricRls::PersistentStateBytes() const {
  const uint64_t w_bytes =
      static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_experts * cfg_.latent_dim *
      sizeof(uint16_t);
  uint64_t bytes = w_bytes +
                   g_fp16_tri_.size() * sizeof(uint16_t) +
                   xbar_fp16_.size() * sizeof(uint16_t);
  if (!cfg_.compact_fp16_state) {
    bytes += g_fp32_.size() * sizeof(float) + c_fp32_.size() * sizeof(float) +
             xbar_cur_f64_.size() * sizeof(double);
  }
  return bytes;
}

uint64_t OnlineGeometricRls::TotalWorkingSetBytes() const {
  uint64_t bytes = PersistentStateBytes();
  bytes += g_fp16_scale_.size() * sizeof(float);
  bytes += h_ring_bf16_.size() * sizeof(uint16_t);
  bytes += layer_step_.size() * sizeof(uint32_t);
  auto batch_bytes = [](const SolveBatch& b) -> uint64_t {
    return b.x_u16.capacity() * sizeof(uint16_t) +
           b.xbar_u16.capacity() * sizeof(uint16_t) +
           b.x_f32.capacity() * sizeof(float) +
           b.xbar_f32.capacity() * sizeof(float) +
           b.idx.capacity() * sizeof(int32_t) +
           b.topk.capacity() * sizeof(uint8_t);
  };
  bytes += batch_bytes(front_batch_);
  if (cfg_.async_background_solve) {
    // Account for the double-buffered spare SolveBatch (#882 F01).
    bytes += batch_bytes(front_batch_);
  }
  return bytes;
}

void OnlineGeometricRls::PredictLayer(uint32_t layer, const float* h_t,
                                      float* out_scores) const {
  const uint32_t E = cfg_.n_experts;
  if (layer_solved_[layer].load(std::memory_order_acquire) == 0) {
    std::memset(out_scores, 0, static_cast<size_t>(E) * sizeof(float));
    return;
  }
  const uint32_t D = cfg_.latent_dim;
  std::lock_guard<std::mutex> lk(w_layer_mu_[layer]);
  const uint16_t* w_l = w_layer_ptrs_[layer].get();
  uint32_t e = 0;
  for (; e + 4 <= E; e += 4) {
    DotF32Fp16x4(h_t,
                 w_l + static_cast<size_t>(e + 0) * D,
                 w_l + static_cast<size_t>(e + 1) * D,
                 w_l + static_cast<size_t>(e + 2) * D,
                 w_l + static_cast<size_t>(e + 3) * D,
                 D, out_scores + e);
  }
  for (; e < E; ++e) {
    out_scores[e] = DotF32Fp16(h_t, w_l + static_cast<size_t>(e) * D, D);
  }
}

void OnlineGeometricRls::PredictWorkerLoop(uint32_t tid) {
  const uint32_t L = cfg_.n_layers;
  const uint32_t E = cfg_.n_experts;
  const uint32_t D = cfg_.latent_dim;
  const uint32_t n_workers = static_cast<uint32_t>(pred_threads_.size()) + 1U;
  uint64_t seen_gen = 0;
  for (;;) {
    const float* h_all = nullptr;
    float* out_scores = nullptr;
    {
      std::unique_lock<std::mutex> lk(pred_mu_);
      pred_cv_.wait(lk, [this, seen_gen]() {
        return pred_stop_ || pred_gen_ != seen_gen;
      });
      if (pred_stop_) return;
      seen_gen = pred_gen_;
      h_all = pred_h_all_;
      out_scores = pred_out_;
    }
    for (uint32_t l = tid; l < L; l += n_workers) {
      PredictLayer(l, h_all + static_cast<size_t>(l) * D,
                   out_scores + static_cast<size_t>(l) * E);
    }
    {
      std::lock_guard<std::mutex> lk(pred_mu_);
      if (--pred_remaining_ == 0) {
        pred_done_cv_.notify_one();
      }
    }
  }
}

void OnlineGeometricRls::PredictAllLayers(const float* h_all,
                                          float* out_scores) const {
  const uint32_t L = cfg_.n_layers;
  const uint32_t E = cfg_.n_experts;
  const uint32_t D = cfg_.latent_dim;
  if (pred_threads_.empty()) {
    for (uint32_t l = 0; l < L; ++l) {
      PredictLayer(l, h_all + static_cast<size_t>(l) * D,
                   out_scores + static_cast<size_t>(l) * E);
    }
    return;
  }
  const uint32_t n_workers = static_cast<uint32_t>(pred_threads_.size()) + 1U;
  {
    std::lock_guard<std::mutex> lk(pred_mu_);
    pred_h_all_ = h_all;
    pred_out_ = out_scores;
    pred_remaining_ = n_workers - 1U;
    pred_gen_++;
  }
  pred_cv_.notify_all();
  for (uint32_t l = 0; l < L; l += n_workers) {
    PredictLayer(l, h_all + static_cast<size_t>(l) * D,
                 out_scores + static_cast<size_t>(l) * E);
  }
  std::unique_lock<std::mutex> lk(pred_mu_);
  pred_done_cv_.wait(lk, [this]() { return pred_remaining_ == 0; });
}

void OnlineGeometricRls::ObserveLayer(uint32_t layer, const float* h_t,
                                      const int32_t* active_experts,
                                      uint32_t topk) {
  const uint32_t D = cfg_.latent_dim;
  const uint32_t U = cfg_.update_every;
  const uint32_t H = cfg_.horizon;
  const uint32_t ring_h = H + 2;
  const uint32_t step = layer_step_[layer];
  const uint32_t bslot = step % U;

  // Compute causal geometric xbar[step] using H[step - 1] (and removing
  // gamma^(H+1) * H[step - 1 - H] for exact finite horizon).
  const size_t slot_off = (static_cast<size_t>(layer) * U + bslot) * D;
  if (step == 0) {
    if (cfg_.compact_fp16_state) {
      std::memset(front_batch_.xbar_u16.data() + slot_off, 0, D * sizeof(uint16_t));
    } else {
      std::memset(front_batch_.xbar_f32.data() + slot_off, 0, D * sizeof(float));
    }
  } else {
    const double r = static_cast<double>(cfg_.gamma);
    const double rp = (H > 0) ? std::pow(r, static_cast<double>(H + 1)) : 0.0;
    const uint32_t prev_slot = (step - 1) % ring_h;
    const uint16_t* h_prev =
        h_ring_bf16_.data() + (static_cast<size_t>(layer) * ring_h + prev_slot) * D;
    const bool drop_old = (H > 0 && step > H);
    const uint16_t* h_old = nullptr;
    if (drop_old) {
      const uint32_t old_slot = (step - 1 - H) % ring_h;
      h_old = h_ring_bf16_.data() +
              (static_cast<size_t>(layer) * ring_h + old_slot) * D;
    }

    if (!cfg_.compact_fp16_state) {
      float* dst_xb = front_batch_.xbar_f32.data() + slot_off;
      double* cur = xbar_cur_f64_.data() + static_cast<size_t>(layer) * D;
      for (uint32_t i = 0; i < D; ++i) {
        double v = cur[i] * r + r * static_cast<double>(Bf16ToFloat(h_prev[i]));
        if (drop_old) {
          v -= rp * static_cast<double>(Bf16ToFloat(h_old[i]));
        }
        cur[i] = v;
        dst_xb[i] = static_cast<float>(v);
      }
      ConvertF32ToFp16(dst_xb, xbar_fp16_.data() + static_cast<size_t>(layer) * D, D);
    } else {
      uint16_t* dst_xb16 = front_batch_.xbar_u16.data() + slot_off;
      uint16_t* xbar_l = xbar_fp16_.data() + static_cast<size_t>(layer) * D;
      uint32_t i = 0;
#if defined(__AVX512F__)
      const __m512 vr = _mm512_set1_ps(static_cast<float>(r));
      const __m512 vrp = _mm512_set1_ps(static_cast<float>(rp));
      for (; i + 16 <= D; i += 16) {
        __m512 vcur = _mm512_cvtph_ps(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xbar_l + i)));
        __m256i hp16 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(h_prev + i));
        __m512 vprev = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(hp16), 16));
        __m512 vv = _mm512_fmadd_ps(vprev, vr, _mm512_mul_ps(vcur, vr));
        if (drop_old) {
          __m256i ho16 = _mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(h_old + i));
          __m512 vold = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(ho16), 16));
          vv = _mm512_fnmadd_ps(vold, vrp, vv);
        }
        __m256i h16 = _mm512_cvtps_ph(vv, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_xb16 + i), h16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xbar_l + i), h16);
      }
#endif
      for (; i < D; ++i) {
        float cur = Fp16ToFloatScalar(xbar_l[i]);
        float v = static_cast<float>(cur * r + r * Bf16ToFloat(h_prev[i]));
        if (drop_old) {
          v -= static_cast<float>(rp * Bf16ToFloat(h_old[i]));
        }
        uint16_t h16 = FloatToFp16Scalar(v);
        dst_xb16[i] = h16;
        xbar_l[i] = h16;
      }
    }
  }

  // Record current h_t into mini-batch and ring buffer (BF16 = exact for BF16 h_t).
  const uint32_t cur_slot = step % ring_h;
  uint16_t* ring_dst =
      h_ring_bf16_.data() + (static_cast<size_t>(layer) * ring_h + cur_slot) * D;
  uint32_t ri = 0;
#if defined(__AVX512F__)
  for (; ri + 16 <= D; ri += 16) {
    __m512i vu = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(h_t + ri));
    __m256i vb = _mm512_cvtepi32_epi16(_mm512_srli_epi32(vu, 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ring_dst + ri), vb);
  }
#endif
  for (; ri < D; ++ri) {
    ring_dst[ri] = FloatToBf16(h_t[ri]);
  }
  if (cfg_.compact_fp16_state) {
    std::memcpy(front_batch_.x_u16.data() + slot_off, ring_dst, D * sizeof(uint16_t));
  } else {
    std::memcpy(front_batch_.x_f32.data() + slot_off, h_t, D * sizeof(float));
  }

  // Record sparse active expert indices (top-k <= 16).
  uint32_t k = std::min(topk, 16U);
  int32_t* dst_idx =
      front_batch_.idx.data() + (static_cast<size_t>(layer) * U + bslot) * 16;
  for (uint32_t j = 0; j < k; ++j) {
    dst_idx[j] = active_experts[j];
  }
  front_batch_.topk[static_cast<size_t>(layer) * U + bslot] =
      static_cast<uint8_t>(k);
  layer_step_[layer] = step + 1;
}

void OnlineGeometricRls::UpdateLayerBlockFromBatch(uint32_t layer,
                                                   const SolveBatch& batch,
                                                   uint32_t block_len) {
  if (block_len == 0) return;
  const uint32_t D = cfg_.latent_dim;
  const uint32_t E = cfg_.n_experts;
  const uint32_t U = cfg_.update_every;
  const float f_pow = std::pow(cfg_.forget, static_cast<float>(cfg_.update_every));

  std::vector<float> x_unpacked;
  std::vector<float> xb_unpacked;
  const float* x_blk = nullptr;
  const float* xb_blk = nullptr;
  if (cfg_.compact_fp16_state) {
    const size_t n_el = static_cast<size_t>(block_len) * D;
    x_unpacked.resize(n_el);
    xb_unpacked.resize(n_el);
    const uint16_t* xu = batch.x_u16.data() + static_cast<size_t>(layer) * U * D;
    const uint16_t* xbu = batch.xbar_u16.data() + static_cast<size_t>(layer) * U * D;
    for (size_t i = 0; i < n_el; ++i) {
      x_unpacked[i] = Bf16ToFloat(xu[i]);
    }
    ConvertFp16ToF32(xbu, xb_unpacked.data(), static_cast<uint32_t>(n_el));
    x_blk = x_unpacked.data();
    xb_blk = xb_unpacked.data();
  } else {
    x_blk = batch.x_f32.data() + static_cast<size_t>(layer) * U * D;
    xb_blk = batch.xbar_f32.data() + static_cast<size_t>(layer) * U * D;
  }
  const int32_t* idx_blk = batch.idx.data() + static_cast<size_t>(layer) * U * 16;
  const uint8_t* k_blk = batch.topk.data() + static_cast<size_t>(layer) * U;

  std::vector<float> g_mat(static_cast<size_t>(D) * D, 0.0f);
  std::vector<float> c_mat(static_cast<size_t>(D) * E, 0.0f);

  if (!cfg_.compact_fp16_state) {
    float* g_dst = g_fp32_.data() + static_cast<size_t>(layer) * D * D;
    float* c_dst = c_fp32_.data() + static_cast<size_t>(layer) * D * E;
    UpdateGramLowerBlocked(g_dst, f_pow, x_blk, block_len, D);
    ScaleF32(f_pow, c_dst, D * E);

    for (uint32_t s = 0; s < block_len; ++s) {
      const float* xbs = xb_blk + static_cast<size_t>(s) * D;
      const int32_t* exps = idx_blk + static_cast<size_t>(s) * 16;
      const uint32_t k = k_blk[s];
      for (uint32_t j = 0; j < k; ++j) {
        int32_t e = exps[j];
        if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
        for (uint32_t i = 0; i < D; ++i) {
          c_dst[static_cast<size_t>(i) * E + e] += xbs[i];
        }
      }
    }
    std::memcpy(g_mat.data(), g_dst, static_cast<size_t>(D) * D * sizeof(float));
    std::memcpy(c_mat.data(), c_dst, static_cast<size_t>(D) * E * sizeof(float));
    PackUpperTriangleFp16Scaled(
        g_dst, g_fp16_tri_.data() + static_cast<size_t>(layer) * tri_elems_, D,
        &g_fp16_scale_[layer]);
  } else {
    UnpackUpperTriangleFp16Scaled(
        g_fp16_tri_.data() + static_cast<size_t>(layer) * tri_elems_, g_mat.data(), D,
        g_fp16_scale_[layer]);
    double tr_old = 0.0;
    for (uint32_t i = 0; i < D; ++i) tr_old += g_mat[static_cast<size_t>(i) * D + i];
    const float diag_old = static_cast<float>(tr_old / D);

    if (diag_old > 1e-8f) {
      std::vector<float> w_old(static_cast<size_t>(D) * E);
      std::vector<float> w_tmp(D);
      {
        // Snapshot current W_fp16 layer buffer under per-layer mutex
        std::lock_guard<std::mutex> lk(w_layer_mu_[layer]);
        const uint16_t* w_l = w_layer_ptrs_[layer].get();
        for (uint32_t e = 0; e < E; ++e) {
          ConvertFp16ToF32(w_l + static_cast<size_t>(e) * D, w_tmp.data(), D);
          for (uint32_t i = 0; i < D; ++i) {
            w_old[static_cast<size_t>(i) * E + e] = w_tmp[i];
          }
        }
      }
      const float reg_old = cfg_.lambda * diag_old;
      for (uint32_t i = 0; i < D; ++i) {
        g_mat[static_cast<size_t>(i) * D + i] += reg_old;
      }
#if defined(__AVX512F__)
      for (uint32_t c = 0; c + 64 <= E; c += 64) {
        for (uint32_t i = 0; i < D; ++i) {
          const float* gi = g_mat.data() + static_cast<size_t>(i) * D;
          __m512 a0 = _mm512_setzero_ps();
          __m512 a1 = _mm512_setzero_ps();
          __m512 a2 = _mm512_setzero_ps();
          __m512 a3 = _mm512_setzero_ps();
          for (uint32_t k = 0; k < D; ++k) {
            __m512 vg = _mm512_set1_ps(gi[k]);
            const float* wk = w_old.data() + static_cast<size_t>(k) * E + c;
            a0 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(wk + 0), a0);
            a1 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(wk + 16), a1);
            a2 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(wk + 32), a2);
            a3 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(wk + 48), a3);
          }
          __m512 vf = _mm512_set1_ps(f_pow);
          float* ci = c_mat.data() + static_cast<size_t>(i) * E + c;
          _mm512_storeu_ps(ci + 0, _mm512_mul_ps(a0, vf));
          _mm512_storeu_ps(ci + 16, _mm512_mul_ps(a1, vf));
          _mm512_storeu_ps(ci + 32, _mm512_mul_ps(a2, vf));
          _mm512_storeu_ps(ci + 48, _mm512_mul_ps(a3, vf));
        }
      }
#else
      for (uint32_t i = 0; i < D; ++i) {
        const float* gi = g_mat.data() + static_cast<size_t>(i) * D;
        float* ci = c_mat.data() + static_cast<size_t>(i) * E;
        for (uint32_t k = 0; k < D; ++k) {
          AxpyF32(f_pow * gi[k], w_old.data() + static_cast<size_t>(k) * E, ci, E);
        }
      }
#endif
      for (uint32_t i = 0; i < D; ++i) {
        g_mat[static_cast<size_t>(i) * D + i] -= reg_old;
      }
    }

    UpdateGramLowerBlocked(g_mat.data(), f_pow, x_blk, block_len, D);
    for (uint32_t s = 0; s < block_len; ++s) {
      const float* xbs = xb_blk + static_cast<size_t>(s) * D;
      const int32_t* exps = idx_blk + static_cast<size_t>(s) * 16;
      const uint32_t k = k_blk[s];
      for (uint32_t j = 0; j < k; ++j) {
        int32_t e = exps[j];
        if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
        for (uint32_t i = 0; i < D; ++i) {
          c_mat[static_cast<size_t>(i) * E + e] += xbs[i];
        }
      }
    }
    PackUpperTriangleFp16Scaled(
        g_mat.data(), g_fp16_tri_.data() + static_cast<size_t>(layer) * tri_elems_, D,
        &g_fp16_scale_[layer]);
  }

  double trace = 0.0;
  for (uint32_t i = 0; i < D; ++i) {
    trace += g_mat[static_cast<size_t>(i) * D + i];
  }
  const float diag_sc = static_cast<float>(trace / D);
  if (diag_sc <= 1e-8f) return;

  const float reg = cfg_.lambda * diag_sc;
  for (uint32_t i = 0; i < D; ++i) {
    g_mat[static_cast<size_t>(i) * D + i] += reg;
  }

  if (!CholeskyDecompose(g_mat.data(), D)) {
    return;
  }
  CholeskySolveMultiRhs(g_mat.data(), c_mat.data(), D, E);

  // Double-buffered per-layer W_fp16 swap: fill transient 768 KiB buffer, then
  // O(1) pointer swap under per-layer mutex (~5 ns) so PredictLayer never blocks!
  auto w_new = std::make_unique<uint16_t[]>(static_cast<size_t>(E) * D);
  for (uint32_t e = 0; e < E; ++e) {
    uint16_t* we = w_new.get() + static_cast<size_t>(e) * D;
    for (uint32_t i = 0; i < D; ++i) {
      we[i] = FloatToFp16Scalar(c_mat[static_cast<size_t>(i) * E + e]);
    }
  }
  {
    std::lock_guard<std::mutex> lk(w_layer_mu_[layer]);
    w_layer_ptrs_[layer].swap(w_new);
  }
  layer_solved_[layer].fetch_add(1, std::memory_order_release);
}

void OnlineGeometricRls::ExecuteBatchSolve(const SolveBatch& batch,
                                           uint32_t req_threads) {
  if (batch.block_len == 0) return;
  const uint32_t L = cfg_.n_layers;
  const uint32_t n_threads = std::min(std::max(req_threads, 1U), L);

  if (n_threads <= 1) {
    for (uint32_t l = 0; l < L; ++l) {
      UpdateLayerBlockFromBatch(l, batch, batch.block_len);
    }
  } else {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (uint32_t tid = 0; tid < n_threads; ++tid) {
      workers.emplace_back([this, tid, n_threads, L, &batch]() {
        for (uint32_t l = tid; l < L; l += n_threads) {
          UpdateLayerBlockFromBatch(l, batch, batch.block_len);
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  solve_count_.fetch_add(1, std::memory_order_release);
}

void OnlineGeometricRls::EnqueueBackgroundBatch(SolveBatch&& batch) {
  {
    std::lock_guard<std::mutex> lk(bg_mu_);
    bg_queue_.push_back(std::move(batch));
  }
  bg_cv_.notify_one();
}

void OnlineGeometricRls::BackgroundWorkerLoop() {
  for (;;) {
    SolveBatch job;
    {
      std::unique_lock<std::mutex> lk(bg_mu_);
      bg_cv_.wait(lk, [this]() { return bg_stop_ || !bg_queue_.empty(); });
      if (bg_stop_ && bg_queue_.empty()) {
        return;
      }
      job = std::move(bg_queue_.front());
      bg_queue_.pop_front();
      bg_busy_ = true;
    }

    ExecuteBatchSolve(job, cfg_.bg_solve_threads);

    {
      std::lock_guard<std::mutex> lk(bg_mu_);
      if (bg_free_batches_.size() < 2) {
        job.block_len = 0;
        bg_free_batches_.push_back(std::move(job));
      }
      bg_busy_ = false;
      if (bg_queue_.empty()) {
        bg_done_cv_.notify_all();
      }
    }
  }
}

void OnlineGeometricRls::WaitForBackgroundSolve() {
  if (!cfg_.async_background_solve) return;
  std::unique_lock<std::mutex> lk(bg_mu_);
  bg_done_cv_.wait(lk, [this]() { return !bg_busy_ && bg_queue_.empty(); });
}

void OnlineGeometricRls::EndToken() {
  const uint32_t L = cfg_.n_layers;
  const uint32_t D = cfg_.latent_dim;
  batch_len_++;
  total_tokens_observed_++;
  uint32_t trigger_len = cfg_.update_every;
  if (cfg_.progressive_warmup && cfg_.update_every >= 64u) {
    if (total_tokens_observed_ <= 16u) {
      trigger_len = 16u;
    } else if (total_tokens_observed_ <= 48u) {
      trigger_len = 32u;
    } else if (total_tokens_observed_ <= 96u) {
      trigger_len = 48u;
    }
  }
  if (batch_len_ >= trigger_len) {
    if (cfg_.async_background_solve) {
      // Zero-allocation handoff to background Cholesky thread using pre-allocated spare!
      SolveBatch handoff;
      SolveBatch next_front;
      {
        std::lock_guard<std::mutex> lk(bg_mu_);
        if (!bg_free_batches_.empty()) {
          next_front = std::move(bg_free_batches_.front());
          bg_free_batches_.pop_front();
        }
      }
      const bool is_empty = cfg_.compact_fp16_state ? next_front.x_u16.empty()
                                                    : next_front.x_f32.empty();
      if (is_empty) {
        const uint32_t U = cfg_.update_every;
        if (cfg_.compact_fp16_state) {
          next_front.x_u16.resize(static_cast<size_t>(L) * U * D);
          next_front.xbar_u16.resize(static_cast<size_t>(L) * U * D);
        } else {
          next_front.x_f32.resize(static_cast<size_t>(L) * U * D);
          next_front.xbar_f32.resize(static_cast<size_t>(L) * U * D);
        }
        next_front.idx.resize(static_cast<size_t>(L) * U * 16);
        next_front.topk.resize(static_cast<size_t>(L) * U);
      }
      handoff = std::move(front_batch_);
      handoff.block_len = batch_len_;
      front_batch_ = std::move(next_front);
      batch_len_ = 0;
      EnqueueBackgroundBatch(std::move(handoff));
    } else {
      FlushUpdates();
    }
  }
}

void OnlineGeometricRls::ObserveToken(const float* h_all,
                                      const int32_t* active_experts_all,
                                      uint32_t topk) {
  const uint32_t L = cfg_.n_layers;
  const uint32_t D = cfg_.latent_dim;
  for (uint32_t l = 0; l < L; ++l) {
    ObserveLayer(l, h_all + static_cast<size_t>(l) * D,
                 active_experts_all + static_cast<size_t>(l) * topk, topk);
  }
  EndToken();
}

void OnlineGeometricRls::FlushUpdates() {
  if (batch_len_ == 0) return;
  front_batch_.block_len = batch_len_;
  if (cfg_.async_background_solve) {
    SolveBatch handoff = std::move(front_batch_);
    handoff.block_len = batch_len_;
    const uint32_t L = cfg_.n_layers;
    const uint32_t D = cfg_.latent_dim;
    const uint32_t U = cfg_.update_every;
    if (cfg_.compact_fp16_state) {
      front_batch_.x_u16.resize(static_cast<size_t>(L) * U * D);
      front_batch_.xbar_u16.resize(static_cast<size_t>(L) * U * D);
    } else {
      front_batch_.x_f32.resize(static_cast<size_t>(L) * U * D);
      front_batch_.xbar_f32.resize(static_cast<size_t>(L) * U * D);
    }
    front_batch_.idx.resize(static_cast<size_t>(L) * U * 16);
    front_batch_.topk.resize(static_cast<size_t>(L) * U);
    batch_len_ = 0;
    EnqueueBackgroundBatch(std::move(handoff));
    WaitForBackgroundSolve();
  } else {
    ExecuteBatchSolve(front_batch_, cfg_.num_threads);
    batch_len_ = 0;
  }
}

void OnlineGeometricRls::RunCausalTrace(uint32_t n_tok, uint32_t topk,
                                        const float* h_by_layer,
                                        const int32_t* idx_by_layer,
                                        float* out_pred) {
  const uint32_t L = cfg_.n_layers;
  const uint32_t E = cfg_.n_experts;
  const uint32_t D = cfg_.latent_dim;
  const uint32_t U = cfg_.update_every;
  const uint32_t n_threads = std::min(std::max(cfg_.num_threads, 1U), L);

  // Process layers in parallel (each layer's RLS is strictly independent).
  auto run_layer = [&](uint32_t l) {
    const float* H_l = h_by_layer + static_cast<size_t>(l) * n_tok * D;
    const int32_t* IDX_l = idx_by_layer + static_cast<size_t>(l) * n_tok * topk;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += U) {
      const uint32_t t1 = std::min(t0 + U, n_tok);
      // 1. Predict block [t0..t1) using current W_q (strictly causal!).
      for (uint32_t t = t0; t < t1; ++t) {
        PredictLayer(l, H_l + static_cast<size_t>(t) * D,
                     out_pred + (static_cast<size_t>(t) * L + l) * E);
      }
      // 2. Observe block [t0..t1) and update W_q.
      for (uint32_t t = t0; t < t1; ++t) {
        ObserveLayer(l, H_l + static_cast<size_t>(t) * D,
                     IDX_l + static_cast<size_t>(t) * topk, topk);
      }
      UpdateLayerBlockFromBatch(l, front_batch_, t1 - t0);
    }
  };

  if (n_threads <= 1) {
    for (uint32_t l = 0; l < L; ++l) run_layer(l);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (uint32_t tid = 0; tid < n_threads; ++tid) {
      workers.emplace_back([&, tid]() {
        for (uint32_t l = tid; l < L; l += n_threads) run_layer(l);
      });
    }
    for (auto& w : workers) w.join();
  }
  solve_count_.fetch_add((n_tok + U - 1) / U, std::memory_order_release);
}

// ============================================================================
// UnifiedExpertCache::Dll
// ============================================================================

void UnifiedExpertCache::Dll::Init(int32_t n) {
  prev.assign(n, -1);
  next.assign(n, -1);
  head = -1;
  tail = -1;
  used = 0.0;
  count = 0;
}

void UnifiedExpertCache::Dll::PushHead(int32_t x, double sz) {
  prev[x] = -1;
  next[x] = head;
  if (head >= 0) {
    prev[head] = x;
  } else {
    tail = x;
  }
  head = x;
  used += sz;
  count++;
}

void UnifiedExpertCache::Dll::Remove(int32_t x, double sz) {
  int32_t p = prev[x];
  int32_t n = next[x];
  if (p >= 0) {
    next[p] = n;
  } else {
    head = n;
  }
  if (n >= 0) {
    prev[n] = p;
  } else {
    tail = p;
  }
  prev[x] = -1;
  next[x] = -1;
  used -= sz;
  count--;
}

// ============================================================================
// UnifiedExpertCache
// ============================================================================

UnifiedExpertCache::UnifiedExpertCache(const UnifiedCacheConfig& config,
                                       const std::vector<double>& item_sizes,
                                       const std::vector<int32_t>& item_exp,
                                       const std::vector<int32_t>& item_layer)
    : cfg_(config),
      item_size_(item_sizes),
      item_exp_(item_exp),
      item_layer_(item_layer) {
  const uint32_t n_items = static_cast<uint32_t>(item_sizes.size());
  cfg_.n_items = n_items;

  // F07 safety: normalize item_exp_ to flat [layer * n_experts + local_e] so
  // callers passing local 0..n_experts-1 never index layer 0 for layers 1..27.
  const int32_t n_exp_per_layer = static_cast<int32_t>(cfg_.n_experts);
  if (n_exp_per_layer > 0) {
    for (uint32_t i = 0; i < n_items; ++i) {
      if (item_layer_[i] > 0 && item_exp_[i] >= 0 &&
          item_exp_[i] < n_exp_per_layer) {
        item_exp_[i] = item_layer_[i] * n_exp_per_layer + item_exp_[i];
      }
    }
  }

  inv_h_.assign(cfg_.n_layers, 1.0 / cfg_.default_half_life);
  inv_h2_.assign(cfg_.n_layers, 1.0 / (cfg_.default_half_life * cfg_.slow_mult));
  alpha_l_.assign(cfg_.n_layers, cfg_.default_alpha);
  layer_mult_.assign(cfg_.n_layers, 1.0);
  if (cfg_.use_3band_lagrange) {
    for (uint32_t l = 0; l < cfg_.n_layers && l < 5U; ++l) {
      layer_mult_[l] = 1.15;
    }
  }
  if (cfg_.layer_mult_early > 0.0) {
    for (uint32_t l = 0; l < cfg_.n_layers && l < cfg_.layer_mult_band; ++l) {
      layer_mult_[l] = cfg_.layer_mult_early;
    }
  }
  use_slow_ = (cfg_.w_slow > 0.0);

  inv_sz_pow_.resize(n_items);
  log_sz_pen_.resize(n_items);
  RebuildSizeWeights();

  // EMA + RLS arrays
  in_c_.assign(n_items, 0);
  pos_.assign(n_items, -1);
  clist_.assign(n_items, -1);
  log_s_.assign(n_items, -1.0e300);
  log_s2_.assign(n_items, -1.0e300);
  last_req_.assign(n_items, -1);
  ins_req_.assign(n_items, -1);
  cscore_.assign(n_items, 0.0);
  layer_refresh_buf_.reserve(512);
  guard_hold_buf_.reserve(64);

  // Build per-layer CSR index for O(512) SpecPrefetch candidate selection
  layer_items_off_.assign(cfg_.n_layers + 1, 0);
  for (uint32_t i = 0; i < n_items; ++i) {
    const int32_t l = item_layer_[i];
    if (l >= 0 && static_cast<uint32_t>(l) < cfg_.n_layers) {
      layer_items_off_[l + 1]++;
    }
  }
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    layer_items_off_[l + 1] += layer_items_off_[l];
  }
  layer_items_.assign(layer_items_off_[cfg_.n_layers], -1);
  {
    std::vector<int32_t> cur_off(layer_items_off_.begin(),
                                 layer_items_off_.begin() + cfg_.n_layers);
    for (uint32_t i = 0; i < n_items; ++i) {
      const int32_t l = item_layer_[i];
      if (l >= 0 && static_cast<uint32_t>(l) < cfg_.n_layers) {
        layer_items_[cur_off[l]++] = static_cast<int32_t>(i);
      }
    }
  }

  // Burst-guarded SIEVE arrays
  sieve_in_.assign(n_items, 0);
  sieve_vis_.assign(n_items, 0);
  sieve_prev_.assign(n_items, -1);
  sieve_next_.assign(n_items, -1);
  sieve_head_ = -1;
  sieve_tail_ = -1;
  sieve_hand_ = -1;
  sieve_count_ = 0;

  // U-S3-FIFO arrays
  s3_loc_.assign(n_items, 0);
  s3_freq_.assign(n_items, 0);
  s3_s_.Init(static_cast<int32_t>(n_items));
  s3_m_.Init(static_cast<int32_t>(n_items));
  s3_g_.Init(static_cast<int32_t>(n_items));
  const double cap = static_cast<double>(cfg_.capacity_bytes);
  s3_s_cap_ = cap * cfg_.s3_small_frac;
  s3_m_cap_ = cap - s3_s_cap_;
  s3_g_cap_ = s3_m_cap_ * cfg_.s3_ghost_mult;

  // kHoptNextUse state (Blueprint B1, opt-in)
  if (cfg_.policy == EvictionPolicy::kHoptNextUse) {
    if (cfg_.hopt_horizon == std::numeric_limits<uint32_t>::max()) {
      hopt_cap_req_ = std::numeric_limits<int64_t>::max() / 4;
    } else {
      hopt_cap_req_ = static_cast<int64_t>(cfg_.hopt_horizon) *
                      static_cast<int64_t>(cfg_.hopt_reqs_per_token);
    }
    hopt_next_req_.assign(n_items, std::numeric_limits<int64_t>::max() / 4);
    if (cfg_.hopt_forecast != HoptForecastMode::kOracleTruncated) {
      hopt_lut_ = HoptDistanceLut(cfg_.hopt_gamma, cfg_.hopt_rls_horizon,
                                  cfg_.hopt_horizon);
    }
  }

  // H1 admission-gate + H3 hawkeye state (opt-in; allocated always, small)
  gate_last_miss_req_.assign(n_items, -1);
  gate_freq_.assign(n_items, 0.0);
  gate_freq_req_.assign(n_items, -1);
  hk_ema_dist_.assign(n_items, 0.0);
  hk_has_hist_.assign(n_items, 0);
  if (cfg_.policy == EvictionPolicy::kHawkeyeReuseEma &&
      cfg_.hawkeye_rls_blend < 1.0) {
    hopt_lut_ = HoptDistanceLut(cfg_.hopt_gamma, cfg_.hopt_rls_horizon,
                                cfg_.hopt_rls_horizon);
  }
  if (cfg_.policy == EvictionPolicy::kBeladyHazard) {
    hopt_lut_ = HoptDistanceLut(cfg_.hopt_gamma, cfg_.hopt_rls_horizon,
                                cfg_.belady_horizon);
  }
}

UnifiedExpertCache::~UnifiedExpertCache() = default;

void UnifiedExpertCache::RebuildSizeWeights() {
  const uint32_t n_items = static_cast<uint32_t>(item_size_.size());
  for (uint32_t i = 0; i < n_items; ++i) {
    double sz_mib = (item_size_[i] > 1.0) ? (item_size_[i] / 1048576.0) : 1.0;
    const int32_t lx = item_layer_[i];
    const double lm =
        (lx >= 0 && static_cast<size_t>(lx) < layer_mult_.size())
            ? layer_mult_[lx]
            : 1.0;
    const double sz_w =
        (cfg_.sz_beta == 0.0) ? 1.0 : std::pow(sz_mib, -cfg_.sz_beta);
    inv_sz_pow_[i] = lm * sz_w;
    const double log_lm = (lm > 0.0) ? std::log2(lm) : 0.0;
    log_sz_pen_[i] =
        ((cfg_.sz_beta == 0.0) ? 0.0 : (cfg_.sz_beta * std::log2(sz_mib))) -
        log_lm;
  }
}

void UnifiedExpertCache::SetPerLayerParams(
    const std::vector<double>& half_life_l,
    const std::vector<double>& alpha_l) {
  for (uint32_t l = 0; l < cfg_.n_layers && l < half_life_l.size(); ++l) {
    inv_h_[l] = 1.0 / half_life_l[l];
    inv_h2_[l] = 1.0 / (half_life_l[l] * cfg_.slow_mult);
  }
  for (uint32_t l = 0; l < cfg_.n_layers && l < alpha_l.size(); ++l) {
    alpha_l_[l] = alpha_l[l];
  }
  scores_dirty_ = true;
}

void UnifiedExpertCache::SetLayerMultipliers(
    const std::vector<double>& layer_mult) {
  for (uint32_t l = 0; l < cfg_.n_layers && l < layer_mult.size(); ++l) {
    layer_mult_[l] = layer_mult[l];
  }
  RebuildSizeWeights();
  scores_dirty_ = true;
}

void UnifiedExpertCache::SetItemClasses(
    const std::vector<uint8_t>& item_class,
    const std::vector<uint32_t>& class_caps) {
  if (item_class.size() != item_size_.size() || class_caps.empty()) {
    use_item_classes_ = false;
    return;
  }
  item_class_ = item_class;
  class_cap_ = class_caps;
  class_cnt_.assign(class_caps.size(), 0u);
  for (uint32_t i = 0; i < item_class_.size(); ++i) {
    if (in_c_[i] && item_class_[i] < class_cnt_.size()) {
      class_cnt_[item_class_[i]]++;
    }
  }
  use_item_classes_ = true;
}

double UnifiedExpertCache::EvictionFloorScore() const {
  if (nc_ <= 0 || scores_dirty_) return 0.0;
  return cscore_[0];
}

uint32_t UnifiedExpertCache::TopColdPrefetchCandidates(
    uint32_t layer, uint32_t max_k, double min_score,
    const uint8_t* exclude_item, int32_t* out_items, float* out_scores) const {
  if (max_k == 0 || layer >= cfg_.n_layers || !out_items) return 0;
  const double td = static_cast<double>(cur_tok_ >= 0 ? cur_tok_ : 0);
  const int32_t beg = layer_items_off_[layer];
  const int32_t end = layer_items_off_[layer + 1];

  // Small fixed top-K insertion buffer (max_k <= 16) -> 0 heap allocs!
  const uint32_t cap_k = std::min<uint32_t>(max_k, 16u);
  int32_t best_id[16];
  double best_sc[16];
  uint32_t cnt = 0;

  for (int32_t p = beg; p < end; ++p) {
    const int32_t iid = layer_items_[p];
    if (in_c_[iid]) continue;
    if (exclude_item && exclude_item[iid]) continue;
    double sc = ComputeItemScore(iid, td);
    if (cfg_.policy == EvictionPolicy::kBeladyHazard) sc = -sc;
    if (sc < min_score) continue;
    if (cnt < cap_k || sc > best_sc[cnt - 1]) {
      uint32_t pos = (cnt < cap_k) ? cnt++ : (cap_k - 1);
      best_id[pos] = iid;
      best_sc[pos] = sc;
      while (pos > 0 && best_sc[pos] > best_sc[pos - 1]) {
        std::swap(best_sc[pos], best_sc[pos - 1]);
        std::swap(best_id[pos], best_id[pos - 1]);
        pos--;
      }
    }
  }
  for (uint32_t i = 0; i < cnt; ++i) {
    out_items[i] = best_id[i];
    if (out_scores) out_scores[i] = static_cast<float>(best_sc[i]);
  }
  return cnt;
}

void UnifiedExpertCache::BeginToken(int32_t tok, const float* pred_scores) {
  if (tok != cur_tok_) {
    cur_tok_ = tok;
    cur_pred_ = pred_scores;
    scores_dirty_ = true;
  } else if (pred_scores != nullptr) {
    cur_pred_ = pred_scores;
    scores_dirty_ = true;
  }
  // Blueprint B1: refresh predicted next-use for all residents from this
  // token's causal hazard scores (O(residents) O(1) LUT lookups). The
  // eviction key (hopt_next_req_[y] - cur_req) then shrinks naturally as
  // req_seq_ advances within the token, matching Belady semantics.
  if (cfg_.policy == EvictionPolicy::kHoptNextUse &&
      cfg_.hopt_forecast != HoptForecastMode::kOracleTruncated) {
    const int64_t rpt = static_cast<int64_t>(cfg_.hopt_reqs_per_token);
    for (int32_t j = 0; j < nc_; ++j) {
      const int32_t x = clist_[j];
      hopt_next_req_[x] =
          req_seq_ + static_cast<int64_t>(HoptPredictDistTok(x, req_seq_)) * rpt;
    }
  }
}

void UnifiedExpertCache::SetTopicScores(const float* topic_scores) {
  if (topic_scores == topic_) return;
  topic_ = topic_scores;
  scores_dirty_ = true;
}

void UnifiedExpertCache::SetEvictionGuidance(const float* guidance_scores) {
  if (guidance_scores == nullptr) {
    if (has_guidance_) {
      has_guidance_ = false;
      guidance_buf_.clear();
      guidance_buf_.shrink_to_fit();
      scores_dirty_ = true;
    }
    return;
  }
  const size_t need =
      static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts);
  if (need == 0) return;
  if (guidance_buf_.size() != need) guidance_buf_.resize(need);
  std::memcpy(guidance_buf_.data(), guidance_scores, need * sizeof(float));
  has_guidance_ = true;
  stats_.guidance_updates++;
  scores_dirty_ = true;
}

void UnifiedExpertCache::SetEvictionGuidanceWeight(double weight) {
  if (cfg_.eviction_guidance_weight == weight) return;
  cfg_.eviction_guidance_weight = weight;
  scores_dirty_ = true;
}

void UnifiedExpertCache::SetEvictionProtectMask(const uint8_t* protect_mask) {
  const size_t n = item_size_.size();
  protect_ptr_ = nullptr;
  if (protect_mask == nullptr) {
    if (has_protect_) {
      has_protect_ = false;
      protect_buf_.clear();
      protect_buf_.shrink_to_fit();
      scores_dirty_ = true;
    }
    return;
  }
  protect_buf_.assign(protect_mask, protect_mask + n);
  has_protect_ = true;
  scores_dirty_ = true;
}

void UnifiedExpertCache::SetEvictionProtectMaskPtr(const uint8_t* protect_mask) {
  protect_buf_.clear();
  protect_ptr_ = protect_mask;
  has_protect_ = (protect_mask != nullptr);
  scores_dirty_ = true;
}

uint64_t UnifiedExpertCache::MetadataBytes() const {
  uint64_t bytes = 0;
  bytes += item_size_.size() * sizeof(double);
  bytes += (item_exp_.size() + item_layer_.size() + layer_items_.size() +
            layer_items_off_.size() + in_c_.size() + pos_.size() +
            clist_.size() + hk_has_hist_.size()) *
           sizeof(int32_t);
  bytes += (last_req_.size() + ins_req_.size() + gate_last_miss_req_.size()) *
           sizeof(int64_t);
  bytes += (log_s_.size() + log_s2_.size() + cscore_.size() +
            inv_sz_pow_.size() + log_sz_pen_.size() + gate_freq_.size() +
            hk_ema_dist_.size()) *
           sizeof(double);
  bytes += guidance_buf_.size() * sizeof(float);
  bytes += protect_buf_.size();
  bytes += hopt_lut_.CapDistance() ? sizeof(HoptDistanceLut) : 0;
  return bytes;
}

bool UnifiedExpertCache::IsProtected(int32_t x) const {
  if (!has_protect_ || x < 0) return false;
  if (protect_ptr_ != nullptr) {
    return static_cast<size_t>(x) < item_size_.size() &&
           protect_ptr_[static_cast<size_t>(x)] != 0u;
  }
  return static_cast<size_t>(x) < protect_buf_.size() &&
         protect_buf_[static_cast<size_t>(x)] != 0u;
}

double UnifiedExpertCache::ComputeGuidance(int32_t x) const {
  if (!has_guidance_ || cfg_.eviction_guidance_weight == 0.0) return 0.0;
  const int32_t idx = item_exp_[x];
  if (idx < 0 || static_cast<size_t>(idx) >= guidance_buf_.size()) return 0.0;
  return std::max(0.0, static_cast<double>(guidance_buf_[static_cast<size_t>(idx)]));
}

void UnifiedExpertCache::SetHoptOracleStream(const int64_t* next_use_by_req_pos,
                                             int64_t n_positions) {
  hopt_oracle_stream_ = next_use_by_req_pos;
  hopt_oracle_n_ = n_positions;
}

uint32_t UnifiedExpertCache::HoptPredictDistTok(int32_t x,
                                                int64_t cur_req) const {
  const uint32_t cap = hopt_lut_.CapDistance();
  uint32_t d_rls = cap;
  if (cur_pred_ != nullptr) {
    d_rls = hopt_lut_.DistanceForHazard(cur_pred_[item_exp_[x]]);
  }
  if (cfg_.hopt_forecast == HoptForecastMode::kRlsGeometric) return d_rls;
  // kEmaBlend: blend with an EMA recency distance proxy (tokens since last
  // access + 1, capped), weight cfg_.hopt_ema_blend on the RLS distance.
  const int64_t rpt = static_cast<int64_t>(cfg_.hopt_reqs_per_token);
  uint32_t d_rec = cap;
  const int64_t last = last_req_[x];
  if (last >= 0 && cur_req > last) {
    const int64_t r = (cur_req - last) / rpt + 1;
    d_rec = static_cast<uint32_t>(
        std::min<int64_t>(r, static_cast<int64_t>(cap)));
  }
  const double w = cfg_.hopt_ema_blend;
  double d = w * static_cast<double>(d_rls) +
             (1.0 - w) * static_cast<double>(d_rec);
  if (d < 1.0) d = 1.0;
  if (d > static_cast<double>(cap)) d = static_cast<double>(cap);
  return static_cast<uint32_t>(d + 0.5);
}

double UnifiedExpertCache::HoptKeyScore(int32_t x) const {
  // Negated next-use key: the min-heap root (min score) is the max-key
  // eviction victim. kDistanceSize matches the repo Belady OPT baseline
  // rule key(i) = next_use_distance(i) * size_mib(i); kDistanceOnly uses
  // the distance alone (heap ties then break by LRU recency via HeapLess).
  int64_t d = hopt_next_req_[x] - hopt_cur_req_;
  if (d < 0) d = 0;
  // Finite-horizon truncation applied at KEY time (relative to the current
  // request), not frozen at last-access time.
  if (cfg_.hopt_forecast == HoptForecastMode::kOracleTruncated &&
      d > hopt_cap_req_) {
    d = hopt_cap_req_;
  }
  // Cold items never accessed under a causal forecast get a fresh
  // prediction so TopColdPrefetchCandidates ranks them meaningfully.
  if (in_c_[x] == 0 &&
      cfg_.hopt_forecast != HoptForecastMode::kOracleTruncated) {
    d = static_cast<int64_t>(HoptPredictDistTok(x, hopt_cur_req_)) *
        static_cast<int64_t>(cfg_.hopt_reqs_per_token);
  }
  if (cfg_.hopt_key_mode == HoptKeyMode::kDistanceOnly) {
    return -static_cast<double>(d);
  }
  const double sz_mib = (item_size_[x] > 1.0) ? (item_size_[x] / 1048576.0) : 1.0;
  return -(static_cast<double>(d) * sz_mib);
}

void UnifiedExpertCache::UpdateLayerPreds(int32_t layer,
                                          const float* pred_scores) {
  if (pred_scores == nullptr) return;
  cur_pred_ = pred_scores;
  if (scores_dirty_ || (cfg_.policy != EvictionPolicy::kEmaRlsHazard &&
                        cfg_.policy != EvictionPolicy::kBeladyHazard)) {
    return;
  }
  const double td = static_cast<double>(cur_tok_ >= 0 ? cur_tok_ : 0);
  // Snapshot resident items in `layer` first so HeapSiftDown never skips an
  // unvisited item swapped into slot j (F07 hardening).
  layer_refresh_buf_.clear();
  for (int32_t j = 0; j < nc_; ++j) {
    const int32_t x = clist_[j];
    if (item_layer_[x] == layer) {
      layer_refresh_buf_.push_back(x);
    }
  }
  for (int32_t x : layer_refresh_buf_) {
    const int32_t j = pos_[x];
    if (j < 0 || j >= nc_) continue;
    const double ns = ComputeItemScore(x, td);
    if (ns != cscore_[j]) {
      const double old_s = cscore_[j];
      cscore_[j] = ns;
      if (ns < old_s) {
        HeapSiftUp(j);
      } else {
        HeapSiftDown(j);
      }
    }
  }
}

bool UnifiedExpertCache::IsResident(int32_t item_id) const {
  if (item_id < 0 || static_cast<size_t>(item_id) >= item_size_.size()) {
    return false;
  }
  if (cfg_.policy == EvictionPolicy::kUS3Fifo) {
    return s3_loc_[item_id] == 1 || s3_loc_[item_id] == 2;
  }
  if (cfg_.policy == EvictionPolicy::kSieveGuarded) {
    return sieve_in_[item_id] != 0;
  }
  return in_c_[item_id] != 0;
}

int32_t UnifiedExpertCache::EvictOne(bool (*skip_fn)(int32_t, void*),
                                     void* user) {
  if (cfg_.policy == EvictionPolicy::kUS3Fifo ||
      cfg_.policy == EvictionPolicy::kSieveGuarded) {
    return -1;
  }
  if (nc_ <= 0) return -1;
  const double td = static_cast<double>(cur_tok_ >= 0 ? cur_tok_ : 0);
  if (scores_dirty_) {
    for (int32_t j = 0; j < nc_; ++j) {
      cscore_[j] = ComputeItemScore(clist_[j], td);
    }
    for (int32_t i = (nc_ >> 1) - 1; i >= 0; --i) {
      HeapSiftDown(i);
    }
    scores_dirty_ = false;
  }
  guard_hold_buf_.clear();
  int32_t victim = -1;
  while (nc_ > 0) {
    const int32_t v = clist_[0];
    nc_--;
    if (nc_ > 0) {
      const int32_t mv = clist_[nc_];
      clist_[0] = mv;
      cscore_[0] = cscore_[nc_];
      pos_[mv] = 0;
      HeapSiftDown(0);
    }
    if ((skip_fn != nullptr && skip_fn(v, user)) || IsProtected(v)) {
      pos_[v] = -1;
      guard_hold_buf_.push_back(v);
      continue;
    }
    const double vsz = item_size_[v];
    in_c_[v] = 0;
    pos_[v] = -1;
    used_bytes_ -= vsz;
    if (used_bytes_ < 0.0) used_bytes_ = 0.0;
    if (use_item_classes_ && item_class_[v] < class_cnt_.size() &&
        class_cnt_[item_class_[v]] > 0) {
      class_cnt_[item_class_[v]]--;
    }
    stats_.evictions++;
    victim = v;
    break;
  }
  for (int32_t g : guard_hold_buf_) {
    const int32_t idx = nc_++;
    pos_[g] = idx;
    clist_[idx] = g;
    cscore_[idx] = ComputeItemScore(g, td);
    HeapSiftUp(idx);
  }
  guard_hold_buf_.clear();
  return victim;
}

double UnifiedExpertCache::ComputeItemScore(int32_t x, double td) const {
  if (IsProtected(x)) return 1.0e30;
  if (cfg_.policy == EvictionPolicy::kHoptNextUse) {
    return HoptKeyScore(x);
  }
  if (cfg_.policy == EvictionPolicy::kBeladyHazard) {
    // Belady-MIN-style causal key: predicted next-use token distance from
    // the RLS hazard combined with eviction guidance, times slab size.
    // Negated so the min-heap root is argmax(key) = eviction victim.
    double p = 0.0;
    if (cur_pred_ != nullptr) {
      const int32_t idx = item_exp_[x];
      if (idx >= 0 && idx < static_cast<int32_t>(cfg_.n_layers * cfg_.n_experts)) {
        p = std::max(0.0, static_cast<double>(cur_pred_[idx]));
      }
    }
    const double g = ComputeGuidance(x);
    if (g > 0.0) {
      const double wg = std::min(1.0, cfg_.eviction_guidance_weight * g);
      p = 1.0 - (1.0 - std::min(1.0, p)) * (1.0 - wg);
    }
    uint32_t d = hopt_lut_.DistanceForHazard(static_cast<float>(p));
    double key = static_cast<double>(d);
    if (cfg_.belady_size_aware) {
      const double sz_mib =
          (item_size_[x] > 1.0) ? (item_size_[x] / 1048576.0) : 1.0;
      key *= sz_mib;
    }
    return -key;
  }
  // H3xH4 protect-due overlay: items whose causal reuse-distance EMA predicts
  // them due within protect_due_tok tokens are shielded from eviction.
  if (cfg_.protect_due_tok > 0.0 && hk_has_hist_[x]) {
    const int64_t window = static_cast<int64_t>(
        cfg_.protect_due_tok * static_cast<double>(cfg_.hopt_reqs_per_token));
    const int64_t dt = (last_req_[x] + static_cast<int64_t>(hk_ema_dist_[x])) - req_seq_;
    if (dt >= 0 && dt <= window) {
      return 1.0e30;
    }
  }
  const int32_t lx = item_layer_[x];
  const double ls = log_s_[x] - td * inv_h_[lx];
  const double e1 = (ls > -60.0) ? std::exp2(ls) : 0.0;
  double e_eff = e1;
  double ls_eff = ls;
  if (use_slow_) {
    const double ls2 = log_s2_[x] - td * inv_h2_[lx];
    const double e2 = (ls2 > -60.0) ? std::exp2(ls2) : 0.0;
    e_eff = e1 + cfg_.w_slow * e2;
    ls_eff = (e_eff > 1e-18) ? std::log2(e_eff) : -60.0;
  }
  const double p =
      (cur_pred_ != nullptr) ? static_cast<double>(cur_pred_[item_exp_[x]]) : 0.0;
  const double a = alpha_l_[lx];
  const int32_t mode = static_cast<int32_t>(cfg_.blend_mode);
  if (mode == 0) {
    const double pv = (p > 0.0) ? p : 0.0;
    double th = 0.0;
    if (topic_ != nullptr && cfg_.topic_horizon_weight != 0.0) {
      th = cfg_.topic_horizon_weight * static_cast<double>(topic_[item_exp_[x]]);
    }
    if (cfg_.topic_horizon_replace && topic_ != nullptr) {
      return (e_eff + a * th) * inv_sz_pow_[x];
    }
    if (topic_ != nullptr && cfg_.topic_horizon_rescue_cut >= 0.0 &&
        pv <= cfg_.topic_horizon_rescue_cut) {
      const double ph = static_cast<double>(topic_[item_exp_[x]]);
      const double bonus = ph - cfg_.topic_horizon_pcut;
      if (bonus > 0.0) th += cfg_.topic_horizon_weight * bonus;
    }
    if (has_guidance_ && cfg_.eviction_guidance_weight != 0.0) {
      const double g = ComputeGuidance(x);
      if (g > 0.0) {
        if (cfg_.eviction_guidance_rescue_cut >= 0.0 &&
            pv <= cfg_.eviction_guidance_rescue_cut) {
          const double bonus = g - cfg_.eviction_guidance_pcut;
          if (bonus > 0.0) th += a * cfg_.eviction_guidance_weight * bonus;
        } else {
          th += a * cfg_.eviction_guidance_weight * g;
        }
      }
    }
    return (e_eff + a * pv + th) * inv_sz_pow_[x];
  } else if (mode == 1) {
    return ls_eff + a * p - log_sz_pen_[x];
  } else if (mode == 4) {
    const double pv = (p > 0.0) ? p : 0.0;
    return (e_eff * (1.0 + a * pv)) * inv_sz_pow_[x];
  } else {
    const double pv = (p > 0.0) ? p : 0.0;
    return (pv + 1e-6 * e_eff) * inv_sz_pow_[x];
  }
}

CacheAccessResult UnifiedExpertCache::AccessS3Fifo(
    int32_t x, std::vector<int32_t>* out_evicted) {
  CacheAccessResult res{};
  const double cap = static_cast<double>(cfg_.capacity_bytes);
  const double sz = item_size_[x];
  stats_.total_requests++;

  if (s3_loc_[x] == 1 || s3_loc_[x] == 2) {
    res.hit = true;
    stats_.hits++;
    if (s3_freq_[x] < 3) s3_freq_[x]++;
    return res;
  }

  res.hit = false;
  stats_.misses++;
  stats_.miss_bytes += static_cast<uint64_t>(sz);
  if (sz > cap) return res;

  const bool in_g = (s3_loc_[x] == 3);
  if (in_g) {
    s3_g_.Remove(x, sz);
    s3_loc_[x] = 0;
  }

  while (s3_s_.used + s3_m_.used + sz > cap) {
    if (s3_s_.tail >= 0 && (s3_s_.used > s3_s_cap_ || s3_m_.tail < 0)) {
      int32_t v = s3_s_.tail;
      double vsz = item_size_[v];
      s3_s_.Remove(v, vsz);
      if (s3_freq_[v] >= cfg_.s3_promo_thresh && vsz <= s3_m_cap_) {
        while (s3_m_.used + vsz > s3_m_cap_ && s3_m_.tail >= 0) {
          int32_t mv = s3_m_.tail;
          double mvsz = item_size_[mv];
          s3_m_.Remove(mv, mvsz);
          if (s3_freq_[mv] > 0) {
            s3_freq_[mv]--;
            s3_m_.PushHead(mv, mvsz);
          } else {
            s3_loc_[mv] = 0;
            res.evicted_count++;
            res.evicted_bytes += static_cast<uint64_t>(mvsz);
            stats_.evictions++;
            if (out_evicted) out_evicted->push_back(mv);
          }
        }
        if (s3_m_.used + vsz <= s3_m_cap_) {
          if (!cfg_.s3_keep_freq) s3_freq_[v] = 0;
          s3_m_.PushHead(v, vsz);
          s3_loc_[v] = 2;
        } else {
          s3_loc_[v] = 0;
          res.evicted_count++;
          res.evicted_bytes += static_cast<uint64_t>(vsz);
          stats_.evictions++;
          if (out_evicted) out_evicted->push_back(v);
        }
      } else {
        s3_freq_[v] = 0;
        res.evicted_count++;
        res.evicted_bytes += static_cast<uint64_t>(vsz);
        stats_.evictions++;
        if (out_evicted) out_evicted->push_back(v);
        if (vsz <= s3_g_cap_) {
          while (s3_g_.used + vsz > s3_g_cap_ && s3_g_.tail >= 0) {
            int32_t gv = s3_g_.tail;
            s3_g_.Remove(gv, item_size_[gv]);
            s3_loc_[gv] = 0;
          }
          s3_g_.PushHead(v, vsz);
          s3_loc_[v] = 3;
        } else {
          s3_loc_[v] = 0;
        }
      }
    } else if (s3_m_.tail >= 0) {
      int32_t mv = s3_m_.tail;
      double mvsz = item_size_[mv];
      s3_m_.Remove(mv, mvsz);
      if (s3_freq_[mv] > 0) {
        s3_freq_[mv]--;
        s3_m_.PushHead(mv, mvsz);
      } else {
        s3_loc_[mv] = 0;
        res.evicted_count++;
        res.evicted_bytes += static_cast<uint64_t>(mvsz);
        stats_.evictions++;
        if (out_evicted) out_evicted->push_back(mv);
      }
    } else {
      break;
    }
  }

  if (s3_s_.used + s3_m_.used + sz <= cap) {
    s3_freq_[x] = 0;
    if (in_g && sz <= s3_m_cap_) {
      while (s3_m_.used + sz > s3_m_cap_ && s3_m_.tail >= 0) {
        int32_t mv = s3_m_.tail;
        double mvsz = item_size_[mv];
        s3_m_.Remove(mv, mvsz);
        if (s3_freq_[mv] > 0) {
          s3_freq_[mv]--;
          s3_m_.PushHead(mv, mvsz);
        } else {
          s3_loc_[mv] = 0;
          res.evicted_count++;
          res.evicted_bytes += static_cast<uint64_t>(mvsz);
          stats_.evictions++;
          if (out_evicted) out_evicted->push_back(mv);
        }
      }
      if (s3_m_.used + sz <= s3_m_cap_) {
        s3_m_.PushHead(x, sz);
        s3_loc_[x] = 2;
      } else {
        s3_s_.PushHead(x, sz);
        s3_loc_[x] = 1;
      }
    } else {
      s3_s_.PushHead(x, sz);
      s3_loc_[x] = 1;
    }
  }

  used_bytes_ = s3_s_.used + s3_m_.used;
  stats_.resident_bytes = static_cast<uint64_t>(used_bytes_);
  stats_.resident_items = static_cast<uint32_t>(s3_s_.count + s3_m_.count);
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  return res;
}

void UnifiedExpertCache::HeapSiftUp(int32_t i) {
  while (i > 0) {
    int32_t p = (i - 1) >> 1;
    if (HeapLess(i, p)) {
      HeapSwap(i, p);
      i = p;
    } else {
      break;
    }
  }
}

void UnifiedExpertCache::HeapSiftDown(int32_t i) {
  for (;;) {
    int32_t l = (i << 1) + 1;
    if (l >= nc_) break;
    int32_t best = l;
    int32_t r = l + 1;
    if (r < nc_ && HeapLess(r, l)) best = r;
    if (HeapLess(best, i)) {
      HeapSwap(i, best);
      i = best;
    } else {
      break;
    }
  }
}

CacheAccessResult UnifiedExpertCache::AccessSieveGuarded(
    int32_t x, std::vector<int32_t>* out_evicted) {
  CacheAccessResult res{};
  const double cap = static_cast<double>(cfg_.capacity_bytes);
  const double sz = item_size_[x];
  const int64_t req_id = req_seq_++;
  stats_.total_requests++;

  if (sieve_in_[x]) {
    res.hit = true;
    stats_.hits++;
    sieve_vis_[x] = 1;
    return res;
  }

  res.hit = false;
  stats_.misses++;
  stats_.miss_bytes += static_cast<uint64_t>(sz);
  if (sz > cap) return res;

  while (used_bytes_ + sz > cap && sieve_tail_ >= 0) {
    int32_t o = (sieve_hand_ >= 0) ? sieve_hand_ : sieve_tail_;
    int wraps = 0;
    while (sieve_vis_[o] ||
           (cfg_.burst_guard_reqs > 0 &&
            (req_id - ins_req_[o]) < cfg_.burst_guard_reqs && wraps < 2)) {
      if (sieve_vis_[o]) sieve_vis_[o] = 0;
      o = sieve_prev_[o];
      if (o < 0) {
        o = sieve_tail_;
        wraps++;
      }
    }
    sieve_hand_ = sieve_prev_[o];
    if (sieve_prev_[o] >= 0) {
      sieve_next_[sieve_prev_[o]] = sieve_next_[o];
    } else {
      sieve_head_ = sieve_next_[o];
    }
    if (sieve_next_[o] >= 0) {
      sieve_prev_[sieve_next_[o]] = sieve_prev_[o];
    } else {
      sieve_tail_ = sieve_prev_[o];
    }
    sieve_prev_[o] = sieve_next_[o] = -1;
    sieve_in_[o] = 0;
    sieve_vis_[o] = 0;
    const double osz = item_size_[o];
    used_bytes_ -= osz;
    sieve_count_--;
    res.evicted_count++;
    res.evicted_bytes += static_cast<uint64_t>(osz);
    stats_.evictions++;
    if (out_evicted) out_evicted->push_back(o);
  }

  if (used_bytes_ + sz <= cap) {
    sieve_in_[x] = 1;
    sieve_vis_[x] = 0;
    ins_req_[x] = req_id;
    used_bytes_ += sz;
    sieve_count_++;
    sieve_prev_[x] = -1;
    sieve_next_[x] = sieve_head_;
    if (sieve_head_ >= 0) {
      sieve_prev_[sieve_head_] = x;
    } else {
      sieve_tail_ = x;
    }
    sieve_head_ = x;
  }

  stats_.resident_bytes = static_cast<uint64_t>(used_bytes_);
  stats_.resident_items = static_cast<uint32_t>(sieve_count_);
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  return res;
}

CacheAccessResult UnifiedExpertCache::AccessEmaRls(
    int32_t x, std::vector<int32_t>* out_evicted) {
  CacheAccessResult res{};
  const double cap = static_cast<double>(cfg_.capacity_bytes);
  const double td = static_cast<double>(cur_tok_ >= 0 ? cur_tok_ : 0);
  const int32_t lx = item_layer_[x];
  const double sz = item_size_[x];
  const int64_t req_id = req_seq_++;
  stats_.total_requests++;

  // Blueprint B1 (kHoptNextUse): update the incoming item's next-use on
  // every access (hit or miss), exactly like the repo Belady baseline sets
  // cur_next[x] = next_use[i] before the residency check.
  if (cfg_.policy == EvictionPolicy::kHoptNextUse) {
    hopt_cur_req_ = req_id;
    if (cfg_.hopt_forecast == HoptForecastMode::kOracleTruncated) {
      int64_t nx = std::numeric_limits<int64_t>::max() / 4;
      if (hopt_oracle_stream_ != nullptr && req_id < hopt_oracle_n_) {
        nx = hopt_oracle_stream_[req_id];
      }
      // Store the TRUE next use; the horizon cap is applied in
      // HoptKeyScore relative to the current request.
      hopt_next_req_[x] = nx;
    } else {
      hopt_next_req_[x] =
          req_id + static_cast<int64_t>(HoptPredictDistTok(x, req_id)) *
                       static_cast<int64_t>(cfg_.hopt_reqs_per_token);
    }
  }

  log_s_[x] = LogAddExp2(log_s_[x], td * inv_h_[lx]);
  if (use_slow_) {
    log_s2_[x] = LogAddExp2(log_s2_[x], td * inv_h2_[lx]);
  }
  const int64_t prev_req = last_req_[x];
  last_req_[x] = req_id;
  GateFreqUpdate(x, req_id);
  if (cfg_.protect_due_tok > 0.0 && prev_req >= 0) {
    // Causal reuse-distance EMA feeding the protect-due overlay (past
    // accesses only). Skipped entirely when the overlay is off.
    const double d = static_cast<double>(req_id - prev_req);
    if (hk_has_hist_[x]) {
      hk_ema_dist_[x] =
          cfg_.protect_alpha * d + (1.0 - cfg_.protect_alpha) * hk_ema_dist_[x];
    } else {
      hk_ema_dist_[x] = d;
      hk_has_hist_[x] = 1;
    }
  }

  if (in_c_[x]) {
    res.hit = true;
    stats_.hits++;
    if (!scores_dirty_) {
      int32_t p = pos_[x];
      cscore_[p] = ComputeItemScore(x, td);
      HeapSiftDown(p);
      HeapSiftUp(pos_[x]);
    }
    return res;
  }

  res.hit = false;
  stats_.misses++;
  stats_.miss_bytes += static_cast<uint64_t>(sz);
  if (sz > cap) return res;

  // H1 admission gate (opt-in): a rejected miss is served but never admitted
  // and never evicts a resident (stream-through).
  if (cfg_.admit_gate != AdmitGate::kNone) {
    const bool reject = GateReject(x, req_id);
    if (reject) {
      gate_last_miss_req_[x] = req_id;
      stats_.gate_bypasses++;
      return res;
    }
    gate_last_miss_req_[x] = -1;
  }

  const uint8_t x_cls = (use_item_classes_ && x >= 0 &&
                         static_cast<size_t>(x) < item_class_.size())
                            ? item_class_[x]
                            : 0u;
  auto need_evict = [&]() -> bool {
    if (used_bytes_ + sz > cap) return true;
    if (use_item_classes_ && x_cls < class_cap_.size() &&
        class_cnt_[x_cls] >= class_cap_[x_cls]) {
      return true;
    }
    return false;
  };
  auto need_class_evict = [&]() -> bool {
    return use_item_classes_ && x_cls < class_cap_.size() &&
           class_cnt_[x_cls] >= class_cap_[x_cls];
  };

  bool hopt_skip_admit = false;  // Blueprint B1 1-hit bypass (kHoptNextUse)
  if (need_evict()) {
    if (scores_dirty_) {
      for (int32_t j = 0; j < nc_; ++j) {
        cscore_[j] = ComputeItemScore(clist_[j], td);
      }
      for (int32_t i = (nc_ >> 1) - 1; i >= 0; --i) {
        HeapSiftDown(i);
      }
      scores_dirty_ = false;
    }
    guard_hold_buf_.clear();
    while (need_evict() && nc_ > 0) {
      // Blueprint B1 1-hit bypass: stream the incoming item through without
      // evicting when its own next-use key >= the max-key resident victim
      // (min-heap root = min score = max key). Oracle mode keeps the repo
      // Belady >= rule (exact parity); forecast modes use strict < on the
      // negated score (strict > on the key) because horizon-capped distances
      // tie at the cap and >= would bypass almost every admission. Only
      // applied while no guarded items are held back (default hopt config
      // has no guards).
      if (cfg_.policy == EvictionPolicy::kHoptNextUse &&
          cfg_.hopt_allow_bypass && guard_hold_buf_.empty()) {
        const double sx = HoptKeyScore(x);
        const bool bypass_hit =
            (cfg_.hopt_forecast == HoptForecastMode::kOracleTruncated)
                ? (sx <= cscore_[0])
                : (sx < cscore_[0]);
        if (bypass_hit) {
          stats_.hopt_bypasses++;
          hopt_skip_admit = true;
          break;
        }
      }
      if (cfg_.policy == EvictionPolicy::kBeladyHazard &&
          cfg_.belady_allow_bypass && guard_hold_buf_.empty()) {
        const double sx = ComputeItemScore(x, td);
        // Strict < on the negated key: ties at the horizon cap must admit,
        // not stream through (matches Hopt forecast-mode bypass semantics).
        if (sx < cscore_[0]) {
          stats_.hopt_bypasses++;
          hopt_skip_admit = true;
          break;
        }
      }
      const int32_t v = clist_[0];
      nc_--;
      if (nc_ > 0) {
        const int32_t mv = clist_[nc_];
        clist_[0] = mv;
        cscore_[0] = cscore_[nc_];
        pos_[mv] = 0;
        HeapSiftDown(0);
      }
      // If we strictly need a slot of class x_cls (not just bytes), hold back
      // other classes so we free a matching-class slot!
      if (need_class_evict() && item_class_[v] != x_cls) {
        pos_[v] = -1;
        guard_hold_buf_.push_back(v);
        continue;
      }
      if (IsProtected(v)) {
        pos_[v] = -1;
        guard_hold_buf_.push_back(v);
        continue;
      }
      // 4-token MoE burst guard: hold back recently admitted items if unguarded
      // candidates remain in the heap.
      if (cfg_.burst_guard_reqs > 0 &&
          (req_id - ins_req_[v]) < cfg_.burst_guard_reqs) {
        pos_[v] = -1;
        guard_hold_buf_.push_back(v);
        continue;
      }
      const double vsz = item_size_[v];
      in_c_[v] = 0;
      pos_[v] = -1;
      used_bytes_ -= vsz;
      if (use_item_classes_ && item_class_[v] < class_cnt_.size() &&
          class_cnt_[item_class_[v]] > 0) {
        class_cnt_[item_class_[v]]--;
      }
      res.evicted_count++;
      res.evicted_bytes += static_cast<uint64_t>(vsz);
      stats_.evictions++;
      if (out_evicted) out_evicted->push_back(v);
    }
    // If heap emptied while still needing eviction, evict lowest-score guarded
    // items (preferring matching class first when class-capped), but NEVER
    // evict a pinned/in-flight protected item: stream the admission through
    // instead when only protected items remain.
    bool held_protected_only = false;
    for (size_t gi = 0; gi < guard_hold_buf_.size(); ++gi) {
      if (!need_evict()) break;
      const int32_t v = guard_hold_buf_[gi];
      if (v < 0) continue;
      if (IsProtected(v)) continue;
      if (need_class_evict() && item_class_[v] != x_cls) continue;
      const double vsz = item_size_[v];
      in_c_[v] = 0;
      pos_[v] = -1;
      used_bytes_ -= vsz;
      if (use_item_classes_ && item_class_[v] < class_cnt_.size() &&
          class_cnt_[item_class_[v]] > 0) {
        class_cnt_[item_class_[v]]--;
      }
      res.evicted_count++;
      res.evicted_bytes += static_cast<uint64_t>(vsz);
      stats_.evictions++;
      if (out_evicted) out_evicted->push_back(v);
      guard_hold_buf_[gi] = -1;
    }
    if (need_evict()) {
      // No unprotected victim available: skip admitting the incoming item so
      // pinned/in-flight residents are never broken.
      held_protected_only = true;
      hopt_skip_admit = true;
      stats_.protected_skips++;
    }
    for (size_t gi = 0; gi < guard_hold_buf_.size(); ++gi) {
      const int32_t g = guard_hold_buf_[gi];
      if (g < 0) continue;
      const int32_t idx = nc_++;
      pos_[g] = idx;
      clist_[idx] = g;
      cscore_[idx] = ComputeItemScore(g, td);
      HeapSiftUp(idx);
    }
    guard_hold_buf_.clear();
    (void)held_protected_only;
  }

  if (!need_evict() && !hopt_skip_admit) {
    in_c_[x] = 1;
    ins_req_[x] = req_id;
    used_bytes_ += sz;
    if (use_item_classes_ && x_cls < class_cnt_.size()) {
      class_cnt_[x_cls]++;
    }
    const int32_t idx = nc_++;
    pos_[x] = idx;
    clist_[idx] = x;
    if (!scores_dirty_) {
      cscore_[idx] = ComputeItemScore(x, td);
      HeapSiftUp(idx);
    }
  }

  stats_.resident_bytes = static_cast<uint64_t>(used_bytes_);
  stats_.resident_items = static_cast<uint32_t>(nc_);
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  return res;
}

// H1 admission gate: decaying per-item access frequency update. No-op when
// the gate is disabled (kNone), preserving exact current behavior.
void UnifiedExpertCache::GateFreqUpdate(int32_t x, int64_t req_id) {
  if (cfg_.admit_gate == AdmitGate::kNone) return;
  const double half_life_req =
      cfg_.gate_freq_half_life_tok * static_cast<double>(cfg_.hopt_reqs_per_token);
  const int64_t last = gate_freq_req_[x];
  double f = gate_freq_[x];
  if (last >= 0 && req_id > last && half_life_req > 0.0) {
    f *= std::exp2(-static_cast<double>(req_id - last) / half_life_req);
  }
  gate_freq_[x] = f + 1.0;
  gate_freq_req_[x] = req_id;
}

// H1 admission gate decision for a MISS (called before gate_last_miss_req_
// is updated). kGhost2Hit: reject unless the item was also bypassed-missed
// within the ghost window. kFreqEma: reject while decaying freq < thresh.
bool UnifiedExpertCache::GateReject(int32_t x, int64_t req_id) const {
  switch (cfg_.admit_gate) {
    case AdmitGate::kNone:
      return false;
    case AdmitGate::kGhost2Hit: {
      const int64_t win = static_cast<int64_t>(cfg_.gate_ghost_window_tok) *
                          static_cast<int64_t>(cfg_.hopt_reqs_per_token);
      const int64_t lm = gate_last_miss_req_[x];
      return (lm < 0) || (req_id - lm > win);
    }
    case AdmitGate::kFreqEma:
      return gate_freq_[x] < cfg_.gate_freq_thresh;
  }
  return false;
}

// H3 eviction key (negated: the min-heap root holds the max key = victim).
// pred_dist blends the per-item reuse-distance EMA with the RLS-hazard
// distance (HoptDistanceLut inversion) when hawkeye_rls_blend < 1.
double UnifiedExpertCache::HawkeyeNegKey(int32_t x, int64_t cur_req) const {
  const double rpt = static_cast<double>(cfg_.hopt_reqs_per_token);
  double dist_req = cfg_.hawkeye_default_tok * rpt;
  if (hk_has_hist_[x]) dist_req = hk_ema_dist_[x];
  if (cfg_.hawkeye_rls_blend < 1.0 && cur_pred_ != nullptr) {
    const uint32_t rls_tok = hopt_lut_.DistanceForHazard(cur_pred_[item_exp_[x]]);
    const double w = cfg_.hawkeye_rls_blend;
    dist_req = w * dist_req + (1.0 - w) * static_cast<double>(rls_tok) * rpt;
  }
  double v = 0.0;
  if (cfg_.hawkeye_key_mode == HawkeyeKeyMode::kDistOnly) {
    v = dist_req;
  } else {
    v = static_cast<double>(last_req_[x]) + dist_req - static_cast<double>(cur_req);
    if (v < 0.0) v = 0.0;  // overdue items tie at 0; LRU tie-break among them
  }
  if (cfg_.hawkeye_size_aware) v *= item_size_[x] / 1048576.0;
  return -v;
}

// H3 kHawkeyeReuseEma access path: causal Belady-imitation. Per-item EMA of
// observed reuse distances (past accesses only) predicts the next-use
// distance; the resident with the max predicted key is evicted. Supports the
// H1 admission gate, per-class caps, burst guard, and 1-hit stream-through
// bypass. Strictly causal: no future trace information is used anywhere.
CacheAccessResult UnifiedExpertCache::AccessHawkeye(
    int32_t x, std::vector<int32_t>* out_evicted) {
  CacheAccessResult res{};
  const double cap = static_cast<double>(cfg_.capacity_bytes);
  const int64_t req_id = req_seq_++;
  stats_.total_requests++;
  const double sz = item_size_[x];
  const uint8_t x_cls = (use_item_classes_ && x >= 0 &&
                         static_cast<size_t>(x) < item_class_.size())
                            ? item_class_[x]
                            : 0u;

  // Causal reuse-distance EMA (uses only past accesses of this item).
  const int64_t prev = last_req_[x];
  if (prev >= 0) {
    const double d = static_cast<double>(req_id - prev);
    if (hk_has_hist_[x]) {
      hk_ema_dist_[x] =
          cfg_.hawkeye_alpha * d + (1.0 - cfg_.hawkeye_alpha) * hk_ema_dist_[x];
    } else {
      hk_ema_dist_[x] = d;
      hk_has_hist_[x] = 1;
    }
  }
  last_req_[x] = req_id;
  GateFreqUpdate(x, req_id);

  if (in_c_[x]) {
    res.hit = true;
    stats_.hits++;
    const int32_t p = pos_[x];
    cscore_[p] = HawkeyeNegKey(x, req_id);
    HeapSiftDown(p);
    HeapSiftUp(pos_[x]);
    return res;
  }

  res.hit = false;
  stats_.misses++;
  stats_.miss_bytes += static_cast<uint64_t>(sz);
  if (sz > cap) return res;

  if (cfg_.admit_gate != AdmitGate::kNone) {
    const bool reject = GateReject(x, req_id);
    if (reject) {
      gate_last_miss_req_[x] = req_id;
      stats_.gate_bypasses++;
      return res;
    }
    gate_last_miss_req_[x] = -1;
  }

  auto need_evict = [&]() -> bool {
    if (used_bytes_ + sz > cap) return true;
    if (use_item_classes_ && x_cls < class_cap_.size() &&
        class_cnt_[x_cls] >= class_cap_[x_cls]) {
      return true;
    }
    return false;
  };
  auto need_class_evict = [&]() -> bool {
    return use_item_classes_ && x_cls < class_cap_.size() &&
           class_cnt_[x_cls] >= class_cap_[x_cls];
  };

  bool skip_admit = false;
  if (need_evict()) {
    // Keys that depend on the advancing request cursor (kDueClamped) or on
    // the current token's RLS preds (rls_blend < 1) go stale in the heap
    // between accesses; refresh all resident keys lazily on eviction
    // pressure, mirroring the kEmaRlsHazard scores_dirty_ protocol.
    const bool keys_time_vary =
        (cfg_.hawkeye_key_mode == HawkeyeKeyMode::kDueClamped) ||
        (cfg_.hawkeye_rls_blend < 1.0);
    if (scores_dirty_ && keys_time_vary) {
      for (int32_t j = 0; j < nc_; ++j) {
        cscore_[j] = HawkeyeNegKey(clist_[j], req_id);
      }
      for (int32_t i = (nc_ >> 1) - 1; i >= 0; --i) {
        HeapSiftDown(i);
      }
      scores_dirty_ = false;
    }
    guard_hold_buf_.clear();
    while (need_evict() && nc_ > 0) {
      // 1-hit stream-through bypass: incoming key >= max resident key.
      if (cfg_.hawkeye_allow_bypass && guard_hold_buf_.empty() &&
          HawkeyeNegKey(x, req_id) <= cscore_[0]) {
        stats_.hopt_bypasses++;
        skip_admit = true;
        break;
      }
      const int32_t v = clist_[0];
      nc_--;
      if (nc_ > 0) {
        const int32_t mv = clist_[nc_];
        clist_[0] = mv;
        cscore_[0] = cscore_[nc_];
        pos_[mv] = 0;
        HeapSiftDown(0);
      }
      if (need_class_evict() && item_class_[v] != x_cls) {
        pos_[v] = -1;
        guard_hold_buf_.push_back(v);
        continue;
      }
      if (cfg_.burst_guard_reqs > 0 &&
          (req_id - ins_req_[v]) < cfg_.burst_guard_reqs) {
        pos_[v] = -1;
        guard_hold_buf_.push_back(v);
        continue;
      }
      const double vsz = item_size_[v];
      in_c_[v] = 0;
      pos_[v] = -1;
      used_bytes_ -= vsz;
      if (use_item_classes_ && item_class_[v] < class_cnt_.size() &&
          class_cnt_[item_class_[v]] > 0) {
        class_cnt_[item_class_[v]]--;
      }
      res.evicted_count++;
      res.evicted_bytes += static_cast<uint64_t>(vsz);
      stats_.evictions++;
      if (out_evicted) out_evicted->push_back(v);
    }
    // Heap emptied while still needing eviction: evict held-back items.
    for (size_t gi = 0; gi < guard_hold_buf_.size(); ++gi) {
      if (!need_evict()) break;
      const int32_t v = guard_hold_buf_[gi];
      if (v < 0) continue;
      if (need_class_evict() && item_class_[v] != x_cls) continue;
      const double vsz = item_size_[v];
      in_c_[v] = 0;
      pos_[v] = -1;
      used_bytes_ -= vsz;
      if (use_item_classes_ && item_class_[v] < class_cnt_.size() &&
          class_cnt_[item_class_[v]] > 0) {
        class_cnt_[item_class_[v]]--;
      }
      res.evicted_count++;
      res.evicted_bytes += static_cast<uint64_t>(vsz);
      stats_.evictions++;
      if (out_evicted) out_evicted->push_back(v);
      guard_hold_buf_[gi] = -1;
    }
    for (size_t gi = 0; gi < guard_hold_buf_.size(); ++gi) {
      const int32_t g = guard_hold_buf_[gi];
      if (g < 0) continue;
      const int32_t idx = nc_++;
      pos_[g] = idx;
      clist_[idx] = g;
      cscore_[idx] = HawkeyeNegKey(g, req_id);
      HeapSiftUp(idx);
    }
    guard_hold_buf_.clear();
  }

  if (!need_evict() && !skip_admit) {
    in_c_[x] = 1;
    ins_req_[x] = req_id;
    used_bytes_ += sz;
    if (use_item_classes_ && x_cls < class_cnt_.size()) {
      class_cnt_[x_cls]++;
    }
    const int32_t idx = nc_++;
    pos_[x] = idx;
    clist_[idx] = x;
    cscore_[idx] = HawkeyeNegKey(x, req_id);
    HeapSiftUp(idx);
  }

  stats_.resident_bytes = static_cast<uint64_t>(used_bytes_);
  stats_.resident_items = static_cast<uint32_t>(nc_);
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  return res;
}

void UnifiedExpertCache::SetClassCaps(const std::vector<uint32_t>& caps) {
  if (!use_item_classes_ || caps.size() != class_cap_.size()) return;
  class_cap_ = caps;
}

CacheAccessResult UnifiedExpertCache::Access(
    int32_t item_id, std::vector<int32_t>* out_evicted, bool polluted) {
  if (polluted) {
    // H1c rejected-draft zero-pollution: the access leaves zero cache-state
    // trace (no EMA / frequency / reuse-distance updates, never admitted);
    // only hit/miss accounting is recorded.
    CacheAccessResult res{};
    req_seq_++;
    stats_.total_requests++;
    if (item_id >= 0 && static_cast<size_t>(item_id) < in_c_.size() &&
        IsResident(item_id)) {
      res.hit = true;
      stats_.hits++;
    } else {
      stats_.misses++;
      if (item_id >= 0 && static_cast<size_t>(item_id) < item_size_.size()) {
        stats_.miss_bytes += static_cast<uint64_t>(item_size_[item_id]);
      }
    }
    return res;
  }
  if (cfg_.policy == EvictionPolicy::kUS3Fifo) {
    return AccessS3Fifo(item_id, out_evicted);
  }
  if (cfg_.policy == EvictionPolicy::kSieveGuarded) {
    return AccessSieveGuarded(item_id, out_evicted);
  }
  if (cfg_.policy == EvictionPolicy::kHoptNextUse) {
    // Blueprint B1: reuses the AccessEmaRls residency/heap machinery with
    // the next-use key score (ComputeItemScore branch) + 1-hit bypass.
    return AccessEmaRls(item_id, out_evicted);
  }
  if (cfg_.policy == EvictionPolicy::kHawkeyeReuseEma) {
    return AccessHawkeye(item_id, out_evicted);
  }
  return AccessEmaRls(item_id, out_evicted);
}

void UnifiedExpertCache::RunTrace(int64_t n_reqs, const int32_t* items,
                                  const int32_t* tok_of_req, int32_t n_tok,
                                  const float* pred_all, uint8_t* out_miss) {
  const int64_t n_exp_tot =
      static_cast<int64_t>(cfg_.n_layers) * cfg_.n_experts;
  for (int64_t i = 0; i < n_reqs; ++i) {
    const int32_t t = tok_of_req[i];
    if (t != cur_tok_) {
      const int32_t pt = t - cfg_.pred_lag;
      const float* p = nullptr;
      if (pred_all != nullptr && pt >= cfg_.start_pred_tok && pt < n_tok) {
        p = pred_all + static_cast<int64_t>(pt) * n_exp_tot;
      }
      BeginToken(t, p);
    }
    const CacheAccessResult r = Access(items[i], nullptr);
    out_miss[i] = r.hit ? 0 : 1;
  }
}

}  // namespace nc16

// ============================================================================
// C ABI exports for Python ctypes parity harness (tests/test_uring_rls.py)
// ============================================================================
extern "C" {

void nc16_rls_run_causal_trace(
    uint32_t n_layers, uint32_t n_experts, uint32_t latent_dim, uint32_t n_tok,
    uint32_t topk, uint32_t horizon, float gamma, float forget, float lambda,
    uint32_t update_every, uint32_t num_threads, int32_t compact_fp16_state,
    const float* h_by_layer, const int32_t* idx_by_layer, float* out_pred,
    uint64_t* out_state_bytes) {
  nc16::RlsPredictorConfig cfg;
  cfg.n_layers = n_layers;
  cfg.n_experts = n_experts;
  cfg.latent_dim = latent_dim;
  cfg.horizon = horizon;
  cfg.gamma = gamma;
  cfg.forget = forget;
  cfg.lambda = lambda;
  cfg.update_every = update_every;
  cfg.num_threads = num_threads;
  cfg.async_background_solve = false;  // Deterministic causal trace replay
  cfg.compact_fp16_state = (compact_fp16_state != 0);

  nc16::OnlineGeometricRls rls(cfg);
  if (out_state_bytes) *out_state_bytes = rls.PersistentStateBytes();
  rls.RunCausalTrace(n_tok, topk, h_by_layer, idx_by_layer, out_pred);
}

void nc16_cache_run_ema_rls(
    int64_t n_reqs, const int32_t* items, const double* item_size,
    const int32_t* item_exp, const int32_t* item_layer,
    const int32_t* tok_of_req, int32_t n_items, int32_t n_layers,
    int32_t n_experts, int32_t n_tok, double cap_bytes,
    const double* half_life_l, const double* alpha_l, double sz_beta,
    double w_slow, double slow_mult, const float* pred_all, int32_t pred_lag,
    int32_t mode, int32_t start_pred_tok, uint8_t* out_miss) {
  nc16::UnifiedCacheConfig cfg;
  cfg.policy = nc16::EvictionPolicy::kEmaRlsHazard;
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  cfg.n_layers = static_cast<uint32_t>(n_layers);
  cfg.n_experts = static_cast<uint32_t>(n_experts);
  cfg.n_items = static_cast<uint32_t>(n_items);
  cfg.sz_beta = sz_beta;
  cfg.w_slow = w_slow;
  cfg.slow_mult = slow_mult;
  cfg.blend_mode = static_cast<nc16::BlendMode>(mode);
  cfg.pred_lag = pred_lag;
  cfg.start_pred_tok = start_pred_tok;

  std::vector<double> sz_v(item_size, item_size + n_items);
  std::vector<int32_t> exp_v(item_exp, item_exp + n_items);
  std::vector<int32_t> lyr_v(item_layer, item_layer + n_items);
  nc16::UnifiedExpertCache cache(cfg, sz_v, exp_v, lyr_v);
  cache.SetPerLayerParams(
      std::vector<double>(half_life_l, half_life_l + n_layers),
      std::vector<double>(alpha_l, alpha_l + n_layers));
  cache.RunTrace(n_reqs, items, tok_of_req, n_tok, pred_all, out_miss);
}

void nc16_cache_run_s3fifo(
    int64_t n_reqs, const int32_t* items, const double* item_size,
    int32_t n_items, double cap_bytes, double small_frac, int32_t promo_thresh,
    double ghost_mult, int32_t keep_freq, uint8_t* out_miss) {
  nc16::UnifiedCacheConfig cfg;
  cfg.policy = nc16::EvictionPolicy::kUS3Fifo;
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  cfg.n_items = static_cast<uint32_t>(n_items);
  cfg.s3_small_frac = small_frac;
  cfg.s3_promo_thresh = promo_thresh;
  cfg.s3_ghost_mult = ghost_mult;
  cfg.s3_keep_freq = (keep_freq != 0);

  std::vector<double> sz_v(item_size, item_size + n_items);
  std::vector<int32_t> exp_v(n_items, 0);
  std::vector<int32_t> lyr_v(n_items, 0);
  nc16::UnifiedExpertCache cache(cfg, sz_v, exp_v, lyr_v);
  std::vector<int32_t> dummy_tok(static_cast<size_t>(n_reqs), 0);
  cache.RunTrace(n_reqs, items, dummy_tok.data(), 1, nullptr, out_miss);
}

void nc16_cache_run_dual_ema_rls(
    int64_t n_reqs, const int32_t* items, const double* item_size,
    const int32_t* item_exp, const int32_t* item_layer,
    const int32_t* tok_of_req, int32_t n_items, int32_t n_layers,
    int32_t n_experts, int32_t n_tok, double cap_bytes,
    const double* half_life_l, const double* alpha_l,
    const double* layer_mult_l, double sz_beta, double w_slow,
    double slow_mult, int64_t burst_guard_reqs, const float* pred_all,
    int32_t pred_lag, int32_t mode, int32_t start_pred_tok,
    uint8_t* out_miss) {
  nc16::UnifiedCacheConfig cfg;
  cfg.policy = nc16::EvictionPolicy::kEmaRlsHazard;
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  cfg.n_layers = static_cast<uint32_t>(n_layers);
  cfg.n_experts = static_cast<uint32_t>(n_experts);
  cfg.n_items = static_cast<uint32_t>(n_items);
  cfg.sz_beta = sz_beta;
  cfg.w_slow = w_slow;
  cfg.slow_mult = slow_mult;
  cfg.burst_guard_reqs = burst_guard_reqs;
  cfg.blend_mode = static_cast<nc16::BlendMode>(mode);
  cfg.pred_lag = pred_lag;
  cfg.start_pred_tok = start_pred_tok;

  std::vector<double> sz_v(item_size, item_size + n_items);
  std::vector<int32_t> exp_v(item_exp, item_exp + n_items);
  std::vector<int32_t> lyr_v(item_layer, item_layer + n_items);
  nc16::UnifiedExpertCache cache(cfg, sz_v, exp_v, lyr_v);
  cache.SetPerLayerParams(
      std::vector<double>(half_life_l, half_life_l + n_layers),
      std::vector<double>(alpha_l, alpha_l + n_layers));
  if (layer_mult_l != nullptr) {
    cache.SetLayerMultipliers(
        std::vector<double>(layer_mult_l, layer_mult_l + n_layers));
  }
  cache.RunTrace(n_reqs, items, tok_of_req, n_tok, pred_all, out_miss);
}

void nc16_cache_run_sieve_guarded(
    int64_t n_reqs, const int32_t* items, const double* item_size,
    int32_t n_items, double cap_bytes, int64_t guard_reqs, uint8_t* out_miss) {
  nc16::UnifiedCacheConfig cfg;
  cfg.policy = nc16::EvictionPolicy::kSieveGuarded;
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  cfg.n_items = static_cast<uint32_t>(n_items);
  cfg.burst_guard_reqs = guard_reqs;

  std::vector<double> sz_v(item_size, item_size + n_items);
  std::vector<int32_t> exp_v(n_items, 0);
  std::vector<int32_t> lyr_v(n_items, 0);
  nc16::UnifiedExpertCache cache(cfg, sz_v, exp_v, lyr_v);
  std::vector<int32_t> dummy_tok(static_cast<size_t>(n_reqs), 0);
  cache.RunTrace(n_reqs, items, dummy_tok.data(), 1, nullptr, out_miss);
}

}  // extern "C"
